import json
import time
import math
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import spearmanr, wilcoxon, rankdata
from cec22_worker import eval_cec22_job


def paired_wilcoxon(prop, base, higher_is_better=True):
    diff = (np.asarray(prop) - np.asarray(base)) if higher_is_better else (np.asarray(base) - np.asarray(prop))
    nz = diff[np.abs(diff) > 1e-9]
    w, t, l = int(np.sum(diff > 1e-9)), int(np.sum(np.abs(diff) <= 1e-9)), int(np.sum(diff < -1e-9))
    if len(nz) == 0:
        return 1.0, 0.0, (w, t, l)
    rk = rankdata(np.abs(nz))
    wp, wm = float(np.sum(rk[nz > 0])), float(np.sum(rk[nz < 0]))
    rrb = (wp - wm) / max(wp + wm, 1e-12)
    try:
        _, pv = wilcoxon(nz, alternative="two-sided")
        pv = float(pv)
    except ValueError:
        pv = 1.0
    return pv, float(rrb), (w, t, l)


def holm_bonferroni(p_vals):
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.empty(m)
    rmax = 0.0
    for ri, idx in enumerate(order):
        rmax = max(rmax, min(1.0, p_vals[idx] * (m - ri)))
        adj[idx] = rmax
    return [float(x) for x in adj]


def bootstrap_ci95(values, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    vals = np.asarray(values, dtype=np.float64)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    lo, hi = np.percentile(vals[idx].mean(axis=1), [2.5, 97.5])
    return float(lo), float(hi)


def main():
    t0 = time.perf_counter()
    # 1. Run DVFO vs jSO on CEC 2022 D=20 (MaxFEs=30000, 15 paired seeds)
    funcs = list(range(1, 13))
    jobs = [(fid, 20, 30000, a, 2000 + s * 29) for fid in funcs for a in ["DVFO", "jSO"] for s in range(15)]
    res_d20 = {(fid, a): [] for fid in funcs for a in ["DVFO", "jSO"]}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for fid, a, seed, bf, rt in ex.map(eval_cec22_job, jobs):
            res_d20[(fid, a)].append(bf)

    print(f"=== CEC 2022 D=20: DVFO vs jSO (MaxFEs=30000, 15 Paired Seeds) | {time.perf_counter()-t0:.1f}s ===", flush=True)
    d_vals, j_vals = [], []
    for fid in funcs:
        m1, s1 = float(np.mean(res_d20[(fid, "DVFO")])), float(np.std(res_d20[(fid, "DVFO")]))
        m2, s2 = float(np.mean(res_d20[(fid, "jSO")])), float(np.std(res_d20[(fid, "jSO")]))
        d_vals.append(m1); j_vals.append(m2)
        print(f"  F{fid:<2}: DVFO={m1:.2e}+/-{s1:.1e} | jSO={m2:.2e}+/-{s2:.1e}", flush=True)
    pv, rrb, wtl = paired_wilcoxon(d_vals, j_vals, higher_is_better=False)
    print(f"  Wilcoxon DVFO vs jSO (D=20, 12 funcs): p={pv:.4f}, r_rb={rrb:+.3f}, W/T/L={wtl[0]}/{wtl[1]}/{wtl[2]}", flush=True)

    # 2. Post-Hoc Nogueira Phi_hat Analysis + 95% CIs across 16 clean datasets
    with open("dvfo_q1_16datasets_results.json") as f:
        res16 = json.load(f)
    ds_names = list(res16.keys())
    algs = ["DVFO", "L-SHADE-Iso", "L-SHADE-Reg", "L-SHADE", "EO", "CMA-ES", "gbest-PSO"]

    print("\n=== NOGUEIRA PHI_HAT STABILITY SUMMARY (N=16 CLEAN DATASETS) ===", flush=True)
    print(f"{'Optimizer':<12} | {'Mean +/- SD':<16} | {'95% Boot CI':<19}")
    print("-" * 54)
    phi_vecs = {}
    for a in algs:
        vec = np.array([res16[dn][a]["nogueira_phi"] for dn in ds_names], dtype=np.float64)
        phi_vecs[a] = vec
        lo, hi = bootstrap_ci95(vec)
        print(f"{a:<12} | {vec.mean():.4f} +/- {vec.std(ddof=1):.4f} | [{lo:.4f}, {hi:.4f}]", flush=True)

    print("\n=== POST-HOC PAIRWISE WILCOXON ON NOGUEIRA PHI_HAT (DVFO vs BASELINES, N=16) ===", flush=True)
    bases = ["L-SHADE-Iso", "L-SHADE-Reg", "L-SHADE", "EO", "CMA-ES", "gbest-PSO"]
    rps, rbs, wtls = [], [], []
    for b in bases:
        p_v, r_v, w_v = paired_wilcoxon(phi_vecs["DVFO"], phi_vecs[b], higher_is_better=True)
        rps.append(p_v); rbs.append(r_v); wtls.append(w_v)
    for b, p_v, ap_v, r_v, w_v in zip(bases, rps, holm_bonferroni(rps), rbs, wtls):
        print(f"  DVFO vs {b:<12}: raw_p={p_v:.4f}, holm_p={ap_v:.4f}, r_rb={r_v:+.3f}, W/T/L={w_v[0]}/{w_v[1]}/{w_v[2]}", flush=True)

    # 3. Generalization-Stability-Sparsity Trade-Off Correlation (Dataset-Level N=16)
    print("\n=== GENERALIZATION-STABILITY-SPARSITY TRADE-OFF (N=16 DATASET MEANS) ===", flush=True)
    for a in algs:
        aucs = [np.mean(res16[dn][a]["test_auc"]) for dn in ds_names]
        phis = [res16[dn][a]["nogueira_phi"] for dn in ds_names]
        prns = [np.mean(res16[dn][a]["sparsity_pct"]) for dn in ds_names]
        r_pa, p_pa = spearmanr(phis, aucs)
        r_sa, p_sa = spearmanr(prns, aucs)
        print(f"  {a:<12}: rho(Phi, AUC)={r_pa:+.3f} (p={p_pa:.3f}) | rho(Pruned%, AUC)={r_sa:+.3f} (p={p_sa:.3f})", flush=True)

    with open("dvfo_q1_final_polish.json", "w", encoding="utf-8") as f:
        json.dump({
            "cec22_d20_dvfo_vs_jso": {str(k): v for k, v in res_d20.items()},
            "nogueira_phi_summary": {a: {"mean": float(phi_vecs[a].mean()), "sd": float(phi_vecs[a].std(ddof=1))} for a in algs},
        }, f, indent=2)


if __name__ == "__main__":
    main()
