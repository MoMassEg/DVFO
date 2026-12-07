import json
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

from cec22_worker import eval_cec22_job, run_dvfo


def paired_wilcoxon(prop, base, higher_is_better=True):
    diff = (np.asarray(prop) - np.asarray(base)) if higher_is_better else (np.asarray(base) - np.asarray(prop))
    nz = diff[np.abs(diff) > 1e-9]
    w = int(np.sum(diff > 1e-9))
    t = int(np.sum(np.abs(diff) <= 1e-9))
    l = int(np.sum(diff < -1e-9))
    if len(nz) == 0:
        return 1.0, 0.0, (w, t, l)
    rk = rankdata(np.abs(nz))
    wp = float(np.sum(rk[nz > 0]))
    wm = float(np.sum(rk[nz < 0]))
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


def run_cec_ablation_15seeds():
    t0 = time.perf_counter()
    variants = ["DVFO", "DVFO-NoHop", "DVFO-NoLoc", "DVFO-NoNLII", "DVFO-NoMAD"]
    jobs = [(fid, 10, 30000, v, s) for fid in range(1, 13) for v in variants for s in range(15)]
    raw = {f"F{fid}": {v: [] for v in variants} for fid in range(1, 13)}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for fid, v, seed, bf, rt in ex.map(eval_cec22_job, jobs):
            raw[f"F{fid}"][v].append((seed, float(bf)))
    summary = {}
    mat = np.zeros((12, len(variants)))
    for fi in range(12):
        fk = f"F{fi+1}"
        summary[fk] = {}
        for vi, v in enumerate(variants):
            vals = [x[1] for x in sorted(raw[fk][v], key=lambda z: z[0])]
            summary[fk][v] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}
            mat[fi, vi] = float(np.mean(vals))
    chi2, p_fr = friedmanchisquare(*[mat[:, j] for j in range(len(variants))])
    ranks = np.mean([rankdata(mat[i]) for i in range(12)], axis=0)
    print(f"[1/3] CEC 2022 D=10 Ablation (15 seeds) done in {time.perf_counter()-t0:.1f}s | Friedman chi2={chi2:.4f}, p={p_fr:.4f}", flush=True)
    return {
        "variants": variants,
        "per_func": summary,
        "friedman_chi2": float(chi2),
        "friedman_p": float(p_fr),
        "mean_ranks": {v: float(ranks[i]) for i, v in enumerate(variants)},
    }


def main():
    out_path = "dvfo_q1_reviewer_fixes.json"
    try:
        with open(out_path) as f:
            out_data = json.load(f)
    except FileNotFoundError:
        out_data = {}

    # 1. CPU-only CEC 2022 D=10 Ablation (15 seeds) before importing torch
    if "cec_ablation_15seeds" not in out_data:
        out_data["cec_ablation_15seeds"] = run_cec_ablation_15seeds()
        with open(out_path, "w") as f:
            json.dump(out_data, f, indent=2)
    else:
        print("[1/3] CEC 2022 D=10 Ablation (15 seeds) already cached.", flush=True)

    # Now safe to import torch and ML suite
    import torch
    from sklearn.model_selection import StratifiedShuffleSplit
    from run_q1_ml_expanded import (
        DEVICE,
        GPUKernelRidgeProblem,
        load_16_datasets,
        nogueira_stability,
        run_cmaes,
        run_eo,
        run_lshade_gpu,
        run_pso,
    )

    with open("dvfo_q1_16datasets_results.json") as f:
        base_16 = json.load(f)

    # 2. All-16-Dataset ML Component Ablation (15 paired splits)
    t_ml = time.perf_counter()
    datasets_16 = load_16_datasets(600)
    abl_specs = [
        ("DVFO-NoHop", {"use_multihop": False}),
        ("DVFO-NoLoc", {"use_centroid": False}),
        ("DVFO-NoNLII", {"use_nlii": False}),
        ("DVFO-NoMAD", {"use_mad": False}),
    ]
    abl_variants = ["DVFO-Full", "DVFO-NoHop", "DVFO-NoLoc", "DVFO-NoNLII", "DVFO-NoMAD"]
    ml_abl_res = out_data.get("ml_ablation_16", {}).get("per_dataset", {})

    for ds in datasets_16:
        dn = ds["name"]
        if dn in ml_abl_res:
            print(f"  [ML Ablation] {dn:<18} (cached)", flush=True)
            continue
        X_all, y_all = ds["X"], ds["y"]
        splits = list(StratifiedShuffleSplit(n_splits=15, test_size=0.20, random_state=2026).split(X_all, y_all))
        dvfo_raw = base_16[dn]["DVFO"]
        ds_res = {
            "DVFO-Full": {
                "raw_loocv_mean": float(np.mean(dvfo_raw["raw_loocv"])),
                "test_auc_mean": float(np.mean(dvfo_raw["test_auc"])),
                "test_auc_std": float(np.std(dvfo_raw["test_auc"], ddof=1)),
                "sparsity_pct_mean": float(np.mean(dvfo_raw["sparsity_pct"])),
                "nogueira_phi": float(dvfo_raw["nogueira_phi"]),
                "raw_loocv_splits": dvfo_raw["raw_loocv"],
                "test_auc_splits": dvfo_raw["test_auc"],
            }
        }
        masks = {v: [] for v, _ in abl_specs}
        per_split = {v: {"raw_loocv": [], "test_auc": [], "sparsity_pct": [], "runtime": []} for v, _ in abl_specs}

        t_ds = time.perf_counter()
        for s_idx, (tr, te) in enumerate(splits):
            seed = 1000 + s_idx * 37
            for vname, kw in abl_specs:
                p = GPUKernelRidgeProblem(X_all[tr], y_all[tr], X_all[te], y_all[te], max_fes=3000, sparsity_eta=0.02, device=DEVICE)
                out = run_dvfo(p, seed=seed, **kw)
                p.fe_count = 0
                m = p.evaluate_heldout_test(out["best_x"])
                per_split[vname]["raw_loocv"].append(m["raw_loocv"])
                per_split[vname]["test_auc"].append(m["test_auc"])
                per_split[vname]["sparsity_pct"].append(m["sparsity_pct"])
                per_split[vname]["runtime"].append(out["runtime"])
                masks[vname].append(m["selected_mask"])

        for vname, _ in abl_specs:
            ds_res[vname] = {
                "raw_loocv_mean": float(np.mean(per_split[vname]["raw_loocv"])),
                "test_auc_mean": float(np.mean(per_split[vname]["test_auc"])),
                "test_auc_std": float(np.std(per_split[vname]["test_auc"], ddof=1)),
                "sparsity_pct_mean": float(np.mean(per_split[vname]["sparsity_pct"])),
                "runtime_mean": float(np.mean(per_split[vname]["runtime"])),
                "nogueira_phi": float(nogueira_stability(masks[vname])),
                "raw_loocv_splits": per_split[vname]["raw_loocv"],
                "test_auc_splits": per_split[vname]["test_auc"],
            }
        ml_abl_res[dn] = ds_res
        print(
            f"  [ML Ablation] {dn:<18} ({time.perf_counter()-t_ds:.1f}s) | "
            f"Full={ds_res['DVFO-Full']['test_auc_mean']:.2f} "
            f"NoHop={ds_res['DVFO-NoHop']['test_auc_mean']:.2f} "
            f"NoLoc={ds_res['DVFO-NoLoc']['test_auc_mean']:.2f} "
            f"NoNLII={ds_res['DVFO-NoNLII']['test_auc_mean']:.2f} "
            f"NoMAD={ds_res['DVFO-NoMAD']['test_auc_mean']:.2f}",
            flush=True,
        )
        out_data["ml_ablation_16"] = {"per_dataset": ml_abl_res}
        with open(out_path, "w") as f:
            json.dump(out_data, f, indent=2)

    # Dataset-level statistical tests for 16-dataset ML Ablation
    ds_names = [ds["name"] for ds in datasets_16]
    abl_stats = {}
    for metric_key, hib in [
        ("test_auc_mean", True),
        ("raw_loocv_mean", False),
        ("nogueira_phi", True),
        ("sparsity_pct_mean", True),
    ]:
        mat = np.array([[ml_abl_res[dn][v][metric_key] for v in abl_variants] for dn in ds_names])
        chi2, p_fr = friedmanchisquare(*[mat[:, j] for j in range(len(abl_variants))])
        ranks = np.mean([rankdata(-mat[i] if hib else mat[i]) for i in range(len(ds_names))], axis=0)
        raw_ps, rrbs, wtls = [], [], []
        for j in range(1, len(abl_variants)):
            pv, rrb, wtl = paired_wilcoxon(mat[:, 0], mat[:, j], higher_is_better=hib)
            raw_ps.append(pv)
            rrbs.append(rrb)
            wtls.append(wtl)
        holm_ps = holm_bonferroni(raw_ps)
        abl_stats[metric_key] = {
            "friedman_chi2": float(chi2),
            "friedman_p": float(p_fr),
            "mean_ranks": {v: float(ranks[j]) for j, v in enumerate(abl_variants)},
            "pairwise_vs_full": {
                abl_variants[j + 1]: {
                    "raw_p": float(raw_ps[j]),
                    "holm_p": float(holm_ps[j]),
                    "r_rb": float(rrbs[j]),
                    "wtl": list(wtls[j]),
                }
                for j in range(len(raw_ps))
            },
        }
    out_data["ml_ablation_16"]["stats"] = abl_stats
    with open(out_path, "w") as f:
        json.dump(out_data, f, indent=2)
    print(f"[2/3] All-16 ML Ablation done in {time.perf_counter()-t_ml:.1f}s", flush=True)

    # 3. Subsampling Sensitivity Check: Full Diabetes (n=768) & Full Credit-G (n=1000)
    t_sub = time.perf_counter()
    full_ds_list = [ds for ds in load_16_datasets(max_samples=5000) if ds["name"] in {"Diabetes", "Credit-G"}]
    algs = ["DVFO", "L-SHADE-Iso", "L-SHADE-Reg", "L-SHADE", "EO", "CMA-ES", "gbest-PSO"]
    sub_res = {}
    for ds in full_ds_list:
        dn = ds["name"]
        X_all, y_all = ds["X"], ds["y"]
        splits = list(StratifiedShuffleSplit(n_splits=15, test_size=0.20, random_state=2026).split(X_all, y_all))
        res = {a: {"raw_loocv": [], "test_auc": [], "test_bacc": [], "test_mcc": [], "sparsity_pct": []} for a in algs}
        masks = {a: [] for a in algs}
        t_ds = time.perf_counter()
        for s_idx, (tr, te) in enumerate(splits):
            seed = 1000 + s_idx * 37
            p_dvfo = GPUKernelRidgeProblem(X_all[tr], y_all[tr], X_all[te], y_all[te], max_fes=3000, sparsity_eta=0.02, device=DEVICE)
            out_dvfo = run_dvfo(p_dvfo, seed=seed)
            dvfo_loss = out_dvfo["best_f"]

            def _mk(eta=0.02):
                return GPUKernelRidgeProblem(X_all[tr], y_all[tr], X_all[te], y_all[te], 3000, eta, DEVICE)

            runs = [
                ("DVFO", out_dvfo),
                ("L-SHADE-Iso", run_lshade_gpu(_mk(0.02), seed, target_loss=dvfo_loss)),
                ("L-SHADE-Reg", run_lshade_gpu(_mk(0.06), seed)),
                ("L-SHADE", run_lshade_gpu(_mk(0.02), seed)),
                ("EO", run_eo(_mk(0.02), seed)),
                ("CMA-ES", run_cmaes(_mk(0.02), seed)),
                ("gbest-PSO", run_pso(_mk(0.02), seed)),
            ]
            for alg, out in runs:
                p_dvfo.fe_count = 0
                m = p_dvfo.evaluate_heldout_test(out["best_x"])
                res[alg]["raw_loocv"].append(m["raw_loocv"])
                res[alg]["test_auc"].append(m["test_auc"])
                res[alg]["test_bacc"].append(m["test_bacc"])
                res[alg]["test_mcc"].append(m["test_mcc"])
                res[alg]["sparsity_pct"].append(m["sparsity_pct"])
                masks[alg].append(m["selected_mask"])

        sub_res[dn] = {"n_full": int(ds["n"]), "d": int(ds["d"]), "optimizers": {}}
        for alg in algs:
            sub_res[dn]["optimizers"][alg] = {
                "raw_loocv_mean": float(np.mean(res[alg]["raw_loocv"])),
                "test_auc_mean": float(np.mean(res[alg]["test_auc"])),
                "test_auc_std": float(np.std(res[alg]["test_auc"], ddof=1)),
                "test_bacc_mean": float(np.mean(res[alg]["test_bacc"])),
                "test_mcc_mean": float(np.mean(res[alg]["test_mcc"])),
                "sparsity_pct_mean": float(np.mean(res[alg]["sparsity_pct"])),
                "nogueira_phi": float(nogueira_stability(masks[alg])),
            }
        print(f"  [Full-n Check] {dn} (n={ds['n']}) done in {time.perf_counter()-t_ds:.1f}s", flush=True)
        out_data["subsampling_sensitivity"] = sub_res
        with open(out_path, "w") as f:
            json.dump(out_data, f, indent=2)

    print(f"[3/3] Subsampling Sensitivity done in {time.perf_counter()-t_sub:.1f}s", flush=True)


if __name__ == "__main__":
    main()
