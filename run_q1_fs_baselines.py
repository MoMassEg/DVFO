import json
import time
import numpy as np
from scipy.stats import friedmanchisquare, rankdata, wilcoxon
from sklearn.model_selection import StratifiedShuffleSplit

from cec22_worker import run_dvfo
from run_q1_ml_expanded import (
    DEVICE,
    GPUKernelRidgeProblem,
    holm_bonferroni,
    load_16_datasets,
    nogueira_stability,
    paired_wilcoxon,
    run_eo,
    run_lshade_gpu,
)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def run_bpso(prob, seed, n_pop=30):
    """Binary-Continuous Hybrid PSO (Kennedy & Eberhart 1997) for wrapper FS + (gamma, alpha)."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    d, D = prob.d, prob.D
    lb_hp, ub_hp = prob.lb[d:], prob.ub[d:]
    span_hp = ub_hp - lb_hp

    X_bin = (rng.random((n_pop, d)) > 0.5).astype(np.float64)
    V_bin = rng.uniform(-1.0, 1.0, size=(n_pop, d))
    X_hp = lb_hp + rng.random((n_pop, 2)) * span_hp
    V_hp = rng.uniform(-0.2 * span_hp, 0.2 * span_hp, size=(n_pop, 2))

    X = np.hstack([X_bin, X_hp])
    f_X = prob.evaluate_batch(X)
    pbest_X, pbest_f = X.copy(), f_X.copy()
    gi = int(np.argmin(f_X))
    gbest_X, gbest_f = X[gi].copy(), float(f_X[gi])

    while prob.fe_count < prob.max_fes:
        B = min(n_pop, prob.max_fes - prob.fe_count)
        w_in = 0.72 - 0.32 * (prob.fe_count / prob.max_fes)
        r1, r2 = rng.random((B, d)), rng.random((B, d))
        V_bin[:B] = np.clip(
            w_in * V_bin[:B] + 1.5 * r1 * (pbest_X[:B, :d] - X_bin[:B]) + 1.5 * r2 * (gbest_X[:d] - X_bin[:B]),
            -4.0,
            4.0,
        )
        X_bin[:B] = (rng.random((B, d)) < _sigmoid(V_bin[:B])).astype(np.float64)

        r1h, r2h = rng.random((B, 2)), rng.random((B, 2))
        V_hp[:B] = w_in * V_hp[:B] + 1.5 * r1h * (pbest_X[:B, d:] - X_hp[:B]) + 1.5 * r2h * (gbest_X[d:] - X_hp[:B])
        X_hp[:B] = np.clip(X_hp[:B] + V_hp[:B], lb_hp, ub_hp)

        X_cand = np.hstack([X_bin[:B], X_hp[:B]])
        f_cand = prob.evaluate_batch(X_cand)
        for i in range(B):
            if f_cand[i] < pbest_f[i]:
                pbest_f[i] = float(f_cand[i])
                pbest_X[i] = X_cand[i].copy()
            if f_cand[i] < gbest_f:
                gbest_f = float(f_cand[i])
                gbest_X = X_cand[i].copy()
    return {"best_f": gbest_f, "best_x": gbest_X, "runtime": time.perf_counter() - t0}


def run_bgwo(prob, seed, n_pop=30):
    """Binary-Continuous Grey Wolf Optimizer (Emary et al. 2016) for wrapper FS + (gamma, alpha)."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    d, D = prob.d, prob.D
    lb_hp, ub_hp = prob.lb[d:], prob.ub[d:]
    span_hp = ub_hp - lb_hp

    X_bin = (rng.random((n_pop, d)) > 0.5).astype(np.float64)
    X_hp = lb_hp + rng.random((n_pop, 2)) * span_hp
    X = np.hstack([X_bin, X_hp])
    f_X = prob.evaluate_batch(X)

    order = np.argsort(f_X)
    alpha_X, alpha_f = X[order[0]].copy(), float(f_X[order[0]])
    beta_X, beta_f = X[order[1]].copy(), float(f_X[order[1]])
    delta_X, delta_f = X[order[2]].copy(), float(f_X[order[2]])

    while prob.fe_count < prob.max_fes:
        B = min(n_pop, prob.max_fes - prob.fe_count)
        a = 2.0 * (1.0 - prob.fe_count / prob.max_fes)
        leaders = [alpha_X, beta_X, delta_X]

        # Binary wolf position update via sigmoid bstep (Emary et al. 2016)
        b_votes = np.zeros((B, d), dtype=np.float64)
        hp_votes = np.zeros((B, 2), dtype=np.float64)
        for L_X in leaders:
            A1 = 2.0 * a * rng.random((B, d)) - a
            C1 = 2.0 * rng.random((B, d))
            D_l = np.abs(C1 * L_X[:d] - X[:B, :d])
            cstep = _sigmoid(10.0 * (A1 * D_l - 0.5))
            bstep = (cstep >= rng.random((B, d))).astype(np.float64)
            X_l = ((L_X[:d] + bstep) >= 1.0).astype(np.float64)
            # Crossover-style stochastic binary step
            b_votes += np.where(rng.random((B, d)) < _sigmoid(10.0 * (L_X[:d] - 0.5) + A1 * D_l), 1.0, 0.0)

            A_h = 2.0 * a * rng.random((B, 2)) - a
            C_h = 2.0 * rng.random((B, 2))
            D_h = np.abs(C_h * L_X[d:] - X[:B, d:])
            hp_votes += L_X[d:] - A_h * D_h

        X_new_bin = (b_votes / 3.0 >= rng.random((B, d))).astype(np.float64)
        X_new_hp = np.clip(hp_votes / 3.0, lb_hp, ub_hp)
        X_cand = np.hstack([X_new_bin, X_new_hp])
        f_cand = prob.evaluate_batch(X_cand)

        X[:B], f_X[:B] = X_cand, f_cand
        for i in range(B):
            fi = float(f_cand[i])
            if fi < alpha_f:
                delta_f, delta_X = beta_f, beta_X.copy()
                beta_f, beta_X = alpha_f, alpha_X.copy()
                alpha_f, alpha_X = fi, X_cand[i].copy()
            elif fi < beta_f:
                delta_f, delta_X = beta_f, beta_X.copy()
                beta_f, beta_X = fi, X_cand[i].copy()
            elif fi < delta_f:
                delta_f, delta_X = fi, X_cand[i].copy()

    return {"best_f": alpha_f, "best_x": alpha_X, "runtime": time.perf_counter() - t0}


def run_bga(prob, seed, n_pop=30):
    """Binary-Continuous Genetic Algorithm (Tournament + Uniform Crossover + Bit-Flip) for wrapper FS."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    d, D = prob.d, prob.D
    lb_hp, ub_hp = prob.lb[d:], prob.ub[d:]
    span_hp = ub_hp - lb_hp

    X_bin = (rng.random((n_pop, d)) > 0.5).astype(np.float64)
    X_hp = lb_hp + rng.random((n_pop, 2)) * span_hp
    X = np.hstack([X_bin, X_hp])
    f_X = prob.evaluate_batch(X)
    bi = int(np.argmin(f_X))
    best_X, best_f = X[bi].copy(), float(f_X[bi])
    p_mut = max(1.0 / max(d, 1), 0.03)

    while prob.fe_count < prob.max_fes:
        B = min(n_pop, prob.max_fes - prob.fe_count)
        cand = np.empty((B, D), dtype=np.float64)
        for i in range(0, B, 2):
            # Tournament selection (k=3)
            t1 = rng.integers(0, n_pop, size=3)
            t2 = rng.integers(0, n_pop, size=3)
            p1 = X[t1[int(np.argmin(f_X[t1]))]]
            p2 = X[t2[int(np.argmin(f_X[t2]))]]
            # Uniform crossover on binary part
            mask = rng.random(d) < 0.5
            c1_b = np.where(mask, p1[:d], p2[:d])
            c2_b = np.where(mask, p2[:d], p1[:d])
            # Bit-flip mutation
            c1_b = np.where(rng.random(d) < p_mut, 1.0 - c1_b, c1_b)
            c2_b = np.where(rng.random(d) < p_mut, 1.0 - c2_b, c2_b)
            # Arithmetic crossover + Gaussian mutation on (gamma, alpha)
            alp = rng.random(2)
            c1_h = np.clip(alp * p1[d:] + (1.0 - alp) * p2[d:] + rng.normal(0.0, 0.1 * span_hp), lb_hp, ub_hp)
            c2_h = np.clip(alp * p2[d:] + (1.0 - alp) * p1[d:] + rng.normal(0.0, 0.1 * span_hp), lb_hp, ub_hp)
            cand[i] = np.concatenate([c1_b, c1_h])
            if i + 1 < B:
                cand[i + 1] = np.concatenate([c2_b, c2_h])

        f_cand = prob.evaluate_batch(cand)
        # Elitist generational replacement
        comb_X = np.vstack([X, cand])
        comb_f = np.concatenate([f_X, f_cand])
        keep = np.argsort(comb_f)[:n_pop]
        X, f_X = comb_X[keep], comb_f[keep]
        if f_X[0] < best_f:
            best_f = float(f_X[0])
            best_X = X[0].copy()

    return {"best_f": best_f, "best_x": best_X, "runtime": time.perf_counter() - t0}


def main():
    out_path = "dvfo_q1_fs_baselines.json"
    try:
        with open(out_path) as f:
            out_data = json.load(f)
    except FileNotFoundError:
        out_data = {}

    datasets_16 = load_16_datasets(600)
    fs_algs = [("BGWO", run_bgwo), ("BPSO", run_bpso), ("BGA", run_bga)]
    fs_res = out_data.get("fs_baselines_16", {})

    t_all = time.perf_counter()
    for ds in datasets_16:
        dn = ds["name"]
        if dn in fs_res:
            print(f"  [FS Baselines] {dn:<18} (cached)", flush=True)
            continue
        X_all, y_all = ds["X"], ds["y"]
        splits = list(StratifiedShuffleSplit(n_splits=15, test_size=0.20, random_state=2026).split(X_all, y_all))
        ds_res = {a: {"raw_loocv": [], "test_acc": [], "test_bacc": [], "test_mcc": [], "test_auc": [], "sparsity_pct": []} for a, _ in fs_algs}
        masks = {a: [] for a, _ in fs_algs}
        t_ds = time.perf_counter()
        for s_idx, (tr, te) in enumerate(splits):
            seed = 1000 + s_idx * 37
            for aname, fn in fs_algs:
                p = GPUKernelRidgeProblem(X_all[tr], y_all[tr], X_all[te], y_all[te], max_fes=3000, sparsity_eta=0.02, device=DEVICE)
                out = fn(p, seed=seed)
                p.fe_count = 0
                m = p.evaluate_heldout_test(out["best_x"])
                ds_res[aname]["raw_loocv"].append(m["raw_loocv"])
                ds_res[aname]["test_acc"].append(m["test_acc"])
                ds_res[aname]["test_bacc"].append(m["test_bacc"])
                ds_res[aname]["test_mcc"].append(m["test_mcc"])
                ds_res[aname]["test_auc"].append(m["test_auc"])
                ds_res[aname]["sparsity_pct"].append(m["sparsity_pct"])
                masks[aname].append(m["selected_mask"])

        for aname, _ in fs_algs:
            ds_res[aname]["nogueira_phi"] = float(nogueira_stability(masks[aname]))
        fs_res[dn] = ds_res
        out_data["fs_baselines_16"] = fs_res
        with open(out_path, "w") as f:
            json.dump(out_data, f, indent=2)
        print(
            f"  [FS Baselines] {dn:<18} ({time.perf_counter()-t_ds:.1f}s) | "
            + " ".join(f"{a}={np.mean(ds_res[a]['test_auc']):.2f}({ds_res[a]['nogueira_phi']:.2f})" for a, _ in fs_algs),
            flush=True,
        )

    # Madelon (D=502) Budget Sensitivity Check: MaxFEs = 15,000 (5x budget)
    if "madelon_15k" not in out_data:
        t_mad = time.perf_counter()
        mad_ds = next(ds for ds in datasets_16 if ds["name"] == "Madelon")
        X_all, y_all = mad_ds["X"], mad_ds["y"]
        splits = list(StratifiedShuffleSplit(n_splits=15, test_size=0.20, random_state=2026).split(X_all, y_all))
        mad_algs = ["DVFO", "L-SHADE", "EO", "BGWO"]
        mad_res = {a: {"raw_loocv": [], "test_auc": [], "sparsity_pct": []} for a in mad_algs}
        mad_masks = {a: [] for a in mad_algs}
        for s_idx, (tr, te) in enumerate(splits):
            seed = 1000 + s_idx * 37
            for aname, runner in [
                ("DVFO", lambda p, s: run_dvfo(p, seed=s)),
                ("L-SHADE", lambda p, s: run_lshade_gpu(p, s)),
                ("EO", lambda p, s: run_eo(p, s)),
                ("BGWO", lambda p, s: run_bgwo(p, s)),
            ]:
                p = GPUKernelRidgeProblem(X_all[tr], y_all[tr], X_all[te], y_all[te], max_fes=15000, sparsity_eta=0.02, device=DEVICE)
                out = runner(p, seed)
                p.fe_count = 0
                m = p.evaluate_heldout_test(out["best_x"])
                mad_res[aname]["raw_loocv"].append(m["raw_loocv"])
                mad_res[aname]["test_auc"].append(m["test_auc"])
                mad_res[aname]["sparsity_pct"].append(m["sparsity_pct"])
                mad_masks[aname].append(m["selected_mask"])
        mad_summary = {}
        for a in mad_algs:
            mad_summary[a] = {
                "raw_loocv_mean": float(np.mean(mad_res[a]["raw_loocv"])),
                "test_auc_mean": float(np.mean(mad_res[a]["test_auc"])),
                "test_auc_std": float(np.std(mad_res[a]["test_auc"], ddof=1)),
                "sparsity_pct_mean": float(np.mean(mad_res[a]["sparsity_pct"])),
                "nogueira_phi": float(nogueira_stability(mad_masks[a])),
            }
        out_data["madelon_15k"] = mad_summary
        with open(out_path, "w") as f:
            json.dump(out_data, f, indent=2)
        print(f"[Madelon 15k] Done in {time.perf_counter()-t_mad:.1f}s: {mad_summary}", flush=True)

    # Equal-Budget, Equal-Objective 8-Algorithm Statistical Comparison (N=16)
    with open("dvfo_q1_16datasets_results.json") as f:
        base_16 = json.load(f)
    eq_algs = ["DVFO", "L-SHADE", "EO", "CMA-ES", "gbest-PSO", "BGWO", "BPSO", "BGA"]
    ds_names = [ds["name"] for ds in datasets_16]
    eq_stats = {}
    for metric, hib in [("raw_loocv", False), ("test_auc", True), ("test_bacc", True), ("test_mcc", True), ("nogueira_phi", True)]:
        mat = np.zeros((len(ds_names), len(eq_algs)))
        for i, dn in enumerate(ds_names):
            for j, a in enumerate(eq_algs):
                src = base_16[dn][a] if a in base_16[dn] else fs_res[dn][a]
                mat[i, j] = src["nogueira_phi"] if metric == "nogueira_phi" else float(np.mean(src[metric]))
        chi2, p_fr = friedmanchisquare(*[mat[:, j] for j in range(len(eq_algs))])
        ranks = np.mean([rankdata(-mat[i] if hib else mat[i]) for i in range(len(ds_names))], axis=0)
        raw_ps, rrbs, wtls = [], [], []
        for j in range(1, len(eq_algs)):
            pv, rrb, wtl = paired_wilcoxon(mat[:, 0], mat[:, j], higher_is_better=hib)
            raw_ps.append(pv)
            rrbs.append(rrb)
            wtls.append(wtl)
        holm_ps = holm_bonferroni(raw_ps)
        # Nemenyi CD for k=8, N=16: q_alpha(0.05, k=8) = 3.031 -> CD = 3.031 * sqrt(8*9 / (6*16)) = 2.625
        cd = 3.031 * np.sqrt(len(eq_algs) * (len(eq_algs) + 1) / (6.0 * len(ds_names)))
        eq_stats[metric] = {
            "friedman_chi2": float(chi2),
            "friedman_p": float(p_fr),
            "nemenyi_cd": float(cd),
            "mean_ranks": {eq_algs[j]: float(ranks[j]) for j in range(len(eq_algs))},
            "pairwise_vs_dvfo": {
                eq_algs[j + 1]: {
                    "raw_p": float(raw_ps[j]),
                    "holm_p": float(holm_ps[j]),
                    "r_rb": float(rrbs[j]),
                    "wtl": list(wtls[j]),
                }
                for j in range(len(raw_ps))
            },
        }
    out_data["equal_budget_8alg_stats"] = eq_stats
    with open(out_path, "w") as f:
        json.dump(out_data, f, indent=2)
    print(f"All FS baselines & equal-budget 8-alg stats completed in {time.perf_counter()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
