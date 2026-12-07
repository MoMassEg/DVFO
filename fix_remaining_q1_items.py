import json
import time
import math
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import friedmanchisquare, rankdata, wilcoxon
from sklearn.model_selection import StratifiedShuffleSplit

from cec22_worker import eval_cec22_job, run_dvfo, run_lshade_np, run_eo_np, run_cmaes_np, run_pso_np


def main():
    t0 = time.perf_counter()

    # 1. Run jSO at CEC 2022 D=10 (15 seeds) BEFORE importing torch so 12 workers stay lightweight
    funcs = list(range(1, 13))
    jobs = [(fid, 10, 30000, "jSO", 2000 + s * 29) for fid in funcs for s in range(15)]
    jso_d10 = {fid: [] for fid in funcs}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for fid, a, seed, bf, rt in ex.map(eval_cec22_job, jobs):
            jso_d10[fid].append(bf)
    print(f"1. CEC 2022 D=10 jSO (15 seeds) completed in {time.perf_counter()-t0:.1f}s", flush=True)

    from run_q1_ml_expanded import (
        load_16_datasets,
        GPUKernelRidgeProblem,
        nogueira_stability,
        DEVICE,
        run_lshade_gpu,
    )
    from dvfo_q1_experiment import ScalingBenchmarkProblem, run_eo, run_cmaes, run_pso

    # 2. ML Component Ablation on Ionosphere-Radar & QSAR-Biodeg (15 paired splits)
    all_ds = {d["name"]: d for d in load_16_datasets(600)}
    abl_targets = ["Ionosphere-Radar", "QSAR-Biodeg"]
    abl_variants = [
        ("DVFO-Full", {}),
        ("DVFO-NoHop", {"use_multihop": False}),
        ("DVFO-NoLoc", {"use_centroid": False}),
        ("DVFO-NoNLII", {"use_nlii": False}),
        ("DVFO-NoMAD", {"use_mad": False}),
    ]
    ml_ablation = {}
    for dname in abl_targets:
        ds = all_ds[dname]
        X_all, y_all = ds["X"], ds["y"]
        splits = list(StratifiedShuffleSplit(n_splits=15, test_size=0.20, random_state=2026).split(X_all, y_all))
        ml_ablation[dname] = {}
        print(f"\n=== ML ABLATION: {dname} (D={ds['D']}, 15 Paired Splits) ===", flush=True)
        for vname, kw in abl_variants:
            loocvs, aucs, prns, rts, masks = [], [], [], [], []
            for s_idx, (tr, te) in enumerate(splits):
                seed = 1000 + s_idx * 37
                prob = GPUKernelRidgeProblem(X_all[tr], y_all[tr], X_all[te], y_all[te], max_fes=3000, sparsity_eta=0.02, device=DEVICE)
                out = run_dvfo(prob, seed=seed, **kw)
                prob.fe_count = 0
                m = prob.evaluate_heldout_test(out["best_x"])
                loocvs.append(m["raw_loocv"])
                aucs.append(m["test_auc"])
                prns.append(m["sparsity_pct"])
                rts.append(out["runtime"])
                masks.append(m["selected_mask"])
            phi = nogueira_stability(masks)
            ml_ablation[dname][vname] = {
                "raw_loocv": loocvs, "test_auc": aucs, "sparsity_pct": prns,
                "runtime": rts, "nogueira_phi": phi,
            }
            print(
                f"  {vname:<12} | LOOCV={np.mean(loocvs):.4f} | AUC={np.mean(aucs):.2f}+/-{np.std(aucs,ddof=1):.2f}% | "
                f"Pruned={np.mean(prns):.1f}% | Phi={phi:.3f} | Time={np.mean(rts):.2f}s",
                flush=True,
            )

    # 3. End-to-End ML Wall-Clock Runtime Comparison (BreastCancer-WDBC, 5 splits) + D=200 synthetic scaling
    print("\n=== END-TO-END ML WALL-CLOCK RUNTIME (BreastCancer-WDBC, 5 splits, MaxFEs=3000) ===", flush=True)
    from dvfo_q1_experiment import run_eo, run_cmaes, run_pso
    from run_q1_ml_expanded import run_lshade_gpu
    ds_w = all_ds["BreastCancer-WDBC"]
    splits_w = list(StratifiedShuffleSplit(n_splits=5, test_size=0.20, random_state=2026).split(ds_w["X"], ds_w["y"]))
    ml_runtimes = {a: [] for a in ["DVFO", "L-SHADE", "EO", "CMA-ES", "gbest-PSO"]}
    for s_idx, (tr, te) in enumerate(splits_w):
        sd = 1000 + s_idx * 37
        for aname, afn in [
            ("DVFO", lambda p, s: run_dvfo(p, seed=s)),
            ("L-SHADE", lambda p, s: run_lshade_gpu(p, seed=s)),
            ("EO", lambda p, s: run_eo(p, seed=s)),
            ("CMA-ES", lambda p, s: run_cmaes(p, seed=s)),
            ("gbest-PSO", lambda p, s: run_pso(p, seed=s)),
        ]:
            p = GPUKernelRidgeProblem(ds_w["X"][tr], ds_w["y"][tr], ds_w["X"][te], ds_w["y"][te], 3000, 0.02, DEVICE)
            ml_runtimes[aname].append(afn(p, sd)["runtime"])
    for a, ts in ml_runtimes.items():
        print(f"  {a:<12}: {np.mean(ts):.3f} +/- {np.std(ts,ddof=1):.3f} s", flush=True)

    # D=200 synthetic scaling
    d200_scale = {}
    for aname, afn in [("DVFO", run_dvfo), ("L-SHADE", run_lshade_np), ("EO", run_eo_np), ("CMA-ES", run_cmaes_np), ("PSO", run_pso_np)]:
        d200_scale[aname] = float(np.mean([afn(ScalingBenchmarkProblem(200, 3000), seed=500+r)["runtime"]*1000.0 for r in range(5)]))
    print("  D=200 Synthetic Scaling (ms):", {k: round(v, 2) for k, v in d200_scale.items()}, flush=True)

    with open("dvfo_q1_extra_polish.json", "w", encoding="utf-8") as f:
        json.dump({
            "jso_d10": {str(k): v for k, v in jso_d10.items()},
            "ml_ablation": ml_ablation,
            "ml_runtimes_wdbc": ml_runtimes,
            "d200_scale": d200_scale,
        }, f, indent=2)
    print("\nSaved dvfo_q1_extra_polish.json successfully.")


if __name__ == "__main__":
    main()
