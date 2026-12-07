# Distributed Vibration-Field Optimization (DVFO)

**A Low-Budget, Stability-Oriented Continuous Metaheuristic for Generalization-Aware Wrapper Feature Selection**

DVFO optimizes continuous feature-weight vectors and kernel hyperparameters under constrained evaluation budgets without relying on global-best broadcasts. Instead of contracting aggressively toward a single elite solution (which frequently overfits leave-one-out training criteria and destabilizes selected feature masks across folds), DVFO regulates search dynamics over a sparse Watts-Strogatz small-world graph using affine-invariant local normalization, multi-hop vibration-field propagation, and endogenous localization feedback.

---

## Algorithmic Architecture

DVFO operates on a population of $N(t)$ agents decaying linearly from $n_{\mathrm{init}} = 30$ to $n_{\min} = 10$ across function evaluations $e(t) \le E_{\max}$, connected over an undirected, self-inclusive Watts-Strogatz graph ($k_{\mathrm{deg}} = 4$, rewiring probability $p_r = 0.2$):

1. **Affine-Invariant Local MAD Signal ($Q_i(t)$):** Inside each closed neighborhood $\mathcal{N}_i(t)$, candidate deficits relative to local minimum $f_{\mathrm{lbest}, i}(t)$ are normalized by $s_i(t) = 1.4826\,\mathrm{MAD}_i(t) + 0.15\,\mathrm{std}_i(t) + \epsilon$, yielding $Q_i(t) = (1 + z_i(t))^{-1} \in (0, 1]$ invariant to outlier scale spikes and strictly positive affine objective transforms.
2. **Distance-Attenuated Multi-Hop Field ($H_i(t)$):** Normalized coordinates $u_i(t) = (P_i(t) - l) \oslash (u - l) \in [0, 1]^D$ define dimension-normalized distances $\hat{d}_{ij}(t)$, producing row-stochastic edge affinities $W_{ij}(t) \propto A_{ij}(t)\exp(-\lambda \hat{d}_{ij}(t))$ ($\lambda = 2.0$). Recursive field propagation $H_i(t) = (1-\rho)Q_i(t) + \rho \sum_j W_{ij}(t) H_j(t-1)$ ($\rho = 0.5$) smooths transient noise while preserving strict bounds $0 < H_i(t) \le 1$ for all $t \ge 0$ (verified algebraically by convex induction and numerically across runs).
3. **Field-Sharpened Barycenter & Localization Instability Index ($\Psi_i(t)$):** Neighborhood barycenters $C_i(t)$ use $H_j(t)^4$ weights alongside discrete dominant neighbors $P_{\mathrm{dom}, i}(t)$. Comparing normalized barycenter drift $\delta_i(t)$ against mean neighborhood dispersion $\bar{r}_i(t)$ defines $\Psi_i(t) = \delta_i(t) / (\delta_i(t) + \bar{r}_i(t) + \epsilon) \in [0, 1)$, which interpolates the target $\tilde{C}_i(t) = \Psi_i(t) C_i(t) + (1 - \Psi_i(t)) P_{\mathrm{dom}, i}(t)$ and modulates attraction ($\alpha_i$), binomial crossover rate ($\mathrm{CR}_i$), and spread-scaled Gaussian diffusion ($\beta_i$).
4. **Isotropic Oriented Synthesis:** Differential vectors draw from local-global / archive pairs oriented by field intensity $H$, scaled by scalar radial sampling $r_{\mathrm{dir}} \sim \mathcal{U}(0, 1)$ to maintain directional coherence.

---

## Key Verified Benchmark Results

All experimental metrics below are backed directly by logged JSON outputs in this repository (`dvfo_q1_16datasets_results.json`, `dvfo_q1_fs_baselines.json`, `dvfo_q1_reviewer_fixes.json`, `dvfo_q1_notebook_results.json`, `dvfo_q1_final_polish.json`, `dvfo_q1_extra_polish.json`, and compiled in `DVFO_Q1_Paper_Results_Summary.md`).

### 1. Real-World Wrapper Feature Selection Across 16 Datasets (`MaxFEs = 3,000`, 15 Paired Splits)

Evaluated via leakage-free GPU-batched exact analytic Leave-One-Out Cross-Validation (LOOCV) Kernel Ridge Regression (class-balanced softplus margin loss + $\eta = 0.02$ feature-weight $\ell_1$ penalty; feature inclusion mask extracted post-hoc at $w_k \ge 0.05$). Datasets exceeding $n = 600$ were deterministically stratified to $n = 600$ prior to 80/20 splitting (`random_state=42` / `random_state=2026`).

#### A. Equal-Budget, Equal-Objective Comparison (8 Optimizers, $N = 16$, $\mathrm{CD}_{0.05} = 2.625$)

| Optimizer | Type | Mean ROC-AUC [95% CI] | Mean Nogueira $\hat{\Phi}$ [95% CI] | Rank AUC | Rank BalAcc | Rank MCC | Rank $\hat{\Phi}$ | Rank LOOCV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DVFO** | Continuous | **81.07** `[74.53, 87.61]` | 0.208 `[0.135, 0.280]` | **3.69 (#2)** | **3.56 (#2)** | **3.75 (#2)** | **4.25 (#2)** | **3.62 (#3)** |
| **BPSO** | Binary FS | **81.82** `[75.47, 88.17]` | 0.222 `[0.128, 0.316]` | 2.75 (#1) | 2.88 (#1) | 2.81 (#1) | 4.44 (#4) | 7.62 (#8) |
| **BGWO** | Binary FS | 80.62 `[74.27, 86.97]` | 0.237 `[0.157, 0.317]` | 4.50 (#3) | 4.38 (#4) | 4.19 (#4) | 4.31 (#3) | 5.69 (#7) |
| **BGA** | Binary FS | 80.44 `[74.02, 86.86]` | **0.284** `[0.195, 0.374]` | 5.44 (#7t) | 5.75 (#8) | 5.94 (#8) | 1.88 (#1) | 5.12 (#5) |
| **CMA-ES** | Continuous | 80.36 `[73.97, 86.75]` | 0.185 `[0.130, 0.240]` | 4.75 (#5) | 3.88 (#3) | 3.94 (#3) | 5.19 (#6) | 4.31 (#4) |
| **EO** | Continuous | 80.66 `[74.44, 86.87]` | 0.187 `[0.117, 0.256]` | 4.62 (#4) | 4.66 (#5) | 4.94 (#5) | 5.56 (#7) | 2.56 (#2) |
| **L-SHADE** | Continuous | 80.46 `[74.38, 86.54]` | 0.203 `[0.139, 0.267]` | 5.44 (#7t) | 5.38 (#6) | 5.25 (#7) | 4.50 (#5) | 1.56 (#1) |
| **gbest-PSO** | Continuous | 80.35 `[73.90, 86.80]` | 0.166 `[0.120, 0.212]` | 4.81 (#6) | 5.53 (#7) | 5.19 (#6) | 5.88 (#8) | 5.50 (#6) |

* **Pareto Balance:** Among all 8 equal-budget solvers, DVFO is the **only optimizer ranking in the top 3 simultaneously** on Held-Out ROC-AUC (#2), Balanced Accuracy (#2, significantly beating BGA at Holm $p = 0.0361$, 12W/4L), MCC (#2), Nogueira stability $\hat{\Phi}$ (#2), and Raw LOOCV (#3). By contrast, specialist solvers invert across criteria (`BPSO` is #1 AUC / #8 LOOCV; `BGA` is #1 $\hat{\Phi}$ / #8 BalAcc & MCC; `L-SHADE` is #1 LOOCV / #7t AUC). Pairwise equal-budget Wilcoxon tests on ROC-AUC (`holm_p >= 0.5174`) and $\hat{\Phi}$ (`holm_p >= 0.0916`) are non-significant after Holm correction.
* **Trajectory Control (`L-SHADE-Iso`) & Regularization Control (`L-SHADE-Reg`):** In the separate 7-optimizer control context (Friedman on $\hat{\Phi}$: $p = 7.164 \times 10^{-3}$), DVFO ranks #1 on $\hat{\Phi}$ (`2.875`) and achieves higher chance-corrected stability than early-stopped `L-SHADE-Iso` on **13 / 16 datasets** (`raw_p = 0.0004`, `holm_p = 0.0026`, $r_{\mathrm{rb}} = +0.912$) at matched inner loss, while differences against `L-SHADE` and `L-SHADE-Reg` ($\eta = 0.06$) on $\hat{\Phi}$ are non-significant (`holm_p = 1.0000`).

#### B. Full 16-Dataset ML Component Ablation ($\mathrm{CD}_{0.05} = 1.525$)

| Variant | AUC Rank (`holm_p` vs. Full, W/T/L) | Raw LOOCV Rank (`holm_p`, W/T/L) | Pruned % Rank (`holm_p`, W/T/L) | $\hat{\Phi}$ Rank (`holm_p`, W/T/L) |
| :--- | :---: | :---: | :---: | :---: |
| **DVFO-Full** | 2.312 (ref) | 3.875 (ref) | 4.094 (ref) | 2.750 (ref) |
| **DVFO-NoHop** | 3.375 (`0.7712`, 12/0/4) | 3.125 (`0.3181`, 6/0/10) | 3.562 (`0.8564`, 7/0/9) | 3.250 (`1.0000`, 11/0/5) |
| **DVFO-NoLoc** | **2.125** (`0.8936`, 10/0/6) | 2.750 (`0.0155`, 4/0/12) | 2.719 (`0.0125`, 2/0/14) | **2.500** (`1.0000`, 7/0/9) |
| **DVFO-NoNLII** | 3.812 (`0.8936`, 11/0/5) | **1.688** (`0.0012`, 2/0/14) | **1.281** (`0.0005`, 1/1/14) | 3.375 (`1.0000`, 11/0/5) |
| **DVFO-NoMAD** | 3.375 (`0.8936`, 10/0/6) | 3.562 (`0.3181`, 6/0/10) | 3.344 (`0.1665`, 4/1/11) | 3.125 (`1.0000`, 7/0/9) |

* Removing NLII (`DVFO-NoNLII`) significantly improves inner LOOCV loss (`holm_p = 0.0012`) and increases pruning (`holm_p = 0.0005`), yet drops Held-Out ROC-AUC on **11 / 16 datasets** (directionally consistent with implicit regularization against LOOCV overfitting, though non-significant under Holm $p = 0.8936$).
* `DVFO-NoLoc` ties `DVFO-Full` statistically on ROC-AUC and avoids drops on severely imbalanced `Climate` (`72.52%` vs. `63.06%`), `PC1` (`81.48%` vs. `79.74%`), and high-$D$ `Madelon` (`60.57%` vs. `58.63%`), while `DVFO-Full` wins **10 / 16** balanced/mid-dimensional datasets.

### 2. Low-Budget CEC 2022 Numerical Suite (`F1–F12`, `MaxFEs = 30,000`, 15 Paired Seeds)

* **$D = 10$** (Friedman $\chi^2 = 40.025, p = 1.476 \times 10^{-7}, \mathrm{CD}_{0.05} = 2.177$): Mean ranks `jSO` (`1.792`), `L-SHADE` (`2.250`), `DVFO` (`2.458`), `CMA-ES` (`4.458`), `EO` (`4.750`), `gbest-PSO` (`5.292`). No significant pairwise difference between `DVFO` and `jSO` (`holm_p = 0.4922`) or `L-SHADE` (`holm_p = 0.1680`), while separating from `EO` and significantly outperforming `gbest-PSO` (`holm_p = 0.0049`).
* **$D = 20$** (Friedman $\chi^2 = 42.494, p = 4.679 \times 10^{-8}, \mathrm{CD}_{0.05} = 2.177$): Mean ranks `L-SHADE` (`2.000`), `jSO` (`2.125`), `CMA-ES` (`2.833`), `DVFO` (`3.208`), `EO` (`5.000`), `gbest-PSO` (`5.833`). Statistically tied within Nemenyi CD of `L-SHADE` and `jSO` (`holm_p = 0.3867` vs. `jSO`, borderline `holm_p = 0.0547` vs. `L-SHADE`), significantly beating `gbest-PSO` (`holm_p = 0.0024`), while trailing `CMA-ES` and `jSO` sharply on hybrid $F_6$.
* **CEC $D = 10$ Ablation (15 Seeds):** Non-significant ($\chi^2 = 3.7818, p = 0.4363$); CEC ablation does not establish component necessity on noise-free synthetic benchmarks.

### 3. Sensitivity Checks & Runtime Scaling

* **Full Un-Subsampled Checks (`MaxFEs = 3,000`):** On full `Credit-G` ($n = 1,000$), `EO` leads both AUC (`75.23%`) and $\hat{\Phi}$ (`0.312`) ahead of `DVFO` (`74.87%`, $\hat{\Phi} = 0.288$), while `DVFO` outperforms `L-SHADE-Iso` (`73.66%`, `0.166`) and `L-SHADE` (`73.38%`, `0.205`). On full `Diabetes` ($n = 768$), `DVFO` achieves `80.77%` AUC ($\hat{\Phi} = 0.308$, trailing `EO` `0.481` and `L-SHADE` `0.433`).
* **`Madelon` ($D = 502$) Budget Check:** Raising the budget 5x to `15,000` FEs improves `DVFO` (`58.63%` $\rightarrow$ `60.39%`), indicating joint budget-to-dimension scarcity and RBF sensitivity to 480 noise features.
* **Wall-Clock Runtime:** On trivial analytic functions (Sphere at `MaxFEs = 3,000`), uncompiled Python neighborhood iteration incurs `~573 ms` overhead at $D = 10$ (`825 ms` at $D = 200$, $2.68\times$ faster than cubic `CMA-ES` at `2,213 ms`). In real end-to-end GPU wrapper runs (`BreastCancer-WDBC`), LOOCV latency dominates: `DVFO` (`3.17 s`), `CMA-ES` (`3.05 s`), `L-SHADE` (`2.78 s`), `EO` (`2.09 s`), `gbest-PSO` (`1.97 s`).

---

## Repository Structure

| File | Description |
| :--- | :--- |
| `cec22_worker.py` | Core pure-NumPy implementation of `run_dvfo`, graph builder `build_graph_topology`, `CEC22Problem`, `run_jso_np`, `run_lshade_np`, `run_eo_np`, `run_cmaes_np`, `run_pso_np`, and parallel worker `eval_cec22_job`. |
| `dvfo_q1_experiment.py` | Baseline optimizer runners (`run_eo`, `run_cmaes`, `run_pso`) and initial 8-dataset ML harness. |
| `run_q1_ml_expanded.py` | Clean 16-dataset GPU exact-LOOCV `GPUKernelRidgeProblem`, `run_lshade_gpu`, `nogueira_stability` ($\hat{\Phi}$), and paired Friedman/Wilcoxon/Holm pipeline (`dvfo_q1_16datasets_results.json`). |
| `run_q1_fs_baselines.py` | Binary wrapper baselines (`run_bgwo`, `run_bpso`, `run_bga`), `Madelon` 15,000-FE budget sensitivity, and 8-algorithm equal-budget statistical separation (`dvfo_q1_fs_baselines.json`). |
| `run_q1_reviewer_fixes.py` | Aligned 15-seed CEC 2022 ablation, full 16-dataset ML component ablation, and full-$n$ un-subsampled sensitivity runs (`dvfo_q1_reviewer_fixes.json`). |
| `run_final_q1_polish.py` | CEC 2022 $D = 20$ `jSO` comparison and Nogueira post-hoc Wilcoxon suite (`dvfo_q1_final_polish.json`). |
| `fix_remaining_q1_items.py` | CEC 2022 $D = 10$ `jSO`, $D = 200$ Sphere scaling, and `WDBC` end-to-end ML runtime timings (`dvfo_q1_extra_polish.json`). |
| `DVFO_Q1_Experiments.ipynb` / `build_q1_notebook.py` | Interactive reproducible Jupyter suite (`dvfo_q1_notebook_results.json`). |
| `DVFO_Q1_Paper_Results_Summary.md` | Complete verified tabular & statistical breakdown across all experiments. |

---

## Quickstart & Reproducibility

### 1. Environment Setup

```bash
conda create -n dvfo python=3.11 -y
conda activate dvfo
pip install -r requirements.txt
```

> **Windows Multiprocessing Note:** Always keep PyTorch (`torch`) imported *after* `ProcessPoolExecutor` CEC worker pools finish (as implemented in `run_q1_reviewer_fixes.py`) to avoid Windows paging-file allocation errors (`WinError 1455`) across spawned processes.

### 2. Minimal Python Usage Example

```python
from cec22_worker import CEC22Problem, run_dvfo

# Optimize CEC 2022 F4 (D=10) under a 30,000-FE low-budget protocol
problem = CEC22Problem(func_id=4, dim=10, max_fes=30000)
result = run_dvfo(
    problem,
    seed=2000,
    n_init=30,
    n_min=10,
    lam=2.0,
    rho=0.5,
    topology="watts_strogatz",
    k_deg=4,
    rewire_p=0.2,
)
print(f"Best error: {result['best_f']:.4e} | Theorem 1 valid: {result['theorem1_ok']}")
```

### 3. Reproducing the Full Benchmark Suite

```bash
# 1. Run 16-dataset ML suite (DVFO, L-SHADE, L-SHADE-Iso, L-SHADE-Reg, EO, CMA-ES, gbest-PSO)
python -u run_q1_ml_expanded.py

# 2. Run binary wrapper FS baselines (BGWO, BPSO, BGA) & Madelon 15k budget check
python -u run_q1_fs_baselines.py

# 3. Run full 16-dataset ML ablation, 15-seed CEC ablation, & full-sample sensitivity checks
python -u run_q1_reviewer_fixes.py
```

---

## Limitations & Scope

* DVFO is designed specifically for **low-budget continuous wrapper feature selection** with noisy resampling losses. It is **not** faster than canonical vector optimizers on cheap analytic functions due to Python neighborhood overhead, and it does not outperform `L-SHADE` or `jSO` on high-budget or rotated hybrid CEC benchmarks (`F6` at $D=20$, `F11` at $D=10$).
* Equal-budget pairwise ROC-AUC contrasts across 16 datasets are not statistically significant after Holm-Bonferroni correction (`holm_p >= 0.5174`), and stability advantages relative to `L-SHADE-Iso` reflect a loss-matched trajectory control rather than unconditional dominance over unstopped `L-SHADE` or `EO` across all full-sample datasets.

---

## Authors & Contact

* **Mohamed S. Amer** (`mohamed.320230188@ejust.edu.eg`)
* **Mahmoud S. Amer** (`mahmoud.320230081@ejust.edu.eg`)
* **Mustafa M. AL-Sayed** (`mustafa.alsayed@ejust.edu.eg`)
