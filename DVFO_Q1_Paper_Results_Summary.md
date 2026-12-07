# DVFO Q1 Journal Paper — Complete Experimental Results & Statistical Summary

All results in this document were generated and verified from `DVFO_Q1_Experiments.ipynb`, `dvfo_q1_notebook_results.json`, `dvfo_q1_16datasets_results.json`, `dvfo_q1_final_polish.json`, and `dvfo_q1_extra_polish.json`.

## 1. Low-Budget CEC 2022 Numerical Benchmark Suite (`F1–F12`, `MaxFEs = 30,000`, 15 Paired Seeds)

> **Protocol Note:** Evaluated under a 30,000-FE low-budget regime matching practical wrapper ML evaluation budgets. All 6 optimizers (`DVFO`, `jSO`, `L-SHADE`, `EO`, `CMA-ES`, `gbest-PSO`) are included in the Friedman/Nemenyi and Holm-adjusted Wilcoxon tests.

### 1.1 CEC 2022 at $D = 10$ (6-Algorithm Comparison)

| Func | DVFO | jSO | L-SHADE | EO | CMA-ES | gbest-PSO |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| F1 | 0.00e+00 +/- 0.0e+00 | 0.00e+00 +/- 0.0e+00 | 7.58e-15 +/- 1.9e-14 | 1.89e-14 +/- 3.4e-14 | 0.00e+00 +/- 0.0e+00 | 7.58e-15 +/- 1.9e-14 |
| F2 | 4.91e+00 +/- 3.8e+00 | 3.64e+00 +/- 3.2e+00 | 3.64e+00 +/- 3.2e+00 | 6.44e+00 +/- 3.0e+00 | 6.74e+00 +/- 3.3e+00 | 2.46e+01 +/- 3.9e+01 |
| F3 | 0.00e+00 +/- 0.0e+00 | 0.00e+00 +/- 0.0e+00 | 0.00e+00 +/- 0.0e+00 | 1.52e-14 +/- 3.9e-14 | 0.00e+00 +/- 0.0e+00 | 5.83e-03 +/- 9.7e-03 |
| F4 | 1.50e+01 +/- 4.5e+00 | 1.25e+01 +/- 5.7e+00 | 1.60e+01 +/- 3.5e+00 | 3.36e+01 +/- 8.6e+00 | 3.47e+01 +/- 9.6e+00 | 2.91e+01 +/- 1.3e+01 |
| F5 | 1.79e-02 +/- 4.8e-02 | 0.00e+00 +/- 0.0e+00 | 5.97e-03 +/- 2.2e-02 | 1.39e-01 +/- 2.2e-01 | 1.03e-01 +/- 1.8e-01 | 1.21e-01 +/- 2.2e-01 |
| F6 | 2.65e+01 +/- 4.6e+01 | 5.21e-01 +/- 3.2e-01 | 1.33e+00 +/- 2.6e+00 | 2.16e+04 +/- 1.6e+04 | 1.80e+01 +/- 2.1e+01 | 2.25e+04 +/- 3.0e+04 |
| F7 | 1.76e+01 +/- 7.9e+00 | 2.39e+01 +/- 3.0e+01 | 7.39e+00 +/- 8.6e+00 | 5.12e+01 +/- 4.4e+01 | 4.32e+01 +/- 4.4e+01 | 2.92e+01 +/- 2.7e+01 |
| F8 | 1.06e+01 +/- 9.6e+00 | 1.13e+01 +/- 9.9e+00 | 1.34e+01 +/- 9.3e+00 | 2.40e+01 +/- 2.9e+00 | 2.16e+01 +/- 1.3e+00 | 3.79e+02 +/- 9.0e+02 |
| F9 | 1.92e+02 +/- 1.8e+02 | 9.58e+01 +/- 1.6e+02 | 1.20e+02 +/- 1.7e+02 | 1.93e+02 +/- 1.8e+02 | 3.17e+02 +/- 1.3e+02 | 3.50e+02 +/- 1.1e+02 |
| F10 | 2.35e+02 +/- 3.3e+01 | 2.59e+02 +/- 4.7e+01 | 2.28e+02 +/- 2.4e+01 | 2.78e+02 +/- 6.1e+01 | 4.28e+02 +/- 3.6e+02 | 3.30e+02 +/- 1.8e+02 |
| F11 | 4.45e+00 +/- 8.9e+00 | 4.85e-13 +/- 1.1e-13 | 4.55e-13 +/- 1.7e-13 | 2.36e-10 +/- 8.8e-10 | 1.79e+02 +/- 3.6e+02 | 2.60e+01 +/- 1.5e+01 |
| F12 | 1.65e+02 +/- 7.0e-01 | 1.66e+02 +/- 7.4e-01 | 1.66e+02 +/- 7.1e-01 | 1.66e+02 +/- 1.5e+00 | 1.68e+02 +/- 2.3e+00 | 1.78e+02 +/- 1.3e+01 |

**6-Algorithm Friedman Omnibus:** $\chi^2 = 40.025$, $p = 1.476e-07$, Nemenyi $\text{CD}_{0.05} = 2.177$
**Mean Ranks (6-alg):** jSO: `1.792`, L-SHADE: `2.250`, DVFO: `2.458`, CMA-ES: `4.458`, EO: `4.750`, gbest-PSO: `5.292`
**Pairwise Wilcoxon (`DVFO` vs. Baselines, Holm-adjusted):** `jSO`: p=0.4922 (holm=0.4922, $r_{rb}=-0.273$, W/T/L=4/2/6) | `L-SHADE`: p=0.0840 (holm=0.1680, $r_{rb}=-0.636$, W/T/L=3/2/7) | `EO`: p=0.0195 (holm=0.0586, $r_{rb}=+0.818$, W/T/L=9/2/1) | `CMA-ES`: p=0.0137 (holm=0.0547, $r_{rb}=+0.855$, W/T/L=9/2/1) | `gbest-PSO`: p=0.0010 (holm=0.0049, $r_{rb}=+1.000$, W/T/L=11/1/0)

### 1.2 CEC 2022 at $D = 20$ (6-Algorithm Comparison)

| Func | DVFO | jSO | L-SHADE | EO | CMA-ES | gbest-PSO |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| F1 | 6.06e-14 +/- 1.4e-14 | 7.96e-14 +/- 3.5e-14 | 8.34e-14 +/- 2.8e-14 | 3.48e-06 +/- 1.3e-05 | 3.14e-12 +/- 7.1e-13 | 3.95e+02 +/- 8.3e+02 |
| F2 | 4.84e+01 +/- 1.5e+01 | 3.26e+01 +/- 2.2e+01 | 3.83e+01 +/- 1.8e+01 | 5.32e+01 +/- 1.1e+01 | 4.77e+01 +/- 5.0e+00 | 7.02e+01 +/- 4.1e+01 |
| F3 | 1.14e-13 +/- 0.0e+00 | 1.14e-13 +/- 0.0e+00 | 1.36e-13 +/- 6.2e-14 | 1.77e-12 +/- 5.9e-12 | 0.00e+00 +/- 0.0e+00 | 1.26e-01 +/- 7.7e-02 |
| F4 | 7.40e+01 +/- 1.8e+01 | 5.87e+01 +/- 1.7e+01 | 4.92e+01 +/- 1.2e+01 | 1.31e+02 +/- 3.6e+01 | 7.95e+01 +/- 2.2e+01 | 1.35e+02 +/- 3.1e+01 |
| F5 | 4.20e-01 +/- 4.5e-01 | 2.11e-01 +/- 2.2e-01 | 1.14e-01 +/- 1.6e-01 | 1.63e+00 +/- 8.1e-01 | 1.99e-01 +/- 2.3e-01 | 1.55e+00 +/- 1.7e+00 |
| F6 | 1.32e+05 +/- 6.4e+04 | 1.65e+04 +/- 8.7e+03 | 2.16e+04 +/- 8.0e+03 | 4.45e+04 +/- 1.7e+04 | 1.87e+02 +/- 1.2e+02 | 9.45e+05 +/- 3.1e+06 |
| F7 | 3.40e+01 +/- 4.6e+00 | 2.54e+01 +/- 2.3e+00 | 2.26e+01 +/- 9.9e-01 | 7.42e+01 +/- 4.3e+01 | 2.70e+01 +/- 8.9e+00 | 5.04e+01 +/- 1.9e+01 |
| F8 | 4.29e+01 +/- 1.2e+01 | 2.52e+01 +/- 9.6e-01 | 2.26e+01 +/- 1.5e+00 | 4.26e+02 +/- 5.4e+02 | 2.25e+01 +/- 2.0e+00 | 1.08e+03 +/- 1.0e+03 |
| F9 | 3.36e+02 +/- 4.6e-01 | 3.36e+02 +/- 7.1e-13 | 3.36e+02 +/- 5.8e-12 | 3.37e+02 +/- 3.7e+00 | 3.36e+02 +/- 7.0e-08 | 4.86e+02 +/- 2.5e+02 |
| F10 | 7.47e+02 +/- 8.3e+02 | 9.08e+02 +/- 6.5e+02 | 6.50e+02 +/- 4.2e+02 | 1.34e+03 +/- 1.0e+03 | 1.25e+03 +/- 5.1e+02 | 1.70e+03 +/- 8.6e+02 |
| F11 | 2.04e-05 +/- 7.7e-05 | 1.85e-12 +/- 9.5e-13 | 2.03e-12 +/- 9.4e-13 | 6.02e-05 +/- 1.6e-04 | 4.44e-07 +/- 4.5e-08 | 2.62e+02 +/- 5.4e+02 |
| F12 | 2.42e+02 +/- 5.3e+00 | 2.56e+02 +/- 1.4e+01 | 2.44e+02 +/- 2.6e+00 | 2.70e+02 +/- 1.3e+01 | 2.94e+02 +/- 2.7e+01 | 3.14e+02 +/- 4.5e+01 |

**6-Algorithm Friedman Omnibus:** $\chi^2 = 42.494$, $p = 4.679e-08$, Nemenyi $\text{CD}_{0.05} = 2.177$
**Mean Ranks (6-alg):** L-SHADE: `2.000`, jSO: `2.125`, CMA-ES: `2.833`, DVFO: `3.208`, EO: `5.000`, gbest-PSO: `5.833`
**Pairwise Wilcoxon (`DVFO` vs. Baselines, Holm-adjusted):** `jSO`: p=0.1934 (holm=0.3867, $r_{rb}=-0.491$, W/T/L=2/2/8) | `L-SHADE`: p=0.0137 (holm=0.0547, $r_{rb}=-0.855$, W/T/L=1/2/9) | `EO`: p=0.0537 (holm=0.1611, $r_{rb}=+0.667$, W/T/L=10/1/1) | `CMA-ES`: p=0.6250 (holm=0.6250, $r_{rb}=-0.200$, W/T/L=3/2/7) | `gbest-PSO`: p=0.0005 (holm=0.0024, $r_{rb}=+1.000$, W/T/L=12/0/0)

### 1.3 CEC 2022 Component Ablation ($D = 10$, 15 Paired Seeds — Exact Seed Match to Table 1.1: `2000 + s * 29`)

| Func | DVFO | DVFO-NoHop | DVFO-NoLoc | DVFO-NoNLII | DVFO-NoMAD |
| :--- | :---: | :---: | :---: | :---: | :---: |
| F1 | 0.00e+00 | 3.79e-15 | 0.00e+00 | 0.00e+00 | 0.00e+00 |
| F2 | 4.91e+00 | 4.07e+00 | 5.77e+00 | 4.52e+00 | 5.35e+00 |
| F3 | 0.00e+00 | 7.58e-15 | 0.00e+00 | 0.00e+00 | 0.00e+00 |
| F4 | 1.50e+01 | 1.51e+01 | 1.48e+01 | 2.39e+01 | 1.53e+01 |
| F5 | 1.79e-02 | 2.05e-13 | 5.97e-03 | 0.00e+00 | 1.19e-02 |
| F6 | 2.65e+01 | 3.03e+01 | 8.53e+01 | 2.21e+00 | 1.72e+02 |
| F7 | 1.76e+01 | 1.88e+01 | 1.75e+01 | 2.56e+01 | 1.75e+01 |
| F8 | 1.06e+01 | 1.35e+01 | 9.99e+00 | 1.05e+01 | 1.05e+01 |
| F9 | 1.92e+02 | 1.68e+02 | 2.39e+02 | 2.15e+02 | 2.40e+02 |
| F10 | 2.35e+02 | 2.22e+02 | 2.29e+02 | 2.22e+02 | 2.35e+02 |
| F11 | 4.45e+00 | 1.50e+00 | 4.24e-13 | 3.60e-10 | 4.55e-13 |
| F12 | 1.65e+02 | 1.65e+02 | 1.65e+02 | 1.65e+02 | 1.65e+02 |

**CEC Ablation Friedman (15 seeds):** $\chi^2 = 3.7818$, $p = 0.4363$ | **Ranks:** DVFO-NoLoc: `2.500`, DVFO-NoNLII: `2.750`, DVFO-NoHop: `2.917`, DVFO: `3.250`, DVFO-NoMAD: `3.583`
> *Interpretation:* No significant difference is detected among the ablated variants on noise-free synthetic CEC 2022 functions ($p = 0.4363$); thus, CEC 2022 ablation does not establish individual component necessity on synthetic benchmarks.

## 2. Clean 16-Dataset Real-World ML Suite (`MaxFEs = 3,000`, 15 Paired Stratified Splits)

### 2.0 Protocol, Baseline Parity, Subsampling Justification & Nogueira $\hat{\Phi}$ Audit
- **Dataset Provenance & Subsampling Justification:** Datasets with $n_{\text{orig}} > 600$ (`Diabetes`: 768, `Credit-G`: 1,000, `Spambase`: 4,601, `Musk`: 6,598, `Madelon`: 2,600, `QSAR-Biodeg`: 1,055, `Ozone`: 2,534, `KC1`: 2,109, `PC1`: 1,109) were deterministically subsampled to $n = 600$ via `StratifiedShuffleSplit(n_splits=1, train_size=600, random_state=42)` **prior** to outer splitting, and the exact same 600-sample subset was shared across all 7 optimizers. Capping $n$ at 600 keeps exact Cholesky-based LOOCV ($O(n_{\text{tr}}^3)$ per batch across $3{,}000$ FEs $\times 15$ splits $\times 7$ optimizers $= 315{,}000$ LOOCV evaluations per dataset) computationally tractable across 16 datasets. Section 2.5 verifies sensitivity on full un-subsampled `Diabetes` ($n=768$) and `Credit-G` ($n=1,000$).
- **Leakage-Free Paired Splitting:** All 15 outer splits (`StratifiedShuffleSplit(n_splits=15, test_size=0.20, random_state=2026)`) share identical `(train, test)` indices and paired seeds (`seed = 1000 + 37 * split_idx`) across all optimizers. Z-score standardization, class-balanced sample weights, and LOOCV feature-weighting run **exclusively** inside each training split.
- **Baseline Tuning Parity:** All optimizers (`DVFO`, `L-SHADE`, `L-SHADE-Iso`, `EO`, `CMA-ES`, `gbest-PSO`) operate under the exact same 3,000-FE budget, search bounds, and objective (`sparsity_eta = 0.02`) using standard literature hyperparameters without per-dataset tuning. `L-SHADE-Iso` additionally terminates early upon matching `DVFO`'s inner objective (`target_loss = dvfo_loss`) to isolate optimizer trajectory effects at equal inner loss, while `L-SHADE-Reg` uses `sparsity_eta = 0.06` as an explicit L1-sparsity control.
- **Nogueira $\hat{\Phi}$ Verification Audit:** Verified against Nogueira, Sechidis, & Brown (JMLR 2018): for each dataset and optimizer, $Z \in \{0, 1\}^{15 \times d}$ records binary selection masks (`w_j >= 0.05`) over the exact same $d$ cleaned features across all $M=15$ independent stratified splits; $\hat{\Phi} = 1 - \frac{\frac{1}{d}\sum_{j=1}^d s_j^2}{(\bar{k}/d)(1 - \bar{k}/d)}$ with unbiased variance $s_j^2 = \frac{M}{M-1} p_j(1 - p_j)$ handles varying selected counts $k_i$ natively via $\bar{k}/d$, and across all 16 datasets $\times$ 7 optimizers, pruning spans `4.5%`–`73.3%` so the denominator $(\bar{k}/d)(1 - \bar{k}/d)$ is strictly positive (no zero-variance degeneracy).

### 2.1 Equal-Budget, Equal-Objective Comparison (8 Optimizers, $N = 16$, $k = 8$, $\text{CD}_{0.05} = 2.625$)

> **Fairness Separation:** `DVFO`, `L-SHADE`, `EO`, `CMA-ES`, `gbest-PSO`, `BGWO`, `BPSO`, and `BGA` all share the exact same `MaxFEs = 3,000` budget and `sparsity_eta = 0.02` objective. `L-SHADE-Iso` (early-stopping at `target_loss = dvfo_loss`) and `L-SHADE-Reg` (`sparsity_eta = 0.06`) are separated into **Section 2.2B** as trajectory and sparsity controls.

| Metric | Friedman $\chi^2$ | $p$-value | Mean Ranks (#1 $\rightarrow$ #8) |
| :--- | :---: | :---: | :--- |
| Raw Inner LOOCV (Lower=Better) | 68.67 | 2.746e-12 | L-SHADE (1.562), EO (2.562), DVFO (3.625), CMA-ES (4.312), BGA (5.125), gbest-PSO (5.500), BGWO (5.688), BPSO (7.625) |
| Held-Out ROC-AUC (Higher=Better) | 15.08 | 3.495e-02 | BPSO (2.750), DVFO (3.688), BGWO (4.500), EO (4.625), CMA-ES (4.750), gbest-PSO (4.812), L-SHADE (5.438), BGA (5.438) |
| Held-Out Bal. Acc (Higher=Better) | 19.59 | 6.520e-03 | BPSO (2.875), DVFO (3.562), CMA-ES (3.875), BGWO (4.375), EO (4.656), L-SHADE (5.375), gbest-PSO (5.531), BGA (5.750) |
| Held-Out MCC (Higher=Better) | 18.98 | 8.253e-03 | BPSO (2.812), DVFO (3.750), CMA-ES (3.938), BGWO (4.188), EO (4.938), gbest-PSO (5.188), L-SHADE (5.250), BGA (5.938) |
| Nogueira $\hat{\Phi}$ (Higher=Better) | 27.96 | 2.237e-04 | BGA (1.875), DVFO (4.250), BGWO (4.312), BPSO (4.438), L-SHADE (4.500), CMA-ES (5.188), EO (5.562), gbest-PSO (5.875) |

#### Dataset-Level ($N = 16$) Mean [95% CI Across 16 Datasets] (ROC-AUC & Nogueira $\hat{\Phi}$)

| Optimizer | Mean ROC-AUC (%) [95% CI across 16 DS] | Mean $\hat{\Phi}$ [95% CI across 16 DS] | Ranks (AUC / BalAcc / MCC / $\hat{\Phi}$ / LOOCV) |
| :--- | :---: | :---: | :---: |
| DVFO | 81.07 [74.53, 87.61] | 0.208 [0.135, 0.280] | 3.69 / 3.56 / 3.75 / 4.25 / 3.62 |
| L-SHADE | 80.46 [74.38, 86.54] | 0.203 [0.139, 0.267] | 5.44 / 5.38 / 5.25 / 4.50 / 1.56 |
| EO | 80.66 [74.44, 86.87] | 0.187 [0.117, 0.256] | 4.62 / 4.66 / 4.94 / 5.56 / 2.56 |
| CMA-ES | 80.36 [73.97, 86.75] | 0.185 [0.130, 0.240] | 4.75 / 3.88 / 3.94 / 5.19 / 4.31 |
| gbest-PSO | 80.35 [73.90, 86.80] | 0.166 [0.120, 0.212] | 4.81 / 5.53 / 5.19 / 5.88 / 5.50 |
| BGWO | 80.62 [74.27, 86.97] | 0.237 [0.157, 0.317] | 4.50 / 4.38 / 4.19 / 4.31 / 5.69 |
| BPSO | 81.82 [75.47, 88.17] | 0.222 [0.128, 0.316] | 2.75 / 2.88 / 2.81 / 4.44 / 7.62 |
| BGA | 80.44 [74.02, 86.86] | 0.284 [0.195, 0.374] | 5.44 / 5.75 / 5.94 / 1.88 / 5.12 |

### 2.2A Equal-Budget Post-Hoc Pairwise Wilcoxon + Holm-Bonferroni (`DVFO` vs. 7 Equal-Budget Baselines, $N = 16$)

| Comparison (`DVFO` vs.) | AUC `raw_p` (`holm_p`, $r_{rb}$, W/T/L) | BalAcc `raw_p` (`holm_p`, $r_{rb}$, W/T/L) | $\hat{\Phi}$ `raw_p` (`holm_p`, $r_{rb}$, W/T/L) |
| :--- | :---: | :---: | :---: |
| L-SHADE | 0.1591 (0.9543, +0.412, 11/0/5) | 0.0739 (0.3696, +0.515, 11/0/5) | 0.7820 (1.0000, +0.088, 9/0/7) |
| EO | 0.2744 (1.0000, +0.324, 9/0/7) | 0.0739 (0.3696, +0.515, 11/0/5) | 0.1297 (0.6487, +0.441, 11/0/5) |
| CMA-ES | 0.0739 (0.5174, +0.515, 12/0/4) | 0.2312 (0.6936, +0.353, 9/0/7) | 0.3225 (1.0000, +0.294, 12/0/4) |
| gbest-PSO | 0.2522 (1.0000, +0.338, 10/0/6) | 0.0182 (0.1095, +0.662, 13/0/3) | 0.1046 (0.6275, +0.471, 11/0/5) |
| BGWO | 0.3225 (1.0000, +0.294, 9/0/7) | 0.3225 (0.6936, +0.294, 10/0/6) | 0.4332 (1.0000, -0.235, 7/0/9) |
| BPSO | 0.2744 (1.0000, -0.324, 6/0/10) | 0.4332 (0.6936, -0.235, 5/0/11) | 0.8603 (1.0000, -0.059, 7/0/9) |
| BGA | 0.1928 (0.9641, +0.382, 12/0/4) | 0.0052 (0.0361, +0.765, 12/0/4) | 0.0131 (0.0916, -0.691, 3/0/13) |

### 2.2B Trajectory & Objective Controls (`L-SHADE-Iso` & `L-SHADE-Reg`, 7-Alg Context)

| Control (`DVFO` vs.) | Control Type | AUC `raw_p` ($r_{rb}$, W/T/L) | $\hat{\Phi}$ `raw_p` (`holm_p` in 7-alg, $r_{rb}$, W/T/L) |
| :--- | :--- | :---: | :---: |
| L-SHADE-Iso | Early-stop at `dvfo_loss` (`eta=0.02`) | 0.4332 (+0.235, 11/0/5) | 0.0004 (0.0026, +0.912, 13/0/3) |
| L-SHADE-Reg | Higher L1 penalty (`eta=0.06`) | 0.0934 (+0.485, 10/0/6) | 0.7057 (1.0000, +0.118, 10/0/6) |

> **Pareto-Balance Finding:** Across the 8 equal-budget, equal-objective optimizers, `DVFO` is the **only optimizer ranking in the top 3 simultaneously** on Held-Out ROC-AUC (#2, `3.688`), Balanced Accuracy (#2, `3.562`), MCC (#2, `3.750`), Nogueira $\hat{\Phi}$ (#2, `4.250`), and Raw LOOCV (#3, `3.625`). By contrast, `BPSO` ranks #1 in ROC-AUC (`2.750`) but #8 (worst) in Raw LOOCV (`7.625`) and #4 in $\hat{\Phi}$, while `BGA` ranks #1 in $\hat{\Phi}$ (`1.875`) but #8 (worst) in ROC-AUC (`5.438`), Balanced Accuracy (`5.750`, where `DVFO` significantly outperforms `BGA`: `holm_p = 0.0361`, 12/4), and MCC (`5.938`).

### 2.3 Full 16-Dataset ML Component Ablation (`MaxFEs = 3,000`, 15 Paired Splits)

#### Dataset-Level ($N = 16$, $k = 5$, Nemenyi $\text{CD}_{0.05} = 1.525$) Friedman & Pairwise Wilcoxon + Holm-Bonferroni (`DVFO-Full` vs. Ablated Variants)

| Metric | Friedman $\chi^2$ | $p$-value | Mean Ranks (Full / NoHop / NoLoc / NoNLII / NoMAD) |
| :--- | :---: | :---: | :--- |
| Held-Out Test ROC-AUC (Higher=Better) | 13.95 | 7.456e-03 | 2.312 / 3.375 / 2.125 / 3.812 / 3.375 |
| Raw Inner LOOCV Loss (Lower=Better) | 18.45 | 1.008e-03 | 3.875 / 3.125 / 2.750 / 1.688 / 3.562 |
| Pruned Features % (Higher=More Sparse) | 30.23 | 4.399e-06 | 4.094 / 3.562 / 2.719 / 1.281 / 3.344 |
| Nogueira Stability $\hat{\Phi}$ (Higher=Better) | 3.40 | 4.932e-01 | 2.750 / 3.250 / 2.500 / 3.375 / 3.125 |

| Comparison (`DVFO-Full` vs.) | AUC `raw_p` (`holm_p`, W/T/L) | Raw LOOCV `raw_p` (`holm_p`, W/T/L) | Pruned % `raw_p` (`holm_p`, W/T/L) | $\hat{\Phi}$ `raw_p` (`holm_p`, W/T/L) |
| :--- | :---: | :---: | :---: | :---: |
| DVFO-NoHop | 0.1928 (0.7712, 12/0/4) | 0.2312 (0.3181, 6/0/10) | 0.8564 (0.8564, 7/0/9) | 0.2522 (1.0000, 11/0/5) |
| DVFO-NoLoc | 0.7820 (0.8936, 10/0/6) | 0.0052 (0.0155, 4/0/12) | 0.0042 (0.0125, 2/0/14) | 0.6322 (1.0000, 7/0/9) |
| DVFO-NoNLII | 0.3225 (0.8936, 11/0/5) | 0.0003 (0.0012, 2/0/14) | 0.0001 (0.0005, 1/1/14) | 0.2522 (1.0000, 11/0/5) |
| DVFO-NoMAD | 0.2979 (0.8936, 10/0/6) | 0.1591 (0.3181, 6/0/10) | 0.0833 (0.1665, 4/1/11) | 0.8209 (1.0000, 7/0/9) |

> **Calibrated Ablation Interpretation:**
> - **`NLII` (Directional Overfitting Resistance, Not Significant on Test AUC):** Removing `NLII` (`DVFO-NoNLII`) yields **statistically significantly lower** inner LOOCV loss (`holm_p = 0.0012`, $r_{rb} = -0.926$, 14/16 datasets) and **significantly higher** pruning (`holm_p = 0.0005`, $r_{rb} = -0.983$, 14/16 datasets), while `DVFO-Full` achieves higher Test ROC-AUC on `11/16` datasets (rank `2.312` vs. `3.812`, $\Delta = 1.500 < \text{CD}_{0.05}=1.525$, `holm_p = 0.8936`). This pattern is **directionally consistent** with implicit regularization against inner LOOCV overfitting, though it is not statistically significant on held-out Test ROC-AUC and may partly reflect sparsity differences.
> - **`Loc` (Landscape-Dependent Refinement Operator):** `DVFO-NoLoc` ranks #1 on Test ROC-AUC (`2.125` vs. `DVFO-Full` `2.312`, statistically tied well within $\text{CD}_{0.05}=1.525$) and #1 on $\hat{\Phi}$ (`2.500` vs. `2.750`), with significantly lower inner LOOCV (`holm_p = 0.0155`, 12/16) and higher pruning (`holm_p = 0.0125`, 14/16). Crucially, `DVFO-NoLoc` avoids `DVFO-Full`'s worst drops on noisy/imbalanced `Climate` (`72.52%` vs. `63.06%`), `PC1` (`81.48%` vs. `79.74%`, $\hat{\Phi}$ `0.30` vs. `0.14`), and ultra-high-$D$ `Madelon` (`60.57%` vs. `58.63%`), whereas `DVFO-Full` still beats `DVFO-NoLoc` on `10/16` balanced/mid-$D$ datasets (`raw_p = 0.7820`, e.g., `SPECTF-Heart` `+2.13%`, `Thoracic` `+1.21%`). `Loc` is therefore beneficial on balanced/mid-$D$ tasks but over-constrains exploration under severe imbalance or ultra-high dimensionality.

#### Per-Dataset ML Ablation Mean Test ROC-AUC (%) & Nogueira $\hat{\Phi}$ (16 Datasets)

| Dataset | Full AUC ($\hat{\Phi}$) | NoHop AUC ($\hat{\Phi}$) | NoLoc AUC ($\hat{\Phi}$) | NoNLII AUC ($\hat{\Phi}$) | NoMAD AUC ($\hat{\Phi}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BreastCancer-WDBC | 98.95 (0.23) | 98.74 (0.18) | 98.84 (0.20) | 98.55 (0.21) | 98.53 (0.16) |
| Ionosphere-Radar | 95.18 (0.24) | 94.70 (0.23) | 95.02 (0.24) | 93.32 (0.22) | 93.61 (0.17) |
| Diabetes | 79.74 (0.46) | 79.61 (0.62) | 79.85 (0.46) | 79.50 (0.40) | 79.97 (0.48) |
| Credit-G | 69.05 (0.11) | 67.00 (0.12) | 68.57 (0.13) | 67.38 (0.16) | 67.50 (0.12) |
| Spambase | 93.49 (0.23) | 92.93 (0.22) | 93.07 (0.21) | 92.93 (0.23) | 92.88 (0.24) |
| Sonar | 89.64 (0.12) | 89.68 (0.12) | 90.08 (0.15) | 88.29 (0.12) | 89.30 (0.14) |
| Musk | 99.65 (0.17) | 99.54 (0.15) | 99.58 (0.18) | 99.57 (0.11) | 99.63 (0.15) |
| Madelon | 58.63 (0.02) | 59.64 (0.01) | 60.57 (0.01) | 59.67 (0.02) | 58.91 (0.01) |
| QSAR-Biodeg | 91.64 (0.14) | 91.00 (0.12) | 91.24 (0.17) | 90.07 (0.16) | 91.73 (0.16) |
| Ozone | 70.33 (0.11) | 69.41 (0.09) | 70.27 (0.09) | 75.40 (0.08) | 66.57 (0.09) |
| SPECTF-Heart | 87.90 (0.08) | 87.22 (0.08) | 85.77 (0.08) | 84.41 (0.13) | 85.24 (0.06) |
| KC1 | 74.79 (0.51) | 74.74 (0.47) | 75.09 (0.52) | 74.89 (0.44) | 74.66 (0.51) |
| KC2 | 81.32 (0.06) | 80.75 (0.11) | 80.81 (0.10) | 80.61 (0.06) | 80.49 (0.08) |
| PC1 | 79.74 (0.14) | 81.53 (0.16) | 81.48 (0.30) | 80.89 (0.24) | 81.92 (0.16) |
| Climate | 63.06 (0.25) | 69.33 (0.21) | 72.52 (0.22) | 68.68 (0.25) | 68.40 (0.26) |
| Thoracic | 64.04 (0.45) | 62.19 (0.35) | 62.83 (0.37) | 60.71 (0.34) | 64.43 (0.46) |

### 2.4 Full Per-Dataset Breakdown (All 16 Datasets × 7 Optimizers)

#### BreastCancer-WDBC

| Optimizer | Raw LOOCV | Test Acc (%) | Bal. Acc (%) | MCC | Test ROC-AUC (%) | Pruned (%) | Nogueira $\hat{\Phi}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DVFO | 0.1764 | 97.25 | 96.60 | 0.94 | 98.95 +/- 1.34 | 44.2 | 0.23 |
| L-SHADE-Iso | 0.1768 | 96.67 | 96.01 | 0.93 | 98.63 +/- 1.55 | 37.1 | 0.19 |
| L-SHADE-Reg | 0.1702 | 96.43 | 95.59 | 0.92 | 98.16 +/- 1.80 | 64.9 | 0.21 |
| L-SHADE | 0.1705 | 96.14 | 95.39 | 0.92 | 98.41 +/- 1.55 | 58.2 | 0.28 |
| EO | 0.1715 | 96.37 | 95.74 | 0.92 | 98.20 +/- 1.66 | 62.4 | 0.14 |
| CMA-ES | 0.1740 | 96.78 | 96.06 | 0.93 | 98.58 +/- 1.45 | 50.9 | 0.22 |
| gbest-PSO | 0.1793 | 96.67 | 95.97 | 0.93 | 99.10 +/- 0.73 | 54.0 | 0.17 |

#### Ionosphere-Radar

| Optimizer | Raw LOOCV | Test Acc (%) | Bal. Acc (%) | MCC | Test ROC-AUC (%) | Pruned (%) | Nogueira $\hat{\Phi}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DVFO | 0.2243 | 90.61 | 87.76 | 0.79 | 95.18 +/- 2.55 | 32.7 | 0.24 |
| L-SHADE-Iso | 0.2243 | 89.86 | 86.88 | 0.78 | 93.06 +/- 4.15 | 29.5 | 0.17 |
| L-SHADE-Reg | 0.2129 | 88.64 | 85.27 | 0.75 | 90.03 +/- 6.24 | 41.8 | 0.12 |
| L-SHADE | 0.2137 | 88.64 | 85.27 | 0.75 | 91.80 +/- 4.99 | 38.0 | 0.18 |
| EO | 0.2203 | 89.86 | 86.94 | 0.78 | 92.39 +/- 3.83 | 47.5 | 0.18 |
| CMA-ES | 0.2209 | 89.30 | 86.14 | 0.77 | 91.82 +/- 3.52 | 39.2 | 0.17 |
| gbest-PSO | 0.2326 | 89.11 | 85.69 | 0.76 | 91.83 +/- 3.73 | 42.8 | 0.13 |

#### Diabetes

| Optimizer | Raw LOOCV | Test Acc (%) | Bal. Acc (%) | MCC | Test ROC-AUC (%) | Pruned (%) | Nogueira $\hat{\Phi}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DVFO | 0.4984 | 73.50 | 68.96 | 0.40 | 79.74 +/- 4.04 | 38.3 | 0.46 |
| L-SHADE-Iso | 0.5002 | 74.06 | 69.82 | 0.42 | 79.30 +/- 4.18 | 42.5 | 0.41 |
| L-SHADE-Reg | 0.4959 | 74.28 | 69.44 | 0.41 | 80.39 +/- 2.97 | 73.3 | 0.26 |
| L-SHADE | 0.4964 | 74.00 | 69.71 | 0.41 | 79.13 +/- 4.00 | 54.2 | 0.36 |
| EO | 0.4982 | 74.00 | 69.52 | 0.41 | 80.39 +/- 3.57 | 47.5 | 0.43 |
| CMA-ES | 0.5038 | 74.83 | 70.49 | 0.43 | 80.40 +/- 2.88 | 46.7 | 0.42 |
| gbest-PSO | 0.5034 | 73.72 | 68.76 | 0.40 | 79.82 +/- 4.58 | 45.8 | 0.39 |

#### Credit-G

| Optimizer | Raw LOOCV | Test Acc (%) | Bal. Acc (%) | MCC | Test ROC-AUC (%) | Pruned (%) | Nogueira $\hat{\Phi}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DVFO | 0.5040 | 70.06 | 63.58 | 0.28 | 69.05 +/- 4.96 | 24.4 | 0.11 |
| L-SHADE-Iso | 0.5027 | 69.33 | 62.80 | 0.26 | 68.84 +/- 4.21 | 19.3 | 0.09 |
| L-SHADE-Reg | 0.4558 | 66.33 | 60.56 | 0.21 | 64.76 +/- 3.29 | 29.4 | 0.08 |
| L-SHADE | 0.4625 | 67.50 | 61.49 | 0.23 | 66.31 +/- 4.55 | 33.1 | 0.15 |
| EO | 0.4851 | 68.17 | 61.18 | 0.23 | 67.62 +/- 2.95 | 40.0 | 0.17 |
| CMA-ES | 0.4676 | 68.56 | 62.14 | 0.24 | 66.69 +/- 5.54 | 30.8 | 0.14 |
| gbest-PSO | 0.4785 | 66.78 | 60.45 | 0.21 | 65.18 +/- 4.34 | 37.1 | 0.16 |

#### Spambase

| Optimizer | Raw LOOCV | Test Acc (%) | Bal. Acc (%) | MCC | Test ROC-AUC (%) | Pruned (%) | Nogueira $\hat{\Phi}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DVFO | 0.2531 | 89.56 | 88.84 | 0.78 | 93.49 +/- 3.32 | 16.7 | 0.23 |
| L-SHADE-Iso | 0.2527 | 89.22 | 88.54 | 0.78 | 93.20 +/- 2.92 | 13.0 | 0.11 |
| L-SHADE-Reg | 0.2427 | 88.22 | 87.21 | 0.75 | 92.29 +/- 2.82 | 28.0 | 0.14 |
| L-SHADE | 0.2418 | 88.56 | 87.97 | 0.76 | 92.28 +/- 3.58 | 22.5 | 0.20 |
| EO | 0.2464 | 88.11 | 87.47 | 0.75 | 92.82 +/- 2.77 | 27.4 | 0.13 |
| CMA-ES | 0.2495 | 87.94 | 87.06 | 0.75 | 92.53 +/- 2.76 | 15.6 | 0.19 |
| gbest-PSO | 0.2527 | 87.44 | 86.70 | 0.74 | 92.43 +/- 2.74 | 27.3 | 0.22 |

#### Sonar

| Optimizer | Raw LOOCV | Test Acc (%) | Bal. Acc (%) | MCC | Test ROC-AUC (%) | Pruned (%) | Nogueira $\hat{\Phi}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DVFO | 0.2182 | 82.38 | 82.30 | 0.65 | 89.64 +/- 3.18 | 28.4 | 0.12 |
| L-SHADE-Iso | 0.2176 | 81.27 | 81.18 | 0.63 | 88.48 +/- 5.21 | 26.6 | 0.09 |
| L-SHADE-Reg | 0.1982 | 77.94 | 77.88 | 0.56 | 85.29 +/- 7.20 | 44.1 | 0.11 |
| L-SHADE | 0.1991 | 78.89 | 78.83 | 0.58 | 87.09 +/- 6.27 | 42.2 | 0.15 |
| EO | 0.2046 | 81.27 | 81.18 | 0.63 | 87.32 +/- 5.91 | 47.2 | 0.11 |
| CMA-ES | 0.2062 | 80.00 | 79.95 | 0.60 | 87.24 +/- 5.03 | 35.6 | 0.12 |
| gbest-PSO | 0.2273 | 79.52 | 79.50 | 0.60 | 86.76 +/- 4.87 | 49.3 | 0.11 |

#### Musk

| Optimizer | Raw LOOCV | Test Acc (%) | Bal. Acc (%) | MCC | Test ROC-AUC (%) | Pruned (%) | Nogueira $\hat{\Phi}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DVFO | 0.1391 | 96.44 | 97.60 | 0.88 | 99.65 +/- 0.38 | 10.2 | 0.17 |
| L-SHADE-Iso | 0.1390 | 96.56 | 97.67 | 0.89 | 99.62 +/- 0.49 | 13.9 | 0.11 |
| L-SHADE-Reg | 0.1385 | 96.33 | 97.08 | 0.88 | 99.40 +/- 0.72 | 25.3 | 0.11 |
| L-SHADE | 0.1368 | 96.78 | 97.80 | 0.89 | 99.58 +/- 0.60 | 20.2 | 0.11 |
| EO | 0.1376 | 96.44 | 97.45 | 0.88 | 99.31 +/- 0.46 | 33.5 | 0.06 |
| CMA-ES | 0.1423 | 96.72 | 97.92 | 0.89 | 99.53 +/- 0.64 | 5.0 | 0.15 |
| gbest-PSO | 0.1439 | 96.44 | 97.45 | 0.88 | 99.47 +/- 0.43 | 44.6 | 0.09 |

#### Madelon

| Optimizer | Raw LOOCV | Test Acc (%) | Bal. Acc (%) | MCC | Test ROC-AUC (%) | Pruned (%) | Nogueira $\hat{\Phi}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DVFO | 0.5679 | 55.50 | 55.50 | 0.11 | 58.63 +/- 5.05 | 7.6 | 0.02 |
| L-SHADE-Iso | 0.5671 | 55.78 | 55.78 | 0.12 | 59.16 +/- 4.54 | 11.8 | 0.02 |
| L-SHADE-Reg | 0.5363 | 56.72 | 56.72 | 0.13 | 59.41 +/- 5.17 | 21.4 | 0.03 |
| L-SHADE | 0.5314 | 56.06 | 56.06 | 0.12 | 59.15 +/- 5.02 | 20.8 | 0.03 |
| EO | 0.5080 | 56.00 | 56.00 | 0.12 | 59.53 +/- 5.08 | 40.3 | 0.02 |
| CMA-ES | 0.5981 | 55.44 | 55.44 | 0.11 | 58.14 +/- 3.70 | 4.5 | 0.01 |
| gbest-PSO | 0.5717 | 55.56 | 55.56 | 0.11 | 57.96 +/- 4.84 | 45.5 | 0.05 |

#### QSAR-Biodeg

| Optimizer | Raw LOOCV | Test Acc (%) | Bal. Acc (%) | MCC | Test ROC-AUC (%) | Pruned (%) | Nogueira $\hat{\Phi}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DVFO | 0.3373 | 86.06 | 84.75 | 0.69 | 91.64 +/- 2.92 | 28.3 | 0.14 |
| L-SHADE-Iso | 0.3372 | 86.28 | 85.17 | 0.70 | 90.64 +/- 2.94 | 28.8 | 0.11 |
| L-SHADE-Reg | 0.3304 | 85.39 | 84.58 | 0.68 | 89.45 +/- 3.13 | 40.7 | 0.13 |
| L-SHADE | 0.3294 | 85.44 | 84.46 | 0.68 | 89.82 +/- 3.53 | 35.8 | 0.14 |
| EO | 0.3373 | 85.44 | 84.54 | 0.68 | 90.25 +/- 3.89 | 36.9 | 0.09 |
| CMA-ES | 0.3369 | 85.94 | 85.08 | 0.69 | 90.49 +/- 2.71 | 28.9 | 0.12 |
| gbest-PSO | 0.3388 | 85.83 | 84.71 | 0.69 | 90.73 +/- 3.14 | 40.5 | 0.16 |

#### Ozone

| Optimizer | Raw LOOCV | Test Acc (%) | Bal. Acc (%) | MCC | Test ROC-AUC (%) | Pruned (%) | Nogueira $\hat{\Phi}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DVFO | 0.4640 | 92.33 | 65.33 | 0.32 | 70.33 +/- 16.46 | 31.5 | 0.11 |
| L-SHADE-Iso | 0.4623 | 90.94 | 63.04 | 0.26 | 73.56 +/- 12.26 | 25.0 | 0.04 |
| L-SHADE-Reg | 0.3876 | 90.22 | 64.20 | 0.26 | 68.84 +/- 15.81 | 45.1 | 0.06 |
| L-SHADE | 0.3781 | 90.00 | 62.53 | 0.23 | 72.08 +/- 12.00 | 43.1 | 0.09 |
| EO | 0.4009 | 90.22 | 63.04 | 0.26 | 71.25 +/- 13.01 | 58.3 | 0.07 |
| CMA-ES | 0.4788 | 91.22 | 62.41 | 0.27 | 64.96 +/- 14.39 | 22.0 | 0.11 |
| gbest-PSO | 0.5165 | 91.72 | 61.52 | 0.26 | 65.60 +/- 13.41 | 58.6 | 0.04 |

#### SPECTF-Heart

| Optimizer | Raw LOOCV | Test Acc (%) | Bal. Acc (%) | MCC | Test ROC-AUC (%) | Pruned (%) | Nogueira $\hat{\Phi}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DVFO | 0.2342 | 82.38 | 82.40 | 0.61 | 87.90 +/- 4.50 | 32.3 | 0.08 |
| L-SHADE-Iso | 0.2340 | 81.62 | 81.88 | 0.59 | 85.53 +/- 4.34 | 27.4 | 0.09 |
| L-SHADE-Reg | 0.2201 | 81.33 | 82.02 | 0.59 | 85.55 +/- 7.08 | 37.0 | 0.12 |
| L-SHADE | 0.2221 | 80.95 | 81.86 | 0.59 | 84.60 +/- 5.06 | 35.8 | 0.12 |
| EO | 0.2238 | 80.48 | 80.44 | 0.57 | 85.57 +/- 5.55 | 39.7 | 0.09 |
| CMA-ES | 0.2273 | 80.86 | 82.57 | 0.60 | 86.74 +/- 4.46 | 32.4 | 0.12 |
| gbest-PSO | 0.2477 | 82.19 | 81.83 | 0.60 | 86.38 +/- 7.15 | 45.5 | 0.07 |

#### KC1

| Optimizer | Raw LOOCV | Test Acc (%) | Bal. Acc (%) | MCC | Test ROC-AUC (%) | Pruned (%) | Nogueira $\hat{\Phi}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DVFO | 0.6146 | 82.56 | 57.02 | 0.19 | 74.79 +/- 4.64 | 53.7 | 0.51 |
| L-SHADE-Iso | 0.6149 | 82.11 | 56.76 | 0.18 | 74.97 +/- 4.72 | 49.2 | 0.43 |
| L-SHADE-Reg | 0.6187 | 83.17 | 57.38 | 0.22 | 74.81 +/- 4.44 | 64.1 | 0.62 |
| L-SHADE | 0.6147 | 82.17 | 56.79 | 0.18 | 74.96 +/- 4.62 | 52.1 | 0.48 |
| EO | 0.6163 | 83.00 | 58.00 | 0.22 | 75.09 +/- 4.35 | 55.9 | 0.46 |
| CMA-ES | 0.6167 | 82.56 | 57.87 | 0.21 | 74.83 +/- 3.82 | 40.3 | 0.23 |
| gbest-PSO | 0.6178 | 82.33 | 57.60 | 0.20 | 75.79 +/- 4.34 | 46.7 | 0.25 |

#### KC2

| Optimizer | Raw LOOCV | Test Acc (%) | Bal. Acc (%) | MCC | Test ROC-AUC (%) | Pruned (%) | Nogueira $\hat{\Phi}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DVFO | 0.5452 | 82.10 | 66.74 | 0.40 | 81.32 +/- 6.92 | 51.1 | 0.06 |
| L-SHADE-Iso | 0.5467 | 82.73 | 66.69 | 0.41 | 80.74 +/- 6.74 | 47.9 | 0.03 |
| L-SHADE-Reg | 0.5482 | 82.60 | 66.95 | 0.41 | 80.01 +/- 9.16 | 66.7 | 0.11 |
| L-SHADE | 0.5373 | 82.60 | 66.39 | 0.40 | 79.59 +/- 7.07 | 58.7 | 0.06 |
| EO | 0.5408 | 82.29 | 66.75 | 0.40 | 82.01 +/- 6.02 | 62.9 | 0.10 |
| CMA-ES | 0.5518 | 81.97 | 65.43 | 0.38 | 79.96 +/- 5.90 | 54.9 | 0.11 |
| gbest-PSO | 0.5545 | 82.60 | 66.61 | 0.41 | 82.38 +/- 4.54 | 61.3 | 0.19 |

#### PC1

| Optimizer | Raw LOOCV | Test Acc (%) | Bal. Acc (%) | MCC | Test ROC-AUC (%) | Pruned (%) | Nogueira $\hat{\Phi}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DVFO | 0.5183 | 89.33 | 61.40 | 0.21 | 79.74 +/- 7.25 | 48.6 | 0.14 |
| L-SHADE-Iso | 0.5225 | 89.83 | 62.44 | 0.24 | 81.85 +/- 6.55 | 45.1 | 0.15 |
| L-SHADE-Reg | 0.5135 | 89.50 | 61.49 | 0.22 | 80.67 +/- 7.29 | 58.4 | 0.39 |
| L-SHADE | 0.5197 | 89.61 | 61.93 | 0.23 | 81.31 +/- 6.41 | 50.8 | 0.23 |
| EO | 0.5174 | 90.56 | 63.21 | 0.26 | 81.11 +/- 8.54 | 54.9 | 0.24 |
| CMA-ES | 0.5240 | 90.00 | 62.53 | 0.25 | 81.75 +/- 5.48 | 39.4 | 0.14 |
| gbest-PSO | 0.5330 | 90.28 | 64.23 | 0.27 | 80.96 +/- 5.93 | 47.0 | 0.19 |

#### Climate

| Optimizer | Raw LOOCV | Test Acc (%) | Bal. Acc (%) | MCC | Test ROC-AUC (%) | Pruned (%) | Nogueira $\hat{\Phi}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DVFO | 0.4354 | 87.59 | 60.57 | 0.21 | 63.06 +/- 9.36 | 33.3 | 0.25 |
| L-SHADE-Iso | 0.4344 | 87.10 | 59.29 | 0.19 | 66.28 +/- 10.92 | 30.7 | 0.16 |
| L-SHADE-Reg | 0.3929 | 87.28 | 61.41 | 0.21 | 65.92 +/- 8.72 | 39.3 | 0.22 |
| L-SHADE | 0.3909 | 86.91 | 62.56 | 0.23 | 67.38 +/- 10.04 | 38.3 | 0.24 |
| EO | 0.4131 | 87.41 | 60.13 | 0.19 | 65.36 +/- 9.94 | 45.7 | 0.24 |
| CMA-ES | 0.4236 | 87.84 | 61.72 | 0.23 | 69.26 +/- 8.30 | 41.7 | 0.29 |
| gbest-PSO | 0.4626 | 87.35 | 59.43 | 0.19 | 68.07 +/- 7.54 | 44.7 | 0.15 |

#### Thoracic

| Optimizer | Raw LOOCV | Test Acc (%) | Bal. Acc (%) | MCC | Test ROC-AUC (%) | Pruned (%) | Nogueira $\hat{\Phi}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DVFO | 0.6453 | 81.21 | 53.60 | 0.08 | 64.04 +/- 7.41 | 43.9 | 0.45 |
| L-SHADE-Iso | 0.6511 | 79.93 | 51.48 | 0.04 | 63.51 +/- 6.45 | 41.7 | 0.38 |
| L-SHADE-Reg | 0.6507 | 81.84 | 53.78 | 0.10 | 65.32 +/- 6.96 | 46.9 | 0.55 |
| L-SHADE | 0.6477 | 80.07 | 51.95 | 0.05 | 63.83 +/- 6.40 | 44.2 | 0.44 |
| EO | 0.6534 | 80.85 | 51.23 | 0.03 | 62.26 +/- 6.00 | 46.7 | 0.44 |
| CMA-ES | 0.6598 | 80.71 | 52.72 | 0.07 | 62.88 +/- 8.89 | 35.8 | 0.43 |
| gbest-PSO | 0.6543 | 81.13 | 51.99 | 0.05 | 63.14 +/- 7.18 | 45.0 | 0.31 |

#### Wrapper Feature-Selection Baselines Breakdown (`BGWO`, `BPSO`, `BGA`, 16 Datasets × 15 Paired Splits)

| Dataset | BGWO AUC ($\hat{\Phi}$, LOOCV) | BPSO AUC ($\hat{\Phi}$, LOOCV) | BGA AUC ($\hat{\Phi}$, LOOCV) |
| :--- | :---: | :---: | :---: |
| BreastCancer-WDBC | 98.83 (0.21, 0.1873) | 99.07 (0.23, 0.1890) | 98.88 (0.26, 0.1855) |
| Ionosphere-Radar | 92.08 (0.11, 0.2470) | 94.91 (0.12, 0.2594) | 93.59 (0.20, 0.2409) |
| Diabetes | 80.15 (0.73, 0.5128) | 80.41 (0.79, 0.5129) | 80.14 (0.81, 0.5125) |
| Credit-G | 70.36 (0.27, 0.5344) | 74.12 (0.28, 0.5802) | 68.11 (0.36, 0.5237) |
| Spambase | 93.53 (0.29, 0.2711) | 93.12 (0.16, 0.2937) | 92.37 (0.33, 0.2689) |
| Sonar | 86.86 (0.14, 0.2341) | 90.67 (0.19, 0.2858) | 84.91 (0.20, 0.2300) |
| Musk | 99.12 (0.14, 0.1409) | 99.07 (0.05, 0.1632) | 99.13 (0.13, 0.1434) |
| Madelon | 58.84 (0.18, 0.4640) | 58.36 (0.03, 0.6474) | 57.74 (0.12, 0.5198) |
| QSAR-Biodeg | 91.66 (0.21, 0.3531) | 91.89 (0.14, 0.3633) | 91.38 (0.23, 0.3516) |
| Ozone | 66.71 (0.06, 0.4768) | 67.56 (0.03, 0.5668) | 74.58 (0.12, 0.4023) |
| SPECTF-Heart | 85.89 (0.08, 0.2730) | 88.43 (0.13, 0.3105) | 86.23 (0.10, 0.2622) |
| KC1 | 74.10 (0.42, 0.6162) | 75.19 (0.43, 0.6169) | 74.47 (0.43, 0.6155) |
| KC2 | 79.26 (0.10, 0.5500) | 81.74 (0.07, 0.5582) | 78.09 (0.13, 0.5513) |
| PC1 | 82.66 (0.26, 0.5410) | 83.26 (0.28, 0.5378) | 81.75 (0.38, 0.5381) |
| Climate | 69.83 (0.24, 0.5630) | 68.80 (0.26, 0.5777) | 66.74 (0.30, 0.5424) |
| Thoracic | 60.08 (0.34, 0.6438) | 62.53 (0.37, 0.6517) | 58.93 (0.45, 0.6346) |

### 2.5 Subsampling Sensitivity Check: Full Un-Subsampled Datasets vs. $n = 600$ (15 Paired Splits)

#### Diabetes (Full $n = 768$, $d = 8$)

| Optimizer | Raw LOOCV | Bal. Acc (%) | MCC | Test ROC-AUC (%) | Pruned (%) | Nogueira $\hat{\Phi}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| DVFO | 0.5063 | 69.65 | 0.41 | 80.77 +/- 4.22 | 28.3 | 0.308 |
| L-SHADE-Iso | 0.5072 | 69.48 | 0.41 | 80.45 +/- 3.39 | 30.0 | 0.308 |
| L-SHADE-Reg | 0.4980 | 69.65 | 0.41 | 79.21 +/- 3.66 | 69.2 | 0.380 |
| L-SHADE | 0.5031 | 69.63 | 0.41 | 80.05 +/- 3.30 | 50.8 | 0.433 |
| EO | 0.5047 | 69.69 | 0.41 | 80.48 +/- 3.61 | 50.0 | 0.481 |
| CMA-ES | 0.5077 | 69.98 | 0.42 | 80.90 +/- 3.53 | 43.3 | 0.312 |
| gbest-PSO | 0.5064 | 70.00 | 0.42 | 81.08 +/- 3.76 | 38.3 | 0.300 |

#### Credit-G (Full $n = 1000$, $d = 48$)

| Optimizer | Raw LOOCV | Bal. Acc (%) | MCC | Test ROC-AUC (%) | Pruned (%) | Nogueira $\hat{\Phi}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| DVFO | 0.5348 | 66.62 | 0.35 | 74.87 +/- 3.89 | 27.2 | 0.288 |
| L-SHADE-Iso | 0.5351 | 66.15 | 0.34 | 73.66 +/- 3.92 | 25.7 | 0.166 |
| L-SHADE-Reg | 0.5266 | 66.30 | 0.34 | 74.26 +/- 3.96 | 35.3 | 0.256 |
| L-SHADE | 0.5261 | 65.97 | 0.33 | 73.38 +/- 4.21 | 31.5 | 0.205 |
| EO | 0.5304 | 66.80 | 0.36 | 75.23 +/- 4.18 | 34.3 | 0.312 |
| CMA-ES | 0.5243 | 65.65 | 0.33 | 72.35 +/- 4.14 | 31.4 | 0.186 |
| gbest-PSO | 0.5371 | 65.32 | 0.32 | 72.98 +/- 4.39 | 33.6 | 0.223 |

> *Sensitivity Conclusion (Reported Plainly):* On full `Credit-G` ($n=1,000, d=48$), `EO` achieves the highest ROC-AUC (`75.23%`) and stability ($\hat{\Phi} = 0.312$), outperforming `DVFO` (`74.87 +/- 3.89%`, $\hat{\Phi} = 0.288$), while `DVFO` still outperforms `L-SHADE-Iso` (`73.66%`, $\hat{\Phi} = 0.166$), `L-SHADE` (`73.38%`, $\hat{\Phi} = 0.205$), `L-SHADE-Reg` (`74.26%`), `CMA-ES` (`72.35%`), and `gbest-PSO` (`72.98%`). On full `Diabetes` ($n=768, d=8$), all optimizers remain tightly clustered on AUC (`79.21%`–`81.08%`; `DVFO` `80.77%`), while `DVFO`'s $\hat{\Phi}$ (`0.308`) trails `EO` (`0.481`), `L-SHADE` (`0.433`), and `L-SHADE-Reg` (`0.380`). Thus, while `DVFO`'s competitive AUC holds without subsampling, its stability lead is not uniform across all full-sample regimes.

### 2.6 `Madelon` ($D = 502$) Evaluation-Budget Sensitivity (`MaxFEs = 3,000` vs. `15,000`, 15 Paired Splits)

| Optimizer | `3k` AUC (%) | `15k` AUC (%) | `15k` Raw LOOCV | `15k` Pruned (%) | `15k` $\hat{\Phi}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| DVFO | 58.63 | 60.39 +/- 3.92 | 0.4472 | 16.7 | 0.049 |
| L-SHADE | 59.15 | 58.47 +/- 5.74 | 0.3913 | 51.1 | 0.141 |
| EO | 59.53 | 60.42 +/- 5.52 | 0.3253 | 70.5 | 0.124 |
| BGWO | 58.84 | 58.61 +/- 6.85 | 0.3769 | 71.0 | 0.253 |

> *Budget Conclusion:* Increasing the budget 5× to `15,000` FEs (~30 FEs/dimension) lifts `DVFO` from `58.63%` to `60.39 +/- 3.92%` AUC and `EO` from `59.53%` to `60.42%`, while `L-SHADE` (`58.47%`) and `BGWO` (`58.61%`) remain near 58.5%. Thus, `Madelon`'s low performance reflects both extreme dimensionality under tight wrapper budgets and kernel-ridge sensitivity to 480 irrelevant noise dimensions.

## 3. Comparative Runtime & Complexity Scaling

### 3.1 Synthetic Sphere Scaling (ms, `MaxFEs = 3,000`, 5 Reps)

| Dim $D$ | DVFO (ms) | L-SHADE (ms) | EO (ms) | CMA-ES (ms) | gbest-PSO (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 10 | 573.37 | 167.74 | 16.27 | 58.25 | 5.54 |
| 20 | 597.04 | 132.15 | 13.94 | 68.62 | 6.50 |
| 50 | 598.37 | 146.22 | 18.25 | 106.19 | 6.50 |
| 100 | 615.84 | 140.72 | 20.81 | 850.59 | 12.99 |
| 200 | 824.66 | 161.95 | 48.51 | 2213.27 | 22.71 |

### 3.2 End-to-End Real-World ML Wall-Clock Runtime (`BreastCancer-WDBC`, `MaxFEs = 3,000`, 5 Splits)

| Optimizer | Mean Runtime +/- SD (s) |
| :--- | :---: |
| DVFO | 3.165 +/- 0.360 |
| L-SHADE | 2.783 +/- 0.370 |
| EO | 2.085 +/- 0.275 |
| CMA-ES | 3.050 +/- 0.071 |
| gbest-PSO | 1.973 +/- 0.224 |

## 4. Calibrated Q1 Claims, Failure-Case Analysis & Scope Limitations

- **Recommended Positioning:** *DVFO: A Low-Budget, Stability-Oriented Metaheuristic for Generalization-Aware Wrapper Feature Selection* — leading with **Pareto-balanced performance across predictive generalization and feature-selection stability among 8 equal-budget continuous and binary wrapper optimizers**, plus **competitive low-budget numerical performance**. Do **not** claim universal state-of-the-art numerical optimization or superior runtime efficiency.
- **Strictly Supported Claims:** (1) **8-Algorithm Equal-Budget Wrapper Comparison (`MaxFEs=3,000`, `eta=0.02`, $N=16$):** `DVFO` is the only optimizer ranking in the top 3 simultaneously across Held-Out ROC-AUC (#2, `3.688`), Balanced Accuracy (#2, `3.562`, significantly outperforming `BGA` `holm_p = 0.0361`, 12/4), MCC (#2, `3.750`), Nogueira $\hat{\Phi}$ (#2, `4.250`), and Raw LOOCV (#3, `3.625`). `BPSO` (#1 AUC) ranks #8 in LOOCV, while `BGA` (#1 $\hat{\Phi}$) ranks #8 in AUC, BalAcc, and MCC. (2) **Trajectory & Sparsity Controls:** Against the loss-matched early-stopping control `L-SHADE-Iso`, `DVFO` achieves higher Nogueira stability (`holm_p = 0.0026`, 13W/3L); against `L-SHADE` and `L-SHADE-Reg`, stability differences are non-significant (`holm_p = 1.0`). (3) **Low-Budget CEC 2022 (`30k` FEs):** No significant difference is detected between `DVFO` and `jSO` (`D=10: p=0.4922`, `D=20: p=0.3867`), and `DVFO` lies within Nemenyi $\text{CD}_{0.05}=2.177$ of `L-SHADE` (borderline under Holm at $D=20$: `holm_p = 0.0547`, 1W/2T/9L), while significantly beating `gbest-PSO` (`holm_p <= 0.0049`). (4) **16-Dataset ML Ablation:** `NLII` is directionally consistent with implicit regularization (`11/16` AUC wins, `holm_p = 0.8936`), while `Loc` is a landscape-dependent refinement operator (10/16 AUC wins on balanced/mid-$D$ data, whereas `DVFO-NoLoc` ties `DVFO-Full` statistically and avoids drops on `Climate`, `PC1`, and `Madelon`).
- **Unsupported Claims to Avoid:** Do not claim statistically significant superiority over `L-SHADE`, `L-SHADE-Reg`, `BGWO`, `BPSO`, or `BGA` on $\hat{\Phi}$, nor statistically significant pairwise superiority on Held-Out ROC-AUC (`holm_p >= 0.51`), nor universal stability superiority on full un-subsampled datasets (`Credit-G` `EO` `0.312` vs. `DVFO` `0.288`; `Diabetes` `EO` `0.481` vs. `DVFO` `0.308`).
- **Failure Cases & Boundary Conditions:** (1) **Ultra-high-$D$ (`Madelon`, $D=502$):** Even at `15,000` FEs, AUC remains `58.47%`–`60.42%` (`DVFO` `60.39%`, $\hat{\Phi}=0.049$), reflecting both tight FE/dim ratios and 480 noisy features. (2) **Severe class imbalance & small minority test counts (`Ozone`, `Climate`, `PC1`):** ~8–15 minority test instances per 20% split at $n \le 600$ cause high ROC-AUC variance (`+/- 9%`–`16%`). (3) **Rotated hybrid/composition landscapes (`CEC F6` at $D=20$, `F11` at $D=10$):** `jSO`, `L-SHADE`, and `CMA-ES` outperform `DVFO`.
