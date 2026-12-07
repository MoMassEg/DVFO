import os
import json
import time
import math
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from scipy.stats import wilcoxon, friedmanchisquare, rankdata, spearmanr
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.datasets import fetch_openml
import datasets as hf_datasets

from cec22_worker import run_dvfo
from dvfo_q1_experiment import run_eo, run_cmaes, run_pso

warnings.filterwarnings("ignore")
hf_datasets.logging.set_verbosity_error()
torch.set_float32_matmul_precision("high")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _clean_Xy(X_raw, y_raw, max_samples=600):
    df_X = pd.DataFrame(X_raw)
    for c in df_X.columns:
        df_X[c] = pd.to_numeric(df_X[c], errors="coerce")
    df_X = df_X.dropna(axis=1, how="all")
    df_X = df_X.fillna(df_X.median(numeric_only=True)).fillna(0.0)
    std = df_X.std(axis=0)
    df_X = df_X[std[std > 1e-12].index]
    X = df_X.values.astype(np.float64)
    y_s = pd.Series(y_raw).astype(str)
    vals = sorted(y_s.unique())
    pos_tokens = {"1", "true", "yes", "m", "malignant", "g", "good", "positive", "tested_positive", "bad", "2"}
    pos_lbl = vals[1] if vals[1].lower() in pos_tokens else vals[-1]
    y = (y_s == pos_lbl).astype(np.int64).values
    if len(y) > max_samples:
        sss = StratifiedShuffleSplit(n_splits=1, train_size=max_samples, random_state=42)
        idx, _ = next(sss.split(X, y))
        X, y = X[idx], y[idx]
    return X, y


def load_16_datasets(max_samples=600):
    out = []
    for name, repo, rev in [
        ("BreastCancer-WDBC", "wwydmanski/wisconsin-breast-cancer", None),
        ("Ionosphere-Radar", "mstz/ionosphere", "refs/convert/parquet"),
    ]:
        ds_d = hf_datasets.load_dataset(repo, revision=rev) if rev else hf_datasets.load_dataset(repo)
        df = pd.concat([ds_d[k].to_pandas() for k in ds_d.keys()], ignore_index=True) if isinstance(ds_d, hf_datasets.DatasetDict) else ds_d.to_pandas()
        drop_c = [c for c in df.columns if str(c).lower() in {"id", "index"} or str(c).lower().startswith("unnamed")]
        df = df.drop(columns=drop_c, errors="ignore").dropna(axis=1, how="all")
        tcol = next((c for c in df.columns if str(c).lower() in {"diagnosis", "is_good", "target", "class"}), df.columns[-1])
        X, y = _clean_Xy(df.drop(columns=[tcol]), df[tcol], max_samples)
        out.append({"name": name, "source": f"HF:{repo}", "X": X, "y": y, "n": X.shape[0], "d": X.shape[1], "D": X.shape[1]+2})

    openml_list = [
        ("Diabetes", 37), ("Credit-G", 31), ("Spambase", 44), ("Sonar", 40),
        ("Musk", 1116), ("Madelon", 1485), ("QSAR-Biodeg", 1494), ("Ozone", 1487),
        ("SPECTF-Heart", 337), ("KC1", 1067), ("KC2", 1063), ("PC1", 1068),
        ("Climate", 1467), ("Thoracic", 1506),
    ]
    for name, oid in openml_list:
        Xr, yr = fetch_openml(data_id=oid, return_X_y=True, as_frame=True, parser="auto")
        Xr = pd.get_dummies(Xr, drop_first=True, dtype=np.float64)
        X, y = _clean_Xy(Xr, yr, max_samples)
        out.append({"name": name, "source": f"OpenML:{oid}", "X": X, "y": y, "n": X.shape[0], "d": X.shape[1], "D": X.shape[1]+2})
    return out


class GPUKernelRidgeProblem:
    def __init__(self, X_tr, y_tr, X_te, y_te, max_fes, sparsity_eta=0.02, device=DEVICE):
        self.device, self.max_fes, self.sparsity_eta, self.fe_count = device, int(max_fes), float(sparsity_eta), 0
        mu, sd = X_tr.mean(0, keepdims=True), np.where(X_tr.std(0, keepdims=True) < 1e-8, 1.0, X_tr.std(0, keepdims=True))
        X_tr_s, X_te_s = (X_tr - mu) / sd, (X_te - mu) / sd
        self.n_tr, self.d = X_tr_s.shape
        self.D = self.d + 2
        self.lb = np.concatenate([np.zeros(self.d), [-3.0, -3.5]]).astype(np.float64)
        self.ub = np.concatenate([np.ones(self.d), [1.0, 1.5]]).astype(np.float64)
        self.span = self.ub - self.lb
        self.X_tr_t = torch.tensor(X_tr_s, dtype=torch.float32, device=device)
        self.X_te_t = torch.tensor(X_te_s, dtype=torch.float32, device=device)
        self.y_tr_t = torch.tensor(np.where(y_tr == 1, 1.0, -1.0), dtype=torch.float32, device=device)
        self.y_te_np = y_te.astype(np.int64)
        np1, nn1 = float((y_tr == 1).sum()), float((y_tr == 0).sum())
        sw = np.where(y_tr == 1, len(y_tr)/(2*max(np1,1)), len(y_tr)/(2*max(nn1,1))).astype(np.float32)
        self.sw_t = torch.tensor(sw / sw.mean(), dtype=torch.float32, device=device)
        self.eye_t = torch.eye(self.n_tr, dtype=torch.float32, device=device)
        self.diag_idx = torch.arange(self.n_tr, device=device)

    @torch.no_grad()
    def evaluate_batch(self, pop, return_parts=False):
        pop_arr = np.asarray(pop, dtype=np.float64)
        if pop_arr.ndim == 1: pop_arr = pop_arr[None, :]
        B = pop_arr.shape[0]
        if not return_parts:
            if self.fe_count + B > self.max_fes: raise RuntimeError("FE budget exceeded")
            self.fe_count += B
        P = torch.tensor(pop_arr, dtype=torch.float32, device=self.device)
        w = P[:, :self.d].clamp(0.0, 1.0)
        gamma = torch.pow(10.0, P[:, self.d]).view(B, 1, 1)
        alpha = torch.pow(10.0, P[:, self.d + 1]).view(B, 1)
        Xw = self.X_tr_t.unsqueeze(0) * w.unsqueeze(1)
        sq = (Xw * Xw).sum(dim=-1)
        dist2 = (sq.unsqueeze(2) + sq.unsqueeze(1) - 2.0 * torch.bmm(Xw, Xw.transpose(1, 2))).clamp_min(0.0)
        A = torch.exp(-gamma * dist2)
        A[:, self.diag_idx, self.diag_idx] += alpha + 1e-5
        L, info = torch.linalg.cholesky_ex(A)
        if (info != 0).any():
            bad = info != 0
            A_bad = A[bad].clone()
            A_bad[:, self.diag_idx, self.diag_idx] += 1e-2
            L_bad, info_bad = torch.linalg.cholesky_ex(A_bad)
            if (info_bad != 0).any():
                A_bad[:, self.diag_idx, self.diag_idx] += 1e-1
                L_bad = torch.linalg.cholesky(A_bad)
            L = L.clone(); L[bad] = L_bad
        c = torch.cholesky_solve(self.y_tr_t.view(1, self.n_tr, 1).expand(B, self.n_tr, 1), L).squeeze(-1)
        L_inv = torch.linalg.solve_triangular(L, self.eye_t.unsqueeze(0).expand(B, self.n_tr, self.n_tr), upper=False)
        diag_inv = (L_inv * L_inv).sum(dim=-2).clamp_min(1e-7)
        margin = (self.y_tr_t.unsqueeze(0) * (self.y_tr_t.unsqueeze(0) - c / diag_inv)).clamp(-15.0, 15.0)
        loo_loss = (F.softplus(-2.0 * margin) * self.sw_t.unsqueeze(0)).mean(dim=-1)
        sp_pen = self.sparsity_eta * w.mean(dim=-1)
        if return_parts:
            return float(loo_loss[0].item()), float(sp_pen[0].item())
        return (loo_loss + sp_pen).detach().cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def evaluate_heldout_test(self, best_x):
        xt = torch.tensor(best_x, dtype=torch.float32, device=self.device)
        w, gamma, alpha = xt[:self.d].clamp(0.0, 1.0), torch.pow(10.0, xt[self.d]), torch.pow(10.0, xt[self.d + 1])
        Xw_tr, Xw_te = self.X_tr_t * w.unsqueeze(0), self.X_te_t * w.unsqueeze(0)
        sq_tr = (Xw_tr * Xw_tr).sum(dim=-1)
        A = torch.exp(-gamma * (sq_tr.unsqueeze(1) + sq_tr.unsqueeze(0) - 2.0 * (Xw_tr @ Xw_tr.T)).clamp_min(0.0))
        A[self.diag_idx, self.diag_idx] += alpha + 1e-5
        L, info = torch.linalg.cholesky_ex(A)
        if info != 0:
            A[self.diag_idx, self.diag_idx] += 1e-2; L = torch.linalg.cholesky(A)
        c = torch.cholesky_solve(self.y_tr_t.unsqueeze(1), L).squeeze(1)
        sq_te = (Xw_te * Xw_te).sum(dim=-1)
        K_te = torch.exp(-gamma * (sq_te.unsqueeze(1) + sq_tr.unsqueeze(0) - 2.0 * (Xw_te @ Xw_tr.T)).clamp_min(0.0))
        scores = (K_te @ c).detach().cpu().numpy().astype(np.float64)
        probs = 1.0 / (1.0 + np.exp(-np.clip(2.0 * scores, -30.0, 30.0)))
        preds = (scores >= 0.0).astype(np.int64)
        raw_loocv, sp_pen = self.evaluate_batch(best_x, return_parts=True)
        return {
            "test_acc": float(accuracy_score(self.y_te_np, preds)) * 100.0,
            "test_bacc": float(balanced_accuracy_score(self.y_te_np, preds)) * 100.0,
            "test_f1": float(f1_score(self.y_te_np, preds, average="macro", zero_division=0)) * 100.0,
            "test_mcc": float(matthews_corrcoef(self.y_te_np, preds)),
            "test_auc": float(roc_auc_score(self.y_te_np, probs)) * 100.0,
            "sparsity_pct": float((best_x[:self.d] < 0.05).mean()) * 100.0,
            "raw_loocv": raw_loocv,
            "sparsity_pen": sp_pen,
            "selected_mask": (best_x[:self.d] >= 0.05).astype(np.int8).tolist(),
        }


def run_lshade_gpu(prob, seed, target_loss=None):
    rng = np.random.default_rng(seed)
    D, lb, ub, fes = prob.D, prob.lb, prob.ub, prob.max_fes
    N_cur, H_mem, p_rate = 36, 5, 0.11
    X = lb + rng.random((N_cur, D)) * (ub - lb)
    f_X = prob.evaluate_batch(X)
    arch, MF, MCR, km = [], np.full(H_mem, 0.5), np.full(H_mem, 0.5), 0
    bi = int(np.argmin(f_X)); bf, bx = float(f_X[bi]), X[bi].copy()
    t_a = time.perf_counter()
    while prob.fe_count < fes and (target_loss is None or bf > target_loss):
        B = min(N_cur, fes - prob.fe_count)
        ord_i = np.argsort(f_X); p_num = min(N_cur, max(2, int(round(p_rate * N_cur))))
        rm = rng.integers(0, H_mem, size=B)
        CR = np.where(MCR[rm] < 0.0, 0.0, np.clip(rng.normal(MCR[rm], 0.1), 0.0, 1.0))
        Fv = np.array([min(next((Mv for _ in range(25) if (Mv := MF[rm[i]] + 0.1*rng.standard_cauchy()) > 0), 0.5), 1.0) for i in range(B)])
        union = np.vstack([X, np.array(arch)]) if arch else X
        Utr = np.empty((B, D))
        for i in range(B):
            pb = int(ord_i[rng.integers(0, p_num)])
            r1 = i
            while r1 == i: r1 = int(rng.integers(0, N_cur))
            r2 = next((c2 for _ in range(30) if (c2 := int(rng.integers(0, len(union)))) not in (i, r1)), r1)
            Vi = X[i] + Fv[i]*(X[pb]-X[i]) + Fv[i]*(X[r1]-union[r2])
            Vi = np.where(Vi < lb, 0.5*(lb+X[i]), np.where(Vi > ub, 0.5*(ub+X[i]), Vi))
            m = rng.random(D) <= CR[i]; m[int(rng.integers(0, D))] = True
            Utr[i] = np.where(m, Vi, X[i])
        fU = prob.evaluate_batch(Utr)
        SF, SCR, dF = [], [], []
        for i in range(B):
            if fU[i] < f_X[i]:
                arch.append(X[i].copy()); SF.append(Fv[i]); SCR.append(CR[i]); dF.append(f_X[i]-fU[i])
                X[i], f_X[i] = Utr[i], fU[i]
        if len(arch) > N_cur: arch = [arch[j] for j in rng.choice(len(arch), size=N_cur, replace=False)]
        if SF:
            w = np.array(dF)/max(np.sum(dF),1e-12); sf, scr = np.array(SF), np.array(SCR)
            MF[km] = np.sum(w*sf*sf)/max(np.sum(w*sf),1e-12)
            MCR[km] = -1.0 if np.max(scr)==0 else np.sum(w*scr*scr)/max(np.sum(w*scr),1e-12)
            km = (km + 1) % H_mem
        ci = int(np.argmin(f_X))
        if f_X[ci] < bf: bf, bx = float(f_X[ci]), X[ci].copy()
        Nn = max(6, min(N_cur, int(round(((6-36)/fes)*prob.fe_count+36))))
        if Nn < N_cur:
            kp = np.argsort(f_X)[:Nn]; X, f_X, N_cur = X[kp], f_X[kp], Nn
            if len(arch) > N_cur: arch = [arch[j] for j in rng.choice(len(arch), size=N_cur, replace=False)]
    return {"best_f": bf, "best_x": bx, "runtime": time.perf_counter() - t_a}


def nogueira_stability(masks):
    """Nogueira et al. (JMLR 2018) chance-corrected feature-selection stability Phi_hat."""
    Z = np.asarray(masks, dtype=np.float64)
    M, d = Z.shape
    if M < 2 or d < 1:
        return 1.0
    p_j = Z.mean(axis=0)
    s2_j = (M / (M - 1.0)) * p_j * (1.0 - p_j)
    k_bar = Z.sum(axis=1).mean()
    denom = (k_bar / d) * (1.0 - k_bar / d)
    if denom <= 1e-12:
        return 0.0
    return float(1.0 - s2_j.mean() / denom)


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


def main():
    t_all = time.perf_counter()
    datasets_16 = load_16_datasets(600)
    print(f"Loaded {len(datasets_16)} real-world datasets.", flush=True)
    for ds in datasets_16:
        print(f"  {ds['name']:<20} | n={ds['n']:>3} | d={ds['d']:>3} | D={ds['D']:>3}", flush=True)

    algs = ["DVFO", "L-SHADE-Iso", "L-SHADE-Reg", "L-SHADE", "EO", "CMA-ES", "gbest-PSO"]
    results = {}
    max_fes = 3000
    n_seeds = 15

    for ds in datasets_16:
        dn = ds["name"]
        X_all, y_all = ds["X"], ds["y"]
        splits = list(StratifiedShuffleSplit(n_splits=n_seeds, test_size=0.20, random_state=2026).split(X_all, y_all))
        res = {a: {"loss": [], "raw_loocv": [], "sparsity_pen": [], "test_acc": [], "test_bacc": [], "test_f1": [], "test_mcc": [], "test_auc": [], "sparsity_pct": [], "nogueira_phi": 0.0} for a in algs}
        masks = {a: [] for a in algs}
        t_ds = time.perf_counter()

        for s_idx, (tr, te) in enumerate(splits):
            seed = 1000 + s_idx * 37
            p_dvfo = GPUKernelRidgeProblem(X_all[tr], y_all[tr], X_all[te], y_all[te], max_fes=max_fes, sparsity_eta=0.02, device=DEVICE)
            out_dvfo = run_dvfo(p_dvfo, seed=seed)
            dvfo_loss = out_dvfo["best_f"]

            # Reuse p_dvfo GPU tensors for evaluation after resetting fe_count
            def _make_p(eta=0.02):
                return GPUKernelRidgeProblem(X_all[tr], y_all[tr], X_all[te], y_all[te], max_fes, eta, DEVICE)

            runs = [
                ("DVFO", out_dvfo),
                ("L-SHADE-Iso", run_lshade_gpu(_make_p(0.02), seed, target_loss=dvfo_loss)),
                ("L-SHADE-Reg", run_lshade_gpu(_make_p(0.06), seed)),
                ("L-SHADE", run_lshade_gpu(_make_p(0.02), seed)),
                ("EO", run_eo(_make_p(0.02), seed)),
                ("CMA-ES", run_cmaes(_make_p(0.02), seed)),
                ("gbest-PSO", run_pso(_make_p(0.02), seed)),
            ]
            for alg, out in runs:
                p_dvfo.fe_count = 0
                m = p_dvfo.evaluate_heldout_test(out["best_x"])
                res[alg]["loss"].append(m["raw_loocv"] + m["sparsity_pen"])
                res[alg]["raw_loocv"].append(m["raw_loocv"])
                res[alg]["sparsity_pen"].append(m["sparsity_pen"])
                res[alg]["test_acc"].append(m["test_acc"])
                res[alg]["test_bacc"].append(m["test_bacc"])
                res[alg]["test_f1"].append(m["test_f1"])
                res[alg]["test_mcc"].append(m["test_mcc"])
                res[alg]["test_auc"].append(m["test_auc"])
                res[alg]["sparsity_pct"].append(m["sparsity_pct"])
                masks[alg].append(m["selected_mask"])

        for a in algs:
            res[a]["nogueira_phi"] = nogueira_stability(masks[a])
        results[dn] = res

        # Per-dataset Wilcoxon on Held-Out AUC (DVFO vs L-SHADE-Iso, L-SHADE, L-SHADE-Reg)
        p_iso, _, wtl_iso = paired_wilcoxon(res["DVFO"]["test_auc"], res["L-SHADE-Iso"]["test_auc"], True)
        p_lsh, _, wtl_lsh = paired_wilcoxon(res["DVFO"]["test_auc"], res["L-SHADE"]["test_auc"], True)
        p_reg, _, wtl_reg = paired_wilcoxon(res["DVFO"]["test_auc"], res["L-SHADE-Reg"]["test_auc"], True)
        print(
            f"[{dn:<18} D={ds['D']:>3}] {time.perf_counter()-t_ds:5.1f}s | "
            f"DVFO AUC={np.mean(res['DVFO']['test_auc']):5.2f}% (LOOCV={np.mean(res['DVFO']['raw_loocv']):.4f}, Phi={res['DVFO']['nogueira_phi']:.2f}, MCC={np.mean(res['DVFO']['test_mcc']):.2f}) | "
            f"Iso={np.mean(res['L-SHADE-Iso']['test_auc']):5.2f}% (p={p_iso:.3f}) | "
            f"Reg={np.mean(res['L-SHADE-Reg']['test_auc']):5.2f}% (p={p_reg:.3f}) | "
            f"LSH={np.mean(res['L-SHADE']['test_auc']):5.2f}% (p={p_lsh:.3f})",
            flush=True,
        )

    # Dataset-level N=16 Friedman & Nemenyi
    print("\n=== DATASET-LEVEL FRIEDMAN & NEMENYI (N=16 CLEAN DATASETS, k=7 ALGORITHMS) ===", flush=True)
    for mkey, neg, lbl in [
        ("raw_loocv", False, "Raw Inner LOOCV Loss (Lower = Better)"),
        ("test_auc", True, "Held-Out Test ROC-AUC (Higher = Better)"),
        ("test_bacc", True, "Held-Out Balanced Accuracy (Higher = Better)"),
        ("test_mcc", True, "Held-Out MCC (Higher = Better)"),
        ("nogueira_phi", True, "Chance-Corrected Stability Nogueira Phi_hat (Higher = Better)"),
    ]:
        mat = np.array([[(-1.0 if neg else 1.0) * np.mean(results[ds["name"]][a][mkey]) for a in algs] for ds in datasets_16])
        chi2_f, p_f = friedmanchisquare(*[mat[:, j] for j in range(len(algs))])
        ranks = np.array([rankdata(row) for row in mat]).mean(axis=0)
        cd = 2.949 * math.sqrt(len(algs) * (len(algs) + 1) / (6.0 * len(datasets_16)))
        print(f"\n[{lbl}] chi2={chi2_f:.2f}, p={p_f:.3e}, CD(0.05)={cd:.3f}")
        for rki, idx in enumerate(np.argsort(ranks), 1):
            print(f"  {rki}. {algs[idx]:<12}: {ranks[idx]:.3f}")

    print("\n=== DATASET-LEVEL PAIRWISE WILCOXON (DVFO vs ALL BASELINES ON HELD-OUT ROC-AUC, N=16) ===")
    dvfo_aucs = np.array([np.mean(results[ds["name"]]["DVFO"]["test_auc"]) for ds in datasets_16])
    bases = ["L-SHADE-Iso", "L-SHADE-Reg", "L-SHADE", "EO", "CMA-ES", "gbest-PSO"]
    rps, rbs, wtls = [], [], []
    for b in bases:
        pv, rrb, wtl = paired_wilcoxon(dvfo_aucs, [np.mean(results[ds["name"]][b]["test_auc"]) for ds in datasets_16], True)
        rps.append(pv); rbs.append(rrb); wtls.append(wtl)
    for b, pv, apv, rrb, wtl in zip(bases, rps, holm_bonferroni(rps), rbs, wtls):
        print(f"  DVFO vs {b:<12}: raw_p={pv:.4f}, holm_p={apv:.4f}, r_rb={rrb:+.3f}, W/T/L={wtl[0]}/{wtl[1]}/{wtl[2]}")

    with open("dvfo_q1_16datasets_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nCompleted 16-dataset Q1 suite in {time.perf_counter()-t_all:.1f}s | Saved dvfo_q1_16datasets_results.json")


if __name__ == "__main__":
    main()
