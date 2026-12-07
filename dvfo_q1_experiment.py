# ==============================================================================
# Distributed Vibration-Field Optimization (DVFO & DVFO-MC) — Q1 Full Protocol
# Single-Cell GPU Benchmark Suite | Real Hugging Face Datasets Only
# All Tables & Statistical Tests Printed Directly (Zero Figures)
# ==============================================================================

import os
import sys
import json
import time
import math
import warnings
import subprocess
from typing import Dict, List, Tuple, Optional

warnings.filterwarnings("ignore")

# Ensure Hugging Face `datasets` is available
try:
    import datasets as hf_datasets
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "datasets"])
    import datasets as hf_datasets

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from scipy.stats import wilcoxon, friedmanchisquare, rankdata
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# Silence verbose Hugging Face / PyTorch logs
hf_datasets.logging.set_verbosity_error()

# ==============================================================================
# 0. GLOBAL Q1 EXPERIMENT CONFIGURATION
# ==============================================================================
CFG = {
    "pop_size": 30,             # Swarm / population size N
    "max_fes": 3000,            # Strictly enforced Max Function Evaluations
    "main_seeds": 20,           # Paired outer splits & seeds for Exp 1, 2, 6
    "ablation_seeds": 15,       # Paired seeds for Exp 3 (Ablations)
    "sensitivity_seeds": 10,    # Paired seeds for Exp 5 (Sensitivity)
    "sparsity_eta": 0.02,       # L1 feature-weight parsimony coefficient
    "test_size": 0.20,          # Strictly held-out outer test split ratio
    "max_samples_cap": 800,     # Safety cap only if a larger fallback dataset loads
    "output_json": (
        "/kaggle/working/dvfo_q1_results.json"
        if os.environ.get("KAGGLE_KERNEL_RUN_TYPE")
        else os.path.join(os.path.dirname(os.path.abspath(__file__)), "dvfo_q1_results.json")
    ),
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_float32_matmul_precision("high")


def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def print_banner(title: str) -> None:
    line = "=" * 96
    print(f"\n{line}\n{title}\n{line}")


# ==============================================================================
# 1. REAL HUGGING FACE TABULAR DATASET LOADER (ZERO SYNTHETIC DATA)
# ==============================================================================
def _clean_dataframe_to_binary(df: pd.DataFrame, max_samples: int = 800) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Clean a real tabular DataFrame into (X, y) for binary classification."""
    df = df.copy()
    # Drop index / ID columns
    drop_cols = [
        c for c in df.columns
        if str(c).lower().startswith("unnamed")
        or str(c).lower() in {"id", "index", "sample_id", "patient_id", "row_id"}
    ]
    if drop_cols:
        df = df.drop(columns=drop_cols, errors="ignore")

    # Drop completely empty columns
    df = df.dropna(axis=1, how="all")

    # Detect binary target column
    preferred_targets = [
        "diagnosis", "target", "class", "label", "is_good", "y",
        "outcome", "heartdisease", "heart_disease", "cancer", "churn"
    ]
    target_col = None
    lower_map = {str(c).lower().strip(): c for c in df.columns}
    for cand in preferred_targets:
        if cand in lower_map and df[lower_map[cand]].nunique(dropna=True) == 2:
            target_col = lower_map[cand]
            break

    if target_col is None:
        # Check last column first, then scan backwards for any binary column
        if df[df.columns[-1]].nunique(dropna=True) == 2:
            target_col = df.columns[-1]
        else:
            for c in reversed(df.columns):
                if df[c].nunique(dropna=True) == 2:
                    target_col = c
                    break

    if target_col is None:
        raise ValueError(f"No binary target column found in columns: {list(df.columns)}")

    df = df.dropna(subset=[target_col]).reset_index(drop=True)
    y_raw = df[target_col]
    X_df = df.drop(columns=[target_col])

    # Encode target cleanly to {0, 1}
    if y_raw.dtype == object or str(y_raw.dtype) in {"category", "string", "bool"}:
        vals = sorted(y_raw.astype(str).unique())
        pos_tokens = {"1", "true", "yes", "m", "malignant", "g", "good", "positive", "pos"}
        if vals[1].lower() in pos_tokens:
            pos_label = vals[1]
        elif vals[0].lower() in pos_tokens:
            pos_label = vals[0]
        else:
            pos_label = vals[1]
        y = (y_raw.astype(str) == pos_label).astype(np.int64).values
    else:
        uniq = np.sort(y_raw.unique())
        y = (y_raw.values == uniq[-1]).astype(np.int64)

    # Convert features to numeric (one-hot if any categorical columns exist)
    num_cols = X_df.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    cat_cols = [c for c in X_df.columns if c not in num_cols]
    parts = []
    if num_cols:
        X_num = X_df[num_cols].astype(np.float64)
        X_num = X_num.fillna(X_num.median(numeric_only=True)).fillna(0.0)
        parts.append(X_num)
    if cat_cols:
        X_cat = pd.get_dummies(X_df[cat_cols].astype(str), drop_first=True, dtype=np.float64)
        parts.append(X_cat)

    X_clean = pd.concat(parts, axis=1)
    # Remove zero-variance columns
    std = X_clean.std(axis=0)
    keep = std[std > 1e-12].index.tolist()
    X_clean = X_clean[keep]

    X = X_clean.values.astype(np.float64)
    feature_names = [str(c) for c in X_clean.columns]

    # Optional stratified cap if a large fallback dataset was selected
    if len(y) > max_samples:
        sss = StratifiedShuffleSplit(n_splits=1, train_size=max_samples, random_state=42)
        idx, _ = next(sss.split(X, y))
        X, y = X[idx], y[idx]

    assert X.shape[0] >= 100 and X.shape[1] >= 5, "Loaded dataset too small."
    assert len(np.unique(y)) == 2, "Target is not binary."
    assert not np.isnan(X).any() and not np.isinf(X).any(), "NaN/Inf in features."
    return X, y, feature_names


def load_hf_dataset_with_fallback(
    display_name: str,
    candidates: List[Tuple[str, Optional[str], Optional[str]]],
    max_samples: int = 800,
) -> Dict:
    """Load real tabular dataset directly from Hugging Face Hub with resilient Parquet/CSV fallback."""
    errors = []
    for repo_id, config_name, revision in candidates:
        try:
            kwargs = {}
            if config_name is not None:
                kwargs["name"] = config_name
            if revision is not None:
                kwargs["revision"] = revision
            ds_dict = hf_datasets.load_dataset(repo_id, **kwargs)
            if isinstance(ds_dict, hf_datasets.DatasetDict):
                dfs = [ds_dict[s].to_pandas() for s in ds_dict.keys()]
                df = pd.concat(dfs, ignore_index=True)
            else:
                df = ds_dict.to_pandas()

            X, y, feat_names = _clean_dataframe_to_binary(df, max_samples=max_samples)
            return {
                "name": display_name,
                "hf_repo": repo_id,
                "revision": revision or "main",
                "X": X,
                "y": y,
                "n_samples": int(X.shape[0]),
                "n_features": int(X.shape[1]),
                "dim": int(X.shape[1] + 2),
                "pos_rate": float(y.mean()),
                "feature_names": feat_names,
            }
        except Exception as e:
            errors.append(f"{repo_id} (rev={revision}): {type(e).__name__}: {str(e)[:120]}")

    raise RuntimeError(
        f"Failed to load real Hugging Face dataset '{display_name}'. "
        f"Verify Internet is ON. Attempts:\n  - " + "\n  - ".join(errors)
    )


# ==============================================================================
# 2. GPU-BATCHED EXACT ANALYTIC LOOCV KERNEL RIDGE EVALUATOR
# ==============================================================================
class GPUKernelRidgeProblem:
    """
    Continuous Real-World Optimization Objective (Strictly Box-Constrained):
      x = [w_1, ..., w_d, log10_gamma, log10_alpha] in Omega subset R^(d+2)
      w_j in [0, 1], log10_gamma in [-3.0, 1.0], log10_alpha in [-3.5, 1.5]

    Evaluates an entire population batch B simultaneously on GPU via
    Exact Analytic Leave-One-Out Cross-Validation (Rifkin & Lippert, 2007):
      (K + alpha I) c = y_tr,   e_i^LOO = c_i / (A^-1)_ii
      y_hat_i^LOO = y_i - e_i^LOO
      f(x) = Balanced_Mean_i[ log(1 + exp(-2 * y_i * y_hat_i^LOO)) ] + eta * mean(w)

    Zero test-set leakage: X_te, y_te are strictly isolated for final post-hoc audit.
    """

    def __init__(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_te: np.ndarray,
        y_te: np.ndarray,
        max_fes: int,
        sparsity_eta: float = 0.02,
        device: torch.device = DEVICE,
    ):
        self.device = device
        self.max_fes = int(max_fes)
        self.sparsity_eta = float(sparsity_eta)
        self.fe_count = 0

        # Strictly fit standardization on training split only (zero leakage)
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = X_tr.std(axis=0, keepdims=True)
        sd = np.where(sd < 1e-8, 1.0, sd)

        X_tr_s = (X_tr - mu) / sd
        X_te_s = (X_te - mu) / sd

        self.n_tr, self.d = X_tr_s.shape
        self.D = self.d + 2

        # Box bounds
        self.lb = np.concatenate([np.zeros(self.d), np.array([-3.0, -3.5])]).astype(np.float64)
        self.ub = np.concatenate([np.ones(self.d), np.array([1.0, 1.5])]).astype(np.float64)
        self.span = self.ub - self.lb

        # Store training & test tensors on GPU
        self.X_tr_t = torch.tensor(X_tr_s, dtype=torch.float32, device=device)
        self.X_te_t = torch.tensor(X_te_s, dtype=torch.float32, device=device)

        y_tr_pm = np.where(y_tr == 1, 1.0, -1.0).astype(np.float32)
        self.y_tr_t = torch.tensor(y_tr_pm, dtype=torch.float32, device=device)
        self.y_te_np = y_te.astype(np.int64)

        # Class-balanced sample weights normalized to mean 1.0
        n_pos = float((y_tr == 1).sum())
        n_neg = float((y_tr == 0).sum())
        w_pos = len(y_tr) / (2.0 * max(n_pos, 1.0))
        w_neg = len(y_tr) / (2.0 * max(n_neg, 1.0))
        sw = np.where(y_tr == 1, w_pos, w_neg).astype(np.float32)
        sw = sw / sw.mean()
        self.sw_t = torch.tensor(sw, dtype=torch.float32, device=device)

        # Preallocated identity & diagonal indices on GPU
        self.eye_t = torch.eye(self.n_tr, dtype=torch.float32, device=device)
        self.diag_idx = torch.arange(self.n_tr, device=device)

    @torch.no_grad()
    def evaluate_batch(self, pop: np.ndarray) -> np.ndarray:
        """Evaluate batch of shape (B, D) on GPU; strictly tracks exact FE count."""
        pop_arr = np.asarray(pop, dtype=np.float64)
        if pop_arr.ndim == 1:
            pop_arr = pop_arr[None, :]

        B = pop_arr.shape[0]
        if self.fe_count + B > self.max_fes:
            raise RuntimeError(
                f"FE budget exceeded: requested {B} with {self.fe_count}/{self.max_fes} used."
            )
        self.fe_count += B

        P = torch.tensor(pop_arr, dtype=torch.float32, device=self.device)
        w = P[:, :self.d].clamp(0.0, 1.0)                       # (B, d)
        gamma = torch.pow(10.0, P[:, self.d]).view(B, 1, 1)     # (B, 1, 1)
        alpha = torch.pow(10.0, P[:, self.d + 1]).view(B, 1)    # (B, 1)

        # Weighted features (B, n_tr, d) & fast Tensor-Core Gram distance matrix
        Xw = self.X_tr_t.unsqueeze(0) * w.unsqueeze(1)
        sq = (Xw * Xw).sum(dim=-1)                              # (B, n_tr)
        dist2 = (sq.unsqueeze(2) + sq.unsqueeze(1) - 2.0 * torch.bmm(Xw, Xw.transpose(1, 2))).clamp_min(0.0)

        # Batched RBF kernel + ridge regularization
        A = torch.exp(-gamma * dist2)
        A[:, self.diag_idx, self.diag_idx] += alpha + 1e-5

        # Batched Cholesky with automatic jitter safeguard
        L, info = torch.linalg.cholesky_ex(A)
        if (info != 0).any():
            bad = info != 0
            A_bad = A[bad].clone()
            A_bad[:, self.diag_idx, self.diag_idx] += 1e-2
            L_bad, info_bad = torch.linalg.cholesky_ex(A_bad)
            if (info_bad != 0).any():
                A_bad[:, self.diag_idx, self.diag_idx] += 1e-1
                L_bad = torch.linalg.cholesky(A_bad)
            L = L.clone()
            L[bad] = L_bad

        # Dual solution c = A^-1 y_tr
        y_col = self.y_tr_t.view(1, self.n_tr, 1).expand(B, self.n_tr, 1)
        c = torch.cholesky_solve(y_col, L).squeeze(-1)          # (B, n_tr)

        # Exact diagonal (A^-1)_ii = sum_k (L^-1)_{k,i}^2
        I_batch = self.eye_t.unsqueeze(0).expand(B, self.n_tr, self.n_tr)
        L_inv = torch.linalg.solve_triangular(L, I_batch, upper=False)
        diag_A_inv = (L_inv * L_inv).sum(dim=-2).clamp_min(1e-7)

        # Exact LOOCV prediction & smooth class-balanced logistic loss
        y_loo = self.y_tr_t.unsqueeze(0) - c / diag_A_inv
        margin = (self.y_tr_t.unsqueeze(0) * y_loo).clamp(-15.0, 15.0)
        loo_loss = (F.softplus(-2.0 * margin) * self.sw_t.unsqueeze(0)).mean(dim=-1)

        # Parsimonious feature sparsity penalty
        sparsity_pen = self.sparsity_eta * w.mean(dim=-1)
        fitness = (loo_loss + sparsity_pen).detach().cpu().numpy().astype(np.float64)
        return fitness

    @torch.no_grad()
    def evaluate_heldout_test(self, best_x: np.ndarray) -> Dict[str, float]:
        """Compute strictly held-out test metrics (Acc, Macro-F1, ROC-AUC, Sparsity)."""
        x_t = torch.tensor(best_x, dtype=torch.float32, device=self.device)
        w = x_t[:self.d].clamp(0.0, 1.0)
        gamma = torch.pow(10.0, x_t[self.d])
        alpha = torch.pow(10.0, x_t[self.d + 1])

        Xw_tr = self.X_tr_t * w.unsqueeze(0)
        Xw_te = self.X_te_t * w.unsqueeze(0)

        sq_tr = (Xw_tr * Xw_tr).sum(dim=-1)
        d2_tr = (sq_tr.unsqueeze(1) + sq_tr.unsqueeze(0) - 2.0 * (Xw_tr @ Xw_tr.T)).clamp_min(0.0)
        A = torch.exp(-gamma * d2_tr)
        A[self.diag_idx, self.diag_idx] += alpha + 1e-5
        L, info = torch.linalg.cholesky_ex(A)
        if info != 0:
            A[self.diag_idx, self.diag_idx] += 1e-2
            L = torch.linalg.cholesky(A)
        c = torch.cholesky_solve(self.y_tr_t.unsqueeze(1), L).squeeze(1)

        sq_te = (Xw_te * Xw_te).sum(dim=-1)
        d2_te = (sq_te.unsqueeze(1) + sq_tr.unsqueeze(0) - 2.0 * (Xw_te @ Xw_tr.T)).clamp_min(0.0)
        K_te = torch.exp(-gamma * d2_te)
        scores = (K_te @ c).detach().cpu().numpy().astype(np.float64)
        probs = 1.0 / (1.0 + np.exp(-np.clip(2.0 * scores, -30.0, 30.0)))
        preds = (scores >= 0.0).astype(np.int64)

        acc = float(accuracy_score(self.y_te_np, preds))
        f1 = float(f1_score(self.y_te_np, preds, average="macro", zero_division=0))
        auc = float(roc_auc_score(self.y_te_np, probs))
        sparsity = float((best_x[:self.d] < 0.05).mean())
        return {
            "test_acc": acc * 100.0,
            "test_f1": f1 * 100.0,
            "test_auc": auc * 100.0,
            "sparsity_pct": sparsity * 100.0,
        }


# ==============================================================================
# 3. SPARSE COMMUNICATION GRAPH TOPOLOGY BUILDER & DIVERSITY METRICS
# ==============================================================================
def build_graph_topology(
    N: int,
    topology: str = "watts_strogatz",
    k: int = 4,
    rewire_p: float = 0.2,
    self_inclusive: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Build static adjacency matrix A in {0, 1}^(N x N) with guaranteed connectivity."""
    if rng is None:
        rng = np.random.default_rng(0)

    A = np.zeros((N, N), dtype=np.float64)
    half_k = max(1, min(k // 2, (N - 1) // 2))

    if topology == "fully_connected":
        A = np.ones((N, N), dtype=np.float64)
        np.fill_diagonal(A, 1.0 if self_inclusive else 0.0)
        return A

    if topology in {"ring", "watts_strogatz"}:
        # Start with k-regular ring lattice
        for i in range(N):
            for offset in range(1, half_k + 1):
                j = (i + offset) % N
                A[i, j] = 1.0
                A[j, i] = 1.0

        if topology == "watts_strogatz":
            for i in range(N):
                for offset in range(1, half_k + 1):
                    j = (i + offset) % N
                    if rng.random() < rewire_p:
                        candidates = [
                            m for m in range(N) if m != i and A[i, m] == 0.0
                        ]
                        if candidates and A[i].sum() > 2 and A[j].sum() > 2:
                            new_j = int(rng.choice(candidates))
                            A[i, j] = 0.0
                            A[j, i] = 0.0
                            A[i, new_j] = 1.0
                            A[new_j, i] = 1.0

    elif topology == "random":
        # Connect each node to a ring spine first (guarantees connected graph), then add random edges
        for i in range(N):
            j = (i + 1) % N
            A[i, j] = 1.0
            A[j, i] = 1.0
        target_edges = (N * k) // 2
        cur_edges = int(A.sum() // 2)
        while cur_edges < target_edges:
            u = int(rng.integers(0, N))
            v = int(rng.integers(0, N))
            if u != v and A[u, v] == 0.0:
                A[u, v] = 1.0
                A[v, u] = 1.0
                cur_edges += 1
    else:
        raise ValueError(f"Unknown topology: {topology}")

    np.fill_diagonal(A, 1.0 if self_inclusive else 0.0)
    return A


def compute_dim_diversity(U: np.ndarray) -> float:
    """Dimension-wise diversity Div(t) in normalized coordinates U in [0, 1]^(N x D) (Eq. 17)."""
    med = np.median(U, axis=0, keepdims=True)
    return float(np.mean(np.abs(U - med)))


def compute_mean_pairwise_dist(U: np.ndarray) -> float:
    """Mean normalized Euclidean distance across all population pairs."""
    diff = U[:, None, :] - U[None, :, :]
    dmat = np.sqrt(np.sum(diff * diff, axis=-1) + 1e-12) / math.sqrt(U.shape[1])
    N = U.shape[0]
    return float(np.sum(dmat) / max(N * (N - 1), 1))


def fast_kmeans_pp(U: np.ndarray, K: int, rng: np.random.Generator, n_iters: int = 6) -> np.ndarray:
    """Lightweight deterministic NumPy K-means++ clustering for DVFO-MC."""
    N, D = U.shape
    K = max(1, min(K, N))
    centers = np.empty((K, D), dtype=np.float64)
    centers[0] = U[int(rng.integers(0, N))]

    for c in range(1, K):
        d2 = np.min(
            np.sum((U[:, None, :] - centers[None, :c, :]) ** 2, axis=-1), axis=1
        )
        total = d2.sum()
        if total <= 1e-12:
            centers[c] = U[int(rng.integers(0, N))]
        else:
            probs = d2 / total
            centers[c] = U[int(rng.choice(N, p=probs))]

    labels = np.zeros(N, dtype=np.int64)
    for _ in range(n_iters):
        d2 = np.sum((U[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        new_labels = np.argmin(d2, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for k_idx in range(K):
            mask = labels == k_idx
            if np.any(mask):
                centers[k_idx] = U[mask].mean(axis=0)
            else:
                # Re-seed empty cluster to farthest point from existing centers
                far = int(np.argmax(np.min(d2, axis=1)))
                centers[k_idx] = U[far]
                labels[far] = k_idx
    return labels


# ==============================================================================
# 4. DVFO & DVFO-MC IMPLEMENTATION (COMPLETE + ALL ABLATION SWITCHES)
# ==============================================================================
def run_dvfo(
    problem,
    seed: int,
    pop_size: int = 30,
    lam: float = 2.0,
    rho: float = 0.5,
    alpha_max: float = 1.60,
    beta_min: float = 0.02,
    beta_max: float = 0.25,
    topology: str = "watts_strogatz",
    k_deg: int = 4,
    rewire_p: float = 0.2,
    self_inclusive: bool = True,
    use_multihop: bool = True,
    use_centroid: bool = True,
    use_nlii: bool = True,
    use_mad: bool = True,
    multi_cluster: bool = False,
    K_clusters: int = 3,
    cluster_period: int = 15,
    log_dynamics: bool = False,
) -> Dict:
    """
    Distributed Vibration-Field Optimization (DVFO) and Multi-Cluster variant (DVFO-MC).
    Includes all Q1 mathematical refinements:
      - Affine-invariant local MAD signal normalization (Eq. 3)
      - Unit-cube scale-invariant distance attenuation (Upgraded Eq. 5)
      - Convex multi-hop vibration field with Theorem 1 check (0 < H_i(t) <= 1) (Eq. 6)
      - Field-sharpened barycentric centroid + dominant-neighbor ridge-free anchoring (Eqs. 7-9)
      - Endogenous Normalized Localization Instability Index (NLII) (Eqs. 8, 10-12)
      - Decentralized oriented differential field gradient + spread-adaptive exploration +
        NLII-regulated selective dimension crossover + synchronous two-phase greedy updates (Eq. 13-15)
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    N, D = pop_size, problem.D
    lb, ub, span = problem.lb, problem.ub, problem.span
    eps = 1e-12
    rho_eff = rho if use_multihop else 0.0

    # Static sparse communication graph G = (V, E)
    A_mask = build_graph_topology(
        N=N, topology=topology, k=k_deg, rewire_p=rewire_p,
        self_inclusive=self_inclusive, rng=rng
    )
    nbr_lists = [np.where(A_mask[i] > 0.5)[0] for i in range(N)]

    # Step 1: Uniform initialization (t = 0)
    P = lb + rng.random((N, D)) * span
    f_pbest = problem.evaluate_batch(P)
    local_arch = P.copy()

    def compute_signals(f_vec: np.ndarray) -> np.ndarray:
        if not use_mad:
            # Ablation: global min-max scaling (non-decentralized)
            f_min, f_max = float(f_vec.min()), float(f_vec.max())
            denom = (f_max - f_min) + eps
            return np.exp(-np.clip(3.0 * (f_vec - f_min) / denom, 0.0, 50.0))
        Q_out = np.empty(N, dtype=np.float64)
        for i in range(N):
            f_nb = f_vec[nbr_lists[i]]
            f_lbest = float(f_nb.min())
            med = float(np.median(f_nb))
            mad = float(np.median(np.abs(f_nb - med)))
            scale = 1.4826 * mad + 0.15 * float(np.std(f_nb)) + eps
            z = max(0.0, (float(f_vec[i]) - f_lbest) / scale)
            Q_out[i] = 1.0 / (1.0 + z)
        return Q_out

    def compute_weights(U_pos: np.ndarray) -> np.ndarray:
        # Unit-cube normalized Euclidean distance in [0, 1] (scale-invariant)
        diff = U_pos[:, None, :] - U_pos[None, :, :]
        d_hat = np.sqrt(np.sum(diff * diff, axis=-1) + eps) / math.sqrt(D)
        raw = A_mask * np.exp(-lam * d_hat)
        row_sum = raw.sum(axis=1, keepdims=True)
        return raw / np.maximum(row_sum, eps)

    # Initial vibration field H(0) and centroid c(0)
    U_P = (P - lb) / span
    Q = compute_signals(f_pbest)
    H = Q.copy()
    W = compute_weights(U_P)
    M = W * (H[None, :] ** 2)
    M_sum = M.sum(axis=1, keepdims=True)
    C_prev = np.where(M_sum > eps, (M @ P) / np.maximum(M_sum, eps), P)

    # Logging buffers
    T_total = (problem.max_fes - N) // N
    checkpoints = [int(round(p * problem.max_fes)) for p in (0.10, 0.25, 0.50, 0.75, 1.00)]
    conv_curve = {}
    best_idx = int(np.argmin(f_pbest))
    best_f = float(f_pbest[best_idx])
    best_x = P[best_idx].copy()

    div_history = []
    dyn_records = {}
    dyn_steps = {1, 10, 20, 40, 60, 80, T_total}
    theorem1_ok = bool(np.all((H > 0.0) & (H <= 1.0 + 1e-9)))
    cluster_labels = None

    for t in range(1, T_total + 1):
        tau = t / max(T_total, 1)
        U_P = (P - lb) / span

        # --- PHASE A: Synchronous Decentralized Signal & Multi-Hop Field Update ---
        Q = compute_signals(f_pbest)
        W = compute_weights(U_P)
        H = (1.0 - rho_eff) * Q + rho_eff * (W @ H)
        if not np.all((H > 0.0) & (H <= 1.0 + 1e-9)):
            theorem1_ok = False

        H_bar = W @ H                               # Local aggregated field strength in (0, 1]
        M = W * (H[None, :] ** 2)                   # Field-sharpened weight matrix (N, N)
        M_sum = M.sum(axis=1, keepdims=True)

        # --- PHASE B: Synchronous Spatial Localization, NLII & Field-Gradient Update ---
        C_cur = np.where(M_sum > eps, (M @ P) / np.maximum(M_sum, eps), P)
        M_masked = np.where(A_mask > 0.5, M, -1.0)
        dom_idx = np.argmax(M_masked, axis=1)
        P_dom = P[dom_idx]

        # Oriented decentralized differential pair: higher-field neighbor vs. lower-field neighbor/archive
        P_r1 = np.empty_like(P)
        P_r2 = np.empty_like(P)
        for i in range(N):
            nb = nbr_lists[i]
            j1 = int(rng.choice(nb))
            j2 = int(rng.choice(nb)) if len(nb) >= 2 and rng.random() < 0.6 else int(rng.integers(0, N))
            if j1 == j2 and N > 1:
                j2 = (j1 + 1) % N
            if rng.random() < 0.35:
                P_r1[i], P_r2[i] = P[j1], local_arch[j2]
            else:
                if H[j1] >= H[j2]:
                    P_r1[i], P_r2[i] = P[j1], P[j2]
                else:
                    P_r1[i], P_r2[i] = P[j2], P[j1]

        if multi_cluster:
            if cluster_labels is None or (t == 1) or (t % cluster_period == 0):
                cluster_labels = fast_kmeans_pp(U_P, K_clusters, rng)
            cl_best = np.empty_like(P)
            for k_idx in range(K_clusters):
                m_k = cluster_labels == k_idx
                if np.any(m_k):
                    idxs = np.where(m_k)[0]
                    best_k = idxs[int(np.argmax(H[idxs]))]
                    cl_best[m_k] = P[best_k]
            P_dom = 0.5 * P_dom + 0.5 * cl_best

        # Normalized local spread r_bar (scalar in unit-cube for NLII + per-dim in native space)
        U_C_cur = (C_cur - lb) / span
        U_C_prev = (C_prev - lb) / span
        shift = np.sqrt(np.sum((U_C_cur - U_C_prev) ** 2, axis=-1)) / math.sqrt(D)

        r_bar_scalar = np.empty(N, dtype=np.float64)
        r_bar_dim = np.empty((N, D), dtype=np.float64)
        for i in range(N):
            nb = nbr_lists[i]
            diff_u = U_P[nb] - U_C_cur[i]
            r_bar_scalar[i] = float(np.mean(np.sqrt(np.sum(diff_u * diff_u, axis=-1) + eps) / math.sqrt(D)))
            r_bar_dim[i] = np.mean(np.abs(P[nb] - C_cur[i]), axis=0)

        # Normalized Localization Instability Index Psi_i(t) in [0, 1) (Eq. 8)
        Psi = shift / (shift + r_bar_scalar + eps)

        # Ridge-free dominant-neighbor anchoring (Eq. 9)
        if use_centroid:
            C_tilde = Psi[:, None] * C_cur + (1.0 - Psi[:, None]) * P_dom
        else:
            C_tilde = P_dom

        # Adaptive response coefficients (Eqs. 10-12)
        if use_nlii:
            alpha = 0.6 + (alpha_max - 0.6) * (1.0 - Psi) * (0.4 + 0.6 * H_bar)
            beta = beta_min + (beta_max - beta_min) * Psi
            cr = 0.60 + 0.35 * (1.0 - Psi)
        else:
            alpha = np.full(N, 0.90, dtype=np.float64)
            beta = np.full(N, 0.10, dtype=np.float64)
            cr = np.full(N, 0.70, dtype=np.float64)

        # Per-dimension spread-adaptive exploratory perturbation (Q1 refinement of Eq. 13)
        F_diff = rng.uniform(0.2, 0.8, size=(N, D))
        eta = rng.standard_normal((N, D))
        R_vec = (r_bar_dim + 1e-4 * span[None, :]) * eta
        anneal = 1.0 - 0.85 * tau

        V_cand = (
            P
            + alpha[:, None] * rng.random((N, D)) * (C_tilde - P)
            + F_diff * (P_r1 - P_r2)
            + (beta * anneal)[:, None] * R_vec
        )
        # Absorbing box-boundary projection (Eq. 14)
        V_cand = np.clip(V_cand, lb, ub)

        # Dimension-wise binomial crossover (preserves converged sparse coordinates)
        mask = rng.random((N, D)) <= cr[:, None]
        j_rand = rng.integers(0, D, size=N)
        mask[np.arange(N), j_rand] = True
        X_cand = np.where(mask, V_cand, P)

        # Batched GPU evaluation & greedy personal-best retention (Eq. 15)
        f_cand = problem.evaluate_batch(X_cand)
        improved = f_cand < f_pbest
        local_arch[improved] = P[improved]
        P[improved] = X_cand[improved]
        f_pbest[improved] = f_cand[improved]
        C_prev = C_cur

        # Track global best for reporting only (never fed back into DVFO agents!)
        cur_best_idx = int(np.argmin(f_pbest))
        if f_pbest[cur_best_idx] < best_f:
            best_f = float(f_pbest[cur_best_idx])
            best_x = P[cur_best_idx].copy()

        # Record convergence checkpoints
        for cp in checkpoints:
            if cp not in conv_curve and problem.fe_count >= cp:
                conv_curve[cp] = best_f

        # Record mechanistic diversity & NLII dynamics if requested
        if log_dynamics:
            U_X = (P - lb) / span
            div_t = compute_dim_diversity(U_X)
            div_history.append((t, div_t))
            if t in dyn_steps:
                dyn_records[t] = {
                    "div": div_t,
                    "nlii_mean": float(Psi.mean()),
                    "H_mean": float(H.mean()),
                    "pair_dist": compute_mean_pairwise_dist(U_X),
                    "best_f": best_f,
                }

    # Consume any exact remainder FEs if max_fes not divisible by N
    rem = problem.max_fes - problem.fe_count
    if rem > 0:
        X_rem = np.clip(best_x[None, :] + 0.01 * span[None, :] * rng.standard_normal((rem, D)), lb, ub)
        f_rem = problem.evaluate_batch(X_rem)
        j = int(np.argmin(f_rem))
        if f_rem[j] < best_f:
            best_f = float(f_rem[j])
            best_x = X_rem[j].copy()

    for cp in checkpoints:
        conv_curve.setdefault(cp, best_f)

    # Convert raw Div(t) into Hussain et al. Exploration% & Exploitation% (Eq. 18)
    if log_dynamics and div_history:
        div_max = max(d for _, d in div_history) + 1e-12
        for t_step, rec in dyn_records.items():
            rec["expl_pct"] = 100.0 * rec["div"] / div_max
            rec["explt_pct"] = 100.0 * abs(rec["div"] - div_max) / div_max

    runtime = time.perf_counter() - t0
    assert problem.fe_count == problem.max_fes, f"Expected {problem.max_fes} FEs, got {problem.fe_count}"
    return {
        "best_f": best_f,
        "best_x": best_x,
        "runtime": runtime,
        "conv": conv_curve,
        "dynamics": dyn_records,
        "theorem1_ok": theorem1_ok,
    }


# ==============================================================================
# 5. FOUR CANONICAL Q1 BASELINES (FAITHFUL, VECTORIZED, EXACT FE BUDGET)
# ==============================================================================
def run_pso(
    problem: GPUKernelRidgeProblem,
    seed: int,
    pop_size: int = 30,
    log_dynamics: bool = False,
) -> Dict:
    """Canonical gbest-PSO with linearly decreasing inertia (0.9 -> 0.4, c1=c2=1.49618)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    N, D = pop_size, problem.D
    lb, ub, span = problem.lb, problem.ub, problem.span
    v_max = 0.2 * span

    X = lb + rng.random((N, D)) * span
    V = rng.uniform(-v_max, v_max, size=(N, D))
    f_cur = problem.evaluate_batch(X)
    P = X.copy()
    f_pbest = f_cur.copy()

    g_idx = int(np.argmin(f_pbest))
    g_best = P[g_idx].copy()
    best_f = float(f_pbest[g_idx])

    T_total = (problem.max_fes - N) // N
    checkpoints = [int(round(p * problem.max_fes)) for p in (0.10, 0.25, 0.50, 0.75, 1.00)]
    conv_curve = {}
    div_history = []
    dyn_records = {}
    dyn_steps = {1, 10, 20, 40, 60, 80, T_total}

    c1, c2 = 1.49618, 1.49618
    for t in range(1, T_total + 1):
        w_in = 0.9 - 0.5 * (t / max(T_total, 1))
        r1 = rng.random((N, D))
        r2 = rng.random((N, D))
        V = w_in * V + c1 * r1 * (P - X) + c2 * r2 * (g_best[None, :] - X)
        V = np.clip(V, -v_max, v_max)
        X = np.clip(X + V, lb, ub)

        f_cur = problem.evaluate_batch(X)
        imp = f_cur < f_pbest
        P[imp] = X[imp]
        f_pbest[imp] = f_cur[imp]

        g_idx = int(np.argmin(f_pbest))
        if f_pbest[g_idx] < best_f:
            best_f = float(f_pbest[g_idx])
            g_best = P[g_idx].copy()

        for cp in checkpoints:
            if cp not in conv_curve and problem.fe_count >= cp:
                conv_curve[cp] = best_f

        if log_dynamics:
            U_X = (X - lb) / span
            div_t = compute_dim_diversity(U_X)
            div_history.append((t, div_t))
            if t in dyn_steps:
                dyn_records[t] = {
                    "div": div_t,
                    "nlii_mean": float("nan"),
                    "H_mean": float("nan"),
                    "pair_dist": compute_mean_pairwise_dist(U_X),
                    "best_f": best_f,
                }

    rem = problem.max_fes - problem.fe_count
    if rem > 0:
        X_rem = np.clip(g_best[None, :] + 0.01 * span[None, :] * rng.standard_normal((rem, D)), lb, ub)
        f_rem = problem.evaluate_batch(X_rem)
        j = int(np.argmin(f_rem))
        if f_rem[j] < best_f:
            best_f = float(f_rem[j])
            g_best = X_rem[j].copy()

    for cp in checkpoints:
        conv_curve.setdefault(cp, best_f)

    if log_dynamics and div_history:
        div_max = max(d for _, d in div_history) + 1e-12
        for t_step, rec in dyn_records.items():
            rec["expl_pct"] = 100.0 * rec["div"] / div_max
            rec["explt_pct"] = 100.0 * abs(rec["div"] - div_max) / div_max

    assert problem.fe_count == problem.max_fes
    return {
        "best_f": best_f,
        "best_x": g_best,
        "runtime": time.perf_counter() - t0,
        "conv": conv_curve,
        "dynamics": dyn_records,
    }


def run_lshade(
    problem: GPUKernelRidgeProblem,
    seed: int,
    n_init: int = 36,
    n_min: int = 6,
    H_mem: int = 5,
    p_rate: float = 0.11,
) -> Dict:
    """Canonical L-SHADE (Tanabe & Fukunaga, 2014) with external archive & LPSR."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    D = problem.D
    lb, ub, span = problem.lb, problem.ub, problem.span
    max_fes = problem.max_fes

    N_cur = n_init
    X = lb + rng.random((N_cur, D)) * span
    f_X = problem.evaluate_batch(X)
    archive = []

    M_F = np.full(H_mem, 0.5, dtype=np.float64)
    M_CR = np.full(H_mem, 0.5, dtype=np.float64)
    k_mem = 0

    best_idx = int(np.argmin(f_X))
    best_f = float(f_X[best_idx])
    best_x = X[best_idx].copy()

    checkpoints = [int(round(p * max_fes)) for p in (0.10, 0.25, 0.50, 0.75, 1.00)]
    conv_curve = {}

    while problem.fe_count < max_fes:
        rem = max_fes - problem.fe_count
        B = min(N_cur, rem)
        order = np.argsort(f_X)
        p_num = max(2, int(round(p_rate * N_cur)))
        p_num = min(p_num, N_cur)

        # Sample F (Cauchy) and CR (Normal) from historical memory
        r_mem = rng.integers(0, H_mem, size=B)
        CR = np.clip(rng.normal(M_CR[r_mem], 0.1), 0.0, 1.0)
        CR = np.where(M_CR[r_mem] < 0.0, 0.0, CR)

        F_vals = np.empty(B, dtype=np.float64)
        for i in range(B):
            val = -1.0
            for _ in range(25):
                val = M_F[r_mem[i]] + 0.1 * rng.standard_cauchy()
                if val > 0.0:
                    break
            F_vals[i] = min(val if val > 0.0 else 0.5, 1.0)

        # Union of population and external archive
        union = np.vstack([X, np.array(archive)]) if archive else X
        U_trials = np.empty((B, D), dtype=np.float64)

        for i in range(B):
            pbest_i = int(order[rng.integers(0, p_num)])
            r1 = i
            while r1 == i:
                r1 = int(rng.integers(0, N_cur))
            r2 = r1
            for _ in range(30):
                cand_r2 = int(rng.integers(0, len(union)))
                if cand_r2 != i and cand_r2 != r1:
                    r2 = cand_r2
                    break

            V_i = X[i] + F_vals[i] * (X[pbest_i] - X[i]) + F_vals[i] * (X[r1] - union[r2])
            # Midpoint boundary repair (Tanabe & Fukunaga 2014)
            low_m = V_i < lb
            high_m = V_i > ub
            V_i[low_m] = 0.5 * (lb[low_m] + X[i, low_m])
            V_i[high_m] = 0.5 * (ub[high_m] + X[i, high_m])

            # Binomial crossover
            j_rand = int(rng.integers(0, D))
            mask = rng.random(D) <= CR[i]
            mask[j_rand] = True
            U_trials[i] = np.where(mask, V_i, X[i])

        f_U = problem.evaluate_batch(U_trials)

        S_F, S_CR, dF = [], [], []
        for i in range(B):
            if f_U[i] < f_X[i]:
                archive.append(X[i].copy())
                S_F.append(F_vals[i])
                S_CR.append(CR[i])
                dF.append(f_X[i] - f_U[i])
                X[i] = U_trials[i]
                f_X[i] = f_U[i]
            elif f_U[i] == f_X[i]:
                X[i] = U_trials[i]

        # Maintain archive size <= N_cur
        if len(archive) > N_cur:
            keep_idx = rng.choice(len(archive), size=N_cur, replace=False)
            archive = [archive[j] for j in keep_idx]

        # Weighted Lehmer mean memory update
        if S_F:
            w_df = np.array(dF, dtype=np.float64)
            w_df = w_df / max(w_df.sum(), 1e-12)
            sf = np.array(S_F, dtype=np.float64)
            scr = np.array(S_CR, dtype=np.float64)
            M_F[k_mem] = np.sum(w_df * sf * sf) / max(np.sum(w_df * sf), 1e-12)
            if np.max(scr) == 0.0:
                M_CR[k_mem] = -1.0
            else:
                M_CR[k_mem] = np.sum(w_df * scr * scr) / max(np.sum(w_df * scr), 1e-12)
            k_mem = (k_mem + 1) % H_mem

        cur_idx = int(np.argmin(f_X))
        if f_X[cur_idx] < best_f:
            best_f = float(f_X[cur_idx])
            best_x = X[cur_idx].copy()

        for cp in checkpoints:
            if cp not in conv_curve and problem.fe_count >= cp:
                conv_curve[cp] = best_f

        # Linear Population Size Reduction (LPSR)
        N_next = int(round(((n_min - n_init) / max_fes) * problem.fe_count + n_init))
        N_next = max(n_min, min(N_cur, N_next))
        if N_next < N_cur:
            keep = np.argsort(f_X)[:N_next]
            X = X[keep]
            f_X = f_X[keep]
            N_cur = N_next
            if len(archive) > N_cur:
                keep_a = rng.choice(len(archive), size=N_cur, replace=False)
                archive = [archive[j] for j in keep_a]

    for cp in checkpoints:
        conv_curve.setdefault(cp, best_f)

    assert problem.fe_count == problem.max_fes
    return {
        "best_f": best_f,
        "best_x": best_x,
        "runtime": time.perf_counter() - t0,
        "conv": conv_curve,
    }


def run_cmaes(problem: GPUKernelRidgeProblem, seed: int) -> Dict:
    """Canonical (mu/mu_w, lambda)-CMA-ES (Hansen & Ostermeier, 2001) in normalized [0, 1]^D."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    D = problem.D
    lb, ub, span = problem.lb, problem.ub, problem.span
    max_fes = problem.max_fes

    # Standard CMA-ES strategy parameters
    lam_pop = 4 + int(math.floor(3.0 * math.log(D)))
    mu = lam_pop // 2
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights /= weights.sum()
    mu_eff = 1.0 / np.sum(weights ** 2)

    cc = (4.0 + mu_eff / D) / (D + 4.0 + 2.0 * mu_eff / D)
    cs = (mu_eff + 2.0) / (D + mu_eff + 5.0)
    c1 = 2.0 / ((D + 1.3) ** 2 + mu_eff)
    cmu = min(1.0 - c1, 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((D + 2.0) ** 2 + mu_eff))
    damps = 1.0 + 2.0 * max(0.0, math.sqrt((mu_eff - 1.0) / (D + 1.0)) - 1.0) + cs
    chi_n = math.sqrt(D) * (1.0 - 1.0 / (4.0 * D) + 1.0 / (21.0 * D * D))

    mean = rng.uniform(0.2, 0.8, size=D)
    sigma = 0.28
    pc = np.zeros(D, dtype=np.float64)
    ps = np.zeros(D, dtype=np.float64)
    C = np.eye(D, dtype=np.float64)
    B_mat = np.eye(D, dtype=np.float64)
    D_vec = np.ones(D, dtype=np.float64)
    invsqrtC = np.eye(D, dtype=np.float64)

    best_f = float("inf")
    best_x = lb + mean * span
    checkpoints = [int(round(p * max_fes)) for p in (0.10, 0.25, 0.50, 0.75, 1.00)]
    conv_curve = {}
    gen = 0

    while problem.fe_count < max_fes:
        gen += 1
        rem = max_fes - problem.fe_count
        B = min(lam_pop, rem)

        Z = rng.standard_normal((B, D))
        Y = Z @ (B_mat * D_vec[None, :]).T
        U_raw = mean[None, :] + sigma * Y
        U_clip = np.clip(U_raw, 0.0, 1.0)
        X_eval = lb + U_clip * span

        f_vals = problem.evaluate_batch(X_eval)
        j_best = int(np.argmin(f_vals))
        if f_vals[j_best] < best_f:
            best_f = float(f_vals[j_best])
            best_x = X_eval[j_best].copy()

        for cp in checkpoints:
            if cp not in conv_curve and problem.fe_count >= cp:
                conv_curve[cp] = best_f

        if B < lam_pop:
            break

        idx = np.argsort(f_vals)
        mean_old = mean.copy()
        U_sel = U_clip[idx[:mu]]
        mean = weights @ U_sel

        y_w = (mean - mean_old) / max(sigma, 1e-12)
        ps = (1.0 - cs) * ps + math.sqrt(cs * (2.0 - cs) * mu_eff) * (invsqrtC @ y_w)
        ps_norm = float(np.linalg.norm(ps))
        hsig = 1.0 if (
            ps_norm / math.sqrt(1.0 - (1.0 - cs) ** (2 * gen)) < (1.4 + 2.0 / (D + 1.0)) * chi_n
        ) else 0.0

        pc = (1.0 - cc) * pc + hsig * math.sqrt(cc * (2.0 - cc) * mu_eff) * y_w

        artmp = (U_sel - mean_old[None, :]) / max(sigma, 1e-12)
        C = (
            (1.0 - c1 - cmu) * C
            + c1 * (np.outer(pc, pc) + (1.0 - hsig) * cc * (2.0 - cc) * C)
            + cmu * (artmp.T @ (weights[:, None] * artmp))
        )
        C = 0.5 * (C + C.T)

        sigma = sigma * math.exp((cs / damps) * (ps_norm / chi_n - 1.0))
        sigma = float(np.clip(sigma, 1e-6, 0.6))

        # Eigendecomposition refresh
        eigvals, B_mat = np.linalg.eigh(C)
        eigvals = np.maximum(eigvals, 1e-12)
        D_vec = np.sqrt(eigvals)
        invsqrtC = B_mat @ np.diag(1.0 / D_vec) @ B_mat.T

    for cp in checkpoints:
        conv_curve.setdefault(cp, best_f)

    assert problem.fe_count == problem.max_fes
    return {
        "best_f": best_f,
        "best_x": best_x,
        "runtime": time.perf_counter() - t0,
        "conv": conv_curve,
    }


def run_eo(problem: GPUKernelRidgeProblem, seed: int, pop_size: int = 30) -> Dict:
    """Canonical Equilibrium Optimizer (Faramarzi et al., 2020) with 4-leader pool + memory."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    N, D = pop_size, problem.D
    lb, ub, span = problem.lb, problem.ub, problem.span

    C = lb + rng.random((N, D)) * span
    f_C = problem.evaluate_batch(C)
    C_mem = C.copy()
    f_mem = f_C.copy()

    # Initialize 4 equilibrium candidates
    top4 = np.argsort(f_mem)[:4]
    C_eq = C_mem[top4].copy()
    f_eq = f_mem[top4].copy()

    T_total = (problem.max_fes - N) // N
    checkpoints = [int(round(p * problem.max_fes)) for p in (0.10, 0.25, 0.50, 0.75, 1.00)]
    conv_curve = {}

    a1, a2, GP = 2.0, 1.0, 0.5
    for t in range(1, T_total + 1):
        t_eo = (1.0 - t / max(T_total, 1)) ** (a2 * t / max(T_total, 1))
        C_ave = C_eq.mean(axis=0, keepdims=True)
        pool = np.vstack([C_eq, C_ave])  # 5 candidates

        idx_pool = rng.integers(0, 5, size=N)
        C_eq_sel = pool[idx_pool]

        lam_eo = rng.random((N, D))
        r_vec = rng.random((N, D))
        F_eo = a1 * np.sign(r_vec - 0.5) * (np.exp(-lam_eo * t_eo) - 1.0)

        r1 = rng.random((N, 1))
        r2 = rng.random((N, 1))
        GCP = np.where(r2 >= GP, 0.5 * r1, 0.0)
        G0 = GCP * (C_eq_sel - lam_eo * C_mem)
        G = G0 * F_eo

        C_new = C_eq_sel + (C_mem - C_eq_sel) * F_eo + (G / np.maximum(lam_eo, 1e-12)) * (1.0 - F_eo)
        C_new = np.clip(C_new, lb, ub)

        f_new = problem.evaluate_batch(C_new)
        imp = f_new < f_mem
        C_mem[imp] = C_new[imp]
        f_mem[imp] = f_new[imp]

        # Update top-4 equilibrium pool
        comb_X = np.vstack([C_eq, C_mem])
        comb_f = np.concatenate([f_eq, f_mem])
        top4 = np.argsort(comb_f)[:4]
        C_eq = comb_X[top4].copy()
        f_eq = comb_f[top4].copy()

        for cp in checkpoints:
            if cp not in conv_curve and problem.fe_count >= cp:
                conv_curve[cp] = float(f_eq[0])

    rem = problem.max_fes - problem.fe_count
    if rem > 0:
        X_rem = np.clip(C_eq[0:1] + 0.01 * span[None, :] * rng.standard_normal((rem, D)), lb, ub)
        f_rem = problem.evaluate_batch(X_rem)
        j = int(np.argmin(f_rem))
        if f_rem[j] < f_eq[0]:
            f_eq[0] = float(f_rem[j])
            C_eq[0] = X_rem[j].copy()

    for cp in checkpoints:
        conv_curve.setdefault(cp, float(f_eq[0]))

    assert problem.fe_count == problem.max_fes
    return {
        "best_f": float(f_eq[0]),
        "best_x": C_eq[0].copy(),
        "runtime": time.perf_counter() - t0,
        "conv": conv_curve,
    }


# ==============================================================================
# 6. Q1 STATISTICAL INFERENCE ENGINE (NON-PARAMETRIC)
# ==============================================================================
def bootstrap_ci95(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = np.asarray(values, dtype=np.float64)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def paired_wilcoxon_and_effect(
    proposed: np.ndarray, baseline: np.ndarray
) -> Tuple[float, float, Tuple[int, int, int]]:
    """
    Two-sided paired Wilcoxon signed-rank test + Kerby matched-pairs rank-biserial r_rb.
    Positive r_rb > 0 indicates `proposed` achieves LOWER (better) loss than `baseline`.
    """
    diff = np.asarray(baseline, dtype=np.float64) - np.asarray(proposed, dtype=np.float64)
    tol = 1e-9
    wins = int(np.sum(diff > tol))
    ties = int(np.sum(np.abs(diff) <= tol))
    losses = int(np.sum(diff < -tol))

    nz = diff[np.abs(diff) > tol]
    if len(nz) == 0:
        return 1.0, 0.0, (wins, ties, losses)

    ranks = rankdata(np.abs(nz))
    w_plus = float(np.sum(ranks[nz > 0]))
    w_minus = float(np.sum(ranks[nz < 0]))
    r_rb = (w_plus - w_minus) / max(w_plus + w_minus, 1e-12)

    try:
        _, p_val = wilcoxon(nz, alternative="two-sided")
        p_val = float(p_val)
    except ValueError:
        p_val = 1.0
    return p_val, float(r_rb), (wins, ties, losses)


def holm_bonferroni(p_vals: List[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank_i, idx in enumerate(order):
        val = min(1.0, p_vals[idx] * (m - rank_i))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def friedman_nemenyi_analysis(loss_matrix: np.ndarray, alg_names: List[str]) -> Dict:
    """
    Friedman omnibus test + Iman-Davenport F_F + Nemenyi Critical Difference (alpha=0.05).
    loss_matrix shape: (n_blocks, k_algs) — lower is better.
    """
    n_blocks, k = loss_matrix.shape
    ranks = np.array([rankdata(row) for row in loss_matrix])
    mean_ranks = ranks.mean(axis=0)

    chi2_f, p_f = friedmanchisquare(*[loss_matrix[:, j] for j in range(k)])
    denom = n_blocks * (k - 1) - chi2_f
    if denom > 1e-12:
        F_id = ((n_blocks - 1) * chi2_f) / denom
        p_id = float(1.0 - stats.f.cdf(F_id, k - 1, (k - 1) * (n_blocks - 1)))
    else:
        F_id, p_id = float("inf"), 0.0

    # Exact Nemenyi q_alpha (alpha = 0.05) from Demsar (2006) Table 5(a)
    q_table = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031}
    if k in q_table:
        q_alpha = q_table[k]
    else:
        q_alpha = float(stats.studentized_range.ppf(0.95, k, np.inf) / math.sqrt(2.0))
    cd = q_alpha * math.sqrt(k * (k + 1) / (6.0 * n_blocks))

    return {
        "chi2_friedman": float(chi2_f),
        "p_friedman": float(p_f),
        "F_iman_davenport": float(F_id),
        "p_iman_davenport": float(p_id),
        "nemenyi_cd_005": float(cd),
        "mean_ranks": {alg_names[j]: float(mean_ranks[j]) for j in range(k)},
    }


class ScalingBenchmarkProblem:
    """Lightweight analytical Sphere evaluator for O(TN(D + C_f)) empirical scaling verification."""

    def __init__(self, D: int, max_fes: int):
        self.D = int(D)
        self.max_fes = int(max_fes)
        self.fe_count = 0
        self.lb = np.full(D, -100.0, dtype=np.float64)
        self.ub = np.full(D, 100.0, dtype=np.float64)
        self.span = self.ub - self.lb

    def evaluate_batch(self, pop: np.ndarray) -> np.ndarray:
        pop_arr = np.asarray(pop, dtype=np.float64)
        if pop_arr.ndim == 1:
            pop_arr = pop_arr[None, :]
        B = pop_arr.shape[0]
        self.fe_count += B
        return np.sum(pop_arr * pop_arr, axis=1)


# ==============================================================================
# 7. MAIN EXECUTION PIPELINE (ALL 6 EXPERIMENTS — PRINTED Q1 REPORT)
# ==============================================================================
def main() -> None:
    global_t0 = time.perf_counter()

    print_banner("DVFO / DVFO-MC — Q1 JOURNAL EXPERIMENTAL SUITE (REAL HUGGING FACE DATA)")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-Only (Enable GPU for 5-10x speedup)"
    print(f"Device            : {DEVICE} ({gpu_name})")
    print(f"PyTorch / NumPy   : {torch.__version__} / {np.__version__}")
    print(f"Budget per Run    : N={CFG['pop_size']}, MaxFEs={CFG['max_fes']} (Strictly Assertion-Checked)")
    print(f"Seeds             : Main={CFG['main_seeds']} | Ablation={CFG['ablation_seeds']} | Sensitivity={CFG['sensitivity_seeds']}")

    # --------------------------------------------------------------------------
    # LOAD 2 REAL, COMPACT TABULAR DATASETS DIRECTLY FROM HUGGING FACE HUB
    # --------------------------------------------------------------------------
    print_banner("SECTION 1: REAL HUGGING FACE DATASET AUDIT")
    datasets_list = [
        load_hf_dataset_with_fallback(
            display_name="BreastCancer-WDBC",
            candidates=[
                ("wwydmanski/wisconsin-breast-cancer", None, None),
                ("BenchmarkDatasets/wisconsin-breast-cancer", None, "refs/convert/parquet"),
                ("BenchmarkDatasets/wisconsin-breast-cancer", None, None),
                ("mstz/breast", None, "refs/convert/parquet"),
            ],
            max_samples=CFG["max_samples_cap"],
        ),
        load_hf_dataset_with_fallback(
            display_name="Ionosphere-Radar",
            candidates=[
                ("mstz/ionosphere", None, "refs/convert/parquet"),
                ("mstz/ionosphere", None, None),
                ("BenchmarkDatasets/Heart-Disease-Dataset-_Comprehensive", None, None),
                ("BenchmarkDatasets/VitalDB", None, None),
            ],
            max_samples=CFG["max_samples_cap"],
        ),
    ]

    print(f"{'Dataset':<20} | {'Hugging Face Repository':<44} | {'n':>4} | {'d':>3} | {'Dim D':>5} | {'Pos%':>6}")
    print("-" * 96)
    for ds in datasets_list:
        print(
            f"{ds['name']:<20} | {ds['hf_repo']:<44} | {ds['n_samples']:>4d} | "
            f"{ds['n_features']:>3d} | {ds['dim']:>5d} | {ds['pos_rate']*100:>5.1f}%"
        )

    # Pre-generate paired stratified splits per dataset & seed (identical across all algorithms)
    paired_splits = {}
    for ds in datasets_list:
        sss = StratifiedShuffleSplit(
            n_splits=CFG["main_seeds"], test_size=CFG["test_size"], random_state=2026
        )
        paired_splits[ds["name"]] = list(sss.split(ds["X"], ds["y"]))

    # --------------------------------------------------------------------------
    # EXPERIMENTS 1 & 2: CORE BENCHMARK + REAL-WORLD ML GENERALIZATION (20 SEEDS)
    # --------------------------------------------------------------------------
    alg_order = ["DVFO", "DVFO-MC", "gbest-PSO", "L-SHADE", "CMA-ES", "EO"]
    all_results = {
        "config": CFG,
        "datasets": [{k: v for k, v in ds.items() if k not in {"X", "y", "feature_names"}} for ds in datasets_list],
        "exp1_2": {},
        "exp3_ablation": {},
        "exp4_dynamics": {},
        "exp5_sensitivity": {},
        "exp6_stats": {},
        "exp6_complexity": [],
    }

    print_banner("EXPERIMENTS 1 & 2: CORE OPTIMIZATION & HELD-OUT GENERALIZATION (20 PAIRED SEEDS)")
    dyn_store = {a: [] for a in ["DVFO", "DVFO-MC", "gbest-PSO"]}
    theorem1_all_pass = True

    for ds_idx, ds in enumerate(datasets_list):
        dname = ds["name"]
        X_all, y_all = ds["X"], ds["y"]
        splits = paired_splits[dname]

        ds_res = {
            alg: {
                "loss": [], "runtime": [], "test_acc": [], "test_f1": [],
                "test_auc": [], "sparsity_pct": [], "conv": []
            }
            for alg in alg_order
        }

        print(f"\n>>> Running {dname} (D={ds['dim']}, {CFG['main_seeds']} seeds x {len(alg_order)} optimizers)...")
        t_ds = time.perf_counter()

        for s_idx, (tr_idx, te_idx) in enumerate(splits):
            run_seed = 1000 + s_idx * 37
            X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
            X_te, y_te = X_all[te_idx], y_all[te_idx]
            track_dyn = (ds_idx == 0 and s_idx < 10)

            for alg in alg_order:
                prob = GPUKernelRidgeProblem(
                    X_tr, y_tr, X_te, y_te,
                    max_fes=CFG["max_fes"],
                    sparsity_eta=CFG["sparsity_eta"],
                    device=DEVICE,
                )
                if alg == "DVFO":
                    out = run_dvfo(prob, seed=run_seed, pop_size=CFG["pop_size"], log_dynamics=track_dyn)
                    theorem1_all_pass = theorem1_all_pass and out["theorem1_ok"]
                elif alg == "DVFO-MC":
                    out = run_dvfo(
                        prob, seed=run_seed, pop_size=CFG["pop_size"],
                        multi_cluster=True, K_clusters=3, log_dynamics=track_dyn
                    )
                    theorem1_all_pass = theorem1_all_pass and out["theorem1_ok"]
                elif alg == "gbest-PSO":
                    out = run_pso(prob, seed=run_seed, pop_size=CFG["pop_size"], log_dynamics=track_dyn)
                elif alg == "L-SHADE":
                    out = run_lshade(prob, seed=run_seed)
                elif alg == "CMA-ES":
                    out = run_cmaes(prob, seed=run_seed)
                elif alg == "EO":
                    out = run_eo(prob, seed=run_seed, pop_size=CFG["pop_size"])

                te_metrics = prob.evaluate_heldout_test(out["best_x"])
                ds_res[alg]["loss"].append(out["best_f"])
                ds_res[alg]["runtime"].append(out["runtime"])
                ds_res[alg]["conv"].append(out["conv"])
                for mk, mv in te_metrics.items():
                    ds_res[alg][mk].append(mv)

                if track_dyn and alg in dyn_store:
                    dyn_store[alg].append(out["dynamics"])

        print(f"    Completed {dname} in {time.perf_counter() - t_ds:.1f}s | Theorem 1 Boundedness Check: {'PASSED' if theorem1_all_pass else 'FAILED'}")

        # Friedman ranks on this dataset
        loss_mat = np.column_stack([ds_res[a]["loss"] for a in alg_order])
        fn_res = friedman_nemenyi_analysis(loss_mat, alg_order)

        # Print Table 1: Optimization Fitness Summary
        print(f"\n[TABLE 1 — {dname}] Optimization Objective Fitness (Exact LOOCV Loss + Sparsity, Lower = Better)")
        print(f"{'Optimizer':<12} | {'Mean +/- Std':<20} | {'Median':>9} | {'Best':>9} | {'Worst':>9} | {'95% Boot CI':<21} | {'Time(s)':>7} | {'Rank':>5}")
        print("-" * 108)
        for alg in alg_order:
            arr = np.array(ds_res[alg]["loss"])
            lo, hi = bootstrap_ci95(arr, seed=42)
            rt = float(np.mean(ds_res[alg]["runtime"]))
            rk = fn_res["mean_ranks"][alg]
            print(
                f"{alg:<12} | {arr.mean():8.5f} +/- {arr.std(ddof=1):7.5f} | "
                f"{np.median(arr):9.5f} | {arr.min():9.5f} | {arr.max():9.5f} | "
                f"[{lo:8.5f}, {hi:8.5f}] | {rt:7.3f} | {rk:5.2f}"
            )

        # Print Table 2: Held-Out Test Generalization
        print(f"\n[TABLE 2 — {dname}] Strictly Held-Out 20% Test Generalization (20 Paired Stratified Splits)")
        print(f"{'Optimizer':<12} | {'Test Acc (%)':<18} | {'Macro-F1 (%)':<18} | {'ROC-AUC (%)':<18} | {'Pruned Feat (%)':<16}")
        print("-" * 94)
        for alg in alg_order:
            acc = np.array(ds_res[alg]["test_acc"])
            f1 = np.array(ds_res[alg]["test_f1"])
            auc = np.array(ds_res[alg]["test_auc"])
            sp = np.array(ds_res[alg]["sparsity_pct"])
            print(
                f"{alg:<12} | {acc.mean():6.2f} +/- {acc.std(ddof=1):5.2f}   | "
                f"{f1.mean():6.2f} +/- {f1.std(ddof=1):5.2f}   | "
                f"{auc.mean():6.2f} +/- {auc.std(ddof=1):5.2f}   | "
                f"{sp.mean():6.2f} +/- {sp.std(ddof=1):5.2f}"
            )

        # Print Table 3: Convergence Trajectory Milestones
        cps = [int(round(p * CFG["max_fes"])) for p in (0.10, 0.25, 0.50, 0.75, 1.00)]
        print(f"\n[TABLE 3 — {dname}] Mean Convergence Profile Across Function Evaluation Milestones")
        print(f"{'Optimizer':<12} | {'10% FEs':>10} | {'25% FEs':>10} | {'50% FEs':>10} | {'75% FEs':>10} | {'100% FEs':>10}")
        print("-" * 76)
        for alg in alg_order:
            vals = [float(np.mean([c[cp] for c in ds_res[alg]["conv"]])) for cp in cps]
            print(
                f"{alg:<12} | {vals[0]:10.5f} | {vals[1]:10.5f} | {vals[2]:10.5f} | "
                f"{vals[3]:10.5f} | {vals[4]:10.5f}"
            )

        all_results["exp1_2"][dname] = {
            "friedman": fn_res,
            "metrics": {
                alg: {k: v for k, v in ds_res[alg].items() if k != "conv"}
                for alg in alg_order
            },
        }

    # --------------------------------------------------------------------------
    # EXPERIMENT 3: SYSTEMATIC COMPONENT ABLATION STUDY (15 SEEDS)
    # --------------------------------------------------------------------------
    print_banner("EXPERIMENT 3: SYSTEMATIC COMPONENT ABLATION STUDY (15 PAIRED SEEDS)")
    ablation_variants = [
        ("DVFO-Full",   dict()),
        ("DVFO-MC",     dict(multi_cluster=True, K_clusters=3)),
        ("DVFO-NoHop",  dict(use_multihop=False)),
        ("DVFO-NoLoc",  dict(use_centroid=False)),
        ("DVFO-NoNLII", dict(use_nlii=False)),
        ("DVFO-NoMAD",  dict(use_mad=False)),
        ("DVFO-NoSelf", dict(self_inclusive=False)),
    ]

    for ds in datasets_list:
        dname = ds["name"]
        X_all, y_all = ds["X"], ds["y"]
        splits = paired_splits[dname][:CFG["ablation_seeds"]]

        abl_losses = {}
        abl_aucs = {}
        for v_name, v_kwargs in ablation_variants:
            if v_name == "DVFO-Full":
                abl_losses[v_name] = np.array(all_results["exp1_2"][dname]["metrics"]["DVFO"]["loss"][:CFG["ablation_seeds"]])
                abl_aucs[v_name] = np.array(all_results["exp1_2"][dname]["metrics"]["DVFO"]["test_auc"][:CFG["ablation_seeds"]])
                continue
            if v_name == "DVFO-MC":
                abl_losses[v_name] = np.array(all_results["exp1_2"][dname]["metrics"]["DVFO-MC"]["loss"][:CFG["ablation_seeds"]])
                abl_aucs[v_name] = np.array(all_results["exp1_2"][dname]["metrics"]["DVFO-MC"]["test_auc"][:CFG["ablation_seeds"]])
                continue

            losses, aucs = [], []
            for s_idx, (tr_idx, te_idx) in enumerate(splits):
                run_seed = 1000 + s_idx * 37
                prob = GPUKernelRidgeProblem(
                    X_all[tr_idx], y_all[tr_idx], X_all[te_idx], y_all[te_idx],
                    max_fes=CFG["max_fes"], sparsity_eta=CFG["sparsity_eta"], device=DEVICE
                )
                out = run_dvfo(prob, seed=run_seed, pop_size=CFG["pop_size"], **v_kwargs)
                te = prob.evaluate_heldout_test(out["best_x"])
                losses.append(out["best_f"])
                aucs.append(te["test_auc"])
            abl_losses[v_name] = np.array(losses)
            abl_aucs[v_name] = np.array(aucs)

        base_arr = abl_losses["DVFO-Full"]
        base_mean = float(base_arr.mean())
        print(f"\n[TABLE 4 — {dname}] Component Ablation Analysis vs. DVFO-Full (15 Paired Seeds)")
        print(f"{'Variant':<14} | {'Mean +/- Std Loss':<20} | {'Delta (%)':>10} | {'Test AUC (%)':>12} | {'Wilcoxon p':>10} | {'Effect r_rb':>11}")
        print("-" * 90)
        ds_abl_summary = {}
        for v_name, _ in ablation_variants:
            arr = abl_losses[v_name]
            auc_m = float(abl_aucs[v_name].mean())
            delta_pct = 100.0 * (float(arr.mean()) - base_mean) / max(abs(base_mean), 1e-12)
            if v_name == "DVFO-Full":
                p_str, r_str = "   ---    ", "    ---    "
                p_val, r_rb = 1.0, 0.0
            else:
                p_val, r_rb, _ = paired_wilcoxon_and_effect(base_arr, arr)
                p_str, r_str = f"{p_val:10.4f}", f"{r_rb:+11.3f}"
            print(
                f"{v_name:<14} | {arr.mean():8.5f} +/- {arr.std(ddof=1):7.5f} | "
                f"{delta_pct:+9.2f}% | {auc_m:12.2f} | {p_str} | {r_str}"
            )
            ds_abl_summary[v_name] = {
                "mean_loss": float(arr.mean()), "std_loss": float(arr.std(ddof=1)),
                "delta_pct": float(delta_pct), "mean_auc": auc_m,
                "p_vs_full": p_val, "r_rb": r_rb,
            }
        all_results["exp3_ablation"][dname] = ds_abl_summary

    # --------------------------------------------------------------------------
    # EXPERIMENT 4: MECHANISTIC DYNAMICS, DIVERSITY & NLII TRAJECTORIES (PRINTED)
    # --------------------------------------------------------------------------
    print_banner("EXPERIMENT 4: MECHANISTIC DIVERSITY, EXPLORATION/EXPLOITATION & NLII DYNAMICS")
    ds0_name = datasets_list[0]["name"]
    steps_sorted = sorted(dyn_store["DVFO"][0].keys())
    print(f"[TABLE 5 — {ds0_name}] Mean Mechanistic Trajectory Across 10 Seeds (DVFO vs. DVFO-MC vs. gbest-PSO)")
    print(
        f"{'Iter':>4} | {'DVFO Expl%':>10} | {'DVFO NLII':>9} | {'DVFO H_bar':>10} | {'DVFO Dist':>9} | "
        f"{'MC Expl%':>8} | {'PSO Expl%':>9} | {'PSO Dist':>8}"
    )
    print("-" * 88)
    dyn_summary = {}
    for st in steps_sorted:
        d_expl = float(np.mean([r[st]["expl_pct"] for r in dyn_store["DVFO"]]))
        d_nlii = float(np.mean([r[st]["nlii_mean"] for r in dyn_store["DVFO"]]))
        d_h    = float(np.mean([r[st]["H_mean"] for r in dyn_store["DVFO"]]))
        d_dist = float(np.mean([r[st]["pair_dist"] for r in dyn_store["DVFO"]]))
        m_expl = float(np.mean([r[st]["expl_pct"] for r in dyn_store["DVFO-MC"]]))
        p_expl = float(np.mean([r[st]["expl_pct"] for r in dyn_store["gbest-PSO"]]))
        p_dist = float(np.mean([r[st]["pair_dist"] for r in dyn_store["gbest-PSO"]]))
        print(
            f"{st:4d} | {d_expl:9.2f}% | {d_nlii:9.4f} | {d_h:10.4f} | {d_dist:9.4f} | "
            f"{m_expl:7.2f}% | {p_expl:8.2f}% | {p_dist:8.4f}"
        )
        dyn_summary[str(st)] = {
            "dvfo_expl_pct": d_expl, "dvfo_nlii": d_nlii, "dvfo_H": d_h, "dvfo_dist": d_dist,
            "mc_expl_pct": m_expl, "pso_expl_pct": p_expl, "pso_dist": p_dist,
        }
    all_results["exp4_dynamics"] = dyn_summary

    # --------------------------------------------------------------------------
    # EXPERIMENT 5: PARAMETER & GRAPH TOPOLOGY SENSITIVITY (10 SEEDS)
    # --------------------------------------------------------------------------
    print_banner("EXPERIMENT 5: PARAMETER & GRAPH TOPOLOGY SENSITIVITY (10 PAIRED SEEDS)")
    ds0 = datasets_list[0]
    X0, y0 = ds0["X"], ds0["y"]
    sens_splits = paired_splits[ds0["name"]][:CFG["sensitivity_seeds"]]

    sens_grid = [
        ("Attenuation", "lam=0.5",                  dict(lam=0.5)),
        ("Attenuation", "lam=1.0",                  dict(lam=1.0)),
        ("Attenuation", "lam=2.0 (Default)",        dict(lam=2.0)),
        ("Attenuation", "lam=5.0",                  dict(lam=5.0)),
        ("Multi-Hop",   "rho=0.2",                  dict(rho=0.2)),
        ("Multi-Hop",   "rho=0.5 (Default)",        dict(rho=0.5)),
        ("Multi-Hop",   "rho=0.8",                  dict(rho=0.8)),
        ("Topology",    "Ring (k=4)",               dict(topology="ring", k_deg=4)),
        ("Topology",    "Watts-Strogatz (Default)", dict(topology="watts_strogatz", k_deg=4, rewire_p=0.2)),
        ("Topology",    "Random k-Regular (k=4)",   dict(topology="random", k_deg=4)),
        ("Topology",    "Fully Connected",          dict(topology="fully_connected")),
        ("Clusters MC", "DVFO-MC (K=2)",            dict(multi_cluster=True, K_clusters=2)),
        ("Clusters MC", "DVFO-MC (K=3, Default)",   dict(multi_cluster=True, K_clusters=3)),
        ("Clusters MC", "DVFO-MC (K=5)",            dict(multi_cluster=True, K_clusters=5)),
    ]

    print(f"[TABLE 6 — {ds0['name']}] One-Factor-at-a-Time Hyperparameter & Topology Sensitivity")
    print(f"{'Factor':<13} | {'Setting':<26} | {'Mean +/- Std Loss':<20} | {'Test AUC (%)':>12} | {'Time(s)':>7}")
    print("-" * 88)
    for factor, label, kwargs in sens_grid:
        losses, aucs, rts = [], [], []
        for s_idx, (tr_idx, te_idx) in enumerate(sens_splits):
            run_seed = 1000 + s_idx * 37
            prob = GPUKernelRidgeProblem(
                X0[tr_idx], y0[tr_idx], X0[te_idx], y0[te_idx],
                max_fes=CFG["max_fes"], sparsity_eta=CFG["sparsity_eta"], device=DEVICE
            )
            out = run_dvfo(prob, seed=run_seed, pop_size=CFG["pop_size"], **kwargs)
            te = prob.evaluate_heldout_test(out["best_x"])
            losses.append(out["best_f"])
            aucs.append(te["test_auc"])
            rts.append(out["runtime"])
        arr_l = np.array(losses)
        print(
            f"{factor:<13} | {label:<26} | {arr_l.mean():8.5f} +/- {arr_l.std(ddof=1):7.5f} | "
            f"{np.mean(aucs):12.2f} | {np.mean(rts):7.3f}"
        )
        all_results["exp5_sensitivity"][label] = {
            "factor": factor, "mean_loss": float(arr_l.mean()),
            "std_loss": float(arr_l.std(ddof=1)), "mean_auc": float(np.mean(aucs)),
            "mean_time": float(np.mean(rts)),
        }

    # --------------------------------------------------------------------------
    # EXPERIMENT 6: NON-PARAMETRIC STATISTICAL RIGOR & EMPIRICAL COMPLEXITY
    # --------------------------------------------------------------------------
    print_banner("EXPERIMENT 6: STATISTICAL INFERENCE (WILCOXON/HOLM + FRIEDMAN/NEMENYI) & SCALING")

    baselines = ["gbest-PSO", "L-SHADE", "CMA-ES", "EO"]
    for prop_name in ["DVFO", "DVFO-MC"]:
        print(f"\n[TABLE 7 — Pairwise Wilcoxon Signed-Rank Tests: {prop_name} vs. Baselines (Holm-Bonferroni Adjusted)]")
        print(
            f"{'Dataset':<20} | {'Baseline':<10} | {'Raw p':>9} | {'Holm p':>9} | "
            f"{'Effect r_rb':>11} | {'W / T / L':>11} | {'Verdict (a=0.05)':<18}"
        )
        print("-" * 100)
        prop_stats = {}
        for ds in datasets_list:
            dname = ds["name"]
            p_arr = np.array(all_results["exp1_2"][dname]["metrics"][prop_name]["loss"])
            raw_ps, r_rbs, wtls = [], [], []
            for b_name in baselines:
                b_arr = np.array(all_results["exp1_2"][dname]["metrics"][b_name]["loss"])
                pv, rrb, wtl = paired_wilcoxon_and_effect(p_arr, b_arr)
                raw_ps.append(pv)
                r_rbs.append(rrb)
                wtls.append(wtl)
            adj_ps = holm_bonferroni(raw_ps)
            prop_stats[dname] = {}
            for b_name, pv, apv, rrb, wtl in zip(baselines, raw_ps, adj_ps, r_rbs, wtls):
                if apv < 0.05 and rrb > 0:
                    verdict = f"{prop_name} Wins (+)"
                elif apv < 0.05 and rrb < 0:
                    verdict = f"{b_name} Wins (-)"
                else:
                    verdict = "No Sig. Diff (=)"
                wtl_str = f"{wtl[0]:2d} / {wtl[1]:2d} / {wtl[2]:2d}"
                print(
                    f"{dname:<20} | {b_name:<10} | {pv:9.5f} | {apv:9.5f} | "
                    f"{rrb:+11.3f} | {wtl_str:>11} | {verdict:<18}"
                )
                prop_stats[dname][b_name] = {
                    "raw_p": pv,
                    "holm_p": apv,
                    "r_rb": rrb,
                    "wins": wtl[0],
                    "ties": wtl[1],
                    "losses": wtl[2],
                    "verdict": verdict,
                }
        all_results["exp6_stats"][prop_name] = prop_stats

    # Pooled Friedman & Nemenyi Critical Difference across all paired runs (2 datasets x 20 seeds = 40 blocks)
    pooled_blocks = np.vstack([
        np.column_stack([all_results["exp1_2"][ds["name"]]["metrics"][a]["loss"] for a in alg_order])
        for ds in datasets_list
    ])
    pooled_fn = friedman_nemenyi_analysis(pooled_blocks, alg_order)
    all_results["exp6_stats"]["pooled_friedman_nemenyi"] = pooled_fn

    print("\n[TABLE 8 — Omnibus Friedman & Iman-Davenport Test + Nemenyi Mean Ranks (Lower = Better)]")
    print(f"{'Scope':<22} | {'Friedman chi2':>13} | {'p_Friedman':>11} | {'Iman-Dav F_F':>12} | {'p_ID':>11} | {'Nemenyi CD(0.05)':>16}")
    print("-" * 98)
    for ds in datasets_list:
        dname = ds["name"]
        fn = all_results["exp1_2"][dname]["friedman"]
        print(
            f"{dname:<22} | {fn['chi2_friedman']:13.3f} | {fn['p_friedman']:11.3e} | "
            f"{fn['F_iman_davenport']:12.3f} | {fn['p_iman_davenport']:11.3e} | {fn['nemenyi_cd_005']:16.3f}"
        )
    print(
        f"{'Pooled (40 Blocks)':<22} | {pooled_fn['chi2_friedman']:13.3f} | {pooled_fn['p_friedman']:11.3e} | "
        f"{pooled_fn['F_iman_davenport']:12.3f} | {pooled_fn['p_iman_davenport']:11.3e} | {pooled_fn['nemenyi_cd_005']:16.3f}"
    )

    print("\nPooled Nemenyi Mean Ranks (1 = Best, 6 = Worst):")
    sorted_ranks = sorted(pooled_fn["mean_ranks"].items(), key=lambda kv: kv[1])
    best_rank = sorted_ranks[0][1]
    for rank_pos, (alg, mr) in enumerate(sorted_ranks, 1):
        sig_note = "Best" if rank_pos == 1 else ("<= CD (Tied)" if (mr - best_rank) <= pooled_fn["nemenyi_cd_005"] else "> CD (Sig. Worse)")
        print(f"  {rank_pos}. {alg:<12}: {mr:5.3f}  [{sig_note}]")

    # Empirical Complexity Scaling across D in {10, 20, 50, 100}
    print("\n[TABLE 9 — Empirical Algorithmic Complexity Scaling (DVFO vs. DVFO-MC, N=30, T=100)]")
    print(f"{'Dim D':>6} | {'DVFO Total(ms)':>14} | {'DVFO ms/iter':>12} | {'MC Total(ms)':>12} | {'MC ms/iter':>10} | {'MC Overhead':>11}")
    print("-" * 78)
    scale_dims = [10, 20, 50, 100]
    for D_sc in scale_dims:
        t_dvfo_list, t_mc_list = [], []
        for rep in range(5):
            prob_d = ScalingBenchmarkProblem(D=D_sc, max_fes=3000)
            out_d = run_dvfo(prob_d, seed=500 + rep, pop_size=30, multi_cluster=False)
            t_dvfo_list.append(out_d["runtime"] * 1000.0)

            prob_m = ScalingBenchmarkProblem(D=D_sc, max_fes=3000)
            out_m = run_dvfo(prob_m, seed=500 + rep, pop_size=30, multi_cluster=True, K_clusters=3)
            t_mc_list.append(out_m["runtime"] * 1000.0)

        m_d = float(np.mean(t_dvfo_list))
        m_m = float(np.mean(t_mc_list))
        ovh = 100.0 * (m_m - m_d) / max(m_d, 1e-9)
        print(
            f"{D_sc:6d} | {m_d:14.2f} | {m_d / 99.0:12.3f} | {m_m:12.2f} | {m_m / 99.0:10.3f} | {ovh:+10.2f}%"
        )
        all_results["exp6_complexity"].append({
            "D": D_sc, "dvfo_ms": m_d, "dvfo_ms_per_iter": m_d / 99.0,
            "mc_ms": m_m, "mc_ms_per_iter": m_m / 99.0, "mc_overhead_pct": ovh,
        })

    # Save complete structured JSON log
    with open(CFG["output_json"], "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    total_wall = time.perf_counter() - global_t0
    print_banner(f"COMPLETED ALL 6 Q1 EXPERIMENTS IN {total_wall:.1f}s | SAVED: {CFG['output_json']}")


if __name__ == "__main__":
    main()
