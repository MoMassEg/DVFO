"""Lightweight pure-NumPy + opfunu worker for parallel CEC 2022 execution on Windows."""
import math
import time
import numpy as np
import opfunu


class CEC22Problem:
    def __init__(self, func_id: int, dim: int, max_fes: int):
        cls = getattr(opfunu.cec_based, f"F{func_id}2022")
        self.fn = cls(ndim=dim)
        self.D = dim
        self.max_fes = max_fes
        self.fe_count = 0
        self.lb = np.full(dim, -100.0, dtype=np.float64)
        self.ub = np.full(dim, 100.0, dtype=np.float64)
        self.span = self.ub - self.lb
        self.f_opt = float(self.fn.f_global)

    def evaluate_batch(self, pop: np.ndarray) -> np.ndarray:
        pop_arr = np.asarray(pop, dtype=np.float64)
        if pop_arr.ndim == 1:
            pop_arr = pop_arr[None, :]
        B = pop_arr.shape[0]
        if self.fe_count + B > self.max_fes:
            raise RuntimeError("FE budget exceeded")
        self.fe_count += B
        vals = np.array([self.fn.evaluate(x) - self.f_opt for x in pop_arr], dtype=np.float64)
        return np.maximum(vals, 0.0)


def build_graph_topology(N: int, topology: str = "watts_strogatz", k: int = 4, rewire_p: float = 0.2, self_inclusive: bool = True, rng=None) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng(0)
    A = np.zeros((N, N), dtype=np.float64)
    half_k = max(1, min(k // 2, (N - 1) // 2))
    if topology == "fully_connected":
        A = np.ones((N, N), dtype=np.float64)
        np.fill_diagonal(A, 1.0 if self_inclusive else 0.0)
        return A
    if topology in {"ring", "watts_strogatz"}:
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
                        cands = [m for m in range(N) if m != i and A[i, m] == 0.0]
                        if cands and A[i].sum() > 2 and A[j].sum() > 2:
                            nj = int(rng.choice(cands))
                            A[i, j] = A[j, i] = 0.0
                            A[i, nj] = A[nj, i] = 1.0
    elif topology == "random":
        for i in range(N):
            j = (i + 1) % N
            A[i, j] = A[j, i] = 1.0
        target_edges = (N * k) // 2
        cur_edges = int(A.sum() // 2)
        while cur_edges < target_edges:
            u, v = int(rng.integers(0, N)), int(rng.integers(0, N))
            if u != v and A[u, v] == 0.0:
                A[u, v] = A[v, u] = 1.0
                cur_edges += 1
    np.fill_diagonal(A, 1.0 if self_inclusive else 0.0)
    return A


def fast_kmeans_pp(U: np.ndarray, K: int, rng, n_iters: int = 6) -> np.ndarray:
    N, D = U.shape
    K = max(1, min(K, N))
    centers = np.empty((K, D), dtype=np.float64)
    centers[0] = U[int(rng.integers(0, N))]
    for c in range(1, K):
        d2 = np.min(np.sum((U[:, None, :] - centers[None, :c, :]) ** 2, axis=-1), axis=1)
        tot = d2.sum()
        centers[c] = U[int(rng.integers(0, N))] if tot <= 1e-12 else U[int(rng.choice(N, p=d2 / tot))]
    labels = np.zeros(N, dtype=np.int64)
    for _ in range(n_iters):
        d2 = np.sum((U[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        nl = np.argmin(d2, axis=1)
        if np.array_equal(nl, labels):
            break
        labels = nl
        for k_idx in range(K):
            m = labels == k_idx
            if np.any(m):
                centers[k_idx] = U[m].mean(axis=0)
            else:
                far = int(np.argmax(np.min(d2, axis=1)))
                centers[k_idx] = U[far]
                labels[far] = k_idx
    return labels


def run_dvfo(
    problem,
    seed: int,
    n_init: int = 30,
    n_min: int = 10,
    lam: float = 2.0,
    rho: float = 0.5,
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
):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    D = problem.D
    lb, ub, span = problem.lb, problem.ub, problem.span
    max_fes = problem.max_fes
    eps = 1e-12
    rho_eff = rho if use_multihop else 0.0

    N = n_init
    A_mask = build_graph_topology(N=N, topology=topology, k=k_deg, rewire_p=rewire_p, self_inclusive=self_inclusive, rng=rng)
    nbr_lists = [np.where(A_mask[i] > 0.5)[0] for i in range(N)]

    P = lb + rng.random((N, D)) * span
    f_pbest = problem.evaluate_batch(P)
    local_arch = P.copy()
    M_F = np.full(N, 0.55, dtype=np.float64)
    M_CR = np.full(N, 0.70, dtype=np.float64)

    def compute_signals(f_vec, nbrs):
        n_cur = len(f_vec)
        if not use_mad:
            f_min, f_max = float(f_vec.min()), float(f_vec.max())
            denom = (f_max - f_min) + eps
            return np.exp(-np.clip(3.0 * (f_vec - f_min) / denom, 0.0, 50.0))
        Q_out = np.empty(n_cur, dtype=np.float64)
        for i in range(n_cur):
            f_nb = f_vec[nbrs[i]]
            f_lbest = float(f_nb.min())
            med = float(np.median(f_nb))
            mad = float(np.median(np.abs(f_nb - med)))
            scale = 1.4826 * mad + 0.15 * float(np.std(f_nb)) + eps
            z = max(0.0, (float(f_vec[i]) - f_lbest) / scale)
            Q_out[i] = 1.0 / (1.0 + z)
        return Q_out

    def compute_weights(U_pos, A_m):
        diff = U_pos[:, None, :] - U_pos[None, :, :]
        d_hat = np.sqrt(np.sum(diff * diff, axis=-1) + eps) / math.sqrt(D)
        raw = A_m * np.exp(-lam * d_hat)
        row_sum = raw.sum(axis=1, keepdims=True)
        return raw / np.maximum(row_sum, eps)

    U_P = (P - lb) / span
    Q = compute_signals(f_pbest, nbr_lists)
    H = Q.copy()
    W = compute_weights(U_P, A_mask)
    M = W * (H[None, :] ** 4)
    M_sum = M.sum(axis=1, keepdims=True)
    C_prev = np.where(M_sum > eps, (M @ P) / np.maximum(M_sum, eps), P)

    best_idx = int(np.argmin(f_pbest))
    best_f = float(f_pbest[best_idx])
    best_x = P[best_idx].copy()
    theorem1_ok = bool(np.all((H > 0.0) & (H <= 1.0 + 1e-9)))
    cluster_labels = None

    checkpoints = [int(round(p * max_fes)) for p in (0.10, 0.25, 0.50, 0.75, 1.00)]
    conv_curve = {}
    div_history = []
    dyn_records = {}
    step = 0

    while problem.fe_count < max_fes:
        step += 1
        tau = problem.fe_count / max_fes
        rem = max_fes - problem.fe_count
        B = min(N, rem)
        U_P = (P - lb) / span

        Q = compute_signals(f_pbest, nbr_lists)
        W = compute_weights(U_P, A_mask)
        H = (1.0 - rho_eff) * Q + rho_eff * (W @ H)
        if not np.all((H > 0.0) & (H <= 1.0 + 1e-9)):
            theorem1_ok = False
        H_bar = W @ H
        M = W * (H[None, :] ** 4)
        M_sum = M.sum(axis=1, keepdims=True)

        C_cur = np.where(M_sum > eps, (M @ P) / np.maximum(M_sum, eps), P)
        M_all = np.where(A_mask > 0.5, M, -1.0)
        dom_idx = np.argmax(M_all, axis=1)
        is_local_peak = (dom_idx == np.arange(N))
        P_dom = P[dom_idx]

        if multi_cluster and N >= K_clusters:
            if cluster_labels is None or (step == 1) or (step % cluster_period == 0):
                cluster_labels = fast_kmeans_pp(U_P, K_clusters, rng)
            cl_best = np.empty_like(P)
            for k_idx in range(K_clusters):
                m_k = cluster_labels == k_idx
                if np.any(m_k):
                    idxs = np.where(m_k)[0]
                    best_k = idxs[int(np.argmax(H[idxs]))]
                    cl_best[m_k] = P[best_k]
            P_dom = 0.5 * P_dom + 0.5 * cl_best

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

        Psi = shift / (shift + r_bar_scalar + eps)
        C_tilde = (Psi[:, None] * C_cur + (1.0 - Psi[:, None]) * P_dom) if use_centroid else P_dom

        P_r1 = np.empty((B, D), dtype=np.float64)
        P_r2 = np.empty((B, D), dtype=np.float64)
        for i in range(B):
            nb = nbr_lists[i]
            j1 = int(rng.choice(nb)) if len(nb) > 0 else i
            j2 = int(rng.integers(0, N))
            if j1 == j2 and N > 1:
                j2 = (j1 + 1) % N
            if rng.random() < 0.35:
                P_r1[i], P_r2[i] = P[j1], local_arch[j2]
            else:
                if H[j1] >= H[j2]:
                    P_r1[i], P_r2[i] = P[j1], P[j2]
                else:
                    P_r1[i], P_r2[i] = P[j2], P[j1]

        if use_nlii:
            alpha = np.where(is_local_peak[:B], 0.0, 0.5 + 0.9 * (1.0 - Psi[:B]) * (0.4 + 0.6 * H_bar[:B]))
            F_scale = np.clip(M_F[:B] + 0.1 * rng.standard_cauchy(B), 0.1, 1.0)
            cr = np.clip(M_CR[:B] * (0.7 + 0.3 * (1.0 - Psi[:B])), 0.1, 1.0)
            beta = 0.10 * Psi[:B] * ((1.0 - tau) ** 2)
        else:
            alpha = np.where(is_local_peak[:B], 0.0, 0.85)
            F_scale = np.full(B, 0.55, dtype=np.float64)
            cr = np.full(B, 0.70, dtype=np.float64)
            beta = np.full(B, 0.05 * ((1.0 - tau) ** 2), dtype=np.float64)

        eta = rng.standard_normal((B, D))
        R_vec = (r_bar_dim[:B] + 1e-6 * span[None, :]) * eta
        r_dir = rng.random((B, 1))

        V_cand = (
            P[:B]
            + alpha[:, None] * r_dir * (C_tilde[:B] - P[:B])
            + F_scale[:, None] * (P_r1 - P_r2)
            + beta[:, None] * R_vec
        )
        V_cand = np.clip(V_cand, lb, ub)

        mask = rng.random((B, D)) <= cr[:, None]
        j_rand = rng.integers(0, D, size=B)
        mask[np.arange(B), j_rand] = True
        X_cand = np.where(mask, V_cand, P[:B])

        f_cand = problem.evaluate_batch(X_cand)
        imp = f_cand < f_pbest[:B]
        if np.any(imp):
            M_F[:B][imp] = 0.7 * M_F[:B][imp] + 0.3 * F_scale[imp]
            M_CR[:B][imp] = 0.7 * M_CR[:B][imp] + 0.3 * cr[imp]
            local_arch[:B][imp] = P[:B][imp]
            P[:B][imp] = X_cand[imp]
            f_pbest[:B][imp] = f_cand[imp]

        C_prev = C_cur
        cur_best_idx = int(np.argmin(f_pbest))
        if f_pbest[cur_best_idx] < best_f:
            best_f = float(f_pbest[cur_best_idx])
            best_x = P[cur_best_idx].copy()

        for cp in checkpoints:
            if cp not in conv_curve and problem.fe_count >= cp:
                conv_curve[cp] = best_f

        if log_dynamics:
            U_X = (P - lb) / span
            div_t = float(np.mean(np.abs(U_X - np.median(U_X, axis=0, keepdims=True))))
            div_history.append((step, div_t))
            diff_p = U_X[:, None, :] - U_X[None, :, :]
            dmat = np.sqrt(np.sum(diff_p * diff_p, axis=-1) + 1e-12) / math.sqrt(D)
            pdist = float(np.sum(dmat) / max(N * (N - 1), 1))
            dyn_records[step] = {
                "div": div_t, "nlii_mean": float(Psi.mean()), "H_mean": float(H.mean()),
                "pair_dist": pdist, "best_f": best_f,
            }

        N_next = int(round(((n_min - n_init) / max_fes) * problem.fe_count + n_init))
        N_next = max(n_min, min(N, N_next))
        if N_next < N:
            keep = np.argsort(f_pbest)[:N_next]
            P = P[keep]
            f_pbest = f_pbest[keep]
            H = H[keep]
            C_prev = C_prev[keep]
            local_arch = local_arch[keep]
            M_F = M_F[keep]
            M_CR = M_CR[keep]
            N = N_next
            A_mask = build_graph_topology(N=N, topology=topology, k=min(k_deg, N - 1), rewire_p=rewire_p, self_inclusive=self_inclusive, rng=rng)
            nbr_lists = [np.where(A_mask[i] > 0.5)[0] for i in range(N)]
            cluster_labels = None

    for cp in checkpoints:
        conv_curve.setdefault(cp, best_f)

    if log_dynamics and div_history:
        div_max = max(d for _, d in div_history) + 1e-12
        for rec in dyn_records.values():
            rec["expl_pct"] = 100.0 * rec["div"] / div_max

    return {
        "best_f": best_f, "best_x": best_x, "runtime": time.perf_counter() - t0,
        "conv": conv_curve, "dynamics": dyn_records, "theorem1_ok": theorem1_ok,
    }


def run_pso_np(problem, seed: int, pop_size: int = 30):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    N, D = pop_size, problem.D
    lb, ub, span = problem.lb, problem.ub, problem.span
    v_max = 0.2 * span
    X = lb + rng.random((N, D)) * span
    V = rng.uniform(-v_max, v_max, size=(N, D))
    P = X.copy()
    f_pbest = problem.evaluate_batch(X)
    g_idx = int(np.argmin(f_pbest))
    g_best, best_f = P[g_idx].copy(), float(f_pbest[g_idx])
    T_total = (problem.max_fes - N) // N
    for t in range(1, T_total + 1):
        w = 0.9 - 0.5 * (t / max(T_total, 1))
        V = np.clip(w * V + 1.49618 * rng.random((N, D)) * (P - X) + 1.49618 * rng.random((N, D)) * (g_best[None, :] - X), -v_max, v_max)
        X = np.clip(X + V, lb, ub)
        fc = problem.evaluate_batch(X)
        imp = fc < f_pbest
        P[imp], f_pbest[imp] = X[imp], fc[imp]
        gi = int(np.argmin(f_pbest))
        if f_pbest[gi] < best_f:
            best_f, g_best = float(f_pbest[gi]), P[gi].copy()
    rem = problem.max_fes - problem.fe_count
    if rem > 0:
        fr = problem.evaluate_batch(np.clip(g_best[None, :] + 0.01 * span * rng.standard_normal((rem, D)), lb, ub))
        best_f = min(best_f, float(fr.min()))
    return {"best_f": best_f, "runtime": time.perf_counter() - t0}


def run_lshade_np(problem, seed: int, n_init: int = 36, n_min: int = 6, H_mem: int = 5, p_rate: float = 0.11):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    D, lb, ub, max_fes = problem.D, problem.lb, problem.ub, problem.max_fes
    N_cur = n_init
    X = lb + rng.random((N_cur, D)) * (ub - lb)
    f_X = problem.evaluate_batch(X)
    archive, M_F, M_CR, k_mem = [], np.full(H_mem, 0.5), np.full(H_mem, 0.5), 0
    best_f = float(f_X.min())
    while problem.fe_count < max_fes:
        B = min(N_cur, max_fes - problem.fe_count)
        order = np.argsort(f_X)
        p_num = min(N_cur, max(2, int(round(p_rate * N_cur))))
        r_mem = rng.integers(0, H_mem, size=B)
        CR = np.where(M_CR[r_mem] < 0.0, 0.0, np.clip(rng.normal(M_CR[r_mem], 0.1), 0.0, 1.0))
        F_vals = np.empty(B)
        for i in range(B):
            val = -1.0
            for _ in range(25):
                val = M_F[r_mem[i]] + 0.1 * rng.standard_cauchy()
                if val > 0.0:
                    break
            F_vals[i] = min(val if val > 0.0 else 0.5, 1.0)
        union = np.vstack([X, np.array(archive)]) if archive else X
        U_tr = np.empty((B, D))
        for i in range(B):
            pb = int(order[rng.integers(0, p_num)])
            r1 = i
            while r1 == i:
                r1 = int(rng.integers(0, N_cur))
            r2 = r1
            for _ in range(30):
                c2 = int(rng.integers(0, len(union)))
                if c2 != i and c2 != r1:
                    r2 = c2
                    break
            Vi = X[i] + F_vals[i] * (X[pb] - X[i]) + F_vals[i] * (X[r1] - union[r2])
            Vi = np.where(Vi < lb, 0.5 * (lb + X[i]), Vi)
            Vi = np.where(Vi > ub, 0.5 * (ub + X[i]), Vi)
            m = rng.random(D) <= CR[i]
            m[int(rng.integers(0, D))] = True
            U_tr[i] = np.where(m, Vi, X[i])
        f_U = problem.evaluate_batch(U_tr)
        SF, SCR, dF = [], [], []
        for i in range(B):
            if f_U[i] < f_X[i]:
                archive.append(X[i].copy())
                SF.append(F_vals[i]); SCR.append(CR[i]); dF.append(f_X[i] - f_U[i])
                X[i], f_X[i] = U_tr[i], f_U[i]
            elif f_U[i] == f_X[i]:
                X[i] = U_tr[i]
        if len(archive) > N_cur:
            archive = [archive[j] for j in rng.choice(len(archive), size=N_cur, replace=False)]
        if SF:
            w = np.array(dF) / max(np.sum(dF), 1e-12)
            sf, scr = np.array(SF), np.array(SCR)
            M_F[k_mem] = np.sum(w * sf * sf) / max(np.sum(w * sf), 1e-12)
            M_CR[k_mem] = -1.0 if np.max(scr) == 0.0 else np.sum(w * scr * scr) / max(np.sum(w * scr), 1e-12)
            k_mem = (k_mem + 1) % H_mem
        best_f = min(best_f, float(f_X.min()))
        N_next = max(n_min, min(N_cur, int(round(((n_min - n_init) / max_fes) * problem.fe_count + n_init))))
        if N_next < N_cur:
            keep = np.argsort(f_X)[:N_next]
            X, f_X, N_cur = X[keep], f_X[keep], N_next
            if len(archive) > N_cur:
                archive = [archive[j] for j in rng.choice(len(archive), size=N_cur, replace=False)]
    return {"best_f": best_f, "runtime": time.perf_counter() - t0}


def run_eo_np(problem, seed: int, pop_size: int = 30):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    N, D, lb, ub, span = pop_size, problem.D, problem.lb, problem.ub, problem.span
    C = lb + rng.random((N, D)) * span
    f_mem = problem.evaluate_batch(C)
    C_mem = C.copy()
    top4 = np.argsort(f_mem)[:4]
    C_eq, f_eq = C_mem[top4].copy(), f_mem[top4].copy()
    T_total = (problem.max_fes - N) // N
    for t in range(1, T_total + 1):
        t_eo = (1.0 - t / max(T_total, 1)) ** (t / max(T_total, 1))
        pool = np.vstack([C_eq, C_eq.mean(axis=0, keepdims=True)])
        C_eq_sel = pool[rng.integers(0, 5, size=N)]
        lam_eo = rng.random((N, D))
        F_eo = 2.0 * np.sign(rng.random((N, D)) - 0.5) * (np.exp(-lam_eo * t_eo) - 1.0)
        GCP = np.where(rng.random((N, 1)) >= 0.5, 0.5 * rng.random((N, 1)), 0.0)
        G = GCP * (C_eq_sel - lam_eo * C_mem) * F_eo
        C_new = np.clip(C_eq_sel + (C_mem - C_eq_sel) * F_eo + (G / np.maximum(lam_eo, 1e-12)) * (1.0 - F_eo), lb, ub)
        fn = problem.evaluate_batch(C_new)
        imp = fn < f_mem
        C_mem[imp], f_mem[imp] = C_new[imp], fn[imp]
        comb_X = np.vstack([C_eq, C_mem])
        comb_f = np.concatenate([f_eq, f_mem])
        top4 = np.argsort(comb_f)[:4]
        C_eq, f_eq = comb_X[top4].copy(), comb_f[top4].copy()
    rem = problem.max_fes - problem.fe_count
    if rem > 0:
        fr = problem.evaluate_batch(np.clip(C_eq[0:1] + 0.01 * span * rng.standard_normal((rem, D)), lb, ub))
        f_eq[0] = min(float(f_eq[0]), float(fr.min()))
    return {"best_f": float(f_eq[0]), "runtime": time.perf_counter() - t0}


def run_cmaes_np(problem, seed: int):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    D, lb, span, max_fes = problem.D, problem.lb, problem.span, problem.max_fes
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
    mean, sigma = rng.uniform(0.2, 0.8, size=D), 0.28
    pc, ps, C, B_mat, D_vec, invsqrtC = np.zeros(D), np.zeros(D), np.eye(D), np.eye(D), np.ones(D), np.eye(D)
    best_f, gen = float("inf"), 0
    while problem.fe_count < max_fes:
        gen += 1
        B = min(lam_pop, max_fes - problem.fe_count)
        Y = rng.standard_normal((B, D)) @ (B_mat * D_vec[None, :]).T
        U_clip = np.clip(mean[None, :] + sigma * Y, 0.0, 1.0)
        f_vals = problem.evaluate_batch(lb + U_clip * span)
        best_f = min(best_f, float(f_vals.min()))
        if B < lam_pop:
            break
        idx = np.argsort(f_vals)
        mean_old = mean.copy()
        U_sel = U_clip[idx[:mu]]
        mean = weights @ U_sel
        y_w = (mean - mean_old) / max(sigma, 1e-12)
        ps = (1.0 - cs) * ps + math.sqrt(cs * (2.0 - cs) * mu_eff) * (invsqrtC @ y_w)
        ps_norm = float(np.linalg.norm(ps))
        hsig = 1.0 if ps_norm / math.sqrt(1.0 - (1.0 - cs) ** (2 * gen)) < (1.4 + 2.0 / (D + 1.0)) * chi_n else 0.0
        pc = (1.0 - cc) * pc + hsig * math.sqrt(cc * (2.0 - cc) * mu_eff) * y_w
        artmp = (U_sel - mean_old[None, :]) / max(sigma, 1e-12)
        C = 0.5 * ((1.0 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1.0 - hsig) * cc * (2.0 - cc) * C) + cmu * (artmp.T @ (weights[:, None] * artmp)))
        C = C + C.T
        sigma = float(np.clip(sigma * math.exp((cs / damps) * (ps_norm / chi_n - 1.0)), 1e-6, 0.6))
        eigvals, B_mat = np.linalg.eigh(C)
        D_vec = np.sqrt(np.maximum(eigvals, 1e-12))
        invsqrtC = B_mat @ np.diag(1.0 / D_vec) @ B_mat.T
    return {"best_f": best_f, "runtime": time.perf_counter() - t0}


def run_jso_np(problem, seed: int, n_init: int = 40, n_min: int = 4, H_mem: int = 5):
    """Canonical jSO (Brest et al., 2017) with weighted mutation & stage-dependent F/CR clamping."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    D, lb, ub, max_fes = problem.D, problem.lb, problem.ub, problem.max_fes
    N_cur = n_init
    X = lb + rng.random((N_cur, D)) * (ub - lb)
    f_X = problem.evaluate_batch(X)
    archive, M_F, M_CR, k_mem = [], np.full(H_mem, 0.3), np.full(H_mem, 0.8), 0
    best_f = float(f_X.min())
    p_min, p_max = 0.05, 0.25
    while problem.fe_count < max_fes:
        tau = problem.fe_count / max_fes
        B = min(N_cur, max_fes - problem.fe_count)
        order = np.argsort(f_X)
        p_rate = p_min + (p_max - p_min) * tau
        p_num = min(N_cur, max(2, int(round(p_rate * N_cur))))
        r_mem = rng.integers(0, H_mem, size=B)
        # Last memory slot fixed at (0.9, 0.9) per jSO specification
        mf_sel = np.where(r_mem == H_mem - 1, 0.9, M_F[r_mem])
        mcr_sel = np.where(r_mem == H_mem - 1, 0.9, M_CR[r_mem])
        CR = np.where(mcr_sel < 0.0, 0.0, np.clip(rng.normal(mcr_sel, 0.1), 0.0, 1.0))
        if tau < 0.25:
            CR = np.maximum(CR, 0.7)
        elif tau < 0.50:
            CR = np.maximum(CR, 0.6)
        F_vals = np.empty(B)
        for i in range(B):
            val = -1.0
            for _ in range(25):
                val = mf_sel[i] + 0.1 * rng.standard_cauchy()
                if val > 0.0:
                    break
            f_v = min(val if val > 0.0 else 0.5, 1.0)
            if tau < 0.60 and f_v > 0.7:
                f_v = 0.7
            F_vals[i] = f_v
        Fw = np.where(tau < 0.2, 0.7 * F_vals, np.where(tau < 0.4, 0.8 * F_vals, 1.2 * F_vals))
        union = np.vstack([X, np.array(archive)]) if archive else X
        U_tr = np.empty((B, D))
        for i in range(B):
            pb = int(order[rng.integers(0, p_num)])
            r1 = i
            while r1 == i:
                r1 = int(rng.integers(0, N_cur))
            r2 = r1
            for _ in range(30):
                c2 = int(rng.integers(0, len(union)))
                if c2 != i and c2 != r1:
                    r2 = c2
                    break
            Vi = X[i] + Fw[i] * (X[pb] - X[i]) + F_vals[i] * (X[r1] - union[r2])
            Vi = np.where(Vi < lb, 0.5 * (lb + X[i]), Vi)
            Vi = np.where(Vi > ub, 0.5 * (ub + X[i]), Vi)
            m = rng.random(D) <= CR[i]
            m[int(rng.integers(0, D))] = True
            U_tr[i] = np.where(m, Vi, X[i])
        f_U = problem.evaluate_batch(U_tr)
        SF, SCR, dF = [], [], []
        for i in range(B):
            if f_U[i] < f_X[i]:
                archive.append(X[i].copy())
                SF.append(F_vals[i]); SCR.append(CR[i]); dF.append(f_X[i] - f_U[i])
                X[i], f_X[i] = U_tr[i], f_U[i]
            elif f_U[i] == f_X[i]:
                X[i] = U_tr[i]
        if len(archive) > N_cur:
            archive = [archive[j] for j in rng.choice(len(archive), size=N_cur, replace=False)]
        if SF:
            w = np.array(dF) / max(np.sum(dF), 1e-12)
            sf, scr = np.array(SF), np.array(SCR)
            M_F[k_mem] = 0.5 * (M_F[k_mem] + np.sum(w * sf * sf) / max(np.sum(w * sf), 1e-12))
            M_CR[k_mem] = -1.0 if np.max(scr) == 0.0 else 0.5 * (M_CR[k_mem] + np.sum(w * scr * scr) / max(np.sum(w * scr), 1e-12))
            k_mem = (k_mem + 1) % (H_mem - 1)
        best_f = min(best_f, float(f_X.min()))
        N_next = max(n_min, min(N_cur, int(round(((n_min - n_init) / max_fes) * problem.fe_count + n_init))))
        if N_next < N_cur:
            keep = np.argsort(f_X)[:N_next]
            X, f_X, N_cur = X[keep], f_X[keep], N_next
            if len(archive) > N_cur:
                archive = [archive[j] for j in rng.choice(len(archive), size=N_cur, replace=False)]
    return {"best_f": best_f, "runtime": time.perf_counter() - t0}


def eval_cec22_job(args):
    fid, D, max_fes, alg_name, seed = args
    prob = CEC22Problem(fid, D, max_fes)
    if alg_name == "DVFO":
        out = run_dvfo(prob, seed=seed)
    elif alg_name == "jSO":
        out = run_jso_np(prob, seed=seed)
    elif alg_name == "DVFO-MC":
        out = run_dvfo(prob, seed=seed, multi_cluster=True)
    elif alg_name == "DVFO-NoLoc":
        out = run_dvfo(prob, seed=seed, use_centroid=False)
    elif alg_name == "DVFO-NoHop":
        out = run_dvfo(prob, seed=seed, use_multihop=False)
    elif alg_name == "DVFO-NoNLII":
        out = run_dvfo(prob, seed=seed, use_nlii=False)
    elif alg_name == "DVFO-NoMAD":
        out = run_dvfo(prob, seed=seed, use_mad=False)
    elif alg_name == "L-SHADE":
        out = run_lshade_np(prob, seed=seed)
    elif alg_name == "EO":
        out = run_eo_np(prob, seed=seed)
    elif alg_name == "CMA-ES":
        out = run_cmaes_np(prob, seed=seed)
    elif alg_name == "gbest-PSO":
        out = run_pso_np(prob, seed=seed)
    else:
        raise ValueError(alg_name)
    return fid, alg_name, seed, out["best_f"], out["runtime"]
