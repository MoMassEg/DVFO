import time
import math
import numpy as np
import opfunu
from dvfo_q1_experiment import build_graph_topology, fast_kmeans_pp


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
        # opfunu evaluate supports 1D; vectorize cleanly
        vals = np.array([self.fn.evaluate(x) - self.f_opt for x in pop_arr], dtype=np.float64)
        return np.maximum(vals, 0.0)


def run_dvfo_q1(
    problem,
    seed: int,
    n_init: int = 36,
    n_min: int = 8,
    lam: float = 2.0,
    rho: float = 0.5,
    topology: str = "watts_strogatz",
    k_deg: int = 4,
    rewire_p: float = 0.2,
    use_multihop: bool = True,
    use_centroid: bool = True,
    use_nlii: bool = True,
    use_mad: bool = True,
    multi_cluster: bool = False,
    K_clusters: int = 3,
    cluster_period: int = 15,
):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    D = problem.D
    lb, ub, span = problem.lb, problem.ub, problem.span
    max_fes = problem.max_fes
    eps = 1e-12
    rho_eff = rho if use_multihop else 0.0

    N = n_init
    A_mask = build_graph_topology(N=N, topology=topology, k=k_deg, rewire_p=rewire_p, self_inclusive=True, rng=rng)
    nbr_lists = [np.where(A_mask[i] > 0.5)[0] for i in range(N)]

    P = lb + rng.random((N, D)) * span
    f_pbest = problem.evaluate_batch(P)
    local_arch = P.copy()

    # Decentralized per-agent adaptive memory for F_diff and CR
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
    M = W * (H[None, :] ** 2)
    M_sum = M.sum(axis=1, keepdims=True)
    C_prev = np.where(M_sum > eps, (M @ P) / np.maximum(M_sum, eps), P)

    best_idx = int(np.argmin(f_pbest))
    best_f = float(f_pbest[best_idx])
    best_x = P[best_idx].copy()
    cluster_labels = None
    step = 0

    while problem.fe_count < max_fes:
        step += 1
        tau = problem.fe_count / max_fes
        rem = max_fes - problem.fe_count
        B = min(N, rem)
        U_P = (P - lb) / span

        # --- PHASE A: Signal & Multi-Hop Field Update ---
        Q = compute_signals(f_pbest, nbr_lists)
        W = compute_weights(U_P, A_mask)
        H = (1.0 - rho_eff) * Q + rho_eff * (W @ H)
        H_bar = W @ H
        M = W * (H[None, :] ** 2)
        M_sum = M.sum(axis=1, keepdims=True)

        # --- PHASE B: Localization, NLII & Field-Gradient Update ---
        C_cur = np.where(M_sum > eps, (M @ P) / np.maximum(M_sum, eps), P)

        # Pick strongest neighbor in N_i; track whether agent i is itself the local field peak
        M_all = np.where(A_mask > 0.5, M, -1.0)
        dom_idx = np.argmax(M_all, axis=1)
        is_local_peak = (dom_idx == np.arange(N))
        P_dom = P[dom_idx]

        # Oriented decentralized differential pair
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

        # NLII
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

        if use_nlii:
            # Peak-preserving attraction: local peaks explore via differential/spread perturbation instead of collapsing to C_cur
            alpha = np.where(is_local_peak[:B], 0.0, 0.5 + 0.9 * (1.0 - Psi[:B]) * (0.4 + 0.6 * H_bar[:B]))
            F_scale = np.clip(M_F[:B] + 0.1 * rng.standard_normal(B), 0.1, 1.0)
            cr = np.clip(M_CR[:B] * (0.7 + 0.3 * (1.0 - Psi[:B])), 0.1, 1.0)
            beta = np.where(is_local_peak[:B], 0.25 * (1.0 - tau), 0.15 * Psi[:B] * ((1.0 - tau) ** 2))
        else:
            alpha = np.where(is_local_peak[:B], 0.0, 0.85)
            F_scale = np.full(B, 0.55, dtype=np.float64)
            cr = np.full(B, 0.70, dtype=np.float64)
            beta = np.full(B, 0.05 * ((1.0 - tau) ** 2), dtype=np.float64)

        eta = rng.standard_normal((B, D))
        R_vec = (r_bar_dim[:B] + 1e-6 * span[None, :]) * eta

        V_cand = (
            P[:B]
            + alpha[:, None] * rng.random((B, D)) * (C_tilde[:B] - P[:B])
            + F_scale[:, None] * (P_r1 - P_r2)
            + beta[:, None] * R_vec
        )
        # Midpoint boundary repair (prevents boundary pile-up)
        V_cand = np.where(V_cand < lb[None, :], 0.5 * (lb[None, :] + P[:B]), V_cand)
        V_cand = np.where(V_cand > ub[None, :], 0.5 * (ub[None, :] + P[:B]), V_cand)

        mask = rng.random((B, D)) <= cr[:, None]
        j_rand = rng.integers(0, D, size=B)
        mask[np.arange(B), j_rand] = True
        X_cand = np.where(mask, V_cand, P[:B])

        f_cand = problem.evaluate_batch(X_cand)
        imp = f_cand < f_pbest[:B]
        if np.any(imp):
            # Decentralized success-history update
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

        # Field-Guided Population Condensation (decentralized LPSR equivalent)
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
            A_mask = build_graph_topology(N=N, topology=topology, k=min(k_deg, N - 1), rewire_p=rewire_p, self_inclusive=True, rng=rng)
            nbr_lists = [np.where(A_mask[i] > 0.5)[0] for i in range(N)]
            cluster_labels = None

    return {"best_f": best_f, "best_x": best_x, "runtime": time.perf_counter() - t0}


# Import baselines from dvfo_q1_experiment
from dvfo_q1_experiment import run_pso, run_lshade, run_cmaes, run_eo


def main():
    funcs = [1, 4]
    D = 10
    max_fes = 10000
    n_seeds = 3
    algs = {
        "DVFO-Q1":    lambda p, sd: run_dvfo_q1(p, sd),
        "DVFO-MC-Q1": lambda p, sd: run_dvfo_q1(p, sd, multi_cluster=True),
        "NoHop":      lambda p, sd: run_dvfo_q1(p, sd, use_multihop=False),
        "NoLoc":      lambda p, sd: run_dvfo_q1(p, sd, use_centroid=False),
        "NoNLII":     lambda p, sd: run_dvfo_q1(p, sd, use_nlii=False),
        "NoMAD":      lambda p, sd: run_dvfo_q1(p, sd, use_mad=False),
        "L-SHADE":    lambda p, sd: run_lshade(p, sd),
        "EO":         lambda p, sd: run_eo(p, sd),
        "CMA-ES":     lambda p, sd: run_cmaes(p, sd),
        "gbest-PSO":  lambda p, sd: run_pso(p, sd),
    }
    for fid in funcs:
        print(f"\n=== CEC2022 F{fid} (D={D}, MaxFEs={max_fes}) ===", flush=True)
        for name, fn in algs.items():
            errs = []
            for s in range(n_seeds):
                prob = CEC22Problem(fid, D, max_fes)
                out = fn(prob, 100 + s * 17)
                errs.append(out["best_f"])
            print(f"  {name:<12}: {np.mean(errs):12.4e} +/- {np.std(errs):10.3e}", flush=True)


if __name__ == "__main__":
    main()
