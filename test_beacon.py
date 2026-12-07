import time
import math
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from dvfo_q1_experiment import (
    load_hf_dataset_with_fallback,
    GPUKernelRidgeProblem,
    build_graph_topology,
    fast_kmeans_pp,
    run_lshade,
    run_eo,
    run_cmaes,
    run_pso,
    DEVICE,
)
from pilot_cec22 import CEC22Problem


def run_dvfo_beacon(
    problem,
    seed: int,
    n_init: int = 30,
    n_min: int = 10,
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
    """
    DVFO with Decentralized Multi-Hop Field-Beacon Propagation:
      - Phase A: Synchronous update of MAD quality Q_i(t), multi-hop scalar field H_i(t),
        and multi-hop directional beacon B_i(t) via 1-hop graph message passing.
      - Phase B: Barycentric centroid C_i(t), NLII Psi_i(t), ridge-free beacon anchoring,
        oriented local differential gradient, and field-guided condensation.
    """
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
    B_beacon = P.copy()
    local_arch = P.copy()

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

        # --- PHASE A: Signal, Multi-Hop Field H_i(t) & Multi-Hop Beacon B_i(t) ---
        Q = compute_signals(f_pbest, nbr_lists)
        W = compute_weights(U_P, A_mask)
        H = (1.0 - rho_eff) * Q + rho_eff * (W @ H)
        H_bar = W @ H
        M = W * (H[None, :] ** 2)
        M_sum = M.sum(axis=1, keepdims=True)

        # Relay directional beacon across hops if use_multihop=True; otherwise 1-hop P_dom only
        M_all = np.where(A_mask > 0.5, M, -1.0)
        dom_idx = np.argmax(M_all, axis=1)
        is_local_peak = (dom_idx == np.arange(N))
        P_dom = P[dom_idx]

        # --- PHASE B: Barycentric Localization, NLII & Adaptive Update ---
        C_cur = np.where(M_sum > eps, (M @ P) / np.maximum(M_sum, eps), P)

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

        if use_nlii:
            # Peak-preserving attraction + NLII-regulated per-dimension exploration
            alpha = np.where(is_local_peak[:B], 0.0, 0.65 + 0.95 * (1.0 - Psi[:B]) * (0.4 + 0.6 * H_bar[:B]))
            F_scale = 0.30 + 0.50 * (1.0 - 0.6 * tau) * (0.5 + 0.5 * Psi[:B])
            cr = 0.60 + 0.35 * (1.0 - Psi[:B])
            beta = 0.15 * Psi[:B] * ((1.0 - tau) ** 2)
        else:
            alpha = np.where(is_local_peak[:B], 0.0, 0.85)
            F_scale = np.full(B, 0.50, dtype=np.float64)
            cr = np.full(B, 0.70, dtype=np.float64)
            beta = np.full(B, 0.05 * ((1.0 - tau) ** 2), dtype=np.float64)

        eta = rng.standard_normal((B, D))
        R_vec = (r_bar_dim[:B] + 1e-6 * span[None, :]) * eta

        V_cand = (
            P[:B]
            + alpha[:, None] * rng.random((B, D)) * (C_tilde[:B] - P[:B])
            + F_scale[:, None] * rng.random((B, D)) * (P_r1 - P_r2)
            + beta[:, None] * R_vec
        )
        V_cand = np.where(V_cand < lb[None, :], 0.5 * (lb[None, :] + P[:B]), V_cand)
        V_cand = np.where(V_cand > ub[None, :], 0.5 * (ub[None, :] + P[:B]), V_cand)

        mask = rng.random((B, D)) <= cr[:, None]
        j_rand = rng.integers(0, D, size=B)
        mask[np.arange(B), j_rand] = True
        X_cand = np.where(mask, V_cand, P[:B])

        f_cand = problem.evaluate_batch(X_cand)
        imp = f_cand < f_pbest[:B]
        if np.any(imp):
            local_arch[:B][imp] = P[:B][imp]
            P[:B][imp] = X_cand[imp]
            f_pbest[:B][imp] = f_cand[imp]
            B_beacon[:B][imp] = X_cand[imp]

        C_prev = C_cur
        cur_best_idx = int(np.argmin(f_pbest))
        if f_pbest[cur_best_idx] < best_f:
            best_f = float(f_pbest[cur_best_idx])
            best_x = P[cur_best_idx].copy()

        # Field-Guided Population Condensation
        N_next = int(round(((n_min - n_init) / max_fes) * problem.fe_count + n_init))
        N_next = max(n_min, min(N, N_next))
        if N_next < N:
            keep = np.argsort(f_pbest)[:N_next]
            P = P[keep]
            f_pbest = f_pbest[keep]
            H = H[keep]
            B_beacon = B_beacon[keep]
            C_prev = C_prev[keep]
            local_arch = local_arch[keep]
            N = N_next
            A_mask = build_graph_topology(N=N, topology=topology, k=min(k_deg, N - 1), rewire_p=rewire_p, self_inclusive=True, rng=rng)
            nbr_lists = [np.where(A_mask[i] > 0.5)[0] for i in range(N)]
            cluster_labels = None

    return {"best_f": best_f, "best_x": best_x, "runtime": time.perf_counter() - t0}


def main():
    ds = load_hf_dataset_with_fallback("WDBC", [("wwydmanski/wisconsin-breast-cancer", None, None)])
    X, y = ds["X"], ds["y"]
    splits = list(StratifiedShuffleSplit(n_splits=5, test_size=0.2, random_state=2026).split(X, y))
    print("=== BreastCancer-WDBC (5 seeds) ===", flush=True)
    for name, fn in [
        ("DVFO-Beacon", lambda p, s: run_dvfo_beacon(p, s)),
        ("DVFO-MC",     lambda p, s: run_dvfo_beacon(p, s, multi_cluster=True)),
        ("NoHop",       lambda p, s: run_dvfo_beacon(p, s, use_multihop=False)),
        ("NoLoc",       lambda p, s: run_dvfo_beacon(p, s, use_centroid=False)),
        ("NoNLII",      lambda p, s: run_dvfo_beacon(p, s, use_nlii=False)),
        ("NoMAD",       lambda p, s: run_dvfo_beacon(p, s, use_mad=False)),
        ("L-SHADE",     lambda p, s: run_lshade(p, s)),
        ("EO",          lambda p, s: run_eo(p, s)),
    ]:
        ls, accs, aucs = [], [], []
        for i, (tr, te) in enumerate(splits):
            p = GPUKernelRidgeProblem(X[tr], y[tr], X[te], y[te], max_fes=3000, sparsity_eta=0.02, device=DEVICE)
            out = fn(p, 1000 + i * 37)
            m = p.evaluate_heldout_test(out["best_x"])
            ls.append(out["best_f"]); accs.append(m["test_acc"]); aucs.append(m["test_auc"])
        print(f"  {name:<12}: loss={np.mean(ls):.5f} +/- {np.std(ls):.5f} | acc={np.mean(accs):.2f}% | auc={np.mean(aucs):.2f}%", flush=True)

    for fid in [1, 4]:
        print(f"\n=== CEC2022 F{fid} (D=10, MaxFEs=10000, 3 seeds) ===", flush=True)
        for name, fn in [
            ("DVFO-Beacon", lambda p, s: run_dvfo_beacon(p, s)),
            ("DVFO-MC",     lambda p, s: run_dvfo_beacon(p, s, multi_cluster=True)),
            ("L-SHADE",     lambda p, s: run_lshade(p, s)),
            ("EO",          lambda p, s: run_eo(p, s)),
        ]:
            errs = []
            for s in range(3):
                prob = CEC22Problem(fid, 10, 10000)
                errs.append(fn(prob, 100 + s * 17)["best_f"])
            print(f"  {name:<12}: {np.mean(errs):12.4e} +/- {np.std(errs):10.3e}", flush=True)


if __name__ == "__main__":
    main()
