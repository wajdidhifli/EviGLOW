"""Training graph construction, symmetric union top-k sparsification, weighted walks, and Dijkstra group distances."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra


def sparsify_similarity_union_topk(sim_matrix: np.ndarray, k: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply symmetric union top-k sparsification to a similarity matrix.

    Preconditioning: symmetrizes, clips to [0, 1], zeros diagonal and non-positive entries.
    For each row i, keeps up to k highest strictly positive entries (tie-break: earlier index),
    then takes undirected edge union `j in topK(i) or i in topK(j)`.
    Note: Union top-k bounds total edges (<= k * n) and average degree (<= 2k), not per-node max degree.
    """
    n = sim_matrix.shape[0]
    S = 0.5 * (sim_matrix.astype(np.float64) + sim_matrix.astype(np.float64).T)
    S = np.clip(S, 0.0, 1.0)
    np.fill_diagonal(S, 0.0)
    S[S <= 0.0] = 0.0

    selected = np.zeros((n, n), dtype=bool)
    for i in range(n):
        row = S[i]
        pos_idx = np.flatnonzero(row > 0.0)
        if pos_idx.size == 0:
            continue
        order = np.argsort(-row[pos_idx], kind="stable")
        top = pos_idx[order[: min(k, pos_idx.size)]]
        selected[i, top] = True

    union_adj = selected | selected.T
    u_idx, v_idx = np.nonzero(np.triu(union_adj, k=1))
    weights = S[u_idx, v_idx]
    return u_idx.astype(np.int64), v_idx.astype(np.int64), weights.astype(np.float64)


def edge_weights_to_lengths(weights: np.ndarray, eps_min: float = 1e-4) -> np.ndarray:
    """Convert similarity/indication weights in (0, 1] to positive path lengths `1 - ln(clip(w, eps, 1))`."""
    w_clipped = np.clip(weights.astype(np.float64), eps_min, 1.0)
    return 1.0 - np.log(w_clipped)


def build_training_graph(
    n_diseases: int,
    n_drugs: int,
    train_pos_pairs: np.ndarray,
    dis_edges: tuple[np.ndarray, np.ndarray, np.ndarray],
    drg_edges: tuple[np.ndarray, np.ndarray, np.ndarray],
    eps_min: float = 1e-4,
) -> dict[str, Any]:
    """Build heterogeneous weighted training graph over canonical indices [0..n_dis-1, n_dis..n_dis+n_drg-1]."""
    n_total = n_diseases + n_drugs
    du, dv, dw = dis_edges
    ru, rv, rw = drg_edges

    pos_d = train_pos_pairs[:, 0].astype(np.int64)
    pos_r = train_pos_pairs[:, 1].astype(np.int64) + n_diseases
    pos_w = np.ones(len(pos_d), dtype=np.float64)

    all_u = np.concatenate([du, dv, ru + n_diseases, rv + n_diseases, pos_d, pos_r])
    all_v = np.concatenate([dv, du, rv + n_diseases, ru + n_diseases, pos_r, pos_d])
    all_w = np.concatenate([dw, dw, rw, rw, pos_w, pos_w])
    all_len = edge_weights_to_lengths(all_w, eps_min=eps_min)

    walk_csr = csr_matrix((all_w, (all_u, all_v)), shape=(n_total, n_total), dtype=np.float64)
    dist_csr = csr_matrix((all_len, (all_u, all_v)), shape=(n_total, n_total), dtype=np.float64)
    walk_csr.sort_indices()
    dist_csr.sort_indices()

    return {
        "n_diseases": int(n_diseases),
        "n_drugs": int(n_drugs),
        "n_total": int(n_total),
        "walk_csr": walk_csr,
        "dist_csr": dist_csr,
        "edge_counts": {
            "indication_undirected": int(len(pos_d)),
            "disease_sim_undirected": int(len(du)),
            "drug_sim_undirected": int(len(ru)),
        },
    }


def generate_weighted_random_walks(
    walk_csr: csr_matrix,
    num_walks: int = 10,
    walk_length: int = 30,
    seed: int = 2026,
) -> list[list[str]]:
    """Generate exact `num_walks` weighted random walks starting from every canonical node 0..N-1."""
    n = walk_csr.shape[0]
    indptr = walk_csr.indptr
    indices = walk_csr.indices
    data = walk_csr.data

    # Precompute cumulative transition distributions per node for O(log deg) sampling
    cdfs: list[np.ndarray | None] = [None] * n
    nbrs: list[np.ndarray | None] = [None] * n
    for u in range(n):
        start, end = indptr[u], indptr[u + 1]
        if end > start:
            w = data[start:end]
            s = float(w.sum())
            cdf = np.cumsum(w / s)
            cdf[-1] = 1.0
            cdfs[u] = cdf
            nbrs[u] = indices[start:end]

    rng = np.random.default_rng(seed)
    walks: list[list[str]] = []
    for _ in range(num_walks):
        order = rng.permutation(n)
        for start_node in order.tolist():
            if cdfs[start_node] is None:
                walks.append([str(start_node)])
                continue
            walk = [str(start_node)]
            cur = start_node
            for _ in range(walk_length - 1):
                cdf = cdfs[cur]
                if cdf is None:
                    break
                r = rng.random()
                pos = int(np.searchsorted(cdf, r, side="right"))
                if pos >= len(cdf):
                    pos = len(cdf) - 1
                cur = int(nbrs[cur][pos])
                walk.append(str(cur))
            walks.append(walk)
    return walks


def compute_group_distance_targets(
    dist_csr: csr_matrix,
    groups: list[np.ndarray],
    unreach_penalty: float = 30.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute D(v, G_h) = min_{d in G_h} dist_train(v, d) with training-graph unreachable ceiling."""
    n = dist_csr.shape[0]
    k = len(groups)
    D_raw = np.empty((n, k), dtype=np.float64)

    # Query Dijkstra once per group (multi-source shortest path from G_h across undirected graph)
    for h, g_nodes in enumerate(groups):
        if len(g_nodes) == 0:
            raise ValueError(f"Group {h} is empty")
        dists = dijkstra(dist_csr, directed=False, indices=g_nodes, min_only=True)
        D_raw[:, h] = dists

    finite_mask = np.isfinite(D_raw)
    d_max_reach = float(D_raw[finite_mask].max()) if np.any(finite_mask) else 0.0
    ceiling = d_max_reach + float(unreach_penalty)
    D = np.where(finite_mask, D_raw, ceiling).astype(np.float32)

    diagnostics = {
        "n_nodes": int(n),
        "n_targets": int(k),
        "d_max_reach_train": d_max_reach,
        "unreachable_ceiling": ceiling,
        "unreachable_entries": int((~finite_mask).sum()),
        "unreachable_fraction": float((~finite_mask).mean()),
    }
    return D, diagnostics


def select_farthest_landmarks_weighted(
    dist_csr: csr_matrix,
    num_landmarks: int = 32,
    seed: int = 2026,
) -> list[int]:
    """Select `num_landmarks` farthest-first individual nodes across training components.

    Fixes original GLOW.py's bug by updating minimum distance over ALL already-selected
    landmarks in each component rather than only the last selected landmark.
    """
    n = dist_csr.shape[0]
    if num_landmarks > n:
        raise ValueError(f"num_landmarks={num_landmarks} exceeds total nodes={n}")

    n_comp, comp_labels = connected_components(dist_csr, directed=False)
    comps: list[np.ndarray] = [np.flatnonzero(comp_labels == c) for c in range(n_comp)]
    # Sort components deterministically by size desc then smallest node id
    comps.sort(key=lambda arr: (-len(arr), int(arr[0])))

    # Allocate proportional landmark budgets across components >= 1 node
    sizes = np.array([len(c) for c in comps], dtype=np.float64)
    raw_alloc = sizes / sizes.sum() * num_landmarks
    alloc = np.floor(raw_alloc).astype(int)
    rem = num_landmarks - int(alloc.sum())
    if rem > 0:
        frac = raw_alloc - alloc
        order = np.argsort(-frac, kind="stable")
        for idx in order:
            if rem == 0:
                break
            if alloc[idx] < len(comps[idx]):
                alloc[idx] += 1
                rem -= 1
    if int(alloc.sum()) < num_landmarks:
        for idx in range(len(comps)):
            while alloc[idx] < len(comps[idx]) and int(alloc.sum()) < num_landmarks:
                alloc[idx] += 1

    # Ensure total equals num_landmarks within component sizes
    rng = np.random.default_rng(seed)
    degrees = np.diff(dist_csr.indptr)
    landmarks: list[int] = []
    for comp_nodes, budget in zip(comps, alloc.tolist()):
        if budget <= 0:
            continue
        # Start from highest-degree node in component (tie-break: lowest node ID)
        comp_degs = degrees[comp_nodes]
        first = int(comp_nodes[int(np.argmax(comp_degs))])
        chosen = [first]
        if budget > 1:
            min_dists = dijkstra(dist_csr, directed=False, indices=[first])[0]
            while len(chosen) < budget:
                comp_dists = min_dists[comp_nodes]
                # Mask already chosen
                mask = np.isin(comp_nodes, chosen)
                comp_dists = np.where(mask, -1.0, comp_dists)
                max_val = comp_dists.max()
                cands = comp_nodes[np.isclose(comp_dists, max_val)]
                nxt = int(cands[0]) if len(cands) == 1 else int(rng.choice(cands))
                chosen.append(nxt)
                new_d = dijkstra(dist_csr, directed=False, indices=[nxt])[0]
                min_dists = np.minimum(min_dists, new_d)
        landmarks.extend(chosen)

    return landmarks
