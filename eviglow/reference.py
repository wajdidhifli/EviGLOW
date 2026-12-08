"""Sequential GLOW reference with explicit benchmark adaptations and bug fixes.

The reference preserves uniform walks, hop distances, fictive-hub penalties,
Word2Vec initialization, then KL-only AdamW refinement. It is not the joint
weighted individual-landmark control. Node order, landmark allocation and best
state restoration are corrected; dimension/budget are matched to this study.
"""

from __future__ import annotations

from typing import Any
import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from eviglow.encoder import compute_memberwise_min_cosine_distance, glow_kl_loss, normalize_graph_distances_asym
from eviglow.graph import generate_weighted_random_walks

ORIGINAL_GLOW_COMMIT = "8488c165b7c7513ca7036be5526055ee82e7ffd2"
ORIGINAL_GLOW_SOURCE_SHA256 = "cf731f63d5d9d0fa9a30709b99042d5947a36464f210e885d4614102c561acab"

REFERENCE_CONFIG = {
    "source_commit": ORIGINAL_GLOW_COMMIT,
    "source_sha256": ORIGINAL_GLOW_SOURCE_SHA256,
    "learning_rate": 0.01,
    "weight_decay": 0.01,  # AdamW default used by the original source.
    "max_epochs": 5000,
    "patience": 50,
    "candidate_landmarks": 50,
    "node_label_regularizer_alpha": 0.0,
}


def reference_graph_targets(
    adjacency: csr_matrix, *, num_landmarks: int, walk_length: int, seed: int,
    candidate_landmarks: int = 50,
) -> tuple[csr_matrix, list[int], np.ndarray, dict[str, Any]]:
    """Corrected farthest-first landmarks; reproduce source hop/hub path lengths.

    The source's active process_sim_landmarks_node_set uses penalty + len(path)
    for paths crossing the fictive hub, i.e. penalty + number_of_edges + 1.
    That differs by one from an unused alternative in the original source.
    """
    hops = adjacency.copy().astype(np.float64)
    hops.data[:] = 1.0
    hops.setdiag(0)
    hops.eliminate_zeros()
    if num_landmarks < 1 or candidate_landmarks < 1 or walk_length < 1:
        raise ValueError("Reference budgets must be positive")
    nc, labels = connected_components(hops, directed=False)
    n = hops.shape[0]
    if n == 0 or num_landmarks > n:
        raise ValueError("Invalid landmark count")
    components = sorted((np.flatnonzero(labels == c) for c in range(nc)), key=lambda c: (-len(c), int(c[0])))
    budget = max(num_landmarks, nc)
    # At least one per component, never duplicate an entity or exceed component capacity.
    alloc = np.ones(nc, dtype=int)
    capacities = np.array([len(c) - 1 for c in components])
    remaining = budget - nc
    while remaining:
        eligible = np.flatnonzero(alloc - 1 < capacities)
        priority = np.array([len(components[i]) / (alloc[i] + 1) for i in eligible])
        chosen = int(eligible[int(np.argmax(priority))])
        alloc[chosen] += 1
        remaining -= 1
    degrees = np.diff(hops.indptr)
    rng = np.random.default_rng(seed)
    anchors: list[int] = []
    landmarks: list[int] = []
    for comp, count in zip(components, alloc):
        anchor = int(comp[np.argmax(degrees[comp])])
        anchors.append(anchor)
        chosen = [anchor]
        nearest = dijkstra(hops, directed=False, indices=anchor, unweighted=True)
        while len(chosen) < count:
            available = comp[~np.isin(comp, chosen)]
            candidates = rng.choice(available, size=min(candidate_landmarks, len(available)), replace=False)
            nxt = int(candidates[np.argmax(nearest[candidates])])
            chosen.append(nxt)
            nearest = np.minimum(nearest, dijkstra(hops, directed=False, indices=nxt, unweighted=True))
        landmarks.extend(chosen)
    D = dijkstra(hops, directed=False, indices=landmarks, unweighted=True).T
    to_anchors = dijkstra(hops, directed=False, indices=anchors, unweighted=True).T
    dist_to_own_anchor = np.min(to_anchors, axis=1)
    for j, landmark in enumerate(landmarks):
        disconnected = ~np.isfinite(D[:, j])
        D[disconnected, j] = dist_to_own_anchor[disconnected] + dist_to_own_anchor[landmark] + walk_length + 3
    if not np.isfinite(D).all() or len(set(landmarks)) != budget:
        raise AssertionError("Invalid reference structural targets")
    return hops, landmarks, D.astype(np.float32), {
        "walks": "uniform_on_shared_sparsified_graph",
        "distances": "unweighted_hops_with_original_active_fictive_hub_penalty",
        "requested_landmarks": int(num_landmarks), "actual_landmarks": int(budget),
        "components": int(nc), "candidate_landmarks": int(candidate_landmarks),
        "hub_cross_component_entries": int(sum(labels[v] != labels[l] for v in range(n) for l in landmarks)),
    }


def reference_walks(hops: csr_matrix, *, num_walks: int, walk_length: int, seed: int) -> list[list[str]]:
    return generate_weighted_random_walks(hops, num_walks=num_walks, walk_length=walk_length, seed=seed)


def train_sequential_reference(
    Z_init: np.ndarray, landmarks: list[int], D_graph: np.ndarray, *,
    learning_rate: float = 0.01, weight_decay: float = 0.01,
    max_epochs: int = 5000, patience: int = 50,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Refine Word2Vec input embeddings with original matrix-wide KL only, on CPU.

    KL is deterministic and evaluated on the full training graph. Score after an
    update, then copy that exact state; include initialization as a candidate.
    """
    if max_epochs < 1 or patience < 1:
        raise ValueError("Reference epoch and patience budgets must be positive")
    Z = torch.nn.Parameter(torch.tensor(Z_init, dtype=torch.float32, device="cpu"))
    groups = [torch.tensor([i], dtype=torch.long) for i in landmarks]
    target = torch.tensor(normalize_graph_distances_asym(D_graph))
    optimizer = torch.optim.AdamW([Z], lr=learning_rate, weight_decay=weight_decay, betas=(0.9, 0.999))

    def objective() -> torch.Tensor:
        return glow_kl_loss(target, compute_memberwise_min_cosine_distance(Z, groups))

    with torch.no_grad():
        best = float(objective())
    if not np.isfinite(best):
        raise RuntimeError("Non-finite reference initialization")
    best_Z, best_epoch, stale = Z_init.copy(), -1, 0
    trace = [{"epoch": -1, "kl": best}]
    for epoch in range(max_epochs):
        optimizer.zero_grad()
        loss = objective()
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite reference loss at epoch {epoch}")
        loss.backward()
        if not torch.isfinite(Z.grad).all():
            raise RuntimeError(f"Non-finite reference gradient at epoch {epoch}")
        optimizer.step()
        with torch.no_grad():
            measured = float(objective())
        if not np.isfinite(measured) or not torch.isfinite(Z).all():
            raise RuntimeError(f"Non-finite reference state at epoch {epoch}")
        trace.append({"epoch": epoch, "kl": measured})
        if measured < best:
            best, best_epoch, best_Z, stale = measured, epoch, Z.detach().numpy().copy(), 0
        else:
            stale += 1
        if stale >= patience:
            break
    return best_Z, {
        "device_actual": "cpu", "fallback_to_cpu": False,
        "objective": "sequential_word2vec_then_KL_only",
        "checkpoint_selection": "minimum_full_training_KL_post_update_including_initialization",
        "best_epoch": int(best_epoch), "best_train_loss": best,
        "epoch_losses": trace, "max_epochs": int(max_epochs), "patience": int(patience),
        "learning_rate": float(learning_rate), "weight_decay": float(weight_decay),
        "epochs_completed": len(trace) - 1,
    }
