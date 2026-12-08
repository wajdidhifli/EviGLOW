"""Direct MONDO cosine regression, isolated from the historical GLOW encoder."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from eviglow.encoder import (
    _build_monitoring_batch, compute_memberwise_min_cosine_distance,
    glow_kl_loss, normalize_graph_distances_asym,
)
from eviglow.ontology import ORGANIZATIONAL_ROOTS, collect_ancestors_inclusive


def build_semantic_targets(records, obo):
    """Reuse the Ward input geometry, without clustering or indication labels.

    IDF counts unique concepts; regression weights all unordered mapped disease
    pairs equally. Aliases share targets. Empty nonroot ancestor sets are excluded.
    """
    concepts = sorted({r["mondo_id"] for r in records if r["status"] == "mapped" and r["mondo_id"]})
    ancestors = {m: collect_ancestors_inclusive(m, obo["parents"]) - ORGANIZATIONAL_ROOTS for m in concepts}
    concepts = [m for m in concepts if ancestors[m]]
    if len(concepts) < 2:
        raise ValueError("At least two valid MONDO concepts are required")
    vocab = sorted(set().union(*(ancestors[m] for m in concepts)))
    index = {a: j for j, a in enumerate(vocab)}
    binary = np.zeros((len(concepts), len(vocab)), dtype=np.float64)
    for i, mid in enumerate(concepts):
        binary[i, [index[a] for a in ancestors[mid]]] = 1.
    idf = 1. + np.log((len(concepts) + 1.) / (binary.sum(axis=0) + 1.))
    features = binary * np.sqrt(idf)
    features /= np.linalg.norm(features, axis=1, keepdims=True)
    ci = {m: i for i, m in enumerate(concepts)}
    valid = sorted((r for r in records if r["status"] == "mapped" and r["mondo_id"] in ci), key=lambda r: r["disease_idx"])
    mapped = np.array([r["disease_idx"] for r in valid], dtype=np.int64)
    if len(np.unique(mapped)) != len(mapped) or np.any(mapped < 0):
        raise ValueError("Invalid or duplicate disease indices")
    rows = features[[ci[r["mondo_id"]] for r in valid]]
    similarity = np.clip(rows @ rows.T, 0., 1.)
    return {"mapped_indices": mapped, "similarity": similarity.astype(np.float32),
            "concept_features": features, "idf": idf,
            "metadata": {"concept_order": concepts, "ancestor_vocabulary": vocab,
                         "mapped_diseases": len(mapped), "unordered_pairs": len(mapped)*(len(mapped)-1)//2,
                         "excluded_disease_indices": sorted(r["disease_idx"] for r in records if r["disease_idx"] not in set(mapped)),
                         "pair_weighting": "uniform_unordered_disease_pairs_no_diagonal"}}


def semantic_loss(Z, mapped, target):
    # Signed cosine regression supplies a gradient even when the evidence ReLU
    # would clip a negative cosine to zero. Targets themselves are nonnegative.
    unit = F.normalize(Z[mapped], p=2, dim=1, eps=1e-12)
    cosine = unit @ unit.T
    i, j = torch.triu_indices(len(mapped), len(mapped), offset=1, device=Z.device)
    return ((cosine[i, j] - target[i, j]) ** 2).mean()


def validate_targets(targets, n_nodes):
    mapped = np.asarray(targets["mapped_indices"])
    S = np.asarray(targets["similarity"])
    if (mapped.ndim != 1 or not np.issubdtype(mapped.dtype, np.integer) or len(mapped) < 2
            or len(np.unique(mapped)) != len(mapped) or np.any(mapped < 0) or np.any(mapped >= n_nodes)):
        raise ValueError("Invalid mapped disease indices")
    if (S.shape != (len(mapped), len(mapped)) or not np.isfinite(S).all()
            or np.any(S < 0) or np.any(S > 1) or not np.allclose(S, S.T, atol=1e-7)
            or not np.allclose(np.diag(S), 1., atol=1e-7)):
        raise ValueError("Semantic targets must be a finite symmetric similarity matrix with unit diagonal")


def calibrate_weight(Z_init, mapped, target, old_groups, old_distances, reference_weight=5.):
    """Match the initial full-Z gradient norm of the old weighted KL, once.

    This uses only initialization, ontology and the current training graph. No
    validation labels, embeddings or metrics enter; weight stays frozen afterward.
    """
    if not np.isfinite(reference_weight) or reference_weight < 0:
        raise ValueError("Invalid reference structural weight")
    Z = torch.tensor(Z_init, dtype=torch.float32, requires_grad=True)
    new = semantic_loss(Z, mapped, target)
    gnew = torch.autograd.grad(new, Z)[0]
    old = glow_kl_loss(torch.tensor(normalize_graph_distances_asym(old_distances)),
                       compute_memberwise_min_cosine_distance(Z, [torch.tensor(g) for g in old_groups]))
    gold = torch.autograd.grad(old, Z)[0]
    a, b = float(gold.norm()), float(gnew.norm())
    if not np.isfinite([a, b]).all() or a <= 1e-12 or b <= 1e-12:
        raise ValueError("Cannot calibrate near-zero or non-finite structural gradients")
    weight = float(reference_weight * a / b)
    if not np.isfinite(weight):
        raise ValueError("Non-finite semantic weight")
    return weight, {"reference_weight": float(reference_weight), "initial_unweighted_kl_grad_norm": a,
                    "initial_unweighted_semantic_grad_norm": b, "effective_semantic_weight": weight,
                    "initial_scaled_gradient_norm": float(weight * b),
                    "rule": "match_initial_full_Z_norm_to_reference_weight_times_KL_then_freeze"}


def _sgns(Z, C, batch):
    dot_pos = (Z[batch["u"]] * C[batch["v"]]).sum(-1)
    dot_neg = torch.bmm(C[batch["neg"]], Z[batch["u"]].unsqueeze(-1)).squeeze(-1)
    return -(F.logsigmoid(dot_pos) + F.logsigmoid(-dot_neg).sum(-1)).mean()


def _monitor(Z, C, mapped, target, batch, weight, epoch):
    z, c = Z.detach().clone().requires_grad_(True), C.detach().clone().requires_grad_(True)
    walk = _sgns(z, c, batch)
    gw = torch.autograd.grad(walk, z)[0]
    sem = semantic_loss(z, mapped, target)
    gs = torch.autograd.grad(sem, z)[0] * weight
    nw, ns = float(gw.norm()), float(gs.norm())
    record = {"epoch": int(epoch), "sgns": float(walk.detach()), "semantic_mse": float(sem.detach()),
              "total": float(walk.detach() + weight * sem.detach()),
              "grad_norm_Z_sgns": nw, "grad_norm_Z_semantic": ns,
              "grad_cosine_Z": float((gw*gs).sum()/(gw.norm()*gs.norm())) if nw > 1e-12 and ns > 1e-12 else None}
    if not np.isfinite([record[k] for k in ("sgns", "semantic_mse", "total", "grad_norm_Z_sgns", "grad_norm_Z_semantic")]).all():
        raise RuntimeError("Non-finite fixed monitoring objective")
    return record


def train_semantic_encoder(ws, targets, old_groups, old_distances, *, cfg, seed,
                           reference_weight=5.):
    """CPU-only matched SGNS recipe; selected Z/C come from the same scored state."""
    Z0, C0 = np.asarray(ws["Z_init"]), np.asarray(ws["C_init"])
    if (Z0.ndim != 2 or Z0.shape != C0.shape or not np.isfinite(Z0).all() or not np.isfinite(C0).all()
            or np.any(np.linalg.norm(Z0, axis=1) <= 1e-12)):
        raise ValueError("Warm start must have finite, nonzero node vectors and matching contexts")
    validate_targets(targets, len(Z0))
    mapped = torch.tensor(targets["mapped_indices"], dtype=torch.long)
    target = torch.tensor(targets["similarity"], dtype=torch.float32)
    weight, calibration = calibrate_weight(Z0, mapped, target, old_groups, old_distances, reference_weight)
    epochs, steps, bs = (int(cfg[k]) for k in ("joint_epochs", "steps_per_epoch", "batch_size"))
    monitor_size, negative = int(cfg["monitor_sample_size"]), int(cfg["w2v_negative"])
    if min(epochs, steps, bs, monitor_size, negative) < 1:
        raise ValueError("Positive training and monitoring budgets required")
    centers, contexts, noise = (np.asarray(ws[k]) for k in ("centers", "contexts", "noise"))
    if (centers.ndim != 1 or contexts.shape != centers.shape or len(centers) == 0
            or not np.issubdtype(centers.dtype, np.integer) or not np.issubdtype(contexts.dtype, np.integer)
            or np.any(centers < 0) or np.any(contexts < 0) or np.any(centers >= len(Z0)) or np.any(contexts >= len(Z0))
            or noise.shape != (len(Z0),) or not np.isfinite(noise).all() or np.any(noise < 0)
            or not np.isclose(noise.sum(), 1.)):
        raise ValueError("Invalid cached SGNS training pairs/noise")
    batch = _build_monitoring_batch(centers, contexts, noise, sample_size=monitor_size,
                                   negative=negative, seed=seed+99991, device=torch.device("cpu"))
    torch.manual_seed(seed)
    Z, C = (torch.nn.Parameter(torch.tensor(a, dtype=torch.float32)) for a in (Z0, C0))
    opt = torch.optim.AdamW([Z, C], lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    centers, contexts = torch.tensor(centers, dtype=torch.long), torch.tensor(contexts, dtype=torch.long)
    noise = torch.tensor(noise, dtype=torch.float32)
    bs = min(bs, len(centers))
    steps = max(1, min(steps, (len(centers)+bs-1)//bs))
    checkpoints = {int(e) for e in cfg["monitor_checkpoints"] if 0 <= int(e) < epochs} | {epochs-1}
    trace = [_monitor(Z, C, mapped, target, batch, weight, -1)]
    best = trace[0]
    state = {"Z": Z.detach().numpy().copy(), "C": C.detach().numpy().copy()}
    losses = []
    for epoch in range(epochs):
        sums = np.zeros(3)
        for _ in range(steps):
            opt.zero_grad()
            idx = torch.randint(0, len(centers), (bs,))
            neg = torch.multinomial(noise, bs*negative, replacement=True).view(bs, negative)
            walk = _sgns(Z, C, {"u": centers[idx], "v": contexts[idx], "neg": neg})
            sem = semantic_loss(Z, mapped, target)
            loss = walk + weight * sem
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite semantic encoder loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_([Z, C], float(cfg["grad_clip"]), error_if_nonfinite=True)
            opt.step()
            sums += [float(loss.detach()), float(walk.detach()), float(sem.detach())]
        if not torch.isfinite(Z).all() or not torch.isfinite(C).all() or torch.any(Z.norm(dim=1) <= 1e-12):
            raise RuntimeError("Invalid semantic encoder parameters")
        losses.append({"epoch": epoch, **dict(zip(("total", "sgns", "semantic_mse"), (sums/steps).tolist()))})
        if epoch in checkpoints:
            trace.append(_monitor(Z, C, mapped, target, batch, weight, epoch))
            if trace[-1]["total"] < best["total"]:
                best = trace[-1]
                state = {"Z": Z.detach().numpy().copy(), "C": C.detach().numpy().copy()}
    selected = _monitor(torch.tensor(state["Z"]), torch.tensor(state["C"]), mapped, target, batch, weight, best["epoch"])
    if abs(selected["total"]-best["total"]) > 1e-7:
        raise AssertionError("Returned state differs from selected monitoring objective")
    return state, {"objective": "SGNS_plus_fixed_weight_MONDO_pair_cosine_MSE", "device": "cpu",
                   "calibration": calibration, "best_epoch": best["epoch"], "best_train_loss": best["total"],
                   "checkpoint_selection": "fixed_training_monitor_SGNS_plus_semantic",
                   "eligible_checkpoint_epochs": [-1, *sorted(checkpoints)], "returned_state_monitor": selected,
                   "monitoring_trace": trace, "epoch_losses": losses,
                   "steps_per_epoch": steps, "joint_epochs": epochs, "batch_size": bs,
                   "training_seed": int(seed)}
