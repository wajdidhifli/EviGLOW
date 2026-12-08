"""Stage 3A isolated trainer: fixed gamma and optional ongoing landmark penalty.

Forked from the frozen Stage 2A kernel; differential tests require exact reproduction.
"""

import numpy as np
import torch
import torch.nn.functional as F

from eviglow.encoder import (_build_monitoring_batch, compute_memberwise_min_cosine_distance,
                             glow_kl_loss, normalize_graph_distances_asym)
from eviglow.semantic_encoder import _sgns


def reference_index(n_diseases, n_drugs, reference):
    reference = np.asarray(reference)
    if (reference.ndim != 2 or reference.shape[1] != 2 or not np.issubdtype(reference.dtype, np.integer)
            or np.any(reference < 0) or np.any(reference[:, 0] >= n_diseases) or np.any(reference[:, 1] >= n_drugs)):
        raise ValueError("Invalid support indication indices")
    Y = np.zeros((n_diseases, n_drugs), bool); Y[tuple(reference.T)] = True
    def padded(rows):
        lists = [np.flatnonzero(row) for row in rows]
        table = np.full((len(rows), max(1, max(map(len, lists), default=0))), -1, dtype=np.int64)
        for i, neighbors in enumerate(lists):
            table[i, :len(neighbors)] = neighbors
        return torch.tensor(table, dtype=torch.long)
    return {"n_diseases": int(n_diseases), "n_drugs": int(n_drugs),
            "diseases_by_drug": padded(Y.T), "drugs_by_disease": padded(Y)}


def kernels(Z, index):
    unit = F.normalize(Z, p=2, dim=1, eps=1e-12); nd = index["n_diseases"]
    return (unit[:nd] @ unit[:nd].T).clamp(0, 1), (unit[nd:] @ unit[nd:].T).clamp(0, 1)


def features(Z, index, queries, *, precomputed=None):
    if queries.ndim != 2 or queries.shape[1] != 2 or queries.dtype != torch.long:
        raise ValueError("Long disease/drug query pairs required")
    if (torch.any(queries < 0) or torch.any(queries[:, 0] >= index["n_diseases"])
            or torch.any(queries[:, 1] >= index["n_drugs"])):
        raise ValueError("Query indices out of bounds")
    D, R = kernels(Z, index) if precomputed is None else precomputed
    d, r = queries.T
    def top_mean(matrix, candidates, query):
        valid = (candidates >= 0) & (candidates != query[:, None])
        values = matrix[query[:, None], candidates.clamp(min=0)].masked_fill(~valid, -1.)
        selected = torch.sort(values, dim=1, descending=True, stable=True).values[:, :3]
        kept = selected >= 0
        score = torch.where(kept, selected, 0.).sum(1)/kept.sum(1).clamp(min=1)
        return score, valid.any(1)
    ed, has_d = top_mean(D, index["diseases_by_drug"][r], d)
    er, has_r = top_mean(R, index["drugs_by_disease"][d], r)
    active = has_d.to(Z.dtype)+has_r.to(Z.dtype)
    scale = torch.where(active > 0, 2./active.clamp(min=1), 0.)
    return torch.stack((ed*scale, er*scale), dim=1)


def supervised(Z, theta, index, pairs, labels, penalty):
    logits = theta[0]+features(Z, index, pairs) @ theta[1:]
    bce = F.binary_cross_entropy_with_logits(logits, labels)
    return bce + .5*penalty*theta[1:].square().sum()


def regularizer(Z, C, walk_batch, groups, target, landmark_weight=5.):
    walk = _sgns(Z, C, walk_batch)
    kl = glow_kl_loss(target, compute_memberwise_min_cosine_distance(Z, groups))
    return walk+landmark_weight*kl, walk, kl


def calibrate(Z, C, theta, index, pairs, labels, walk_batch, groups, target, penalty, ratio=.1):
    z = Z.detach().clone().requires_grad_(True)
    task = supervised(z, theta.detach(), index, pairs, labels, penalty)
    gt = torch.autograd.grad(task, z)[0]
    reg, _, _ = regularizer(z, C.detach(), walk_batch, groups, target)
    gr = torch.autograd.grad(reg, z)[0]
    nt, nr = float(gt.norm()), float(gr.norm())
    if not np.isfinite([nt, nr]).all() or min(nt, nr) <= 1e-12 or not np.isfinite(ratio) or ratio < 0:
        raise ValueError("Cannot calibrate zero/nonfinite task or support gradients")
    gamma = float(ratio*nt/nr)
    return gamma, {"gamma": gamma, "initial_task_Z_grad_norm": nt, "initial_regularizer_Z_grad_norm": nr,
                   "initial_scaled_regularizer_Z_grad_norm": gamma*nr, "declared_norm_ratio": float(ratio),
                   "rule": "fixed_initial_training_only_norm_ratio"}


def _monitor(Z, C, theta, index, pairs, labels, walk_batch, groups, target, gamma, penalty, epoch, chunk=4096, landmark_weight=5.):
    with torch.no_grad():
        total_bce = 0.; K = kernels(Z, index)
        for start in range(0, len(pairs), chunk):
            p, y = pairs[start:start+chunk], labels[start:start+chunk]
            logits = theta[0]+features(Z, index, p, precomputed=K) @ theta[1:]
            total_bce += float(F.binary_cross_entropy_with_logits(logits, y, reduction="sum"))
        bce = total_bce/len(pairs)
        head_penalty = float(.5*penalty*theta[1:].square().sum())
        reg, walk, kl = regularizer(Z, C, walk_batch, groups, target, landmark_weight)
        result = {"epoch": int(epoch), "query_bce": bce, "head_penalty": head_penalty,
                  "sgns": float(walk), "landmark_kl": float(kl), "scaled_support_regularizer": float(gamma*reg),
                  "total": bce+head_penalty+float(gamma*reg)}
        if not np.isfinite(list(result.values())).all():
            raise RuntimeError("Non-finite task checkpoint monitor")
        return result


def train(initial, frozen_head, references, query_pairs, query_labels, ws, groups, D_graph, *, n_diseases, cfg, seed, fixed_calibration, landmark_weight=0.):
    """No validation inputs accepted. Query labels intentionally train parameters."""
    Z0, C0 = np.asarray(initial["Z"]), np.asarray(initial["C"])
    if (Z0.ndim != 2 or C0.shape != Z0.shape or not np.isfinite(Z0).all() or not np.isfinite(C0).all()
            or np.any(np.linalg.norm(Z0, axis=1) <= 1e-12)):
        raise ValueError("Finite matched cached Z/C required")
    if set(map(tuple, references)).intersection(map(tuple, query_pairs)):
        raise ValueError("Supervised query pairs must be absent from support references")
    if len(query_pairs) != len(query_labels) or not np.isin(query_labels, (0, 1)).all() or len(np.unique(query_labels)) != 2:
        raise ValueError("Both query label classes required")
    epochs, steps, bs, neg = (int(cfg[k]) for k in ("joint_epochs", "steps_per_epoch", "batch_size", "w2v_negative"))
    if min(epochs, steps, bs, neg, int(cfg["monitor_sample_size"])) < 1:
        raise ValueError("Positive fixed budgets required")
    index = reference_index(n_diseases, len(Z0)-n_diseases, references)
    pairs, labels = torch.tensor(query_pairs, dtype=torch.long), torch.tensor(query_labels, dtype=torch.float32)
    penalty = float(cfg["evidence_head_lambda"])
    theta0 = np.array([frozen_head["b"], frozen_head["alpha"], frozen_head["beta"]], dtype=np.float32)
    if not np.isfinite(theta0).all() or np.any(theta0[1:] < 0) or penalty < 0:
        raise ValueError("Finite nonnegative initial head and penalty required")
    torch.manual_seed(seed)
    Z, C, theta = (torch.nn.Parameter(torch.tensor(a, dtype=torch.float32)) for a in (Z0, C0, theta0))
    group_t = [torch.tensor(g, dtype=torch.long) for g in groups]
    p_target = torch.tensor(normalize_graph_distances_asym(D_graph))
    if p_target.shape != (len(Z0), len(group_t)):
        raise ValueError("Support-only structural target dimensions differ")
    centers, contexts, noise = (np.asarray(ws[k]) for k in ("centers", "contexts", "noise"))
    if (centers.ndim != 1 or contexts.shape != centers.shape or len(centers) == 0 or noise.shape != (len(Z0),)
            or not np.isfinite(noise).all() or np.any(noise < 0) or not np.isclose(noise.sum(), 1.)
            or not np.issubdtype(centers.dtype, np.integer) or not np.issubdtype(contexts.dtype, np.integer)
            or np.any(centers < 0) or np.any(contexts < 0) or np.any(centers >= len(Z0)) or np.any(contexts >= len(Z0))):
        raise ValueError("Invalid support SGNS cache")
    walk_monitor = _build_monitoring_batch(centers, contexts, noise, sample_size=int(cfg["monitor_sample_size"]),
                                          negative=neg, seed=seed+99991, device=torch.device("cpu"))
    rng = np.random.default_rng(seed+88881)
    monitor_ids = rng.choice(len(pairs), size=min(int(cfg["monitor_sample_size"]), len(pairs)), replace=False)
    if landmark_weight not in (0., 5.):
        raise ValueError("Only prespecified KL weights zero and five permitted")
    calibration = dict(fixed_calibration)
    gamma = float(calibration["gamma"])
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("Positive finite inherited gamma required")
    opt = torch.optim.AdamW([{"params": [Z, C], "weight_decay": float(cfg["weight_decay"])},
                            {"params": [theta], "weight_decay": 0.}], lr=float(cfg["lr"]))
    centers, contexts = torch.tensor(centers, dtype=torch.long), torch.tensor(contexts, dtype=torch.long)
    noise = torch.tensor(noise, dtype=torch.float32)
    # Independent query RNG preserves the original trainer's SGNS draw stream.
    walk_rng = torch.Generator().manual_seed(seed)
    query_rng = torch.Generator().manual_seed(seed+70771)
    query_bs, walk_bs = min(bs, len(pairs)), min(bs, len(centers))
    steps = max(1, min(steps, (len(centers)+walk_bs-1)//walk_bs))
    checkpoints = {int(e) for e in cfg["monitor_checkpoints"] if 0 <= int(e) < epochs} | {epochs-1}
    def observe(epoch):
        return _monitor(Z, C, theta, index, pairs, labels, walk_monitor, group_t, p_target, gamma, penalty, epoch, landmark_weight=landmark_weight)
    def state():
        return {"Z": Z.detach().numpy().copy(), "C": C.detach().numpy().copy(), "theta": theta.detach().numpy().copy()}
    trace = [observe(-1)]; best = trace[0]; selected = state(); losses = []
    for epoch in range(epochs):
        sums = np.zeros(3)
        for _ in range(steps):
            opt.zero_grad()
            q = torch.randint(0, len(pairs), (query_bs,), generator=query_rng)
            task = supervised(Z, theta, index, pairs[q], labels[q], penalty)
            w = torch.randint(0, len(centers), (walk_bs,), generator=walk_rng)
            negatives = torch.multinomial(noise, walk_bs*neg, replacement=True, generator=walk_rng).view(walk_bs, neg)
            reg, _, _ = regularizer(Z, C, {"u": centers[w], "v": contexts[w], "neg": negatives}, group_t, p_target, landmark_weight)
            loss = task+gamma*reg
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite task-training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_([Z, C, theta], float(cfg["grad_clip"]), error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                theta[1:].clamp_(min=0)
            sums += [float(loss.detach()), float(task.detach()), float(reg.detach())]
        if (not all(torch.isfinite(a).all() for a in (Z, C, theta)) or torch.any(Z.norm(dim=1) <= 1e-12)):
            raise RuntimeError("Invalid fine-tuned state")
        losses.append({"epoch": epoch, **dict(zip(("total", "task", "unscaled_regularizer"), (sums/steps).tolist()))})
        if epoch in checkpoints:
            trace.append(observe(epoch))
            if trace[-1]["total"] < best["total"]:
                best, selected = trace[-1], state()
    returned = _monitor(torch.tensor(selected["Z"]), torch.tensor(selected["C"]), torch.tensor(selected["theta"]),
                        index, pairs, labels, walk_monitor, group_t, p_target, gamma, penalty, best["epoch"], landmark_weight=landmark_weight)
    if abs(returned["total"]-best["total"]) > 1e-7:
        raise AssertionError("Returned Z/C/head differ from selected state")
    return selected, {"seed": int(seed), "objective": "BCE_Q_plus_head_L2_plus_gamma_SGNS_plus_weighted_landmark_KL_S",
                      "landmark_weight": landmark_weight, "gamma_source": "verified_stage2a_fixed",
                      "calibration": calibration, "best_epoch": best["epoch"], "best_training_objective": best["total"],
                      "eligible_checkpoint_epochs": [-1, *sorted(checkpoints)], "monitoring_trace": trace,
                      "returned_state_monitor": returned, "epoch_losses": losses,
                      "query_pairs": len(pairs), "query_positives": int(labels.sum()), "support_positives": len(references),
                      "relative_Z_shift": float(np.linalg.norm(selected["Z"]-Z0)/max(np.linalg.norm(Z0), 1e-12)),
                      "joint_epochs": epochs, "steps_per_epoch": steps, "new_word2vec_fits": 0}
