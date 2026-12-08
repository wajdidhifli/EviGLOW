"""Joint SGNS + asymmetric member-wise minimum structural alignment encoder."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from gensim.models import Word2Vec
from eviglow.gensim_check import assert_word2vec_backend


def resolve_device(prefer_mps: bool = True) -> tuple[torch.device, dict[str, Any]]:
    """Select MPS when requested and available, otherwise CPU, returning explicit device info."""
    mps_built = bool(torch.backends.mps.is_built())
    mps_avail = bool(torch.backends.mps.is_available())
    if prefer_mps and mps_avail:
        dev = torch.device("mps")
        fallback_reason = None
    else:
        dev = torch.device("cpu")
        fallback_reason = "MPS unavailable" if prefer_mps else "CPU requested"
    info = {
        "selected_device": str(dev),
        "mps_built": mps_built,
        "mps_available": mps_avail,
        "fallback_to_cpu": bool(prefer_mps and dev.type != "mps"),
        "fallback_reason": fallback_reason,
    }
    return dev, info


def warm_start_word2vec(
    walks: list[list[str]],
    n_nodes: int,
    embedding_dim: int = 64,
    window: int = 10,
    negative: int = 5,
    epochs: int = 10,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray]:
    """Train Gensim SGNS warm-start and align Z, C rows strictly by canonical node index 0..N-1."""
    # A valid dot product of -1 was incorrectly treated as a Cython exception in
    # some Gensim binaries. Finite embeddings alone cannot detect that corruption.
    assert_word2vec_backend()
    w2v = Word2Vec(
        walks,
        min_count=1,
        vector_size=embedding_dim,
        window=window,
        sg=1,
        hs=0,
        negative=negative,
        workers=1,
        epochs=epochs,
        seed=seed,
    )

    Z_init = np.empty((n_nodes, embedding_dim), dtype=np.float32)
    C_init = np.empty((n_nodes, embedding_dim), dtype=np.float32)
    for node_idx in range(n_nodes):
        key = str(node_idx)
        if key not in w2v.wv:
            raise KeyError(f"Canonical node {key} missing from Word2Vec vocabulary")
        Z_init[node_idx] = w2v.wv[key]
        vocab_pos = w2v.wv.key_to_index[key]
        C_init[node_idx] = w2v.syn1neg[vocab_pos]
    return Z_init, C_init


def extract_sgns_pairs_and_noise(
    walks: list[list[str]],
    n_nodes: int,
    window: int = 10,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract dynamic-window skip-gram `(center, context)` pairs and unigram^0.75 noise distribution."""
    rng = np.random.default_rng(seed)
    counts = np.zeros(n_nodes, dtype=np.int64)
    centers_list: list[np.ndarray] = []
    contexts_list: list[np.ndarray] = []

    for walk in walks:
        arr = np.fromiter((int(x) for x in walk), dtype=np.int64, count=len(walk))
        np.add.at(counts, arr, 1)
        length = len(arr)
        if length < 2:
            continue
        for pos in range(length):
            win = int(rng.integers(1, window + 1))
            lo = max(0, pos - win)
            hi = min(length, pos + win + 1)
            ctx = np.concatenate([arr[lo:pos], arr[pos + 1 : hi]])
            if len(ctx) > 0:
                centers_list.append(np.full(len(ctx), arr[pos], dtype=np.int64))
                contexts_list.append(ctx)

    if centers_list:
        centers = np.concatenate(centers_list)
        contexts = np.concatenate(contexts_list)
    else:
        centers = np.zeros(0, dtype=np.int64)
        contexts = np.zeros(0, dtype=np.int64)

    noise = np.power(np.maximum(counts.astype(np.float64), 1.0), 0.75)
    noise /= noise.sum()
    return centers, contexts, noise.astype(np.float32)


def normalize_graph_distances_asym(D_np: np.ndarray) -> np.ndarray:
    """Apply GLOW's graph-target normalization: matrix min-max -> matrix sum normalization."""
    D = np.asarray(D_np, dtype=np.float32)
    d_min = float(D.min())
    d_max = float(D.max())
    if d_max > d_min:
        mm = (D - d_min) / (d_max - d_min)
    else:
        mm = np.zeros_like(D, dtype=np.float32)
    s = float(mm.sum())
    if s > 0.0:
        return (mm / s).astype(np.float32)
    return np.full_like(D, 1.0 / D.size, dtype=np.float32)


def compute_memberwise_min_cosine_distance(
    Z: torch.Tensor,
    target_groups: list[torch.Tensor],
) -> torch.Tensor:
    """Compute member-wise minimum cosine distance d_emb(v, G_h) = min_{u in G_h} clamp(1 - cos(z_v, z_u), 1e-8).

    For singleton groups G_h = [l_h], recovers individual-landmark alignment identically.
    """
    norms = Z.norm(p=2, dim=1, keepdim=True).clamp(min=1e-12)
    Z_norm = Z / norms

    all_targets = torch.unique(torch.cat(target_groups))
    # Map target global node IDs into local column indices of Z_target
    max_id = int(all_targets.max().item()) + 1
    remap = torch.empty(max_id, dtype=torch.long, device=Z.device)
    remap[all_targets] = torch.arange(len(all_targets), dtype=torch.long, device=Z.device)

    Z_t = Z_norm[all_targets]
    cos_mat = Z_norm @ Z_t.T
    d_all = torch.clamp(1.0 - cos_mat, min=1e-8, max=2.0)

    cols = [d_all[:, remap[g]].min(dim=1).values for g in target_groups]
    return torch.stack(cols, dim=1)


def glow_kl_loss(p_target: torch.Tensor, d_emb: torch.Tensor, epsilon: float = 1e-10) -> torch.Tensor:
    """Asymmetric GLOW KL(p || q) with sum-only normalization on d_emb and epsilon smoothing."""
    q = d_emb / d_emb.sum().clamp(min=1e-12)
    p_s = p_target + epsilon
    q_s = q + epsilon
    p_s = p_s / p_s.sum()
    q_s = q_s / q_s.sum()
    return F.kl_div(torch.log(q_s), p_s, reduction="sum")


def prepare_sgns_warm_start(
    walks: list[list[str]],
    n_nodes: int,
    *,
    embedding_dim: int = 64,
    window: int = 10,
    negative: int = 5,
    w2v_epochs: int = 10,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compute common Gensim SGNS warm start (Z_init, C_init) and dynamic-window SGNS pairs."""
    Z_init, C_init = warm_start_word2vec(
        walks,
        n_nodes=n_nodes,
        embedding_dim=embedding_dim,
        window=window,
        negative=negative,
        epochs=w2v_epochs,
        seed=seed,
    )
    centers_np, contexts_np, noise_np = extract_sgns_pairs_and_noise(
        walks, n_nodes=n_nodes, window=window, seed=seed
    )
    return {
        "Z_init": Z_init,
        "C_init": C_init,
        "centers": centers_np,
        "contexts": contexts_np,
        "noise": noise_np,
    }


def _build_monitoring_batch(
    centers_np: np.ndarray,
    contexts_np: np.ndarray,
    noise_np: np.ndarray,
    *,
    sample_size: int,
    negative: int,
    seed: int,
    device: torch.device,
) -> dict[str, torch.Tensor] | None:
    """Draw one fixed, isolated training-only monitoring batch (u, v, neg) independent of PyTorch RNG."""
    n_pairs = len(centers_np)
    if n_pairs == 0 or sample_size <= 0:
        return None
    rng = np.random.default_rng(seed)
    m = min(int(sample_size), n_pairs)
    if m == n_pairs:
        idx = np.arange(n_pairs, dtype=np.int64)
    else:
        idx = rng.choice(n_pairs, size=m, replace=False)
    p64 = np.asarray(noise_np, dtype=np.float64)
    p64 = p64 / p64.sum()
    neg = rng.choice(len(p64), size=(m, negative), replace=True, p=p64)
    return {
        "u": torch.tensor(centers_np[idx], dtype=torch.long, device=device),
        "v": torch.tensor(contexts_np[idx], dtype=torch.long, device=device),
        "neg": torch.tensor(neg, dtype=torch.long, device=device),
    }


def _evaluate_monitoring_checkpoint(
    Z: torch.Tensor,
    C: torch.Tensor,
    Z_init_cpu: torch.Tensor,
    Z_init_norm_cpu: torch.Tensor,
    groups_cpu: list[torch.Tensor],
    p_target_cpu: torch.Tensor,
    mon_batch_cpu: dict[str, torch.Tensor] | None,
    *,
    lambda_struct: float,
    checkpoint_label: str,
    epoch_idx: int,
) -> dict[str, Any]:
    """Measure fixed-batch SGNS/KL losses, pre-clipping Z gradient norms & cosine, and Z shift.

    Evaluates strictly on detached CPU float32 clones so monitoring never perturbs live
    device parameters, optimizer state, or MPS autograd/allocator buffers.
    """
    if Z.device.type == "mps":
        torch.mps.synchronize()

    Z_eval = Z.detach().to(device="cpu", dtype=torch.float32, copy=True).requires_grad_(True)
    C_eval = C.detach().to(device="cpu", dtype=torch.float32, copy=True).requires_grad_(True)

    if mon_batch_cpu is not None:
        dot_pos = (Z_eval[mon_batch_cpu["u"]] * C_eval[mon_batch_cpu["v"]]).sum(dim=-1)
        dot_neg = torch.bmm(C_eval[mon_batch_cpu["neg"]], Z_eval[mon_batch_cpu["u"]].unsqueeze(-1)).squeeze(-1)
        l_sgns_mon = -(F.logsigmoid(dot_pos) + F.logsigmoid(-dot_neg).sum(dim=-1)).mean()
        g_sgns = torch.autograd.grad(l_sgns_mon, Z_eval, retain_graph=False)[0].detach().clone()
        sgns_loss_val = float(l_sgns_mon.detach())
        norm_sgns_t = g_sgns.norm(p=2)
        norm_sgns = float(norm_sgns_t)
    else:
        g_sgns = torch.zeros_like(Z_eval.detach())
        sgns_loss_val = 0.0
        norm_sgns_t = torch.zeros((), dtype=torch.float32)
        norm_sgns = 0.0

    lam = float(lambda_struct)
    if lam == 0.0:
        with torch.no_grad():
            d_emb_mon = compute_memberwise_min_cosine_distance(Z_eval, groups_cpu)
            struct_kl_val = float(glow_kl_loss(p_target_cpu, d_emb_mon))
        scaled_struct_val = 0.0
        norm_struct = 0.0
        grad_cosine: float | None = None
        grad_ratio: float | None = 0.0 if norm_sgns > 1e-12 else None
    else:
        d_emb_mon = compute_memberwise_min_cosine_distance(Z_eval, groups_cpu)
        l_kl_mon = glow_kl_loss(p_target_cpu, d_emb_mon)
        l_scaled_mon = lam * l_kl_mon
        g_struct = torch.autograd.grad(l_scaled_mon, Z_eval, retain_graph=False)[0].detach().clone()
        struct_kl_val = float(l_kl_mon.detach())
        scaled_struct_val = float(l_scaled_mon.detach())
        norm_struct_t = g_struct.norm(p=2)
        norm_struct = float(norm_struct_t)
        if norm_sgns > 1e-12 and norm_struct > 1e-12:
            grad_cosine = float(((g_sgns * g_struct).sum() / (norm_sgns_t * norm_struct_t)))
        else:
            grad_cosine = None
        grad_ratio = float(norm_struct / norm_sgns) if norm_sgns > 1e-12 else None

    with torch.no_grad():
        Z_det = Z_eval.detach()
        diff = Z_det - Z_init_cpu
        rms_l2_shift = float(torch.sqrt((diff * diff).mean()))
        rel_fro_shift = float(diff.norm(p=2) / Z_init_cpu.norm(p=2).clamp(min=1e-12))
        Z_n = Z_det / Z_det.norm(p=2, dim=1, keepdim=True).clamp(min=1e-12)
        one_minus_cos = 1.0 - (Z_n * Z_init_norm_cpu).sum(dim=1)
        mean_cos_shift = float(one_minus_cos.mean())
        max_cos_shift = float(one_minus_cos.max())

    return {
        "checkpoint": checkpoint_label,
        "epoch": int(epoch_idx),
        "sgns_loss_mon": sgns_loss_val,
        "struct_kl_mon": struct_kl_val,
        "scaled_struct_loss_mon": scaled_struct_val,
        "grad_norm_Z_sgns": norm_sgns,
        "grad_norm_Z_struct": norm_struct,
        "grad_ratio_struct_to_sgns": grad_ratio,
        "grad_cosine_Z": grad_cosine,
        "rms_l2_shift_from_init": rms_l2_shift,
        "rel_fro_shift_from_init": rel_fro_shift,
        "mean_one_minus_cos_from_init": mean_cos_shift,
        "max_one_minus_cos_from_init": max_cos_shift,
    }


def train_joint_encoder(
    walks: list[list[str]],
    n_nodes: int,
    target_groups: list[np.ndarray],
    D_graph_np: np.ndarray,
    *,
    embedding_dim: int = 64,
    window: int = 10,
    negative: int = 5,
    w2v_epochs: int = 10,
    joint_epochs: int = 25,
    steps_per_epoch: int = 32,
    batch_size: int = 4096,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    lambda_struct: float = 5.0,
    grad_clip: float = 5.0,
    seed: int = 2026,
    prefer_mps: bool = True,
    precomputed_warm_start: dict[str, Any] | None = None,
    monitor_checkpoints: tuple[int, ...] = (0, 4, 9, 14, 19, 24),
    monitor_sample_size: int = 16384,
    monitor_seed: int | None = None,
    selected_state: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Warm-start with Word2Vec and optimize joint SGNS + lambda_struct * KL(p_struct || q_emb)."""
    if joint_epochs < 1 or steps_per_epoch < 1 or batch_size < 1:
        raise ValueError("Epochs, steps, and batch size must be positive")
    if monitor_sample_size < 1:
        raise ValueError("A positive fixed monitoring sample is required for checkpoint selection")
    if not np.isfinite(lambda_struct) or lambda_struct < 0:
        raise ValueError("lambda_struct must be finite and nonnegative")
    device, dev_info = resolve_device(prefer_mps=prefer_mps)

    if precomputed_warm_start is None:
        ws = prepare_sgns_warm_start(
            walks,
            n_nodes=n_nodes,
            embedding_dim=embedding_dim,
            window=window,
            negative=negative,
            w2v_epochs=w2v_epochs,
            seed=seed,
        )
    else:
        ws = precomputed_warm_start

    Z_init = ws["Z_init"]
    C_init = ws["C_init"]
    centers_np = ws["centers"]
    contexts_np = ws["contexts"]
    noise_np = ws["noise"]

    p_target_np = normalize_graph_distances_asym(D_graph_np)

    # Set PyTorch RNG seeds
    torch.manual_seed(seed)
    if device.type == "mps":
        torch.mps.manual_seed(seed)

    Z = torch.nn.Parameter(torch.tensor(Z_init, dtype=torch.float32, device=device))
    C = torch.nn.Parameter(torch.tensor(C_init, dtype=torch.float32, device=device))
    p_target = torch.tensor(p_target_np, dtype=torch.float32, device=device)
    noise_t = torch.tensor(noise_np, dtype=torch.float32, device=device)
    groups_t = [torch.tensor(g, dtype=torch.long, device=device) for g in target_groups]

    cpu_dev = torch.device("cpu")
    Z_init_cpu = torch.tensor(Z_init, dtype=torch.float32, device=cpu_dev)
    Z_init_norm_cpu = Z_init_cpu / Z_init_cpu.norm(p=2, dim=1, keepdim=True).clamp(min=1e-12)
    p_target_cpu = torch.tensor(p_target_np, dtype=torch.float32, device=cpu_dev)
    groups_cpu = [torch.tensor(g, dtype=torch.long, device=cpu_dev) for g in target_groups]

    mon_batch_cpu = _build_monitoring_batch(
        centers_np,
        contexts_np,
        noise_np,
        sample_size=monitor_sample_size,
        negative=negative,
        seed=(seed + 99991) if monitor_seed is None else int(monitor_seed),
        device=cpu_dev,
    )

    n_pairs = len(centers_np)
    has_pairs = n_pairs > 0
    if has_pairs:
        centers_t = torch.tensor(centers_np, dtype=torch.long, device=device)
        contexts_t = torch.tensor(contexts_np, dtype=torch.long, device=device)

    optimizer = torch.optim.AdamW([Z, C], lr=lr, weight_decay=weight_decay)

    best_loss = float("inf")
    best_epoch = -1
    best_Z = Z.detach().cpu().numpy().copy()
    best_C = C.detach().cpu().numpy().copy()
    epoch_losses: list[dict[str, float]] = []
    monitoring_trace: list[dict[str, Any]] = []

    # Always compare the initial state and the final state, even for short smoke runs.
    mon_set = {int(e) for e in monitor_checkpoints if 0 <= e < joint_epochs} | {joint_epochs - 1}
    if monitor_sample_size > 0:
        monitoring_trace.append(
            _evaluate_monitoring_checkpoint(
                Z,
                C,
                Z_init_cpu,
                Z_init_norm_cpu,
                groups_cpu,
                p_target_cpu,
                mon_batch_cpu,
                lambda_struct=lambda_struct,
                checkpoint_label="init",
                epoch_idx=-1,
            )
        )
        best_loss = monitoring_trace[-1]["sgns_loss_mon"] + float(lambda_struct) * monitoring_trace[-1]["struct_kl_mon"]
        if not np.isfinite(best_loss):
            raise RuntimeError("Non-finite initial monitoring objective")

    effective_bs = min(batch_size, n_pairs) if has_pairs else 0
    n_steps = max(1, min(steps_per_epoch, max(1, (n_pairs + max(1, effective_bs) - 1) // max(1, effective_bs)))) if has_pairs else 1

    # Verify actual tensor placement before training loop
    actual_device = str(Z.device)
    lam_val = float(lambda_struct)

    for epoch in range(joint_epochs):
        tot_sum = 0.0
        sgns_sum = 0.0
        kl_sum = 0.0

        for _ in range(n_steps):
            optimizer.zero_grad()
            if has_pairs:
                idx = torch.randint(0, n_pairs, (effective_bs,), device=device)
                u = centers_t[idx]
                v = contexts_t[idx]
                neg = torch.multinomial(noise_t, effective_bs * negative, replacement=True).view(effective_bs, negative)
                dot_pos = (Z[u] * C[v]).sum(dim=-1)
                dot_neg = torch.bmm(C[neg], Z[u].unsqueeze(-1)).squeeze(-1)
                l_sgns = -(F.logsigmoid(dot_pos) + F.logsigmoid(-dot_neg).sum(dim=-1)).mean()
            else:
                l_sgns = torch.zeros((), dtype=torch.float32, device=device)

            if lam_val == 0.0:
                loss = l_sgns
                kl_step_val = 0.0
            else:
                d_emb = compute_memberwise_min_cosine_distance(Z, groups_t)
                l_struct = glow_kl_loss(p_target, d_emb)
                loss = l_sgns + lam_val * l_struct
                kl_step_val = float(l_struct.detach().cpu())

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss encountered at epoch {epoch}")

            if has_pairs or lam_val > 0:
                loss.backward()
                torch.nn.utils.clip_grad_norm_([Z, C], grad_clip, error_if_nonfinite=True)
                optimizer.step()

            tot_sum += float(loss.detach().cpu())
            sgns_sum += float(l_sgns.detach().cpu())
            kl_sum += kl_step_val

        if device.type == "mps":
            torch.mps.synchronize()
        if not (torch.isfinite(Z).all() and torch.isfinite(C).all()):
            raise RuntimeError(f"Non-finite encoder parameters after epoch {epoch}")

        mean_tot = tot_sum / n_steps
        mean_sgns = sgns_sum / n_steps
        mean_kl = kl_sum / n_steps
        epoch_losses.append({
            "epoch": epoch,
            "total": mean_tot,
            "sgns": mean_sgns,
            "kl": mean_kl,
            "scaled_kl": lam_val * mean_kl,
        })
        if epoch in mon_set and monitor_sample_size > 0:
            monitoring_trace.append(
                _evaluate_monitoring_checkpoint(
                    Z,
                    C,
                    Z_init_cpu,
                    Z_init_norm_cpu,
                    groups_cpu,
                    p_target_cpu,
                    mon_batch_cpu,
                    lambda_struct=lambda_struct,
                    checkpoint_label=f"epoch_{epoch}",
                    epoch_idx=epoch,
                )
            )
            # Score and save the SAME parameter state on a fixed training-only sample.
            # Changing minibatch losses above are diagnostics, never checkpoint criteria.
            record = monitoring_trace[-1]
            monitor_loss = record["sgns_loss_mon"] + lam_val * record["struct_kl_mon"]
            if not np.isfinite(monitor_loss):
                raise RuntimeError(f"Non-finite monitoring objective after epoch {epoch}")
            if monitor_loss < best_loss:
                best_loss = monitor_loss
                best_epoch = epoch
                best_Z = Z.detach().cpu().numpy().copy()
                best_C = C.detach().cpu().numpy().copy()

    if not (np.isfinite(best_Z).all() and np.isfinite(best_C).all()):
        raise RuntimeError("Trained embeddings contain non-finite values")

    if monitor_sample_size > 0:
        Zb_p = torch.tensor(best_Z, dtype=torch.float32, device=cpu_dev)
        Cb_p = torch.tensor(best_C, dtype=torch.float32, device=cpu_dev)
        monitoring_trace.append(
            _evaluate_monitoring_checkpoint(
                Zb_p,
                Cb_p,
                Z_init_cpu,
                Z_init_norm_cpu,
                groups_cpu,
                p_target_cpu,
                mon_batch_cpu,
                lambda_struct=lambda_struct,
                checkpoint_label="returned_best_ckpt",
                epoch_idx=best_epoch,
            )
        )

    info = {
        "device_requested": "mps" if prefer_mps else "cpu",
        "device_actual": actual_device,
        **dev_info,
        "embedding_dim": int(embedding_dim),
        "n_nodes": int(n_nodes),
        "n_groups_or_landmarks": int(len(target_groups)),
        "n_sgns_pairs_extracted": int(n_pairs),
        "joint_epochs": int(joint_epochs),
        "steps_per_epoch": int(n_steps),
        "batch_size": int(effective_bs),
        "lambda_struct": lam_val,
        "best_epoch": int(best_epoch),
        "best_train_loss": float(best_loss),
        "checkpoint_selection": "fixed_training_monitor_sgns_plus_lambda_kl",
        "eligible_checkpoint_epochs": [-1, *sorted(mon_set)],
        "initial_epoch_loss": epoch_losses[0],
        "final_epoch_loss": epoch_losses[-1],
        "epoch_losses": epoch_losses,
        "monitoring_trace": monitoring_trace,
        "monitoring_sample_size": int(min(monitor_sample_size, n_pairs)) if monitor_sample_size > 0 else 0,
    }
    if selected_state is not None:
        selected_state.update(Z=best_Z.copy(), C=best_C.copy())
    return best_Z, info
