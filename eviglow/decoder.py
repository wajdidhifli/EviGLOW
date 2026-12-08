"""Calibrated Multi-Hop Dual-Scale EviGLOW (v5): Top-3 + Normalized Support Density + 3-Hop Motif + Regularized GLOW Bridge.

Preserves v2's fixed-budget 3-episode 1:99 empirical BCE + SGNS schedule (zero cross-fold drift),
supports Fdataset/Cdataset/LRSSL via cached Table A/Cross-Dataset initializations, refreshes GLOW
landmark diffusion without permuting landmark slots at test inference, and provides exact additive
local, 3-hop motif, GLOW reference-anchor, and propensity explanations.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

from eviglow import cross_dataset as cd
from eviglow import task_study as legacy
from eviglow.availability_head import fit_head
from eviglow.bnnr_full import full_ranking_metrics
from eviglow.bnnr_smoke import ranking_diagnostics
from eviglow.checkpoints import StageStore, atomic_json, file_hash
from eviglow.encoder import _build_monitoring_batch
from eviglow.heads import compute_evidence_features
from eviglow.metrics import compute_nguyen_full_matrix_metrics
from eviglow.provenance import (
    BenchmarkDataset,
    build_table_a_splits,
    collect_reproducibility_metadata,
    extract_fold_pairs,
    load_benchmark_dataset,
)
from eviglow.semantic_encoder import _sgns
from eviglow.table_a import fold_seed_schedule
from eviglow.task_evidence import kernels as top3_kernels, reference_index
from eviglow.task_pipeline import PARENT as FDATASET_PARENT, episode_partitions, mean_logits
from eviglow.similarity import clean_similarity_matrix

DEFAULT_OUTPUT = Path("artifacts/v5_fdataset_oof")


def build_dense_diffusion_glow_prior(
    n_diseases: int,
    n_drugs: int,
    support_pos: np.ndarray,
    disease_sim: np.ndarray,
    drug_sim: np.ndarray,
    *,
    num_anchors: int = 256,
    sim_power: float = 6.0,
    alpha_ppr: float = 0.35,
    n_steps: int = 3,
    fixed_landmarks: list[int] | None = None,
) -> tuple[np.ndarray, list[int]]:
    """Compute sharp Personalized PageRank diffusion profiles T_diff across fixed GLOW landmarks.

    Passing `fixed_landmarks` keeps landmark column slots invariant when refreshing diffusion profiles
    from episode support edges to complete outer training edges.
    """
    S_dd_raw = clean_similarity_matrix(disease_sim).astype(np.float64)
    S_rr_raw = clean_similarity_matrix(drug_sim).astype(np.float64)
    S_dd = np.power(S_dd_raw, float(sim_power))
    S_rr = np.power(S_rr_raw, float(sim_power))
    Y = np.zeros((n_diseases, n_drugs), dtype=np.float64)
    if len(support_pos) > 0:
        Y[support_pos[:, 0], support_pos[:, 1]] = 1.0

    A = np.block([[S_dd, Y], [Y.T, S_rr]])
    row_sum = A.sum(axis=1, keepdims=True)
    isolated = row_sum[:, 0] <= 1e-12
    P = np.divide(A, np.maximum(row_sum, 1e-12))
    if np.any(isolated):
        P[isolated, isolated] = 1.0

    n_total = n_diseases + n_drugs
    if fixed_landmarks is None:
        n_dis_anc = min(num_anchors // 2, n_diseases)
        n_drg_anc = min(num_anchors - n_dis_anc, n_drugs)

        def _select_dense_landmarks(sim_mat: np.ndarray, degs: np.ndarray, k: int, offset: int) -> list[int]:
            if k <= 0:
                return []
            first = int(np.argmax(degs))
            chosen = [first]
            min_dist = 1.0 - np.clip(sim_mat[first], 0.0, 1.0)
            while len(chosen) < k:
                cand = min_dist.copy()
                cand[chosen] = -1.0
                nxt = int(np.argmax(cand))
                chosen.append(nxt)
                min_dist = np.minimum(min_dist, 1.0 - np.clip(sim_mat[nxt], 0.0, 1.0))
            return [offset + idx for idx in chosen]

        landmarks = _select_dense_landmarks(S_dd, Y.sum(axis=1), n_dis_anc, 0) + _select_dense_landmarks(
            S_rr, Y.sum(axis=0), n_drg_anc, n_diseases
        )
    else:
        landmarks = [int(x) for x in fixed_landmarks]
        if len(landmarks) == 0 or any(x < 0 or x >= n_total for x in landmarks):
            raise ValueError("Invalid fixed_landmarks indices")

    H = len(landmarks)
    E = np.zeros((n_total, H), dtype=np.float64)
    for h, node_idx in enumerate(landmarks):
        E[node_idx, h] = 1.0
    X = E.copy()
    for _ in range(n_steps):
        X = (1.0 - alpha_ppr) * (P @ X) + alpha_ppr * E

    X = np.clip(X, 1e-8, None)
    X /= X.sum(axis=1, keepdims=True)
    return X.astype(np.float32), landmarks


def fast_top3_features(
    Z: torch.Tensor,
    index: dict[str, Any],
    queries: torch.Tensor,
    *,
    precomputed: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Exact R1a top-3 local disease and drug similarity evidence using topk."""
    D, R = top3_kernels(Z, index) if precomputed is None else precomputed
    d, r = queries.T

    def _top_mean(matrix: torch.Tensor, candidates: torch.Tensor, query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        valid = (candidates >= 0) & (candidates != query[:, None])
        values = matrix[query[:, None], candidates.clamp(min=0)].masked_fill(~valid, -1.0)
        k = min(3, values.shape[1])
        selected = torch.topk(values, k=k, dim=1).values
        kept = selected >= 0.0
        score = torch.where(kept, selected, 0.0).sum(1) / kept.sum(1).clamp(min=1)
        return score, valid.any(1)

    ed, has_d = _top_mean(D, index["diseases_by_drug"][r], d)
    er, has_r = _top_mean(R, index["drugs_by_disease"][d], r)
    active = has_d.to(Z.dtype) + has_r.to(Z.dtype)
    scale = torch.where(active > 0, 2.0 / active.clamp(min=1), 0.0)
    return torch.stack((ed * scale, er * scale), dim=1)


def compute_raw_multihop_priors(
    n_diseases: int,
    n_drugs: int,
    support_pos: np.ndarray,
    S_dd_clean: np.ndarray,
    S_rr_clean: np.ndarray,
    *,
    m3_scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute strictly out-of-self 2-hop KNN densities (p=4) and scaled 3-hop motif matrix (p=2)."""
    Y = np.zeros((n_diseases, n_drugs), dtype=np.float64)
    if len(support_pos) > 0:
        Y[support_pos[:, 0], support_pos[:, 1]] = 1.0

    Sd4 = np.power(S_dd_clean, 4.0)
    Sr4 = np.power(S_rr_clean, 4.0)
    np.fill_diagonal(Sd4, 0.0)
    np.fill_diagonal(Sr4, 0.0)
    kd4 = (Sd4 @ Y) / (Sd4.sum(axis=1, keepdims=True) + 1e-8)
    kr4 = (Y @ Sr4) / (Sr4.sum(axis=0, keepdims=True) + 1e-8)

    Sd2 = np.power(S_dd_clean, 2.0)
    Sr2 = np.power(S_rr_clean, 2.0)
    np.fill_diagonal(Sd2, 0.0)
    np.fill_diagonal(Sr2, 0.0)
    Wd2 = Sd2 / (Sd2.sum(axis=1, keepdims=True) + 1e-8)
    Wr2 = Sr2 / (Sr2.sum(axis=0, keepdims=True) + 1e-8)
    m3 = Wd2 @ Y @ Wr2

    if m3_scale is None:
        p99 = float(np.percentile(m3, 99.0))
        scale = float(np.clip(0.20 / max(p99, 1e-5), 1.0, 200.0))
    else:
        scale = float(m3_scale)
    m3_scaled = np.clip(m3 * scale, 0.0, 2.5)
    return kd4.astype(np.float32), kr4.astype(np.float32), m3_scaled.astype(np.float32), scale


def z_multiscale_matrices(
    D_cos: torch.Tensor,
    R_cos: torch.Tensor,
    support_mat: torch.Tensor,
    eye_d: torch.Tensor,
    eye_r: torch.Tensor,
    *,
    need_density: bool,
    need_motif3: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    fd = fr = m3_z = None
    if need_density:
        kd4 = D_cos.pow(4) * eye_d
        kr4 = R_cos.pow(4) * eye_r
        fd = (kd4 @ support_mat) / (kd4.sum(dim=1, keepdim=True) + 1e-6)
        fr = (support_mat @ kr4) / (kr4.sum(dim=0, keepdim=True) + 1e-6)
    if need_motif3:
        kd2 = D_cos.pow(2) * eye_d
        kr2 = R_cos.pow(2) * eye_r
        wd2 = kd2 / (kd2.sum(dim=1, keepdim=True) + 1e-6)
        wr2 = kr2 / (kr2.sum(dim=0, keepdim=True) + 1e-6)
        m3_z = wd2 @ support_mat @ wr2
    return fd, fr, m3_z


class V5CalibratedModel(nn.Module):
    """Interpretable additive dual-scale EviGLOW decoder."""

    def __init__(
        self,
        *,
        n_diseases: int,
        n_drugs: int,
        Z_init: np.ndarray,
        theta_init: tuple[float, float, float],
        S_dd_raw: np.ndarray,
        S_rr_raw: np.ndarray,
        T_diff: np.ndarray,
        kd_raw: np.ndarray,
        kr_raw: np.ndarray,
        m3_raw: np.ndarray,
        use_global_bridge: bool = True,
        use_glow_prior: bool = True,
        use_density: bool = True,
        use_motif3: bool = True,
        gamma_init_raw: float = -2.7,
        seed: int = 2026,
    ) -> None:
        super().__init__()
        self.n_diseases = int(n_diseases)
        self.n_drugs = int(n_drugs)
        self.num_anchors = int(T_diff.shape[1])
        self.use_global_bridge = bool(use_global_bridge)
        self.use_glow_prior = bool(use_glow_prior)
        self.use_density = bool(use_density)
        self.use_motif3 = bool(use_motif3)

        self.Z = nn.Parameter(torch.tensor(Z_init, dtype=torch.float32))
        th = torch.tensor(
            [theta_init[0], theta_init[1], theta_init[2], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32
        )
        self.theta = nn.Parameter(th)
        self.u_dis = nn.Parameter(torch.zeros(self.n_diseases, dtype=torch.float32))
        self.v_drg = nn.Parameter(torch.zeros(self.n_drugs, dtype=torch.float32))

        self.register_buffer("S_dd", torch.tensor(clean_similarity_matrix(S_dd_raw), dtype=torch.float32))
        self.register_buffer("S_rr", torch.tensor(clean_similarity_matrix(S_rr_raw), dtype=torch.float32))
        self.register_buffer("kd_raw", torch.tensor(kd_raw, dtype=torch.float32))
        self.register_buffer("kr_raw", torch.tensor(kr_raw, dtype=torch.float32))
        self.register_buffer("m3_raw", torch.tensor(m3_raw, dtype=torch.float32))
        self.register_buffer("eye_d", 1.0 - torch.eye(self.n_diseases, dtype=torch.float32))
        self.register_buffer("eye_r", 1.0 - torch.eye(self.n_drugs, dtype=torch.float32))

        T_norm = np.clip(T_diff.astype(np.float32), 1e-8, None)
        T_norm = T_norm / T_norm.sum(axis=1, keepdims=True)
        self.register_buffer("T_prior", torch.tensor(T_norm, dtype=torch.float32))
        if self.use_glow_prior:
            self.register_buffer("log_T_prior", torch.log(self.T_prior))
            delta_init = torch.zeros_like(self.T_prior)
        else:
            self.register_buffer("log_T_prior", torch.zeros_like(self.T_prior))
            g = torch.Generator().manual_seed(seed + 131)
            delta_init = 0.05 * torch.randn(T_norm.shape, generator=g, dtype=torch.float32)
        self.delta = nn.Parameter(delta_init)
        self.gamma_raw = nn.Parameter(torch.full((self.num_anchors,), float(gamma_init_raw), dtype=torch.float32))

    def set_glow_prior(self, T_diff: np.ndarray) -> None:
        if not self.use_glow_prior:
            return
        T_norm = np.clip(T_diff.astype(np.float32), 1e-8, None)
        T_norm = T_norm / T_norm.sum(axis=1, keepdims=True)
        t_tensor = torch.tensor(T_norm, dtype=torch.float32, device=self.T_prior.device)
        self.T_prior.copy_(t_tensor)
        self.log_T_prior.copy_(torch.log(t_tensor))

    def anchor_profiles(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        psi = F.softmax(self.log_T_prior + self.delta, dim=1)
        gamma = float(self.num_anchors) * F.softplus(self.gamma_raw)
        return psi[: self.n_diseases], psi[self.n_diseases :], gamma

    def precompute_step(self, ref_idx: dict[str, Any], support_mat: torch.Tensor):
        D_cos, R_cos = top3_kernels(self.Z, ref_idx)
        A = self.anchor_profiles() if self.use_global_bridge else None
        fd, fr, m3_z = z_multiscale_matrices(
            D_cos,
            R_cos,
            support_mat,
            self.eye_d,
            self.eye_r,
            need_density=self.use_density,
            need_motif3=self.use_motif3,
        )
        return (D_cos, R_cos), A, fd, fr, m3_z

    def forward_logits(self, pairs: torch.Tensor, ref_idx: dict[str, Any], step_cache: Any) -> torch.Tensor:
        K, A, fd, fr, m3_z = step_cache
        feats = fast_top3_features(self.Z, ref_idx, pairs, precomputed=K)
        d, r = pairs[:, 0], pairs[:, 1]
        logits = self.theta[0] + feats @ self.theta[1:3]
        if self.use_density and fd is not None and fr is not None:
            logits = (
                logits
                + self.theta[3] * fd[d, r]
                + self.theta[4] * fr[d, r]
                + self.theta[5] * self.kd_raw[d, r]
                + self.theta[6] * self.kr_raw[d, r]
            )
        if self.use_motif3 and m3_z is not None:
            logits = logits + self.theta[7] * m3_z[d, r] + self.theta[8] * self.m3_raw[d, r]
        u_c = self.u_dis - self.u_dis.mean()
        v_c = self.v_drg - self.v_drg.mean()
        logits = logits + u_c[d] + v_c[r]
        if self.use_global_bridge and A is not None:
            psi_d, psi_r, gamma = A
            logits = logits + ((psi_d[d] * psi_r[r]) * gamma[None, :]).sum(dim=1)
        return logits


def train_v5_episode(
    *,
    initial_state: dict[str, np.ndarray],
    frozen_head: dict[str, Any],
    support: np.ndarray,
    query_pairs: np.ndarray,
    query_labels: np.ndarray,
    ws: dict[str, np.ndarray],
    disease_sim: np.ndarray,
    drug_sim: np.ndarray,
    n_diseases: int,
    n_drugs: int,
    fixed_gamma: float,
    variant_cfg: dict[str, Any],
    seed: int,
) -> tuple[V5CalibratedModel, dict[str, Any]]:
    """Train one episode cleanly using v2's exact 1:99 BCE + SGNS schedule."""
    Z0 = np.asarray(initial_state["Z"], dtype=np.float32)
    C0 = np.asarray(initial_state["C"], dtype=np.float32)
    theta0 = (float(frozen_head["b"]), float(frozen_head["alpha"]), float(frozen_head["beta"]))

    num_anchors = int(variant_cfg.get("num_anchors", 256))
    sim_power = float(variant_cfg.get("sim_power", 6.0))
    alpha_ppr = float(variant_cfg.get("alpha_ppr", 0.35))
    diff_steps = int(variant_cfg.get("diff_steps", 3))
    T_diff, landmarks = build_dense_diffusion_glow_prior(
        n_diseases,
        n_drugs,
        support,
        disease_sim,
        drug_sim,
        num_anchors=num_anchors,
        sim_power=sim_power,
        alpha_ppr=alpha_ppr,
        n_steps=diff_steps,
    )
    S_dd_clean = clean_similarity_matrix(disease_sim)
    S_rr_clean = clean_similarity_matrix(drug_sim)
    kd_raw, kr_raw, m3_raw, m3_scale = compute_raw_multihop_priors(
        n_diseases, n_drugs, support, S_dd_clean, S_rr_clean
    )
    support_mat = torch.zeros((n_diseases, n_drugs), dtype=torch.float32)
    if len(support) > 0:
        support_mat[support[:, 0], support[:, 1]] = 1.0

    use_global = bool(variant_cfg.get("use_global_bridge", True))
    use_glow = bool(variant_cfg.get("use_glow_prior", True))
    use_density = bool(variant_cfg.get("use_density", True))
    use_motif3 = bool(variant_cfg.get("use_motif3", True))

    torch.manual_seed(seed)
    model = V5CalibratedModel(
        n_diseases=n_diseases,
        n_drugs=n_drugs,
        Z_init=Z0,
        theta_init=theta0,
        S_dd_raw=disease_sim,
        S_rr_raw=drug_sim,
        T_diff=T_diff,
        kd_raw=kd_raw,
        kr_raw=kr_raw,
        m3_raw=m3_raw,
        use_global_bridge=use_global,
        use_glow_prior=use_glow,
        use_density=use_density,
        use_motif3=use_motif3,
        gamma_init_raw=float(variant_cfg.get("gamma_init_raw", -2.7)),
        seed=seed,
    )
    C = nn.Parameter(torch.tensor(C0, dtype=torch.float32))
    ref_idx = reference_index(n_diseases, n_drugs, support)
    pairs_t = torch.tensor(query_pairs, dtype=torch.long)
    labels_t = torch.tensor(query_labels, dtype=torch.float32)
    centers = torch.tensor(ws["centers"], dtype=torch.long)
    contexts = torch.tensor(ws["contexts"], dtype=torch.long)
    noise = torch.tensor(ws["noise"], dtype=torch.float32)
    walk_monitor = _build_monitoring_batch(
        ws["centers"], ws["contexts"], ws["noise"], sample_size=16384, negative=5, seed=seed + 99991, device=torch.device("cpu")
    )

    opt = torch.optim.AdamW(
        [
            {"params": [model.Z, C], "weight_decay": 1e-4},
            {"params": [model.u_dis, model.v_drg], "weight_decay": 1e-4},
            {"params": [model.delta], "weight_decay": float(variant_cfg.get("delta_l2", 0.05))},
            {"params": [model.theta, model.gamma_raw], "weight_decay": 0.0},
        ],
        lr=float(variant_cfg.get("lr", 2e-3)),
    )
    epochs = int(variant_cfg.get("joint_epochs", 30))
    bs = 4096
    query_bs = min(bs, len(pairs_t))
    walk_bs = min(bs, len(centers))
    steps = max(1, min(32, (len(centers) + walk_bs - 1) // walk_bs))
    sim_weight = float(variant_cfg.get("sim_weight", 0.05))
    kl_weight = float(variant_cfg.get("kl_weight", 0.10)) if use_glow and use_global else 0.0

    walk_rng = torch.Generator().manual_seed(seed)
    query_rng = torch.Generator().manual_seed(seed + 70771)
    sim_rng = torch.Generator().manual_seed(seed + 31313)
    checkpoints = {0, 4, 9, 14, 19, 24, epochs - 1}

    def _observe(ep: int) -> dict[str, float]:
        model.eval()
        with torch.no_grad():
            total_bce = 0.0
            sc = model.precompute_step(ref_idx, support_mat)
            for s in range(0, len(pairs_t), 4096):
                p, y = pairs_t[s : s + 4096], labels_t[s : s + 4096]
                logits = model.forward_logits(p, ref_idx, sc)
                total_bce += float(F.binary_cross_entropy_with_logits(logits, y, reduction="sum"))
            bce = total_bce / len(pairs_t)
            sgns = float(_sgns(model.Z, C, walk_monitor))
            tot = bce + 0.5 * 1e-4 * float(model.theta[1:].square().sum()) + fixed_gamma * sgns
            return {"epoch": float(ep), "bce": bce, "sgns": sgns, "total": tot}

    best = _observe(-1)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for epoch in range(epochs):
        model.train()
        for _ in range(steps):
            opt.zero_grad()
            sc = model.precompute_step(ref_idx, support_mat)
            q = torch.randint(0, len(pairs_t), (query_bs,), generator=query_rng)
            logits = model.forward_logits(pairs_t[q], ref_idx, sc)
            loss = F.binary_cross_entropy_with_logits(logits, labels_t[q]) + 0.5 * 1e-4 * model.theta[1:].square().sum()

            w = torch.randint(0, len(centers), (walk_bs,), generator=walk_rng)
            negs = torch.multinomial(noise, walk_bs * 5, replacement=True, generator=walk_rng).view(walk_bs, 5)
            loss = loss + fixed_gamma * _sgns(model.Z, C, {"u": centers[w], "v": contexts[w], "neg": negs})

            if sim_weight > 0.0:
                unit = F.normalize(model.Z, p=2, dim=1, eps=1e-12)
                zd, zr = unit[:n_diseases], unit[n_diseases:]
                d1 = torch.randint(0, n_diseases, (1024,), generator=sim_rng)
                d2 = torch.randint(0, n_diseases, (1024,), generator=sim_rng)
                r1 = torch.randint(0, n_drugs, (1024,), generator=sim_rng)
                r2 = torch.randint(0, n_drugs, (1024,), generator=sim_rng)
                md, mr = d1 != d2, r1 != r2
                l_sim = 0.5 * (
                    F.mse_loss((zd[d1[md]] * zd[d2[md]]).sum(1), model.S_dd[d1[md], d2[md]])
                    + F.mse_loss((zr[r1[mr]] * zr[r2[mr]]).sum(1), model.S_rr[r1[mr], r2[mr]])
                )
                loss = loss + sim_weight * l_sim

            if kl_weight > 0.0 and sc[1] is not None:
                psi_all = torch.cat([sc[1][0], sc[1][1]], dim=0).clamp(min=1e-12)
                loss = loss + kl_weight * F.kl_div(torch.log(psi_all), model.T_prior, reduction="batchmean")

            loss = loss + 1e-3 * 0.5 * (model.u_dis.square().mean() + model.v_drg.square().mean())
            if use_global:
                loss = loss + 1e-4 * F.softplus(model.gamma_raw).square().mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + [C], 5.0, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                model.theta[1:].clamp_(min=0.0)

        if epoch in checkpoints:
            rec = _observe(epoch)
            if rec["total"] < best["total"]:
                best = rec
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model, {
        "best_epoch": int(best["epoch"]),
        "best_total": float(best["total"]),
        "best_bce": float(best["bce"]),
        "theta": model.theta.detach().numpy().tolist(),
        "gamma_mean": float((model.num_anchors * F.softplus(model.gamma_raw)).mean().item()) if use_global else 0.0,
        "u_std": float(model.u_dis.std().item()),
        "v_std": float(model.v_drg.std().item()),
        "landmarks": landmarks,
        "m3_scale": m3_scale,
        "glow_params": {"num_anchors": num_anchors, "sim_power": sim_power, "alpha_ppr": alpha_ppr, "diff_steps": diff_steps},
    }


def predict_v5_pairs(
    model: V5CalibratedModel,
    ref_pairs: np.ndarray,
    query_pairs: np.ndarray,
    *,
    disease_sim: np.ndarray,
    drug_sim: np.ndarray,
    ep_info: dict[str, Any],
    refresh_glow: bool = False,
) -> np.ndarray:
    """Predict raw logits using complete training reference support (and optionally refreshed GLOW diffusion)."""
    model.eval()
    S_dd_clean = clean_similarity_matrix(disease_sim)
    S_rr_clean = clean_similarity_matrix(drug_sim)
    kd_f, kr_f, m3_f, _ = compute_raw_multihop_priors(
        model.n_diseases,
        model.n_drugs,
        ref_pairs,
        S_dd_clean,
        S_rr_clean,
        m3_scale=float(ep_info["m3_scale"]),
    )
    model.kd_raw.copy_(torch.tensor(kd_f, dtype=torch.float32))
    model.kr_raw.copy_(torch.tensor(kr_f, dtype=torch.float32))
    model.m3_raw.copy_(torch.tensor(m3_f, dtype=torch.float32))

    if refresh_glow and model.use_glow_prior and model.use_global_bridge:
        gp = ep_info["glow_params"]
        T_ref, _ = build_dense_diffusion_glow_prior(
            model.n_diseases,
            model.n_drugs,
            ref_pairs,
            disease_sim,
            drug_sim,
            num_anchors=int(gp["num_anchors"]),
            sim_power=float(gp["sim_power"]),
            alpha_ppr=float(gp["alpha_ppr"]),
            n_steps=int(gp["diff_steps"]),
            fixed_landmarks=ep_info["landmarks"],
        )
        model.set_glow_prior(T_ref)

    ref_idx = reference_index(model.n_diseases, model.n_drugs, ref_pairs)
    supp_mat = torch.zeros((model.n_diseases, model.n_drugs), dtype=torch.float32)
    if len(ref_pairs) > 0:
        supp_mat[ref_pairs[:, 0], ref_pairs[:, 1]] = 1.0

    q_t = torch.tensor(query_pairs, dtype=torch.long)
    out = np.empty(len(query_pairs), dtype=np.float64)
    with torch.no_grad():
        sc = model.precompute_step(ref_idx, supp_mat)
        for s in range(0, len(q_t), 8192):
            out[s : s + 8192] = model.forward_logits(q_t[s : s + 8192], ref_idx, sc).cpu().numpy()
    return out


def explain_v5_pair(
    model: V5CalibratedModel,
    ref_pairs: np.ndarray,
    d: int,
    r: int,
    *,
    landmarks: list[int],
    top_k_anchors: int = 5,
    top_k_neighbors: int = 3,
) -> dict[str, Any]:
    """Return exact additive log-odds attribution matching `forward_logits` and named local/GLOW evidence."""
    model.eval()
    ref_idx = reference_index(model.n_diseases, model.n_drugs, ref_pairs)
    supp_mat = torch.zeros((model.n_diseases, model.n_drugs), dtype=torch.float32)
    if len(ref_pairs) > 0:
        supp_mat[ref_pairs[:, 0], ref_pairs[:, 1]] = 1.0

    with torch.no_grad():
        sc = model.precompute_step(ref_idx, supp_mat)
        (D_cos, R_cos), A, fd, fr, m3_z = sc
        q = torch.tensor([[d, r]], dtype=torch.long)
        total_logit = float(model.forward_logits(q, ref_idx, sc).item())
        feats = fast_top3_features(model.Z, ref_idx, q, precomputed=(D_cos, R_cos))[0]
        th = model.theta.detach()

        top3_dis = float((th[1] * feats[0]).item())
        top3_drg = float((th[2] * feats[1]).item())
        dens_z_dis = float((th[3] * fd[d, r]).item()) if (model.use_density and fd is not None) else 0.0
        dens_z_drg = float((th[4] * fr[d, r]).item()) if (model.use_density and fr is not None) else 0.0
        dens_raw_dis = float((th[5] * model.kd_raw[d, r]).item()) if model.use_density else 0.0
        dens_raw_drg = float((th[6] * model.kr_raw[d, r]).item()) if model.use_density else 0.0
        motif3_z = float((th[7] * m3_z[d, r]).item()) if (model.use_motif3 and m3_z is not None) else 0.0
        motif3_raw = float((th[8] * model.m3_raw[d, r]).item()) if model.use_motif3 else 0.0

        u_c = float((model.u_dis[d] - model.u_dis.mean()).item())
        v_c = float((model.v_drg[r] - model.v_drg.mean()).item())

        anchor_terms = []
        glow_sum = 0.0
        if model.use_global_bridge and A is not None:
            psi_d, psi_r, gamma = A
            vec = (psi_d[d] * psi_r[r]) * gamma
            glow_sum = float(vec.sum().item())
            order = torch.argsort(vec, descending=True)[:top_k_anchors]
            for h_idx in order.tolist():
                node_idx = int(landmarks[h_idx])
                anchor_terms.append({
                    "anchor_slot": int(h_idx),
                    "node_idx": node_idx,
                    "node_type": "disease" if node_idx < model.n_diseases else "drug",
                    "entity_idx": node_idx if node_idx < model.n_diseases else node_idx - model.n_diseases,
                    "contribution": float(vec[h_idx].item()),
                })

        # Extract supporting neighbor diseases (treating drug r) & drugs (for disease d)
        cands_d = [int(x) for x in ref_idx["diseases_by_drug"][r].tolist() if x >= 0 and x != d]
        dis_neighbors = sorted(
            ({"disease_idx": x, "cos_sim": float(D_cos[d, x].item())} for x in cands_d),
            key=lambda x: -x["cos_sim"],
        )[:top_k_neighbors]
        cands_r = [int(x) for x in ref_idx["drugs_by_disease"][d].tolist() if x >= 0 and x != r]
        drg_neighbors = sorted(
            ({"drug_idx": x, "cos_sim": float(R_cos[r, x].item())} for x in cands_r),
            key=lambda x: -x["cos_sim"],
        )[:top_k_neighbors]

        bias = float(th[0].item())
        reconstructed = bias + top3_dis + top3_drg + dens_z_dis + dens_z_drg + dens_raw_dis + dens_raw_drg + motif3_z + motif3_raw + u_c + v_c + glow_sum
        return {
            "disease_idx": int(d),
            "drug_idx": int(r),
            "total_logit": total_logit,
            "reconstructed_logit": float(reconstructed),
            "prob": float(1.0 / (1.0 + np.exp(-total_logit))),
            "components": {
                "bias": bias,
                "local_top3_disease": top3_dis,
                "local_top3_drug": top3_drg,
                "density_z_disease": dens_z_dis,
                "density_z_drug": dens_z_drg,
                "density_raw_disease": dens_raw_dis,
                "density_raw_drug": dens_raw_drg,
                "motif3_z": motif3_z,
                "motif3_raw": motif3_raw,
                "global_glow_bridge": glow_sum,
                "propensity_disease": u_c,
                "propensity_drug": v_c,
            },
            "top_disease_neighbors": dis_neighbors,
            "top_drug_neighbors": drg_neighbors,
            "top_glow_anchors": anchor_terms,
        }


VARIANTS: dict[str, dict[str, Any]] = {
    "v5_dens_glow": {"use_global_bridge": True, "use_glow_prior": True, "use_density": True, "use_motif3": False, "refresh_glow": False},
    "v5_multihop_glow": {"use_global_bridge": True, "use_glow_prior": True, "use_density": True, "use_motif3": True, "refresh_glow": True},
    "v5_multihop_glow_staticT": {"use_global_bridge": True, "use_glow_prior": True, "use_density": True, "use_motif3": True, "refresh_glow": False},
    "v5_multihop_noglow": {"use_global_bridge": False, "use_glow_prior": False, "use_density": True, "use_motif3": True, "refresh_glow": False},
}


def _build_split_a_episode_inputs_from_scratch(
    data: BenchmarkDataset,
    cfg: dict[str, Any],
    outer: dict[str, np.ndarray],
    fold: int,
) -> list[tuple]:
    """Build Split A episode warm starts and GLOW/walk initializations from scratch (no private caches required)."""
    from eviglow.encoder import prepare_sgns_warm_start, train_joint_encoder
    from eviglow.graph import (
        build_training_graph,
        compute_group_distance_targets,
        generate_weighted_random_walks,
        select_farthest_landmarks_weighted,
        sparsify_similarity_union_topk,
    )

    sched = fold_seed_schedule(cfg, fold)
    parts = episode_partitions(
        outer["train_pairs"], outer["train_labels"], outer["test_pairs"], seed=int(sched["head_seed"])
    )
    dis_edges = sparsify_similarity_union_topk(data.disease_sim, k=int(cfg["sparsify_k"]))
    drg_edges = sparsify_similarity_union_topk(data.drug_sim, k=int(cfg["sparsify_k"]))

    ep_inputs = []
    for e, (support, queries, labels) in enumerate(parts):
        ep_seed = int(sched["stage_seeds"][f"outer_cf_{e}"])
        graph = build_training_graph(
            data.n_diseases, data.n_drugs, support, dis_edges, drg_edges, eps_min=float(cfg["eps_min_weight"])
        )
        landmarks = select_farthest_landmarks_weighted(
            graph["dist_csr"], num_landmarks=int(cfg["n_clusters_K"]), seed=int(cfg["seed"])
        )
        groups = [np.array([int(lm)], dtype=np.int64) for lm in landmarks]
        D_graph, _ = compute_group_distance_targets(
            graph["dist_csr"], groups, unreach_penalty=float(cfg["unreach_penalty"])
        )
        walks = generate_weighted_random_walks(
            graph["walk_csr"], num_walks=int(cfg["num_walks"]), walk_length=int(cfg["walk_length"]), seed=ep_seed
        )
        ws = prepare_sgns_warm_start(
            walks,
            graph["walk_csr"].shape[0],
            embedding_dim=int(cfg["embedding_dim_d"]),
            window=int(cfg["w2v_window"]),
            negative=int(cfg["w2v_negative"]),
            w2v_epochs=int(cfg["w2v_epochs"]),
            seed=ep_seed,
        )
        init_glow: dict[str, np.ndarray] = {}
        init_walk: dict[str, np.ndarray] = {}
        for lam, state_out in ((5.0, init_glow), (0.0, init_walk)):
            train_joint_encoder(
                [],
                graph["walk_csr"].shape[0],
                groups,
                D_graph,
                embedding_dim=int(cfg["embedding_dim_d"]),
                window=int(cfg["w2v_window"]),
                negative=int(cfg["w2v_negative"]),
                w2v_epochs=int(cfg["w2v_epochs"]),
                joint_epochs=int(cfg["joint_epochs"]),
                steps_per_epoch=int(cfg["steps_per_epoch"]),
                batch_size=int(cfg["batch_size"]),
                lr=float(cfg["lr"]),
                weight_decay=float(cfg["weight_decay"]),
                lambda_struct=lam,
                grad_clip=float(cfg["grad_clip"]),
                seed=ep_seed,
                prefer_mps=False,
                precomputed_warm_start=ws,
                monitor_checkpoints=tuple(cfg["monitor_checkpoints"]),
                monitor_sample_size=int(cfg["monitor_sample_size"]),
                selected_state=state_out,
            )
        f_g = compute_evidence_features(init_glow["Z"], data.n_diseases, support, queries, aggregations=("top3",))["top3"]
        h_g = fit_head(f_g, labels, "available_rescaled", lambda_head=1e-4)
        f_w = compute_evidence_features(init_walk["Z"], data.n_diseases, support, queries, aggregations=("top3",))["top3"]
        h_w = fit_head(f_w, labels, "available_rescaled", lambda_head=1e-4)
        fg = _calibrate_sgns_gamma(init_glow["Z"], ws, h_g, support, queries, labels, data.n_diseases, ep_seed)
        ep_inputs.append((e, support, queries, labels, ws, init_glow, init_walk, h_g, h_w, fg, ep_seed))
    return ep_inputs


def _load_dataset_episode_inputs(
    repo_root: Path,
    dataset_name: str,
    data: BenchmarkDataset,
    splits: dict[str, Any],
    fold: int,
) -> tuple[dict[str, np.ndarray], list[tuple]]:
    """Load cached Split A SGNS/GLOW initializations if present locally, else build deterministically from scratch."""
    outer = extract_fold_pairs(data.didr, splits["fold_matrix"], fold)

    if dataset_name == "Fdataset":
        parent_root = repo_root / FDATASET_PARENT
        manifest_path = parent_root / "run_manifest.json"
        if not manifest_path.exists():
            cfg = cd.locked_config(dataset_name, repo_root)
            return outer, _build_split_a_episode_inputs_from_scratch(data, cfg, outer, fold)
        manifest = legacy.read(manifest_path)
        cfg = manifest["identity"]["config"]
        parent = StageStore(parent_root, manifest["identity"])
        sched = fold_seed_schedule(cfg, fold)
        parts = episode_partitions(outer["train_pairs"], outer["train_labels"], outer["test_pairs"], seed=sched["head_seed"])

        ep_inputs = []
        for e, (support, queries, labels) in enumerate(parts):
            part = f"outer_cf_{e}"
            base = sched["seed_name"]
            (ws, _), _ = legacy.load(parent, f"warm_starts/{base}/weighted/{part}")
            (init_glow, _), _ = legacy.load(parent, f"fits/{base}/adapted_landmark_glow_lambda5/{part}")
            (init_walk, _), _ = legacy.load(parent, f"fits/{base}/shared_walk_only_lambda0/{part}")
            ep_seed = int(sched["stage_seeds"][part])
            f_g = compute_evidence_features(init_glow["Z"], data.n_diseases, support, queries, aggregations=("top3",))["top3"]
            h_g = fit_head(f_g, labels, "available_rescaled", lambda_head=1e-4)
            f_w = compute_evidence_features(init_walk["Z"], data.n_diseases, support, queries, aggregations=("top3",))["top3"]
            h_w = fit_head(f_w, labels, "available_rescaled", lambda_head=1e-4)
            fg = _calibrate_sgns_gamma(init_glow["Z"], ws, h_g, support, queries, labels, data.n_diseases, ep_seed)
            ep_inputs.append((e, support, queries, labels, ws, init_glow, init_walk, h_g, h_w, fg, ep_seed))
        return outer, ep_inputs

    # Cdataset or LRSSL: reuse cross_dataset caches if present, else build from scratch
    slug = dataset_name.lower()
    cfg = cd.locked_config(dataset_name, repo_root)
    if fold == 0:
        fold_dir = repo_root / f"artifacts/cross_dataset_{slug}_fold1_smoke"
    else:
        fold_dir = repo_root / f"artifacts/cross_dataset_{slug}_full_oof_seed2026/folds/fold{fold + 1:02d}"
    manifest_path = fold_dir / "run_manifest.json"
    if not manifest_path.exists():
        return outer, _build_split_a_episode_inputs_from_scratch(data, cfg, outer, fold)

    sched = fold_seed_schedule(cfg, fold)
    parts = episode_partitions(outer["train_pairs"], outer["train_labels"], outer["test_pairs"], seed=int(sched["head_seed"]))
    manifest = legacy.read(manifest_path)
    store = StageStore(fold_dir, manifest["identity"])

    ep_inputs = []
    for e, (support, queries, labels) in enumerate(parts):
        (ws, _), _ = legacy.load(store, f"warm_starts/episode{e}")
        (init_glow, _), _ = legacy.load(store, f"inits/episode{e}/glow_task")
        (init_walk, _), _ = legacy.load(store, f"inits/episode{e}/walk_task")
        (_, head_rec), _ = legacy.load(store, f"initial_heads/episode{e}/glow_task")
        h_g = head_rec["head"]
        (_, head_rec_w), _ = legacy.load(store, f"initial_heads/episode{e}/walk_task")
        h_w = head_rec_w["head"]
        ep_seed = int(sched["stage_seeds"][f"outer_cf_{e}"])
        fg = _calibrate_sgns_gamma(init_glow["Z"], ws, h_g, support, queries, labels, data.n_diseases, ep_seed)
        ep_inputs.append((e, support, queries, labels, ws, init_glow, init_walk, h_g, h_w, fg, ep_seed))
    return outer, ep_inputs


def _calibrate_sgns_gamma(
    Z_init: np.ndarray,
    ws: dict[str, np.ndarray],
    h_g: dict[str, Any],
    support: np.ndarray,
    queries: np.ndarray,
    labels: np.ndarray,
    n_diseases: int,
    ep_seed: int,
) -> float:
    z_t = torch.tensor(Z_init, dtype=torch.float32, requires_grad=True)
    th_t = torch.tensor([h_g["b"], h_g["alpha"], h_g["beta"]], dtype=torch.float32)
    ri = reference_index(n_diseases, Z_init.shape[0] - n_diseases, support)
    ids = np.random.default_rng(ep_seed + 88881).choice(len(queries), size=min(16384, len(queries)), replace=False)
    l_task = F.binary_cross_entropy_with_logits(
        th_t[0] + fast_top3_features(z_t, ri, torch.tensor(queries[ids], dtype=torch.long)) @ th_t[1:],
        torch.tensor(labels[ids], dtype=torch.float32),
    )
    gt = torch.autograd.grad(l_task, z_t)[0]
    wb = _build_monitoring_batch(
        ws["centers"], ws["contexts"], ws["noise"], sample_size=16384, negative=5, seed=ep_seed + 99991, device=torch.device("cpu")
    )
    z_s = torch.tensor(Z_init, dtype=torch.float32, requires_grad=True)
    gs = torch.autograd.grad(_sgns(z_s, torch.tensor(ws["C_init"], dtype=torch.float32), wb), z_s)[0]
    return float(0.1 * gt.norm() / gs.norm().clamp(min=1e-12))


def run_dataset_folds(
    dataset_name: str,
    repo_root: Path,
    outdir: Path,
    *,
    folds: tuple[int, ...] = (0, 1, 2),
    variant_names: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Run controlled v5 multi-hop GLOW study on Fdataset, Cdataset, or LRSSL."""
    selected = {k: VARIANTS[k] for k in variant_names} if variant_names else dict(VARIANTS)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        data = load_benchmark_dataset(dataset_name, repo_root / "data", verify_mondo=False)
        splits = build_table_a_splits(data.didr, n_folds=10, seed=2026)

        identity = {
            "study": f"v5_multihop_glow_{dataset_name.lower()}",
            "dataset": dataset_name,
            "variants": selected,
            "source_hash": file_hash(Path(__file__)),
            "package_versions": collect_reproducibility_metadata(repo_root)["package_versions"],
        }
        store = StageStore(outdir, identity)

        # Load matched references if available
        ref_mats: dict[str, np.ndarray] = {}
        if dataset_name == "Fdataset" and (repo_root / "artifacts/v3_fdataset_full_oof/full_oof_matrices.npz").exists():
            ref_npz = np.load(repo_root / "artifacts/v3_fdataset_full_oof/full_oof_matrices.npz")
            for k in ("glow_task_expanded", "bnnr_python", "omc2_python"):
                if k in ref_npz:
                    ref_mats[k] = ref_npz[k]
        else:
            ref_exp_path = repo_root / f"artifacts/reference_expansion_oof_seed2026/{dataset_name.lower()}/oof_matrices.npz"
            if ref_exp_path.exists():
                r_npz = np.load(ref_exp_path)
                for src_k, dst_k in [("glow_task", "glow_task_expanded"), ("bnnr_python", "bnnr_python")]:
                    if src_k in r_npz:
                        ref_mats[dst_k] = r_npz[src_k]
            omc_path = repo_root / f"artifacts/omc2_{dataset_name.lower()}_full_oof/full_oof.npz"
            if omc_path.exists():
                omc_npz = np.load(omc_path)
                if "scores" in omc_npz:
                    ref_mats["omc2_python"] = omc_npz["scores"]

        fold_results: dict[str, list[float]] = {k: [] for k in (*selected, *ref_mats)}
        fold_p99: dict[str, list[float]] = {k: [] for k in selected}
        oof_partial: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {k: {} for k in selected}

        with store.exclusive():
            t0 = time.perf_counter()
            for fold in folds:
                outer, ep_inputs = _load_dataset_episode_inputs(repo_root, dataset_name, data, splits, fold)
                outer_train_pos = outer["train_pairs"][outer["train_labels"] == 1]

                for vname, vflags in selected.items():
                    v_key = f"folds/fold{fold + 1:02d}/{vname}"
                    cached = store.load(v_key, {"fold": fold, "flags": vflags})
                    if cached is None:
                        ep_logits = []
                        ep_infos = []
                        for (e, support, queries, labels, ws, init_glow, init_walk, h_g, h_w, fg, ep_seed) in ep_inputs:
                            use_glow = bool(vflags["use_glow_prior"])
                            model, info = train_v5_episode(
                                initial_state=init_glow if use_glow else init_walk,
                                frozen_head=h_g if use_glow else h_w,
                                support=support,
                                query_pairs=queries,
                                query_labels=labels,
                                ws=ws,
                                disease_sim=data.disease_sim,
                                drug_sim=data.drug_sim,
                                n_diseases=data.n_diseases,
                                n_drugs=data.n_drugs,
                                fixed_gamma=fg,
                                variant_cfg=vflags,
                                seed=ep_seed,
                            )
                            logits = predict_v5_pairs(
                                model,
                                outer_train_pos,
                                outer["test_pairs"],
                                disease_sim=data.disease_sim,
                                drug_sim=data.drug_sim,
                                ep_info=info,
                                refresh_glow=bool(vflags.get("refresh_glow", False)),
                            )
                            ep_logits.append(logits)
                            ep_infos.append(info)
                        _, ens_probs = mean_logits(ep_logits)
                        store.save(v_key, {"fold": fold, "flags": vflags}, {"probs": ens_probs}, {"episodes": ep_infos})
                    else:
                        arrs, _ = cached
                        ens_probs = arrs["probs"]

                    diag = ranking_diagnostics(outer["test_pairs"], outer["test_labels"], ens_probs, data.n_diseases)
                    fold_results[vname].append(diag["partial_ranking_aupr"])
                    fold_p99[vname].append(float(np.percentile(ens_probs, 99)))
                    oof_partial[vname][fold] = (outer["test_pairs"], ens_probs)

                d_t, r_t = outer["test_pairs"].T
                for rk, mat in ref_mats.items():
                    diag_r = ranking_diagnostics(outer["test_pairs"], outer["test_labels"], mat[d_t, r_t], data.n_diseases)
                    fold_results[rk].append(diag_r["partial_ranking_aupr"])

                print(
                    f"[v5:{dataset_name}] Fold {fold + 1}: "
                    + " | ".join(f"{k}={fold_results[k][-1]:.5f}" for k in (*selected, *ref_mats)),
                    flush=True,
                )

            # Concatenated partial summary across executed folds
            cat_d = np.concatenate([oof_partial[next(iter(selected))][f][0][:, 0] for f in folds])
            cat_y = np.concatenate([extract_fold_pairs(data.didr, splits["fold_matrix"], f)["test_labels"] for f in folds])
            cat_summary = {}
            for k in (*selected, *ref_mats):
                if k in selected:
                    sc = np.concatenate([oof_partial[k][f][1] for f in folds])
                else:
                    sc = np.concatenate([ref_mats[k][oof_partial[next(iter(selected))][f][0][:, 0], oof_partial[next(iter(selected))][f][0][:, 1]] for f in folds])
                P_cat = np.stack([cat_d, np.zeros_like(cat_d)], axis=1)
                dg_c = ranking_diagnostics(P_cat, cat_y, sc, data.n_diseases)
                cat_summary[k] = {
                    "concat_unanchored_aupr": dg_c["partial_ranking_aupr"],
                    "pooled_ap": dg_c["pooled_ap"],
                    "pooled_auroc": dg_c["pooled_auroc"],
                }

            summary: dict[str, Any] = {
                "dataset": dataset_name,
                "folds": list(folds),
                "total_wall_s": time.perf_counter() - t0,
                "mean_partial_aupr": {k: float(np.mean(v)) for k, v in fold_results.items()},
                "per_fold_partial_aupr": fold_results,
                "p99_range": {k: [float(min(v)), float(max(v))] for k, v in fold_p99.items()},
                "concat_summary": cat_summary,
            }

            if len(folds) == 10 and set(folds) == set(range(10)):
                full_metrics: dict[str, Any] = {}
                save_mats: dict[str, np.ndarray] = {}
                for vname in selected:
                    mat = np.full(data.didr.shape, np.nan, dtype=np.float64)
                    for f, (tp, pr) in oof_partial[vname].items():
                        mat[tp[:, 0], tp[:, 1]] = pr
                    full_metrics[vname] = full_ranking_metrics(data.didr, mat)
                    save_mats[vname] = mat
                for rk, mat in ref_mats.items():
                    full_metrics[rk] = full_ranking_metrics(data.didr, mat)
                    save_mats[rk] = mat
                summary["full_oof_metrics"] = full_metrics
                np.savez_compressed(outdir / "full_oof_matrices.npz", **save_mats)
                lines = [
                    f"# EviGLOW v5 Multi-Hop Calibrated Study ({dataset_name} — 10-fold OOF)",
                    "",
                    "| Method | Nguyen AUPR | Nguyen AUC | Pooled AP | Macro AP | P@1 | P@10 | Macro R@10 |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
                for mname, fm in full_metrics.items():
                    lines.append(
                        f"| {mname} | {fm['nguyen_aupr']:.6f} | {fm['nguyen_auc']:.6f} | "
                        f"{fm['pooled_ap']:.6f} | {fm['macro_disease_ap']:.6f} | "
                        f"{fm['retrieval']['1']['precision']:.4f} | {fm['retrieval']['10']['precision']:.4f} | "
                        f"{fm['retrieval']['10']['macro_recall']:.4f} |"
                    )
                (outdir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

            atomic_json(outdir / "results.json", summary)
            return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="Fdataset", choices=["Fdataset", "Cdataset", "LRSSL"])
    p.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--outdir", type=Path)
    p.add_argument("--folds", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--variants", nargs="+", type=str, default=["v5_multihop_glow_staticT"])
    args = p.parse_args()
    out = args.outdir or (args.repo_root / f"artifacts/v5_{args.dataset.lower()}_full_10fold")
    res = run_dataset_folds(
        args.dataset,
        args.repo_root,
        out,
        folds=tuple(args.folds),
        variant_names=tuple(args.variants) if args.variants else None,
    )
    print("Mean partial AUPR:", res["mean_partial_aupr"])
    print("Concat summary:", res["concat_summary"])
    if "full_oof_metrics" in res:
        for mname, fm in res["full_oof_metrics"].items():
            print(
                f"FULL OOF {mname:26s}: NguyenAUPR={fm['nguyen_aupr']:.6f} NguyenAUC={fm['nguyen_auc']:.6f} "
                f"PooledAP={fm['pooled_ap']:.6f} MacroAP={fm['macro_disease_ap']:.6f} "
                f"P@1={fm['retrieval']['1']['precision']:.4f} P@10={fm['retrieval']['10']['precision']:.4f} "
                f"R@10={fm['retrieval']['10']['macro_recall']:.4f}"
            )


if __name__ == "__main__":
    main()
