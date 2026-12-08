"""Dual-Scale Global-Local EviGLOW (v3): local multi-view attention evidence + global GLOW reference bridge.

Preserves exact additive entity-level + reference-anchor logit decomposition:
  eta(d, r) = (b0 + u_d_centered + v_r_centered)
              + E_loc_dis(d, r) + E_loc_drg(d, r)
              + E_glob(d, r)
where every local supporting entity and every global GLOW reference anchor
contributes an exact nonnegative additive term to the predicted logit.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eviglow.encoder import prepare_sgns_warm_start, train_joint_encoder
from eviglow.graph import (
    build_training_graph,
    compute_group_distance_targets,
    generate_weighted_random_walks,
    select_farthest_landmarks_weighted,
    sparsify_similarity_union_topk,
)
from eviglow.metrics import compute_heldout_nguyen_diagnostic
from eviglow.semantic_encoder import _sgns


def clean_similarity_matrix(sim: np.ndarray) -> np.ndarray:
    """Symmetrize, clip to [0, 1], and zero self-similarity diagonal."""
    S = np.asarray(sim, dtype=np.float32)
    S = 0.5 * (S + S.T)
    S = np.clip(S, 0.0, 1.0)
    np.fill_diagonal(S, 0.0)
    return S


def build_reference_tables(
    n_diseases: int,
    n_drugs: int,
    ref_pos_pairs: np.ndarray,
) -> dict[str, Any]:
    """Build padded neighbor lookup tables and dense boolean incidence matrix from positive pairs."""
    ref = np.asarray(ref_pos_pairs, dtype=np.int64)
    if ref.ndim != 2 or ref.shape[1] != 2:
        raise ValueError("ref_pos_pairs must have shape (m, 2)")
    Y = np.zeros((n_diseases, n_drugs), dtype=bool)
    if len(ref) > 0:
        if (
            np.any(ref < 0)
            or np.any(ref[:, 0] >= n_diseases)
            or np.any(ref[:, 1] >= n_drugs)
        ):
            raise ValueError("Reference pair indices out of bounds")
        Y[ref[:, 0], ref[:, 1]] = True

    def _pad(rows: np.ndarray) -> torch.Tensor:
        lists = [np.flatnonzero(row) for row in rows]
        width = max(1, max((len(x) for x in lists), default=0))
        table = np.full((len(rows), width), -1, dtype=np.int64)
        for i, nbrs in enumerate(lists):
            if len(nbrs) > 0:
                table[i, : len(nbrs)] = nbrs
        return torch.tensor(table, dtype=torch.long)

    return {
        "n_diseases": int(n_diseases),
        "n_drugs": int(n_drugs),
        "Y_bool": torch.tensor(Y, dtype=torch.bool),
        "diseases_by_drug": _pad(Y.T),
        "drugs_by_disease": _pad(Y),
    }


def build_glow_structural_prior(
    graph: dict[str, Any],
    *,
    num_anchors: int = 64,
    tau_glow: float = 2.0,
    unreach_penalty: float = 30.0,
    seed: int = 2026,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Select farthest-first GLOW anchors on G_train and compute normalized structural profile T0."""
    n_total = int(graph["n_total"])
    k = min(int(num_anchors), n_total)
    landmarks = select_farthest_landmarks_weighted(graph["dist_csr"], num_landmarks=k, seed=seed)
    groups = [np.array([idx], dtype=np.int64) for idx in landmarks]
    D_raw, _ = compute_group_distance_targets(graph["dist_csr"], groups, unreach_penalty=unreach_penalty)
    # Numerically stable softmax(-D / tau)
    scaled = -D_raw.astype(np.float64) / float(tau_glow)
    scaled -= scaled.max(axis=1, keepdims=True)
    exp_d = np.exp(scaled)
    T0 = (exp_d / exp_d.sum(axis=1, keepdims=True)).astype(np.float32)
    T0 = np.clip(T0, 1e-8, 1.0)
    T0 /= T0.sum(axis=1, keepdims=True)
    return T0, groups, D_raw


class DualScaleEviGLOW(nn.Module):
    """Interpretable Dual-Scale Global-Local Drug-Disease Predictor."""

    def __init__(
        self,
        *,
        n_diseases: int,
        n_drugs: int,
        Z_init: np.ndarray,
        S_dd_raw: np.ndarray,
        S_rr_raw: np.ndarray,
        T0_prior: np.ndarray,
        use_global_bridge: bool = True,
        use_glow_prior: bool = True,
        use_raw_similarity: bool = True,
        use_propensity: bool = True,
        use_depth_scaling: bool = True,
        use_dual_bridge: bool = False,
        kl_gate_kappa: float = 5.0,
        init_tau: float = 6.0,
        seed: int = 2026,
    ) -> None:
        super().__init__()
        self.n_diseases = int(n_diseases)
        self.n_drugs = int(n_drugs)
        self.n_total = self.n_diseases + self.n_drugs
        self.num_anchors = int(T0_prior.shape[1])
        self.use_global_bridge = bool(use_global_bridge)
        self.use_glow_prior = bool(use_glow_prior)
        self.use_raw_similarity = bool(use_raw_similarity)
        self.use_propensity = bool(use_propensity)
        self.use_depth_scaling = bool(use_depth_scaling)
        self.use_dual_bridge = bool(use_dual_bridge and use_global_bridge and use_glow_prior)
        self.kl_gate_kappa = float(kl_gate_kappa)

        self.Z = nn.Parameter(torch.tensor(Z_init, dtype=torch.float32))
        self.register_buffer("S_dd", torch.tensor(clean_similarity_matrix(S_dd_raw), dtype=torch.float32))
        self.register_buffer("S_rr", torch.tensor(clean_similarity_matrix(S_rr_raw), dtype=torch.float32))

        if self.use_glow_prior:
            log_t0 = np.log(np.clip(T0_prior, 1e-8, 1.0)).astype(np.float32)
            self.register_buffer("log_T0", torch.tensor(log_t0, dtype=torch.float32))
            self.register_buffer("T0", torch.tensor(T0_prior, dtype=torch.float32))
            delta_init = torch.zeros((self.n_total, self.num_anchors), dtype=torch.float32)
        else:
            uniform = np.full((self.n_total, self.num_anchors), 1.0 / self.num_anchors, dtype=np.float32)
            self.register_buffer("log_T0", torch.tensor(np.log(uniform), dtype=torch.float32))
            self.register_buffer("T0", torch.tensor(uniform, dtype=torch.float32))
            gen = torch.Generator().manual_seed(seed + 1313)
            delta_init = 0.1 * torch.randn((self.n_total, self.num_anchors), generator=gen, dtype=torch.float32)

        self.delta = nn.Parameter(delta_init)
        self.gamma_raw = nn.Parameter(torch.full((self.num_anchors,), -1.0, dtype=torch.float32))

        # Complementary free anchor branch for Dual Bridge (only active when use_dual_bridge=True)
        gen_f = torch.Generator().manual_seed(seed + 2424)
        self.delta_free = nn.Parameter(0.1 * torch.randn((self.n_total, self.num_anchors), generator=gen_f, dtype=torch.float32))
        self.gamma_free_raw = nn.Parameter(torch.full((self.num_anchors,), -1.0, dtype=torch.float32))
        # Frozen training-degree buffers (updated during training setup from Inner_Train_pos only)
        self.register_buffer("train_dis_deg", torch.zeros(self.n_diseases, dtype=torch.float32))
        self.register_buffer("train_drg_deg", torch.zeros(self.n_drugs, dtype=torch.float32))

        # Calibrated entity propensity
        self.b0 = nn.Parameter(torch.tensor(-5.5, dtype=torch.float32))
        self.u_dis = nn.Parameter(torch.zeros(self.n_diseases, dtype=torch.float32))
        self.v_drg = nn.Parameter(torch.zeros(self.n_drugs, dtype=torch.float32))

        # Nonnegative local multi-view channel weights (parameterized directly and clamped >= 0)
        self.alpha_emb_dis = nn.Parameter(torch.tensor(2.5, dtype=torch.float32))
        self.alpha_raw_dis = nn.Parameter(torch.tensor(0.5 if self.use_raw_similarity else 0.0, dtype=torch.float32))
        self.alpha_emb_drg = nn.Parameter(torch.tensor(2.5, dtype=torch.float32))
        self.alpha_raw_drg = nn.Parameter(torch.tensor(0.5 if self.use_raw_similarity else 0.0, dtype=torch.float32))

        # Smooth softmax temperatures (> 0 via softplus) and consensus depth scales (>= 0)
        self.tau_dis_raw = nn.Parameter(torch.tensor(float(init_tau), dtype=torch.float32))
        self.tau_drg_raw = nn.Parameter(torch.tensor(float(init_tau), dtype=torch.float32))
        self.depth_dis = nn.Parameter(torch.tensor(0.10 if self.use_depth_scaling else 0.0, dtype=torch.float32))
        self.depth_drg = nn.Parameter(torch.tensor(0.10 if self.use_depth_scaling else 0.0, dtype=torch.float32))

    def clamp_constraints_(self) -> None:
        with torch.no_grad():
            self.alpha_emb_dis.clamp_(min=0.0)
            self.alpha_emb_drg.clamp_(min=0.0)
            if self.use_raw_similarity:
                self.alpha_raw_dis.clamp_(min=0.0)
                self.alpha_raw_drg.clamp_(min=0.0)
            else:
                self.alpha_raw_dis.zero_()
                self.alpha_raw_drg.zero_()
            if self.use_depth_scaling:
                self.depth_dis.clamp_(min=0.0, max=2.0)
                self.depth_drg.clamp_(min=0.0, max=2.0)
            else:
                self.depth_dis.zero_()
                self.depth_drg.zero_()

    def kernels(self) -> tuple[torch.Tensor, torch.Tensor]:
        unit = F.normalize(self.Z, p=2, dim=1, eps=1e-12)
        zd = unit[: self.n_diseases]
        zr = unit[self.n_diseases :]
        k_dd = (zd @ zd.T).clamp(0.0, 1.0)
        k_rr = (zr @ zr.T).clamp(0.0, 1.0)
        return k_dd, k_rr

    def anchor_profiles(self) -> tuple[torch.Tensor, ...]:
        psi = F.softmax(self.log_T0 + self.delta, dim=1)
        psi_dis = psi[: self.n_diseases]
        psi_drg = psi[self.n_diseases :]
        gamma = float(self.num_anchors) * F.softplus(self.gamma_raw)
        if not self.use_dual_bridge:
            return psi_dis, psi_drg, gamma
        psi_f = F.softmax(self.delta_free, dim=1)
        psi_f_dis = psi_f[: self.n_diseases]
        psi_f_drg = psi_f[self.n_diseases :]
        gamma_f = float(self.num_anchors) * F.softplus(self.gamma_free_raw)
        return psi_dis, psi_drg, gamma, psi_f_dis, psi_f_drg, gamma_f

    def dual_pair_gate(self, d: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        g_d = self.kl_gate_kappa / (self.kl_gate_kappa + self.train_dis_deg[d])
        g_r = self.kl_gate_kappa / (self.kl_gate_kappa + self.train_drg_deg[r])
        return 0.5 * (g_d + g_r)

    def _channel_evidence(
        self,
        K_emb: torch.Tensor,
        K_raw: torch.Tensor,
        candidates: torch.Tensor,
        queries_self: torch.Tensor,
        queries_other: torch.Tensor,
        alpha_emb: torch.Tensor,
        alpha_raw: torch.Tensor,
        tau_raw: torch.Tensor,
        depth_coeff: torch.Tensor,
        edge_drop_mask: torch.Tensor | None,
        transpose_mask: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute attention-weighted multi-view local evidence for one channel."""
        cand_safe = candidates.clamp(min=0)
        valid = (candidates >= 0) & (candidates != queries_self[:, None])
        if edge_drop_mask is not None:
            if not transpose_mask:
                dropped = edge_drop_mask[cand_safe, queries_other[:, None]]
            else:
                dropped = edge_drop_mask[queries_other[:, None], cand_safe]
            valid = valid & (~dropped)

        has_nbr = valid.any(dim=1)
        emb_vals = K_emb[queries_self[:, None], cand_safe]
        raw_vals = K_raw[queries_self[:, None], cand_safe] if self.use_raw_similarity else torch.zeros_like(emb_vals)

        a_e = alpha_emb.clamp(min=0.0)
        a_r = alpha_raw.clamp(min=0.0) if self.use_raw_similarity else torch.zeros_like(alpha_emb)
        denom_mix = (a_e + a_r).clamp(min=1e-6)
        # Convex combination in [0, 1] keeps attention temperature scale-invariant
        attn_sim = (a_e * emb_vals + a_r * raw_vals) / denom_mix
        tau = F.softplus(tau_raw).clamp(min=0.1, max=30.0)

        logits_att = torch.where(valid, tau * attn_sim, torch.full_like(attn_sim, -1e9))
        max_l = torch.where(
            has_nbr[:, None],
            logits_att.max(dim=1, keepdim=True).values,
            torch.zeros((len(queries_self), 1), dtype=attn_sim.dtype, device=attn_sim.device),
        )
        w_unnorm = torch.exp(torch.where(valid, logits_att - max_l, torch.full_like(logits_att, -40.0))) * valid.to(attn_sim.dtype)
        weights = w_unnorm / w_unnorm.sum(dim=1, keepdim=True).clamp(min=1e-12)

        pooled_emb = (weights * emb_vals).sum(dim=1)
        pooled_raw = (weights * raw_vals).sum(dim=1)
        m_cnt = valid.sum(dim=1).to(attn_sim.dtype)
        depth_mult = 1.0 + depth_coeff.clamp(min=0.0) * torch.log1p(m_cnt) if self.use_depth_scaling else torch.ones_like(m_cnt)

        score = depth_mult * (a_e * pooled_emb + a_r * pooled_raw)
        score = torch.where(has_nbr, score, torch.zeros_like(score))
        return score, has_nbr

    def forward_pairs(
        self,
        pairs: torch.Tensor,
        ref_tables: dict[str, Any],
        *,
        edge_drop_mask: torch.Tensor | None = None,
        precomputed_kernels: tuple[torch.Tensor, torch.Tensor] | None = None,
        precomputed_anchors: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute exact decomposed logits for (B, 2) disease/drug pairs."""
        d = pairs[:, 0]
        r = pairs[:, 1]
        K_dd, K_rr = self.kernels() if precomputed_kernels is None else precomputed_kernels

        e_dis_raw, has_dis = self._channel_evidence(
            K_dd,
            self.S_dd,
            ref_tables["diseases_by_drug"][r],
            d,
            r,
            self.alpha_emb_dis,
            self.alpha_raw_dis,
            self.tau_dis_raw,
            self.depth_dis,
            edge_drop_mask,
            transpose_mask=False,
        )
        e_drg_raw, has_drg = self._channel_evidence(
            K_rr,
            self.S_rr,
            ref_tables["drugs_by_disease"][d],
            r,
            d,
            self.alpha_emb_drg,
            self.alpha_raw_drg,
            self.tau_drg_raw,
            self.depth_drg,
            edge_drop_mask,
            transpose_mask=True,
        )

        # R1a two-channel availability scaling
        active = has_dis.to(K_dd.dtype) + has_drg.to(K_dd.dtype)
        r1a_scale = torch.where(active > 0, 2.0 / active.clamp(min=1.0), torch.zeros_like(active))
        e_dis = r1a_scale * e_dis_raw
        e_drg = r1a_scale * e_drg_raw

        if self.use_propensity:
            u_centered = self.u_dis - self.u_dis.mean()
            v_centered = self.v_drg - self.v_drg.mean()
            propensity = self.b0 + u_centered[d] + v_centered[r]
        else:
            propensity = self.b0.expand(len(d))

        if self.use_global_bridge:
            ap = self.anchor_profiles() if precomputed_anchors is None else precomputed_anchors
            if self.use_dual_bridge:
                psi_dis, psi_drg, gamma, psi_f_dis, psi_f_drg, gamma_f = ap
                gate = self.dual_pair_gate(d, r)
                e_s = ((psi_dis[d] * psi_drg[r]) * gamma[None, :]).sum(dim=1)
                e_f = ((psi_f_dis[d] * psi_f_drg[r]) * gamma_f[None, :]).sum(dim=1)
                e_glob = gate * e_s + (1.0 - gate) * e_f
            else:
                psi_dis, psi_drg, gamma = ap
                e_glob = ((psi_dis[d] * psi_drg[r]) * gamma[None, :]).sum(dim=1)
        else:
            e_glob = torch.zeros_like(propensity)

        logits = propensity + e_dis + e_drg + e_glob
        return {
            "logits": logits,
            "propensity": propensity,
            "e_dis": e_dis,
            "e_drg": e_drg,
            "e_glob": e_glob,
            "r1a_scale": r1a_scale,
            "has_dis": has_dis,
            "has_drg": has_drg,
        }


def predict_full_matrix(
    model: DualScaleEviGLOW,
    ref_tables: dict[str, Any],
    *,
    chunk_size: int = 8192,
) -> np.ndarray:
    """Evaluate exact model probabilities across the entire (n_diseases, n_drugs) matrix."""
    model.eval()
    nd, nr = model.n_diseases, model.n_drugs
    grid_d = np.repeat(np.arange(nd, dtype=np.int64), nr)
    grid_r = np.tile(np.arange(nr, dtype=np.int64), nd)
    pairs = torch.tensor(np.column_stack((grid_d, grid_r)), dtype=torch.long)

    probs = np.empty(len(pairs), dtype=np.float64)
    with torch.no_grad():
        K = model.kernels()
        A = model.anchor_profiles() if model.use_global_bridge else None
        for start in range(0, len(pairs), chunk_size):
            out = model.forward_pairs(
                pairs[start : start + chunk_size],
                ref_tables,
                edge_drop_mask=None,
                precomputed_kernels=K,
                precomputed_anchors=A,
            )
            probs[start : start + chunk_size] = torch.sigmoid(out["logits"]).cpu().numpy()
    return probs.reshape(nd, nr)


def predict_pairs(
    model: DualScaleEviGLOW,
    ref_tables: dict[str, Any],
    query_pairs: np.ndarray,
    *,
    chunk_size: int = 8192,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact `(logits, probabilities)` for specified `(d, r)` pairs."""
    model.eval()
    pairs = torch.tensor(np.asarray(query_pairs, dtype=np.int64), dtype=torch.long)
    logits = np.empty(len(pairs), dtype=np.float64)
    with torch.no_grad():
        K = model.kernels()
        A = model.anchor_profiles() if model.use_global_bridge else None
        for start in range(0, len(pairs), chunk_size):
            out = model.forward_pairs(
                pairs[start : start + chunk_size],
                ref_tables,
                edge_drop_mask=None,
                precomputed_kernels=K,
                precomputed_anchors=A,
            )
            logits[start : start + chunk_size] = out["logits"].cpu().numpy()
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
    return logits, probs


def explain_v3_pair(
    model: DualScaleEviGLOW,
    ref_tables: dict[str, Any],
    disease_idx: int,
    drug_idx: int,
    *,
    disease_ids: list[str],
    disease_names: list[str],
    drug_ids: list[str],
    drug_names: list[str],
    anchor_labels: list[str] | None = None,
) -> dict[str, Any]:
    """Produce exact additive explanation breaking logit down into propensity + local entities + GLOW anchors."""
    model.eval()
    with torch.no_grad():
        d = int(disease_idx)
        r = int(drug_idx)
        K_dd, K_rr = model.kernels()
        ap = model.anchor_profiles()
        psi_dis, psi_drg, gamma = ap[:3]
        out = model.forward_pairs(torch.tensor([[d, r]], dtype=torch.long), ref_tables)
        logit = float(out["logits"][0].item())
        prob = float(torch.sigmoid(out["logits"][0]).item())
        r1a = float(out["r1a_scale"][0].item())
        propensity = float(out["propensity"][0].item())

        def _local_list(
            K_emb: torch.Tensor,
            K_raw: torch.Tensor,
            cands: torch.Tensor,
            self_idx: int,
            alpha_emb: torch.Tensor,
            alpha_raw: torch.Tensor,
            tau_raw: torch.Tensor,
            depth_coeff: torch.Tensor,
            ids: list[str],
            names: list[str],
            is_disease: bool,
        ) -> list[dict[str, Any]]:
            valid_idx = [int(x) for x in cands.tolist() if int(x) >= 0 and int(x) != self_idx]
            if not valid_idx:
                return []
            idx_t = torch.tensor(valid_idx, dtype=torch.long)
            emb_v = K_emb[self_idx, idx_t]
            raw_v = K_raw[self_idx, idx_t] if model.use_raw_similarity else torch.zeros_like(emb_v)
            a_e = float(alpha_emb.clamp(min=0.0).item())
            a_r = float(alpha_raw.clamp(min=0.0).item()) if model.use_raw_similarity else 0.0
            denom = max(a_e + a_r, 1e-6)
            attn_sim = (a_e * emb_v + a_r * raw_v) / denom
            tau = float(F.softplus(tau_raw).clamp(min=0.1, max=30.0).item())
            w = torch.softmax(tau * attn_sim, dim=0)
            depth_mult = 1.0 + float(depth_coeff.clamp(min=0.0).item()) * np.log1p(len(valid_idx)) if model.use_depth_scaling else 1.0
            entries = []
            for j, nbr in enumerate(valid_idx):
                wj = float(w[j].item())
                ke = float(emb_v[j].item())
                kr = float(raw_v[j].item())
                ce = r1a * depth_mult * wj * a_e * ke
                cr = r1a * depth_mult * wj * a_r * kr
                entries.append({
                    "entity_idx": nbr,
                    "entity_id": ids[nbr],
                    "entity_name": names[nbr],
                    "known_indication": [disease_ids[nbr], drug_ids[r]] if is_disease else [disease_ids[d], drug_ids[nbr]],
                    "attention_weight": wj,
                    "embedding_cosine_nonneg": ke,
                    "raw_similarity": kr,
                    "emb_logit_contribution": ce,
                    "raw_logit_contribution": cr,
                    "logit_contribution": ce + cr,
                })
            entries.sort(key=lambda item: (-item["logit_contribution"], item["entity_idx"]))
            return entries

        dis_contribs = _local_list(
            K_dd, model.S_dd, ref_tables["diseases_by_drug"][r], d,
            model.alpha_emb_dis, model.alpha_raw_dis, model.tau_dis_raw, model.depth_dis,
            disease_ids, disease_names, True,
        )
        drg_contribs = _local_list(
            K_rr, model.S_rr, ref_tables["drugs_by_disease"][d], r,
            model.alpha_emb_drg, model.alpha_raw_drg, model.tau_drg_raw, model.depth_drg,
            drug_ids, drug_names, False,
        )

        anchor_contribs = []
        if model.use_global_bridge:
            if model.use_dual_bridge:
                psi_dis, psi_drg, gamma, psi_f_dis, psi_f_drg, gamma_f = ap
                gate_val = float(model.dual_pair_gate(torch.tensor([d]), torch.tensor([r]))[0].item())
                g_terms_s = (gate_val * psi_dis[d] * psi_drg[r] * gamma).cpu().numpy()
                g_terms_f = ((1.0 - gate_val) * psi_f_dis[d] * psi_f_drg[r] * gamma_f).cpu().numpy()
                for h in range(len(g_terms_s)):
                    anchor_contribs.append({
                        "anchor_idx": h,
                        "anchor_label": (anchor_labels[h] if anchor_labels is not None else f"anchor_{h}") + "_glow",
                        "branch": "glow_structural",
                        "gate_weight": gate_val,
                        "psi_disease": float(psi_dis[d, h].item()),
                        "psi_drug": float(psi_drg[r, h].item()),
                        "gamma": float(gamma[h].item()),
                        "logit_contribution": float(g_terms_s[h]),
                    })
                    anchor_contribs.append({
                        "anchor_idx": h,
                        "anchor_label": f"free_anchor_{h}",
                        "branch": "free_latent",
                        "gate_weight": 1.0 - gate_val,
                        "psi_disease": float(psi_f_dis[d, h].item()),
                        "psi_drug": float(psi_f_drg[r, h].item()),
                        "gamma": float(gamma_f[h].item()),
                        "logit_contribution": float(g_terms_f[h]),
                    })
            else:
                g_terms = (psi_dis[d] * psi_drg[r] * gamma).cpu().numpy()
                for h in range(len(g_terms)):
                    anchor_contribs.append({
                        "anchor_idx": h,
                        "anchor_label": anchor_labels[h] if anchor_labels is not None else f"anchor_{h}",
                        "psi_disease": float(psi_dis[d, h].item()),
                        "psi_drug": float(psi_drg[r, h].item()),
                        "gamma": float(gamma[h].item()),
                        "logit_contribution": float(g_terms[h]),
                    })
            anchor_contribs.sort(key=lambda item: (-item["logit_contribution"], item["anchor_idx"]))

        reconstructed = (
            propensity
            + sum(x["logit_contribution"] for x in dis_contribs)
            + sum(x["logit_contribution"] for x in drg_contribs)
            + sum(x["logit_contribution"] for x in anchor_contribs)
        )
        err = abs(logit - reconstructed)
        if err > 1e-5:
            raise AssertionError(f"v3 additive attribution mismatch: {logit} vs {reconstructed} (err={err})")

        return {
            "disease_idx": d,
            "disease_id": disease_ids[d],
            "disease_name": disease_names[d],
            "drug_idx": r,
            "drug_id": drug_ids[r],
            "drug_name": drug_names[r],
            "predicted_logit": logit,
            "predicted_probability": prob,
            "propensity_logit": propensity,
            "r1a_availability_factor": r1a,
            "local_disease_logit": float(out["e_dis"][0].item()),
            "local_drug_logit": float(out["e_drg"][0].item()),
            "global_bridge_logit": float(out["e_glob"][0].item()),
            "supporting_diseases": dis_contribs,
            "supporting_drugs": drg_contribs,
            "global_anchors": anchor_contribs,
            "reconstruction_error": err,
        }


def _sample_dense_sim_loss(
    model: DualScaleEviGLOW,
    *,
    sample_size: int,
    rng: torch.Generator,
) -> torch.Tensor:
    unit = F.normalize(model.Z, p=2, dim=1, eps=1e-12)
    zd = unit[: model.n_diseases]
    zr = unit[model.n_diseases :]
    d1 = torch.randint(0, model.n_diseases, (sample_size,), generator=rng)
    d2 = torch.randint(0, model.n_diseases, (sample_size,), generator=rng)
    r1 = torch.randint(0, model.n_drugs, (sample_size,), generator=rng)
    r2 = torch.randint(0, model.n_drugs, (sample_size,), generator=rng)
    cos_d = (zd[d1] * zd[d2]).sum(dim=1)
    cos_r = (zr[r1] * zr[r2]).sum(dim=1)
    target_d = model.S_dd[d1, d2]
    target_r = model.S_rr[r1, r2]
    mask_d = d1 != d2
    mask_r = r1 != r2
    loss_d = F.mse_loss(cos_d[mask_d], target_d[mask_d]) if mask_d.any() else torch.zeros((), dtype=torch.float32)
    loss_r = F.mse_loss(cos_r[mask_r], target_r[mask_r]) if mask_r.any() else torch.zeros((), dtype=torch.float32)
    return 0.5 * (loss_d + loss_r)


def train_dual_scale_v3(
    *,
    n_diseases: int,
    n_drugs: int,
    inner_train_pos: np.ndarray,
    inner_val_pairs: np.ndarray,
    inner_val_labels: np.ndarray,
    disease_sim: np.ndarray,
    drug_sim: np.ndarray,
    variant_cfg: dict[str, Any],
    precomputed_init: dict[str, Any] | None = None,
    seed: int = 2026,
) -> tuple[DualScaleEviGLOW, dict[str, Any]]:
    """Train Dual-Scale EviGLOW (v3) on Inner_Train with dynamic edge masking and Inner_Val early stopping."""
    n_total = n_diseases + n_drugs
    num_anchors = int(variant_cfg.get("num_anchors", 64))
    emb_dim = int(variant_cfg.get("embedding_dim", 64))

    if precomputed_init is None:
        dis_edges = sparsify_similarity_union_topk(disease_sim, k=int(variant_cfg.get("sparsify_k", 10)))
        drg_edges = sparsify_similarity_union_topk(drug_sim, k=int(variant_cfg.get("sparsify_k", 10)))
        graph = build_training_graph(
            n_diseases,
            n_drugs,
            inner_train_pos,
            dis_edges,
            drg_edges,
            eps_min=float(variant_cfg.get("eps_min_weight", 1e-4)),
        )
        walks = generate_weighted_random_walks(
            graph["walk_csr"],
            num_walks=int(variant_cfg.get("num_walks", 10)),
            walk_length=int(variant_cfg.get("walk_length", 30)),
            seed=seed,
        )
        ws = prepare_sgns_warm_start(
            walks,
            n_nodes=n_total,
            embedding_dim=emb_dim,
            window=int(variant_cfg.get("w2v_window", 10)),
            negative=int(variant_cfg.get("w2v_negative", 5)),
            w2v_epochs=int(variant_cfg.get("w2v_epochs", 10)),
            seed=seed,
        )
        T0, groups, D_raw = build_glow_structural_prior(
            graph,
            num_anchors=num_anchors,
            tau_glow=float(variant_cfg.get("tau_glow", 2.0)),
            unreach_penalty=float(variant_cfg.get("unreach_penalty", 30.0)),
            seed=seed,
        )
        # Run short GLOW joint warm-start when use_glow_prior=True (or walk-only when False)
        use_glow = bool(variant_cfg.get("use_glow_prior", True))
        Z_start, _ = train_joint_encoder(
            walks,
            n_total,
            groups,
            D_raw,
            embedding_dim=emb_dim,
            joint_epochs=int(variant_cfg.get("init_joint_epochs", 15)),
            steps_per_epoch=int(variant_cfg.get("init_steps_per_epoch", 24)),
            lambda_struct=float(variant_cfg.get("init_lambda_struct", 5.0)) if use_glow else 0.0,
            seed=seed,
            prefer_mps=False,
            precomputed_warm_start=ws,
        )
    else:
        Z_start = precomputed_init["Z_glow"] if variant_cfg.get("use_glow_prior", True) else precomputed_init["Z_walk"]
        T0 = precomputed_init["T0"]
        ws = precomputed_init["ws"]
        groups = precomputed_init["groups"]

    ref_tables = build_reference_tables(n_diseases, n_drugs, inner_train_pos)
    Y_bool = ref_tables["Y_bool"]
    # Build complete negative pool per disease strictly excluding ALL Inner_Train_pos AND Inner_Val!
    # Wait: Inner_Val negatives ARE unknown benchmark zeros, whereas Inner_Val positives MUST NOT be sampled as negatives!
    # To avoid any validation-pair overlap cleanly, exclude ALL inner_val_pairs from negative sampling too.
    forbidden = Y_bool.clone()
    if len(inner_val_pairs) > 0:
        ivp = np.asarray(inner_val_pairs, dtype=np.int64)
        forbidden[ivp[:, 0], ivp[:, 1]] = True

    neg_by_dis: list[np.ndarray] = []
    for d in range(n_diseases):
        neg_by_dis.append(np.flatnonzero(~forbidden[d].numpy()))
    all_neg_d, all_neg_r = np.nonzero(~forbidden.numpy())
    all_neg_pairs = np.column_stack((all_neg_d, all_neg_r)).astype(np.int64)

    pos_pairs_t = torch.tensor(np.asarray(inner_train_pos, dtype=np.int64), dtype=torch.long)
    all_neg_t = torch.tensor(all_neg_pairs, dtype=torch.long)

    # Node positive degrees inside Inner_Train for optional degree-gated GLOW KL
    node_deg = np.zeros(n_total, dtype=np.float32)
    node_deg[:n_diseases] = Y_bool.numpy().sum(axis=1)
    node_deg[n_diseases:] = Y_bool.numpy().sum(axis=0)
    kl_kappa = float(variant_cfg.get("kl_gate_kappa", 5.0))
    if bool(variant_cfg.get("degree_gated_kl", False)):
        kl_node_gate = torch.tensor(kl_kappa / (kl_kappa + node_deg), dtype=torch.float32)
    else:
        kl_node_gate = torch.ones(n_total, dtype=torch.float32)

    torch.manual_seed(seed)
    model = DualScaleEviGLOW(
        n_diseases=n_diseases,
        n_drugs=n_drugs,
        Z_init=Z_start,
        S_dd_raw=disease_sim,
        S_rr_raw=drug_sim,
        T0_prior=T0,
        use_global_bridge=bool(variant_cfg.get("use_global_bridge", True)),
        use_glow_prior=bool(variant_cfg.get("use_glow_prior", True)),
        use_raw_similarity=bool(variant_cfg.get("use_raw_similarity", True)),
        use_propensity=bool(variant_cfg.get("use_propensity", True)),
        use_depth_scaling=bool(variant_cfg.get("use_depth_scaling", True)),
        use_dual_bridge=bool(variant_cfg.get("use_dual_bridge", False)),
        kl_gate_kappa=float(variant_cfg.get("kl_gate_kappa", 5.0)),
        init_tau=float(variant_cfg.get("init_tau", 6.0)),
        seed=seed,
    )
    with torch.no_grad():
        model.train_dis_deg.copy_(torch.tensor(node_deg[:n_diseases], dtype=torch.float32))
        model.train_drg_deg.copy_(torch.tensor(node_deg[n_diseases:], dtype=torch.float32))

    centers = torch.tensor(ws["centers"], dtype=torch.long)
    contexts = torch.tensor(ws["contexts"], dtype=torch.long)
    noise = torch.tensor(ws["noise"], dtype=torch.float32)
    C_sgns = nn.Parameter(torch.tensor(ws["C_init"], dtype=torch.float32))

    lr = float(variant_cfg.get("lr", 1e-3))
    wd = float(variant_cfg.get("weight_decay", 1e-4))
    optimizer = torch.optim.AdamW(
        [
            {"params": [model.Z, C_sgns], "lr": lr, "weight_decay": wd},
            {"params": [model.delta, model.delta_free, model.u_dis, model.v_drg], "lr": lr, "weight_decay": wd},
            {
                "params": [
                    model.gamma_raw,
                    model.gamma_free_raw,
                    model.b0,
                    model.alpha_emb_dis,
                    model.alpha_raw_dis,
                    model.alpha_emb_drg,
                    model.alpha_raw_drg,
                    model.tau_dis_raw,
                    model.tau_drg_raw,
                    model.depth_dis,
                    model.depth_drg,
                ],
                "lr": lr * 2.0,
                "weight_decay": 0.0,
            },
        ]
    )

    max_epochs = int(variant_cfg.get("max_epochs", 80))
    steps_per_epoch = int(variant_cfg.get("steps_per_epoch", 12))
    eval_every = int(variant_cfg.get("eval_every", 2))
    patience = int(variant_cfg.get("patience", 8))
    pos_bs = min(int(variant_cfg.get("pos_batch_size", 256)), len(pos_pairs_t))
    neg_global_bs = min(int(variant_cfg.get("neg_batch_size", 2048)), len(all_neg_t))
    nce_neg_k = int(variant_cfg.get("nce_neg_k", 24))
    tau_nce = float(variant_cfg.get("tau_nce", 1.0))
    w_pu_neg = float(variant_cfg.get("pu_neg_weight", 0.5))
    w_infonce = float(variant_cfg.get("infonce_weight", 0.25))
    w_kl = float(variant_cfg.get("kl_weight", 0.05)) if model.use_glow_prior and model.use_global_bridge else 0.0
    w_sim = float(variant_cfg.get("sim_weight", 0.05))
    w_sgns = float(variant_cfg.get("sgns_weight", 0.05))
    w_prop_l2 = float(variant_cfg.get("prop_l2", 5e-3))
    w_head_l2 = float(variant_cfg.get("head_l2", 1e-4))
    edge_drop_extra = float(variant_cfg.get("edge_drop_extra", 0.10))
    w2v_neg = int(variant_cfg.get("w2v_negative", 5))

    rng_np = np.random.default_rng(seed + 4242)
    rng_t = torch.Generator().manual_seed(seed + 5252)

    val_pairs_np = np.asarray(inner_val_pairs, dtype=np.int64)
    val_labels_np = np.asarray(inner_val_labels, dtype=np.int64)

    def _eval_inner_val() -> tuple[float, float]:
        _, probs_val = predict_pairs(model, ref_tables, val_pairs_np)
        diag = compute_heldout_nguyen_diagnostic(val_pairs_np, val_labels_np, probs_val, n_diseases)
        from sklearn.metrics import average_precision_score
        val_ap = float(average_precision_score(val_labels_np, probs_val))
        return float(diag["diag_nguyen_heldout_aupr"]), val_ap

    best_score, best_ap = _eval_inner_val()
    best_epoch = -1
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_improve = 0
    history: list[dict[str, Any]] = [{"epoch": -1, "val_aupr": best_score, "val_ap": best_ap}]

    # Prior-adjusted BCE positive weight (keeps BCE well-behaved under balanced batching + PU weighting)
    base_neg_pos_ratio = max(1.0, len(all_neg_pairs) / max(1, len(inner_train_pos)))

    for epoch in range(max_epochs):
        model.train()
        ep_loss = 0.0
        for _ in range(steps_per_epoch):
            optimizer.zero_grad()

            p_idx = torch.randint(0, len(pos_pairs_t), (pos_bs,), generator=rng_t)
            pos_b = pos_pairs_t[p_idx]
            n_idx = torch.randint(0, len(all_neg_t), (neg_global_bs,), generator=rng_t)
            neg_b = all_neg_t[n_idx]

            # Dynamic edge-dropout mask: strictly mask current batch positives + small stochastic extra dropout
            edge_mask = torch.zeros((n_diseases, n_drugs), dtype=torch.bool)
            if edge_drop_extra > 0.0:
                rand_drop = torch.rand((n_diseases, n_drugs), generator=rng_t) < edge_drop_extra
                edge_mask = rand_drop & Y_bool
            edge_mask[pos_b[:, 0], pos_b[:, 1]] = True

            # Sample column-matched negatives per positive for disease-wise InfoNCE
            pos_d_np = pos_b[:, 0].numpy()
            elig_mask = np.array([len(neg_by_dis[int(di)]) > 0 for di in pos_d_np], dtype=bool)
            elig_pos_b = pos_b[torch.tensor(elig_mask, dtype=torch.bool)]
            n_elig = int(elig_mask.sum())
            if n_elig > 0:
                nce_neg_r = np.empty((n_elig, nce_neg_k), dtype=np.int64)
                for i, di in enumerate(pos_d_np[elig_mask]):
                    pool = neg_by_dis[int(di)]
                    nce_neg_r[i] = rng_np.choice(pool, size=nce_neg_k, replace=len(pool) < nce_neg_k)
                nce_pairs = torch.tensor(
                    np.column_stack((np.repeat(pos_d_np[elig_mask], nce_neg_k), nce_neg_r.ravel())),
                    dtype=torch.long,
                )

            K_curr = model.kernels()
            A_curr = model.anchor_profiles() if model.use_global_bridge else None

            out_pos = model.forward_pairs(pos_b, ref_tables, edge_drop_mask=edge_mask, precomputed_kernels=K_curr, precomputed_anchors=A_curr)
            out_neg = model.forward_pairs(neg_b, ref_tables, edge_drop_mask=edge_mask, precomputed_kernels=K_curr, precomputed_anchors=A_curr)

            # Prior-adjusted BCE positive weight (keeps BCE well-behaved under balanced batching + PU weighting)
            # Match negative empirical weight gently with w_pu_neg so global probability calibration stays high
            bce_pos = F.binary_cross_entropy_with_logits(out_pos["logits"], torch.ones_like(out_pos["logits"]))
            bce_neg = F.binary_cross_entropy_with_logits(out_neg["logits"], torch.zeros_like(out_neg["logits"]))
            loss_bce = (bce_pos + w_pu_neg * bce_neg) / (1.0 + w_pu_neg)

            loss = loss_bce
            if n_elig > 0:
                out_nce = model.forward_pairs(nce_pairs, ref_tables, edge_drop_mask=edge_mask, precomputed_kernels=K_curr, precomputed_anchors=A_curr)
                pos_elig_logits = out_pos["logits"][torch.tensor(elig_mask, dtype=torch.bool)]
                nce_logits = torch.cat(
                    [pos_elig_logits.unsqueeze(1), out_nce["logits"].view(n_elig, nce_neg_k)],
                    dim=1,
                ) / tau_nce
                loss_nce = F.cross_entropy(nce_logits, torch.zeros(n_elig, dtype=torch.long))
                loss = loss + w_infonce * loss_nce

            if w_kl > 0.0 and A_curr is not None:
                psi_all = torch.cat([A_curr[0], A_curr[1]], dim=0).clamp(min=1e-12)
                per_node_kl = (model.T0 * (torch.log(model.T0.clamp(min=1e-12)) - torch.log(psi_all))).sum(dim=1)
                loss_kl = (kl_node_gate * per_node_kl).mean()
                loss = loss + w_kl * loss_kl

            if w_sim > 0.0:
                loss = loss + w_sim * _sample_dense_sim_loss(model, sample_size=1024, rng=rng_t)

            if w_sgns > 0.0 and len(centers) > 0:
                w_bs = min(2048, len(centers))
                w_idx = torch.randint(0, len(centers), (w_bs,), generator=rng_t)
                negs_w = torch.multinomial(noise, w_bs * w2v_neg, replacement=True, generator=rng_t).view(w_bs, w2v_neg)
                loss = loss + w_sgns * _sgns(model.Z, C_sgns, {"u": centers[w_idx], "v": contexts[w_idx], "neg": negs_w})

            if model.use_propensity:
                loss = loss + w_prop_l2 * 0.5 * (model.u_dis.square().mean() + model.v_drg.square().mean())

            head_reg = (
                model.alpha_emb_dis.square()
                + model.alpha_raw_dis.square()
                + model.alpha_emb_drg.square()
                + model.alpha_raw_drg.square()
            )
            if model.use_global_bridge:
                head_reg = head_reg + (F.softplus(model.gamma_raw).square().mean())
                if model.use_dual_bridge:
                    head_reg = head_reg + (F.softplus(model.gamma_free_raw).square().mean())
            loss = loss + w_head_l2 * head_reg

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite v3 training loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + [C_sgns], 5.0, error_if_nonfinite=True)
            optimizer.step()
            model.clamp_constraints_()
            ep_loss += float(loss.detach().item())

        if (epoch + 1) % eval_every == 0 or epoch == max_epochs - 1:
            val_aupr, val_ap = _eval_inner_val()
            history.append({
                "epoch": int(epoch),
                "train_loss": ep_loss / steps_per_epoch,
                "val_aupr": val_aupr,
                "val_ap": val_ap,
            })
            # Selection purely on Inner_Val partial Nguyen AUPR (outer test remains sealed!)
            if val_aupr > best_score + 1e-5:
                best_score = val_aupr
                best_ap = val_ap
                best_epoch = int(epoch)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

    model.load_state_dict(best_state)
    model.eval()
    return model, {
        "best_epoch": int(best_epoch),
        "best_inner_val_aupr": float(best_score),
        "best_inner_val_ap": float(best_ap),
        "epochs_run": int(history[-1]["epoch"] + 1 if history[-1]["epoch"] >= 0 else 0),
        "history": history,
        "learned_params": {
            "b0": float(model.b0.item()),
            "alpha_emb_dis": float(model.alpha_emb_dis.item()),
            "alpha_raw_dis": float(model.alpha_raw_dis.item()),
            "alpha_emb_drg": float(model.alpha_emb_drg.item()),
            "alpha_raw_drg": float(model.alpha_raw_drg.item()),
            "tau_dis": float(F.softplus(model.tau_dis_raw).item()),
            "tau_drg": float(F.softplus(model.tau_drg_raw).item()),
            "depth_dis": float(model.depth_dis.item()),
            "depth_drg": float(model.depth_drg.item()),
            "gamma_mean": float(F.softplus(model.gamma_raw).mean().item()) if model.use_global_bridge else 0.0,
            "gamma_max": float(F.softplus(model.gamma_raw).max().item()) if model.use_global_bridge else 0.0,
            "u_dis_std": float(model.u_dis.std().item()),
            "v_drg_std": float(model.v_drg.std().item()),
        },
        "base_neg_pos_ratio": float(base_neg_pos_ratio),
    }
