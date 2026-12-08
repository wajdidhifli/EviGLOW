"""Clean public scikit-learn-style API for EviGLOW.

Provides the `EviGLOW` estimator with:
  - `fit(Y_train, disease_sim, drug_sim)`
  - `predict(pairs=None, *, return_logits=False)`
  - `explain_pair(disease_idx, drug_idx, *, disease_names=None, drug_names=None, top_k=5)`
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from scipy.special import expit

from eviglow.availability_head import fit_head
from eviglow.encoder import prepare_sgns_warm_start, train_joint_encoder
from eviglow.graph import (
    build_training_graph,
    compute_group_distance_targets,
    generate_weighted_random_walks,
    select_farthest_landmarks_weighted,
    sparsify_similarity_union_topk,
)
from eviglow.heads import compute_evidence_features
from eviglow.task_pipeline import episode_partitions, mean_logits
from eviglow.v3_model import clean_similarity_matrix
from eviglow.v5_calibrated import (
    VARIANTS,
    _calibrate_sgns_gamma,
    predict_v5_pairs,
    train_v5_episode,
)
from eviglow.v6_replication import LOCKED_FORMULA, apply_locked_spectral_formula
from eviglow.v6_spectral import _knn_impute_zero_slices, compute_spectral_evidence_matrix


class EviGLOW:
    """Interpretable additive graph decoder paired with closed-form kernel ridge spectral evidence.

    Parameters
    ----------
    embedding_dim : int, default=64
        Dimensionality of node embeddings.
    n_landmarks_init : int, default=32
        Number of farthest-first landmarks for GLOW initialization.
    sparsify_k : int, default=10
        Top-k within-type neighbors retained when building the training graph.
    num_walks : int, default=10
        Random walks per node for SGNS warm start.
    walk_length : int, default=30
        Length of each random walk.
    joint_epochs : int, default=25
        Number of epochs for GLOW structural alignment.
    w_lin : float, default=2.0
        Linear spectral fusion weight in Eq. (5).
    w_tail : float, default=2.5
        All-pair log-tail spectral fusion weight in Eq. (5).
    w_cold_tail : float, default=4.0
        Additional cold-pair log-tail fusion weight in Eq. (5). Set to 0.0 for the no-cold-bonus variant.
    k_knn : int, default=10
        Nearest neighbors used for zero-degree row/column imputation in the spectral branch.
    c_spec : float, default=0.04
        Spectral Tikhonov regularization scale.
    seed : int, default=2026
        Random seed for deterministic training.
    """

    def __init__(
        self,
        *,
        embedding_dim: int = 64,
        n_landmarks_init: int = 32,
        sparsify_k: int = 10,
        num_walks: int = 10,
        walk_length: int = 30,
        w2v_window: int = 10,
        w2v_negative: int = 5,
        w2v_epochs: int = 10,
        joint_epochs: int = 25,
        steps_per_epoch: int = 32,
        batch_size: int = 4096,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        lambda_struct: float = 5.0,
        w_lin: float = float(LOCKED_FORMULA["w_lin"]),
        w_tail: float = float(LOCKED_FORMULA["w_tail"]),
        w_cold_tail: float = float(LOCKED_FORMULA["w_cold_tail"]),
        k_knn: int = int(LOCKED_FORMULA["k_knn"]),
        c_spec: float = float(LOCKED_FORMULA["c_spec"]),
        tail_scale: float = float(LOCKED_FORMULA["tail_scale"]),
        seed: int = 2026,
    ) -> None:
        self.embedding_dim = int(embedding_dim)
        self.n_landmarks_init = int(n_landmarks_init)
        self.sparsify_k = int(sparsify_k)
        self.num_walks = int(num_walks)
        self.walk_length = int(walk_length)
        self.w2v_window = int(w2v_window)
        self.w2v_negative = int(w2v_negative)
        self.w2v_epochs = int(w2v_epochs)
        self.joint_epochs = int(joint_epochs)
        self.steps_per_epoch = int(steps_per_epoch)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.lambda_struct = float(lambda_struct)
        self.w_lin = float(w_lin)
        self.w_tail = float(w_tail)
        self.w_cold_tail = float(w_cold_tail)
        self.k_knn = int(k_knn)
        self.c_spec = float(c_spec)
        self.tail_scale = float(tail_scale)
        self.seed = int(seed)

        self._fitted = False

    def fit(
        self,
        Y_train: np.ndarray,
        disease_sim: np.ndarray,
        drug_sim: np.ndarray,
        *,
        train_pairs: np.ndarray | None = None,
    ) -> "EviGLOW":
        """Fit the 3-episode EviGLOW base decoder and closed-form spectral branch strictly on training data."""
        Y = np.asarray(Y_train, dtype=np.int64)
        if Y.ndim != 2 or 0 in Y.shape:
            raise ValueError("Y_train must be a nonempty 2D binary matrix of shape (n_diseases, n_drugs)")
        n_diseases, n_drugs = Y.shape
        Sd = np.asarray(disease_sim, dtype=np.float64)
        Sr = np.asarray(drug_sim, dtype=np.float64)
        if Sd.shape != (n_diseases, n_diseases) or Sr.shape != (n_drugs, n_drugs):
            raise ValueError("Similarity matrix dimensions must match Y_train")

        if train_pairs is None:
            d_grid, r_grid = np.meshgrid(np.arange(n_diseases), np.arange(n_drugs), indexing="ij")
            tp = np.column_stack([d_grid.ravel(), r_grid.ravel()]).astype(np.int64)
        else:
            tp = np.asarray(train_pairs, dtype=np.int64)
        tl = Y[tp[:, 0], tp[:, 1]].astype(np.int64)
        train_pos = tp[tl == 1]
        if len(train_pos) == 0:
            raise ValueError("Y_train must contain at least one positive indication")

        dis_edges = sparsify_similarity_union_topk(Sd, k=self.sparsify_k)
        drg_edges = sparsify_similarity_union_topk(Sr, k=self.sparsify_k)

        dummy_test = np.zeros((0, 2), dtype=np.int64)
        parts = episode_partitions(tp, tl, dummy_test, seed=self.seed + 17)
        vflags = dict(VARIANTS["v5_multihop_glow_staticT"])
        vflags["num_anchors"] = min(int(vflags.get("num_anchors", 256)), n_diseases + n_drugs)

        self.models_: list[Any] = []
        self.episode_infos_: list[dict[str, Any]] = []
        for e, (support, queries, labels) in enumerate(parts):
            ep_seed = self.seed + 101 * (e + 1)
            graph = build_training_graph(
                n_diseases, n_drugs, support, dis_edges, drg_edges, eps_min=1e-4
            )
            n_lm = min(self.n_landmarks_init, graph["dist_csr"].shape[0])
            landmarks = select_farthest_landmarks_weighted(
                graph["dist_csr"], num_landmarks=n_lm, seed=self.seed
            )
            groups = [np.array([int(lm)], dtype=np.int64) for lm in landmarks]
            D_graph, _ = compute_group_distance_targets(graph["dist_csr"], groups, unreach_penalty=20.0)
            walks = generate_weighted_random_walks(
                graph["walk_csr"], num_walks=self.num_walks, walk_length=self.walk_length, seed=ep_seed
            )
            ws = prepare_sgns_warm_start(
                walks,
                graph["walk_csr"].shape[0],
                embedding_dim=self.embedding_dim,
                window=self.w2v_window,
                negative=self.w2v_negative,
                w2v_epochs=self.w2v_epochs,
                seed=ep_seed,
            )
            init_glow: dict[str, np.ndarray] = {}
            train_joint_encoder(
                [],
                graph["walk_csr"].shape[0],
                groups,
                D_graph,
                embedding_dim=self.embedding_dim,
                window=self.w2v_window,
                negative=self.w2v_negative,
                w2v_epochs=self.w2v_epochs,
                joint_epochs=self.joint_epochs,
                steps_per_epoch=self.steps_per_epoch,
                batch_size=self.batch_size,
                lr=self.lr,
                weight_decay=self.weight_decay,
                lambda_struct=self.lambda_struct,
                grad_clip=5.0,
                seed=ep_seed,
                prefer_mps=False,
                precomputed_warm_start=ws,
                selected_state=init_glow,
            )
            f_g = compute_evidence_features(
                init_glow["Z"], n_diseases, support, queries, aggregations=("top3",)
            )["top3"]
            h_g = fit_head(f_g, labels, "available_rescaled", lambda_head=1e-4)
            fg = _calibrate_sgns_gamma(init_glow["Z"], ws, h_g, support, queries, labels, n_diseases, ep_seed)
            model, info = train_v5_episode(
                initial_state=init_glow,
                frozen_head=h_g,
                support=support,
                query_pairs=queries,
                query_labels=labels,
                ws=ws,
                disease_sim=Sd,
                drug_sim=Sr,
                n_diseases=n_diseases,
                n_drugs=n_drugs,
                fixed_gamma=fg,
                variant_cfg=vflags,
                seed=ep_seed,
            )
            self.models_.append(model)
            self.episode_infos_.append(info)

        self.n_diseases_ = n_diseases
        self.n_drugs_ = n_drugs
        self.train_pos_ = train_pos
        self.disease_sim_ = Sd
        self.drug_sim_ = Sr
        self.spectral_ = compute_spectral_evidence_matrix(
            n_diseases,
            n_drugs,
            train_pos,
            Sd,
            Sr,
            k_knn=self.k_knn,
            c_spec=self.c_spec,
            n_glow_iters=0,
            tail_scale=self.tail_scale,
        )
        self._fitted = True
        return self

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("EviGLOW instance is not fitted yet. Call `fit(...)` first.")

    def predict(
        self,
        pairs: np.ndarray | None = None,
        *,
        return_logits: bool = False,
    ) -> np.ndarray:
        """Predict fused EviGLOW probabilities (or logits) for `pairs` or the full (D, R) matrix."""
        self._check_fitted()
        full_matrix = pairs is None
        if full_matrix:
            d_grid, r_grid = np.meshgrid(
                np.arange(self.n_diseases_), np.arange(self.n_drugs_), indexing="ij"
            )
            query = np.column_stack([d_grid.ravel(), r_grid.ravel()]).astype(np.int64)
        else:
            query = np.asarray(pairs, dtype=np.int64)

        ep_logits = [
            predict_v5_pairs(
                m,
                self.train_pos_,
                query,
                disease_sim=self.disease_sim_,
                drug_sim=self.drug_sim_,
                ep_info=inf,
                refresh_glow=False,
            )
            for m, inf in zip(self.models_, self.episode_infos_)
        ]
        l0, _ = mean_logits(ep_logits)
        d, r = query[:, 0], query[:, 1]
        rx = self.spectral_["rel_x"][d, r]
        tx = self.spectral_["tail_x"][d, r]
        cg = self.spectral_["cold_mask"][d, r].astype(np.float64)
        fused = l0 + self.w_lin * rx + (self.w_tail + self.w_cold_tail * cg) * tx
        out = fused if return_logits else expit(np.clip(fused, -30.0, 30.0))
        return out.reshape(self.n_diseases_, self.n_drugs_) if full_matrix else out

    def explain_pair(
        self,
        disease_idx: int,
        drug_idx: int,
        *,
        disease_names: list[str] | None = None,
        drug_names: list[str] | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Return exact additive logit components, top landmark anchors, and signed spectral terms for (d, r)."""
        self._check_fitted()
        d, r = int(disease_idx), int(drug_idx)
        d_names = disease_names or [f"disease_{i}" for i in range(self.n_diseases_)]
        r_names = drug_names or [f"drug_{j}" for j in range(self.n_drugs_)]

        pair_arr = np.array([[d, r]], dtype=np.int64)
        comp_accum: dict[str, float] = {
            "intercept": 0.0,
            "entity_propensities": 0.0,
            "local_disease": 0.0,
            "local_drug": 0.0,
            "densities": 0.0,
            "paths_3edge": 0.0,
            "landmark_bridge": 0.0,
        }
        anchor_contrib: dict[int, float] = {}
        ep_logits: list[float] = []

        for m, inf in zip(self.models_, self.episode_infos_):
            # Refresh raw multihop buffers on outer-training positives
            logit_e = float(
                predict_v5_pairs(
                    m,
                    self.train_pos_,
                    pair_arr,
                    disease_sim=self.disease_sim_,
                    drug_sim=self.drug_sim_,
                    ep_info=inf,
                    refresh_glow=False,
                )[0]
            )
            ep_logits.append(logit_e)
            with torch.no_grad():
                from eviglow.task_evidence import reference_index
                from eviglow.v5_calibrated import fast_top3_features

                ref_idx = reference_index(self.n_diseases_, self.n_drugs_, self.train_pos_)
                supp_mat = torch.zeros((self.n_diseases_, self.n_drugs_), dtype=torch.float32)
                supp_mat[self.train_pos_[:, 0], self.train_pos_[:, 1]] = 1.0
                K, A, fd, fr, m3_z = m.precompute_step(ref_idx, supp_mat)
                feats = fast_top3_features(m.Z, ref_idx, torch.tensor(pair_arr, dtype=torch.long), precomputed=K)[0]
                th = m.theta.detach()
                u_c = m.u_dis - m.u_dis.mean()
                v_c = m.v_drg - m.v_drg.mean()
                comp_accum["intercept"] += float(th[0]) / 3.0
                comp_accum["entity_propensities"] += float(u_c[d] + v_c[r]) / 3.0
                comp_accum["local_disease"] += float(th[1] * feats[0]) / 3.0
                comp_accum["local_drug"] += float(th[2] * feats[1]) / 3.0
                dens = (
                    float(th[3] * fd[d, r] + th[4] * fr[d, r] + th[5] * m.kd_raw[d, r] + th[6] * m.kr_raw[d, r])
                    if (m.use_density and fd is not None and fr is not None)
                    else 0.0
                )
                paths = (
                    float(th[7] * m3_z[d, r] + th[8] * m.m3_raw[d, r])
                    if (m.use_motif3 and m3_z is not None)
                    else 0.0
                )
                comp_accum["densities"] += dens / 3.0
                comp_accum["paths_3edge"] += paths / 3.0
                if A is not None:
                    psi_d, psi_r, gamma = A
                    c_vec = (psi_d[d] * psi_r[r] * gamma).cpu().numpy()
                    comp_accum["landmark_bridge"] += float(c_vec.sum()) / 3.0
                    for h, node_idx in enumerate(inf["landmarks"]):
                        anchor_contrib[int(node_idx)] = anchor_contrib.get(int(node_idx), 0.0) + float(c_vec[h]) / 3.0

        l0 = float(np.mean(ep_logits))
        rx = float(self.spectral_["rel_x"][d, r])
        tx = float(self.spectral_["tail_x"][d, r])
        cg = bool(self.spectral_["cold_mask"][d, r])
        spec_shift = float(self.w_lin * rx + (self.w_tail + self.w_cold_tail * float(cg)) * tx)
        l_final = l0 + spec_shift

        # Exact signed entity terms inside unclipped X_tilde (Eq. 10)
        Sd = clean_similarity_matrix(self.disease_sim_).astype(np.float64)
        np.fill_diagonal(Sd, 1.0)
        Sr = clean_similarity_matrix(self.drug_sim_).astype(np.float64)
        np.fill_diagonal(Sr, 1.0)
        Sd0, Sr0 = Sd.copy(), Sr.copy()
        np.fill_diagonal(Sd0, 0.0)
        np.fill_diagonal(Sr0, 0.0)
        ev_r, vec_r = np.linalg.eigh(Sr)
        ev_d, vec_d = np.linalg.eigh(Sd)
        ev_r = np.clip(ev_r, 0.0, None)
        ev_d = np.clip(ev_d, 0.0, None)
        lam_r = max(self.c_spec * float(ev_r.max()), 0.2)
        lam_d = max(self.c_spec * float(ev_d.max()), 0.2)
        H_R = (vec_r * (ev_r / (ev_r + lam_r))[None, :]) @ vec_r.T
        H_D = (vec_d * (ev_d / (ev_d + lam_d))[None, :]) @ vec_d.T
        Y = np.zeros((self.n_diseases_, self.n_drugs_), dtype=np.float64)
        Y[self.train_pos_[:, 0], self.train_pos_[:, 1]] = 1.0
        y_d_imp, y_r_imp, _, _, _ = _knn_impute_zero_slices(Y, Sd0, Sr0, k_knn=self.k_knn)
        Y1, Y2 = Y + y_d_imp, Y + y_r_imp
        wx1 = float(self.spectral_["wx1"])
        wx2 = float(self.spectral_["wx2"])

        signed_terms: list[dict[str, Any]] = []
        for rp in np.flatnonzero(Y1[d] > 0):
            signed_terms.append({
                "kind": "drug",
                "entity_idx": int(rp),
                "name": r_names[int(rp)],
                "contribution": float(wx1 * Y1[d, rp] * H_R[rp, r]),
            })
        for dp in np.flatnonzero(Y2[:, r] > 0):
            signed_terms.append({
                "kind": "disease",
                "entity_idx": int(dp),
                "name": d_names[int(dp)],
                "contribution": float(wx2 * H_D[d, dp] * Y2[dp, r]),
            })

        ranked_anchors = []
        for node_idx, val in sorted(anchor_contrib.items(), key=lambda x: x[1], reverse=True)[:top_k]:
            if node_idx < self.n_diseases_:
                ranked_anchors.append({"node_type": "disease", "entity_idx": node_idx, "name": d_names[node_idx], "contribution": val})
            else:
                rj = node_idx - self.n_diseases_
                ranked_anchors.append({"node_type": "drug", "entity_idx": rj, "name": r_names[rj], "contribution": val})

        pos_spec = sorted([t for t in signed_terms if t["contribution"] > 0], key=lambda x: x["contribution"], reverse=True)[:top_k]
        neg_spec = sorted([t for t in signed_terms if t["contribution"] < 0], key=lambda x: x["contribution"])[:top_k]

        return {
            "disease_idx": d,
            "drug_idx": r,
            "disease_name": d_names[d],
            "drug_name": r_names[r],
            "cold_pair": cg,
            "base_logit": l0,
            "spectral_shift": spec_shift,
            "final_logit": l_final,
            "final_prob": float(expit(np.clip(l_final, -30.0, 30.0))),
            "logit_components": {**comp_accum, "spectral_shift": spec_shift},
            "top_landmarks": ranked_anchors,
            "spectral_unclipped_X_tilde": float(sum(t["contribution"] for t in signed_terms)),
            "spectral_clipped_X": rx,
            "top_positive_spectral_terms": pos_spec,
            "top_negative_spectral_terms": neg_spec,
        }
