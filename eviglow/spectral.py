"""Versioned closed-form availability-gated spectral evidence channel and fold-isolation audit tools.

Preserves EviGLOW v5 as the reference model while isolating the closed-form (nit=0)
modality-reliability-weighted KNN-imputed spectral channel and cold-start gate strictly
from training reference graphs without touching outer-test or fitted-query entries.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, brier_score_loss

from eviglow.bnnr_full import full_ranking_metrics
from eviglow.metrics import compute_nguyen_full_matrix_metrics
from eviglow.provenance import build_table_a_splits, extract_fold_pairs
from eviglow.similarity import clean_similarity_matrix


def transform_spectral_tail(rel_x: np.ndarray, scale: float = 50.0) -> np.ndarray:
    """Apply nonnegative log1p tail compression mapping [0, 1] -> [0, 1]."""
    x = np.clip(np.asarray(rel_x, dtype=np.float64), 0.0, 1.0)
    return np.log1p(float(scale) * x) / np.log1p(float(scale))


def _knn_impute_zero_slices(
    Y: np.ndarray,
    Sd0: np.ndarray,
    Sr0: np.ndarray,
    k_knn: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Impute strictly zero-degree training diseases and drugs using top-k training similarities."""
    n_diseases, n_drugs = Y.shape
    row_deg = Y.sum(axis=1)
    col_deg = Y.sum(axis=0)
    cold_disease = row_deg == 0
    cold_drug = col_deg == 0

    y_d_imp = np.zeros_like(Y, dtype=np.float64)
    zd = np.flatnonzero(cold_disease)
    cold_dis_nbr_also_cold = 0
    cold_dis_total_nbrs = 0
    if len(zd) > 0 and k_knn > 0:
        k_d = min(int(k_knn), n_diseases)
        idx_d = np.argsort(-Sd0[zd], axis=1, kind="stable")[:, :k_d]
        wd = np.take_along_axis(Sd0[zd], idx_d, axis=1)
        denom_d = np.maximum(wd.sum(axis=1, keepdims=True), 1e-12)
        y_d_imp[zd] = np.einsum("ij,ijk->ik", wd, Y[idx_d]) / denom_d
        cold_dis_nbr_also_cold = int(cold_disease[idx_d].sum())
        cold_dis_total_nbrs = int(idx_d.size)

    y_r_imp = np.zeros_like(Y, dtype=np.float64)
    zr = np.flatnonzero(cold_drug)
    cold_drg_nbr_also_cold = 0
    cold_drg_total_nbrs = 0
    if len(zr) > 0 and k_knn > 0:
        k_r = min(int(k_knn), n_drugs)
        idx_r = np.argsort(-Sr0[:, zr], axis=0, kind="stable")[:k_r, :]
        wr = np.take_along_axis(Sr0[:, zr], idx_r, axis=0)
        for j, col in enumerate(zr):
            y_r_imp[:, col] = (Y[:, idx_r[:, j]] @ wr[:, j]) / max(float(wr[:, j].sum()), 1e-12)
        cold_drg_nbr_also_cold = int(cold_drug[idx_r].sum())
        cold_drg_total_nbrs = int(idx_r.size)

    audit = {
        "n_cold_diseases": int(len(zd)),
        "n_cold_drugs": int(len(zr)),
        "cold_disease_nbr_also_cold": cold_dis_nbr_also_cold,
        "cold_disease_nbr_total": cold_dis_total_nbrs,
        "cold_drug_nbr_also_cold": cold_drg_nbr_also_cold,
        "cold_drug_nbr_total": cold_drg_total_nbrs,
    }
    return y_d_imp, y_r_imp, cold_disease, cold_drug, audit


def compute_spectral_evidence_matrix(
    n_diseases: int,
    n_drugs: int,
    ref_pos_pairs: np.ndarray,
    disease_sim: np.ndarray,
    drug_sim: np.ndarray,
    *,
    k_knn: int = 10,
    c_spec: float = 0.04,
    n_glow_iters: int = 0,
    tail_scale: float = 50.0,
) -> dict[str, Any]:
    """Compute closed-form dual-space spectral evidence strictly from training reference positives.

    Returns matrices of shape `(n_diseases, n_drugs)` alongside cold masks and audit metadata.
    """
    ref = np.asarray(ref_pos_pairs, dtype=np.int64)
    if ref.size > 0:
        if ref.ndim != 2 or ref.shape[1] != 2:
            raise ValueError("ref_pos_pairs must have shape (m, 2)")
        if np.any(ref < 0) or np.any(ref[:, 0] >= n_diseases) or np.any(ref[:, 1] >= n_drugs):
            raise ValueError("Reference pair indices out of bounds")

    Sd = clean_similarity_matrix(disease_sim).astype(np.float64)
    np.fill_diagonal(Sd, 1.0)
    Sr = clean_similarity_matrix(drug_sim).astype(np.float64)
    np.fill_diagonal(Sr, 1.0)

    Y = np.zeros((n_diseases, n_drugs), dtype=np.float64)
    if len(ref) > 0:
        Y[ref[:, 0], ref[:, 1]] = 1.0

    Sd0 = Sd.copy()
    np.fill_diagonal(Sd0, 0.0)
    Sr0 = Sr.copy()
    np.fill_diagonal(Sr0, 0.0)

    y_d_imp, y_r_imp, cold_disease, cold_drug, knn_audit = _knn_impute_zero_slices(Y, Sd0, Sr0, k_knn=k_knn)

    ev_r, vec_r = np.linalg.eigh(Sr)
    ev_r = np.clip(ev_r, 0.0, None)
    ev_d, vec_d = np.linalg.eigh(Sd)
    ev_d = np.clip(ev_d, 0.0, None)

    lam_r = max(float(c_spec) * float(ev_r.max()), 0.2)
    lam_d = max(float(c_spec) * float(ev_d.max()), 0.2)
    fr = ev_r / (ev_r + lam_r)
    fd = ev_d / (ev_d + lam_d)

    Y1 = Y + y_d_imp
    Y2 = Y + y_r_imp
    X1 = (Y1 @ vec_r * fr[None, :]) @ vec_r.T
    X2 = vec_d @ (fd[:, None] * (vec_d.T @ Y2))

    for _ in range(int(n_glow_iters)):
        X1 = np.where(Y1 > 0, Y1, np.clip(X1, 0.0, 1.0))
        X1 = (X1 @ vec_r * fr[None, :]) @ vec_r.T
        X2 = np.where(Y2 > 0, Y2, np.clip(X2, 0.0, 1.0))
        X2 = vec_d @ (fd[:, None] * (vec_d.T @ X2))

    rel_d = float((Sd0 > 0.05).mean())
    rel_r = float((Sr0 > 0.05).mean())
    denom_rel = rel_d + rel_r
    if denom_rel <= 0.0:
        wx1, wx2 = 0.5, 0.5
    else:
        wx1 = rel_r / denom_rel
        wx2 = rel_d / denom_rel

    rel_x = np.clip(wx1 * X1 + wx2 * X2, 0.0, 1.0)
    tail_x = transform_spectral_tail(rel_x, scale=tail_scale)
    cold_mask = cold_disease[:, None] | cold_drug[None, :]

    return {
        "X1": X1,
        "X2": X2,
        "rel_x": rel_x,
        "tail_x": tail_x,
        "cold_disease": cold_disease,
        "cold_drug": cold_drug,
        "cold_mask": cold_mask,
        "rel_d": rel_d,
        "rel_r": rel_r,
        "wx1": wx1,
        "wx2": wx2,
        "lam_r": lam_r,
        "lam_d": lam_d,
        "knn_audit": knn_audit,
        "n_ref_positives": int(Y.sum()),
    }


def extract_spectral_pair_features(
    spec_out: dict[str, Any],
    query_pairs: np.ndarray,
) -> dict[str, np.ndarray]:
    """Slice precomputed spectral evidence matrices and cold-gate indicators onto query pairs."""
    q = np.asarray(query_pairs, dtype=np.int64)
    d, r = q[:, 0], q[:, 1]
    rel_x = spec_out["rel_x"][d, r].astype(np.float64)
    tail_x = spec_out["tail_x"][d, r].astype(np.float64)
    cold_dis = spec_out["cold_disease"][d].astype(bool)
    cold_drg = spec_out["cold_drug"][r].astype(bool)
    cold_gate = (cold_dis | cold_drg).astype(np.float64)
    return {
        "rel_x": rel_x,
        "tail_x": tail_x,
        "gated_tail": cold_gate * tail_x,
        "cold_gate": cold_gate.astype(bool),
        "cold_disease": cold_dis,
        "cold_drug": cold_drg,
    }


def reproduce_and_audit_closed_form_probe(
    repo_root: Path,
    datasets: tuple[str, ...] = ("Fdataset", "Cdataset", "LRSSL"),
    *,
    n_glow_iters: int = 0,
) -> dict[str, Any]:
    """Reproduce the closed-form (nit=0) spectral probe from versioned code and verify fold isolation."""
    from eviglow.reporting import load_all_dataset_matrices

    report: dict[str, Any] = {}
    for ds in datasets:
        Y_all, mats, data = load_all_dataset_matrices(repo_root, ds)
        splits = build_table_a_splits(data.didr, n_folds=10, seed=2026)
        v5_probs = mats["v5_multihop_glow"]
        # Exact inverse of expit(mean_logits); verify no boundary clipping needed
        clipped_count = int(np.sum((v5_probs <= 1e-12) | (v5_probs >= 1.0 - 1e-12)))
        v5_logits = logit(np.clip(v5_probs, 1e-7, 1.0 - 1e-7))
        omc = mats["omc2_python"]
        m_d1 = Y_all.sum(axis=1) == 1

        oof_x1 = np.zeros_like(Y_all, dtype=np.float64)
        oof_x2 = np.zeros_like(Y_all, dtype=np.float64)
        oof_rel_x = np.zeros_like(Y_all, dtype=np.float64)
        oof_cold = np.zeros_like(Y_all, dtype=bool)
        coverage = np.zeros_like(Y_all, dtype=np.int8)
        fold_audits: list[dict[str, Any]] = []
        wx_values: set[tuple[float, float]] = set()

        for fold in range(10):
            outer = extract_fold_pairs(data.didr, splits["fold_matrix"], fold)
            train_mask = outer["train_mask"]
            test_mask = outer["test_mask"]
            if np.any(train_mask & test_mask):
                raise AssertionError(f"{ds} fold {fold}: train/test overlap")
            train_pos = outer["train_pairs"][outer["train_labels"] == 1]
            # Verify no test pair appears in ref_pos_pairs
            if np.any(test_mask[train_pos[:, 0], train_pos[:, 1]]):
                raise AssertionError(f"{ds} fold {fold}: test positive leaked into spectral reference")

            spec = compute_spectral_evidence_matrix(
                data.n_diseases,
                data.n_drugs,
                train_pos,
                data.disease_sim,
                data.drug_sim,
                k_knn=10,
                c_spec=0.04,
                n_glow_iters=n_glow_iters,
            )
            dt, rt = outer["test_pairs"].T
            oof_x1[dt, rt] = spec["X1"][dt, rt]
            oof_x2[dt, rt] = spec["X2"][dt, rt]
            oof_rel_x[dt, rt] = spec["rel_x"][dt, rt]
            oof_cold[dt, rt] = spec["cold_mask"][dt, rt]
            coverage[dt, rt] += 1
            wx_values.add((round(spec["wx1"], 12), round(spec["wx2"], 12)))

            n_test_pairs = len(dt)
            n_test_cold = int(oof_cold[dt, rt].sum())
            n_test_cold_pos = int(outer["test_labels"][oof_cold[dt, rt]].sum())
            fold_audits.append({
                "fold": fold,
                "n_train_pos": len(train_pos),
                "n_test_pairs": n_test_pairs,
                "n_test_cold_pairs": n_test_cold,
                "n_test_cold_positives": n_test_cold_pos,
                **spec["knn_audit"],
            })

        if not np.all(coverage == 1):
            raise AssertionError(f"{ds}: OOF coverage != 1")

        # Verify wx1/wx2 are invariant across folds because Sd/Sr are static
        assert len(wx_values) == 1
        wx1, wx2 = next(iter(wx_values))
        tail_x = transform_spectral_tail(oof_rel_x)
        raw_ng = compute_nguyen_full_matrix_metrics(Y_all, oof_rel_x)
        raw_d1 = compute_nguyen_full_matrix_metrics(Y_all[m_d1], oof_rel_x[m_d1])["nguyen_auc"]

        # Exact probe check for (2, 2.5, 4) from task-799
        sc_probe = v5_logits + 2.0 * oof_rel_x + 2.5 * tail_x + 4.0 * oof_cold.astype(np.float64) * tail_x
        pr_probe = expit(np.clip(sc_probe, -30.0, 30.0))
        fm_probe = full_ranking_metrics(Y_all, pr_probe)
        d1_probe = compute_nguyen_full_matrix_metrics(Y_all[m_d1], pr_probe[m_d1])["nguyen_auc"]
        brier_v5 = float(brier_score_loss(Y_all.ravel(), v5_probs.ravel()))
        brier_probe = float(brier_score_loss(Y_all.ravel(), pr_probe.ravel()))
        brier_omc2 = float(brier_score_loss(Y_all.ravel(), np.clip(omc.ravel(), 0.0, 1.0)))

        # Pair-level cold vs warm breakdown across scored entries
        cold_flat = oof_cold.ravel()
        y_flat = Y_all.ravel()
        probe_auc_d1_vs_pair_cold = {
            "total_scored_pairs": int(Y_all.size),
            "pair_cold_count": int(cold_flat.sum()),
            "pair_cold_positives": int(y_flat[cold_flat].sum()),
            "pair_warm_count": int((~cold_flat).sum()),
            "pair_warm_positives": int(y_flat[~cold_flat].sum()),
            "pair_cold_pooled_ap_v5": float(average_precision_score(y_flat[cold_flat], v5_probs.ravel()[cold_flat])),
            "pair_cold_pooled_ap_probe": float(average_precision_score(y_flat[cold_flat], pr_probe.ravel()[cold_flat])),
            "pair_warm_pooled_ap_v5": float(average_precision_score(y_flat[~cold_flat], v5_probs.ravel()[~cold_flat])),
            "pair_warm_pooled_ap_probe": float(average_precision_score(y_flat[~cold_flat], pr_probe.ravel()[~cold_flat])),
        }

        report[ds] = {
            "wx1_drug_branch": wx1,
            "wx2_disease_branch": wx2,
            "v5_clipped_logit_count": clipped_count,
            "fold_isolation_verified": True,
            "raw_spectral_only": {**raw_ng, "d1_nguyen_auc": raw_d1},
            "probe_2_2p5_4": {
                **fm_probe,
                "d1_nguyen_auc": d1_probe,
                "brier": brier_probe,
            },
            "reference_brier": {"v5": brier_v5, "omc2": brier_omc2},
            "pair_level_regime_audit": probe_auc_d1_vs_pair_cold,
            "fold_audits": fold_audits,
        }
    return report
