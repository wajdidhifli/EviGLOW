"""Prediction heads: Two-stage Additive Evidence Head (with exact explanations) and Original GLOW Head."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler

from eviglow.provenance import file_sha256

AGGREGATIONS = ("mean", "top3", "top5")
GLOW_OPERATORS = ("hadamard", "L1", "L2", "cosine")
GLOW_C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)


def _normalize_rows(Z: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(Z.astype(np.float64), axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return Z.astype(np.float64) / norms


def compute_evidence_features(
    Z: np.ndarray,
    n_diseases: int,
    ref_pos_pairs: np.ndarray,
    query_pairs: np.ndarray,
    aggregations: tuple[str, ...] = AGGREGATIONS,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute strictly self-excluded evidence channel scores E_disease and E_drug.

    Channel conventions (Correction 1):
    - E_disease(a, d): compares candidate disease d with diseases d' != d treated by drug a (coefficient alpha).
    - E_drug(a, d): compares candidate drug a with drugs a' != a used for disease d (coefficient beta).
    Empty neighbor sets produce channel score 0.0 and empty_mask True.
    """
    Z_norm = _normalize_rows(Z)
    Z_dis = Z_norm[:n_diseases]
    Z_drg = Z_norm[n_diseases:]

    K_dd = np.clip(Z_dis @ Z_dis.T, 0.0, 1.0)
    K_rr = np.clip(Z_drg @ Z_drg.T, 0.0, 1.0)
    np.fill_diagonal(K_dd, 0.0)
    np.fill_diagonal(K_rr, 0.0)

    # Build reference incidence matrix & neighbor lookups strictly from ref_pos_pairs
    n_drugs = Z.shape[0] - n_diseases
    Y_ref = np.zeros((n_diseases, n_drugs), dtype=np.uint8)
    dis_by_drug: list[list[int]] = [[] for _ in range(n_drugs)]
    drg_by_dis: list[list[int]] = [[] for _ in range(n_diseases)]
    for d, r in ref_pos_pairs:
        di, ri = int(d), int(r)
        if Y_ref[di, ri] == 0:
            Y_ref[di, ri] = 1
            dis_by_drug[ri].append(di)
            drg_by_dis[di].append(ri)

    q_d = query_pairs[:, 0].astype(np.int64)
    q_r = query_pairs[:, 1].astype(np.int64)
    n_q = len(q_d)

    out: dict[str, dict[str, np.ndarray]] = {
        agg: {
            "e_disease": np.zeros(n_q, dtype=np.float64),
            "e_drug": np.zeros(n_q, dtype=np.float64),
            "empty_disease": np.ones(n_q, dtype=bool),
            "empty_drug": np.ones(n_q, dtype=bool),
        }
        for agg in aggregations
    }

    # Precompute full matrices per agg in O(n_drugs * avg_deg log avg_deg + n_dis * n_drugs)
    e_dis_mats: dict[str, np.ndarray] = {}
    e_drg_mats: dict[str, np.ndarray] = {}
    cnt_dis = np.maximum(Y_ref.sum(axis=0, keepdims=True) - Y_ref, 0)  # |N(a) \ {d}| for each (d, a)
    cnt_drg = np.maximum(Y_ref.sum(axis=1, keepdims=True) - Y_ref, 0)  # |N(d) \ {a}| for each (d, a)

    if "mean" in aggregations:
        sum_dis = K_dd @ Y_ref.astype(np.float64)
        e_dis_mats["mean"] = np.divide(sum_dis, cnt_dis, out=np.zeros_like(sum_dis), where=cnt_dis > 0)
        sum_drg = Y_ref.astype(np.float64) @ K_rr
        e_drg_mats["mean"] = np.divide(sum_drg, cnt_drg, out=np.zeros_like(sum_drg), where=cnt_drg > 0)

    for top_name, k_top in (("top3", 3), ("top5", 5)):
        if top_name not in aggregations:
            continue
        mat_dis = np.zeros((n_diseases, n_drugs), dtype=np.float64)
        for a, nbrs in enumerate(dis_by_drug):
            if not nbrs:
                continue
            nbr_arr = np.asarray(nbrs, dtype=np.int64)
            sub = K_dd[:, nbr_arr].copy()  # shape (n_diseases, deg_a)
            # Exclude self when candidate d is in nbrs (already 0 in K_dd diag; mask to -1 so sort ignores self!)
            for col_j, d_prime in enumerate(nbrs):
                sub[d_prime, col_j] = -1.0
            sub_sorted = np.sort(sub, axis=1)[:, ::-1]
            m_use = min(k_top, len(nbrs))
            top_slice = sub_sorted[:, :m_use]
            valid = top_slice >= 0.0
            cnt = valid.sum(axis=1)
            sums = np.where(valid, top_slice, 0.0).sum(axis=1)
            mat_dis[:, a] = np.divide(sums, cnt, out=np.zeros(n_diseases, dtype=np.float64), where=cnt > 0)
        e_dis_mats[top_name] = mat_dis

        mat_drg = np.zeros((n_diseases, n_drugs), dtype=np.float64)
        for d, nbrs in enumerate(drg_by_dis):
            if not nbrs:
                continue
            nbr_arr = np.asarray(nbrs, dtype=np.int64)
            sub = K_rr[:, nbr_arr].copy()  # shape (n_drugs, deg_d)
            for col_j, a_prime in enumerate(nbrs):
                sub[a_prime, col_j] = -1.0
            sub_sorted = np.sort(sub, axis=1)[:, ::-1]
            m_use = min(k_top, len(nbrs))
            top_slice = sub_sorted[:, :m_use]
            valid = top_slice >= 0.0
            cnt = valid.sum(axis=1)
            sums = np.where(valid, top_slice, 0.0).sum(axis=1)
            mat_drg[d, :] = np.divide(sums, cnt, out=np.zeros(n_drugs, dtype=np.float64), where=cnt > 0)
        e_drg_mats[top_name] = mat_drg

    empty_dis_q = cnt_dis[q_d, q_r] == 0
    empty_drg_q = cnt_drg[q_d, q_r] == 0
    for agg in aggregations:
        out[agg]["e_disease"] = e_dis_mats[agg][q_d, q_r]
        out[agg]["e_drug"] = e_drg_mats[agg][q_d, q_r]
        out[agg]["empty_disease"] = empty_dis_q.copy()
        out[agg]["empty_drug"] = empty_drg_q.copy()
    return out


def fit_additive_evidence_head(
    e_disease: np.ndarray,
    e_drug: np.ndarray,
    labels: np.ndarray,
    lambda_head: float = 1e-4,
) -> dict[str, Any]:
    """Fit constrained logistic model logit = b + alpha*E_disease + beta*E_drug (alpha, beta >= 0).

    Minimizes unweighted mean BCE + 0.5 * lambda_head * (alpha^2 + beta^2) via convex L-BFGS-B.
    """
    y = np.asarray(labels, dtype=np.float64)
    x1 = np.asarray(e_disease, dtype=np.float64)
    x2 = np.asarray(e_drug, dtype=np.float64)
    n = len(y)
    # Initialize intercept at prior log-odds
    pos_rate = np.clip(float(y.mean()), 1e-6, 1.0 - 1e-6)
    b0 = float(np.log(pos_rate / (1.0 - pos_rate)))

    def obj_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        b, alpha, beta = params[0], params[1], params[2]
        eta = b + alpha * x1 + beta * x2
        # Numerically stable softplus(eta) - y * eta
        loss_bce = np.mean(np.logaddexp(0.0, eta) - y * eta)
        reg = 0.5 * lambda_head * (alpha * alpha + beta * beta)
        p = expit(eta)
        diff = (p - y) / n
        gb = float(diff.sum())
        ga = float(np.dot(diff, x1)) + lambda_head * alpha
        gbt = float(np.dot(diff, x2)) + lambda_head * beta
        return float(loss_bce + reg), np.array([gb, ga, gbt], dtype=np.float64)

    res = minimize(
        obj_and_grad,
        x0=np.array([b0, 1.0, 1.0], dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None), (0.0, None), (0.0, None)],
        options={"ftol": 1e-12, "gtol": 1e-9, "maxiter": 1000},
    )
    b, alpha, beta = float(res.x[0]), float(max(0.0, res.x[1])), float(max(0.0, res.x[2]))
    return {
        "b": b,
        "alpha": alpha,
        "beta": beta,
        "lambda_head": float(lambda_head),
        "class_weight": None,
        "bce_reduction": "mean",
        "converged": bool(res.success),
        "loss": float(res.fun),
    }


def predict_additive_evidence_head(
    head_params: dict[str, Any],
    e_disease: np.ndarray,
    e_drug: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(logits, probabilities)` for query evidence channels."""
    logits = (
        float(head_params["b"])
        + float(head_params["alpha"]) * np.asarray(e_disease, dtype=np.float64)
        + float(head_params["beta"]) * np.asarray(e_drug, dtype=np.float64)
    )
    return logits, expit(logits)


def explain_pair(
    Z: np.ndarray,
    n_diseases: int,
    ref_pos_pairs: np.ndarray,
    disease_idx: int,
    drug_idx: int,
    agg: str,
    head_params: dict[str, Any],
    *,
    disease_ids: list[str],
    disease_names: list[str],
    drug_ids: list[str],
    drug_names: list[str],
    disease_sim: np.ndarray,
    drug_sim: np.ndarray,
    disease_mapping_status: list[str],
    mondo_ids: list[str | None],
) -> dict[str, Any]:
    """Generate exact entity-level additive explanation record for candidate `(drug_idx, disease_idx)`."""
    Z_norm = _normalize_rows(Z)
    Z_dis = Z_norm[:n_diseases]
    Z_drg = Z_norm[n_diseases:]

    dis_nbrs = sorted({int(d) for d, r in ref_pos_pairs if int(r) == drug_idx and int(d) != disease_idx})
    drg_nbrs = sorted({int(r) for d, r in ref_pos_pairs if int(d) == disease_idx and int(r) != drug_idx})

    b = float(head_params["b"])
    alpha = float(head_params["alpha"])
    beta = float(head_params["beta"])

    top_k_cap = None if agg == "mean" else (3 if agg == "top3" else 5)

    # Disease evidence channel: candidate disease d vs d' treated by drug a
    dis_candidates = []
    for d_prime in dis_nbrs:
        cos_sim = float(np.clip(np.dot(Z_dis[disease_idx], Z_dis[d_prime]), 0.0, 1.0))
        dis_candidates.append((d_prime, cos_sim))
    dis_candidates.sort(key=lambda item: (-item[1], item[0]))
    if top_k_cap is not None:
        dis_selected = dis_candidates[: min(top_k_cap, len(dis_candidates))]
    else:
        dis_selected = dis_candidates

    supporting_diseases = []
    if dis_selected:
        m_dis = len(dis_selected)
        e_disease = float(sum(s for _, s in dis_selected) / m_dis)
        for d_prime, cos_sim in dis_selected:
            delta = (alpha / m_dis) * cos_sim
            supporting_diseases.append({
                "disease_idx": d_prime,
                "disease_id": disease_ids[d_prime],
                "disease_name": disease_names[d_prime],
                "mondo_id": mondo_ids[d_prime],
                "training_indication": f"({drug_ids[drug_idx]}, {disease_ids[d_prime]})",
                "embedding_cosine_nonneg": cos_sim,
                "logit_contribution": delta,
                "external_phenotype_similarity": float(disease_sim[disease_idx, d_prime]),
            })
    else:
        e_disease = 0.0

    # Drug evidence channel: candidate drug a vs a' used for disease d
    drg_candidates = []
    for a_prime in drg_nbrs:
        cos_sim = float(np.clip(np.dot(Z_drg[drug_idx], Z_drg[a_prime]), 0.0, 1.0))
        drg_candidates.append((a_prime, cos_sim))
    drg_candidates.sort(key=lambda item: (-item[1], item[0]))
    if top_k_cap is not None:
        drg_selected = drg_candidates[: min(top_k_cap, len(drg_candidates))]
    else:
        drg_selected = drg_candidates

    supporting_drugs = []
    if drg_selected:
        m_drg = len(drg_selected)
        e_drug = float(sum(s for _, s in drg_selected) / m_drg)
        for a_prime, cos_sim in drg_selected:
            delta = (beta / m_drg) * cos_sim
            supporting_drugs.append({
                "drug_idx": a_prime,
                "drug_id": drug_ids[a_prime],
                "drug_name": drug_names[a_prime],
                "training_indication": f"({drug_ids[a_prime]}, {disease_ids[disease_idx]})",
                "embedding_cosine_nonneg": cos_sim,
                "logit_contribution": delta,
                "external_chemical_similarity": float(drug_sim[drug_idx, a_prime]),
            })
    else:
        e_drug = 0.0

    c_disease = alpha * e_disease
    c_drug = beta * e_drug
    logit = b + c_disease + c_drug
    prob = float(expit(logit))

    sum_entities = sum(x["logit_contribution"] for x in supporting_diseases) + sum(x["logit_contribution"] for x in supporting_drugs)
    if abs(logit - (b + sum_entities)) > 1e-9:
        raise AssertionError(f"Additive logit decomposition mismatch: {logit} vs {b + sum_entities}")

    has_dis = len(supporting_diseases) > 0
    has_drg = len(supporting_drugs) > 0
    if has_dis and has_drg:
        status = "BOTH_ACTIVE"
    elif has_dis:
        status = "DISEASE_ONLY"
    elif has_drg:
        status = "DRUG_ONLY"
    else:
        status = "INSUFFICIENT_EVIDENCE"

    return {
        "drug_idx": int(drug_idx),
        "drug_id": drug_ids[drug_idx],
        "drug_name": drug_names[drug_idx],
        "disease_idx": int(disease_idx),
        "disease_id": disease_ids[disease_idx],
        "disease_name": disease_names[disease_idx],
        "disease_mapping_status": disease_mapping_status[disease_idx],
        "disease_mondo_id": mondo_ids[disease_idx],
        "aggregation": agg,
        "evidence_status": status,
        "predicted_probability": prob,
        "predicted_logit": float(logit),
        "baseline_intercept_b": b,
        "alpha_disease": alpha,
        "beta_drug": beta,
        "E_disease": e_disease,
        "E_drug": e_drug,
        "disease_channel_logit": float(c_disease),
        "drug_channel_logit": float(c_drug),
        "n_ref_diseases_treated_by_drug_excl_target": len(dis_nbrs),
        "n_ref_drugs_treating_disease_excl_target": len(drg_nbrs),
        "supporting_diseases": supporting_diseases,
        "supporting_drugs": supporting_drugs,
    }


def compute_glow_edge_features(Z: np.ndarray, n_diseases: int, pairs: np.ndarray, operator: str) -> np.ndarray:
    """Compute a single GLOW edge feature representation (`hadamard`, `L1`, `L2`, or `cosine`)."""
    qd = Z[pairs[:, 0].astype(np.int64)].astype(np.float64)
    qr = Z[pairs[:, 1].astype(np.int64) + n_diseases].astype(np.float64)
    if operator == "hadamard":
        return qd * qr
    if operator == "L1":
        return np.abs(qd - qr)
    if operator == "L2":
        return (qd - qr) ** 2
    if operator == "cosine":
        dn = np.linalg.norm(qd, axis=1, keepdims=True)
        rn = np.linalg.norm(qr, axis=1, keepdims=True)
        dn = np.where(dn > 1e-12, dn, 1.0)
        rn = np.where(rn > 1e-12, rn, 1.0)
        return np.sum((qd / dn) * (qr / rn), axis=1, keepdims=True)
    raise ValueError(f"Unknown GLOW edge operator {operator!r}")


def _fit_glow_head_single(
    Z: np.ndarray,
    n_diseases: int,
    train_pairs: np.ndarray,
    train_labels: np.ndarray,
    eval_pairs: np.ndarray,
    operator: str,
    C: float,
    seed: int,
) -> dict[str, Any]:
    """Fit StandardScaler + L2 LogisticRegression for one GLOW operator and return numerical params."""
    X_tr = compute_glow_edge_features(Z, n_diseases, train_pairs, operator)
    X_ev = compute_glow_edge_features(Z, n_diseases, eval_pairs, operator)
    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr)
    X_ev_s = scaler.transform(X_ev)
    clf = LogisticRegression(C=C, penalty="l2", solver="lbfgs", max_iter=1000, random_state=seed)
    clf.fit(X_tr_s, train_labels)
    logits_ev = clf.decision_function(X_ev_s)
    probs_ev = clf.predict_proba(X_ev_s)[:, 1]
    return {
        "eval_probs": probs_ev,
        "eval_logits": logits_ev,
        "fitted_params": {
            "operator": operator,
            "C": float(C),
            "scaler_mean": np.asarray(scaler.mean_, dtype=np.float64),
            "scaler_scale": np.asarray(scaler.scale_, dtype=np.float64),
            "scaler_var": np.asarray(scaler.var_, dtype=np.float64),
            "coef": np.asarray(clf.coef_, dtype=np.float64).ravel(),
            "intercept": float(clf.intercept_[0]),
        },
    }


def _score_binary_metrics(labels: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    prec, rec, _ = precision_recall_curve(labels, probs)
    return {
        "ap": float(average_precision_score(labels, probs)),
        "auprc_trapezoid": float(auc(rec, prec)),
        "auroc": float(roc_auc_score(labels, probs)),
    }


def tune_glow_head_on_split(
    Z_tune: np.ndarray,
    tune_train_pairs: np.ndarray,
    tune_train_labels: np.ndarray,
    tune_val_pairs: np.ndarray,
    tune_val_labels: np.ndarray,
    n_diseases: int,
    seed: int = 2026,
) -> dict[str, Any]:
    """Tune single GLOW operator + C on `(Tune_Train -> Tune_Val)` inside `Z_tune`, returning full params."""
    best_ap = -1.0
    best_fit: dict[str, Any] | None = None
    best_metrics: dict[str, float] | None = None
    tuning_records: list[dict[str, Any]] = []

    for op in GLOW_OPERATORS:
        X_tr = compute_glow_edge_features(Z_tune, n_diseases, tune_train_pairs, op)
        X_va = compute_glow_edge_features(Z_tune, n_diseases, tune_val_pairs, op)
        scaler = StandardScaler().fit(X_tr)
        X_tr_s = scaler.transform(X_tr)
        X_va_s = scaler.transform(X_va)
        for C in GLOW_C_GRID:
            clf = LogisticRegression(C=C, penalty="l2", solver="lbfgs", max_iter=1000, random_state=seed)
            clf.fit(X_tr_s, tune_train_labels)
            p_va = clf.predict_proba(X_va_s)[:, 1]
            l_va = clf.decision_function(X_va_s)
            m = _score_binary_metrics(tune_val_labels, p_va)
            tuning_records.append({
                "operator": op,
                "C": float(C),
                "tune_val_ap": m["ap"],
                "tune_val_auprc_trapezoid": m["auprc_trapezoid"],
                "tune_val_auroc": m["auroc"],
            })
            if m["ap"] > best_ap:
                best_ap = m["ap"]
                best_metrics = m
                best_fit = {
                    "val_probs": p_va,
                    "val_logits": l_va,
                    "fitted_params": {
                        "operator": op,
                        "C": float(C),
                        "scaler_mean": np.asarray(scaler.mean_, dtype=np.float64),
                        "scaler_scale": np.asarray(scaler.scale_, dtype=np.float64),
                        "scaler_var": np.asarray(scaler.var_, dtype=np.float64),
                        "coef": np.asarray(clf.coef_, dtype=np.float64).ravel(),
                        "intercept": float(clf.intercept_[0]),
                    },
                }

    assert best_fit is not None and best_metrics is not None
    fp = best_fit["fitted_params"]
    return {
        "best_operator": fp["operator"],
        "best_C": fp["C"],
        "best_tune_val_ap": best_metrics["ap"],
        "best_tune_val_auprc_trapezoid": best_metrics["auprc_trapezoid"],
        "best_tune_val_auroc": best_metrics["auroc"],
        "tuning_grid": tuning_records,
        "val_probs": best_fit["val_probs"],
        "val_logits": best_fit["val_logits"],
        "fitted_params": fp,
    }


def tune_and_fit_glow_head(
    Z_tune: np.ndarray,
    tune_train_pairs: np.ndarray,
    tune_train_labels: np.ndarray,
    tune_val_pairs: np.ndarray,
    tune_val_labels: np.ndarray,
    Z_outer: np.ndarray,
    outer_train_pairs: np.ndarray,
    outer_train_labels: np.ndarray,
    outer_test_pairs: np.ndarray,
    n_diseases: int,
    seed: int = 2026,
) -> dict[str, Any]:
    """Tune single GLOW operator + C inside isolated Z_tune space, then fit inside Z_outer on Outer_Train."""
    tune_res = tune_glow_head_on_split(
        Z_tune,
        tune_train_pairs,
        tune_train_labels,
        tune_val_pairs,
        tune_val_labels,
        n_diseases,
        seed=seed,
    )
    outer_fit = _fit_glow_head_single(
        Z_outer,
        n_diseases,
        outer_train_pairs,
        outer_train_labels,
        outer_test_pairs,
        operator=tune_res["best_operator"],
        C=tune_res["best_C"],
        seed=seed,
    )
    return {
        "best_operator": tune_res["best_operator"],
        "best_C": tune_res["best_C"],
        "best_tune_val_ap": tune_res["best_tune_val_ap"],
        "tuning_grid": tune_res["tuning_grid"],
        "test_probs": outer_fit["eval_probs"],
        "test_logits": outer_fit["eval_logits"],
        "fitted_params": outer_fit["fitted_params"],
    }


def save_inference_bundle(
    bundle_dir: Path,
    *,
    Z: np.ndarray,
    n_diseases: int,
    disease_ids: list[str],
    drug_ids: list[str],
    ref_pos_pairs: np.ndarray,
    evidence_agg: str,
    evidence_head_params: dict[str, Any],
    glow_fitted_params: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist complete reloadable inference bundle containing both heads, Z, entity order, and ref positives."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    npz_path = bundle_dir / "bundle_arrays.npz"
    json_path = bundle_dir / "bundle_manifest.json"

    np.savez_compressed(
        npz_path,
        Z=np.asarray(Z, dtype=np.float32),
        ref_pos_pairs=np.asarray(ref_pos_pairs, dtype=np.int64),
        glow_scaler_mean=np.asarray(glow_fitted_params["scaler_mean"], dtype=np.float64),
        glow_scaler_scale=np.asarray(glow_fitted_params["scaler_scale"], dtype=np.float64),
        glow_scaler_var=np.asarray(glow_fitted_params["scaler_var"], dtype=np.float64),
        glow_coef=np.asarray(glow_fitted_params["coef"], dtype=np.float64),
        glow_intercept=np.array([float(glow_fitted_params["intercept"])], dtype=np.float64),
    )
    npz_sha = file_sha256(npz_path)

    manifest = {
        "schema_version": 1,
        "n_diseases": int(n_diseases),
        "n_drugs": int(len(drug_ids)),
        "embedding_dim": int(Z.shape[1]),
        "disease_ids": list(disease_ids),
        "drug_ids": list(drug_ids),
        "n_ref_positive_pairs": int(len(ref_pos_pairs)),
        "evidence_head": {
            "aggregation": str(evidence_agg),
            "params": {k: (float(v) if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool) else v) for k, v in evidence_head_params.items()},
        },
        "glow_head": {
            "operator": str(glow_fitted_params["operator"]),
            "C": float(glow_fitted_params["C"]),
            "scaler_mean": [float(x) for x in glow_fitted_params["scaler_mean"]],
            "scaler_scale": [float(x) for x in glow_fitted_params["scaler_scale"]],
            "coef": [float(x) for x in glow_fitted_params["coef"]],
            "intercept": float(glow_fitted_params["intercept"]),
        },
        "bundle_arrays_npz": str(npz_path.name),
        "bundle_arrays_sha256": npz_sha,
        "metadata": metadata or {},
    }
    json_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_inference_bundle(bundle_dir: Path) -> dict[str, Any]:
    """Load and checksum-verify a saved inference bundle for retraining-free prediction."""
    json_path = bundle_dir / "bundle_manifest.json"
    manifest = json.loads(json_path.read_text(encoding="utf-8"))
    npz_path = bundle_dir / manifest["bundle_arrays_npz"]
    actual_sha = file_sha256(npz_path)
    if actual_sha != manifest["bundle_arrays_sha256"]:
        raise ValueError(f"Inference bundle SHA-256 mismatch: {actual_sha} != {manifest['bundle_arrays_sha256']}")

    arrs = np.load(npz_path)
    return {
        "manifest": manifest,
        "Z": arrs["Z"],
        "n_diseases": int(manifest["n_diseases"]),
        "disease_ids": manifest["disease_ids"],
        "drug_ids": manifest["drug_ids"],
        "ref_pos_pairs": arrs["ref_pos_pairs"],
        "evidence_agg": manifest["evidence_head"]["aggregation"],
        "evidence_head_params": manifest["evidence_head"]["params"],
        "glow_operator": manifest["glow_head"]["operator"],
        "glow_C": float(manifest["glow_head"]["C"]),
        "glow_scaler_mean": arrs["glow_scaler_mean"],
        "glow_scaler_scale": arrs["glow_scaler_scale"],
        "glow_coef": arrs["glow_coef"],
        "glow_intercept": float(arrs["glow_intercept"][0]),
    }


def predict_from_inference_bundle(bundle: dict[str, Any], query_pairs: np.ndarray) -> dict[str, Any]:
    """Score candidate pairs with both Evidence Head and Original GLOW Head strictly from a loaded bundle."""
    Z = bundle["Z"]
    n_dis = int(bundle["n_diseases"])
    agg = bundle["evidence_agg"]
    evi_feats = compute_evidence_features(
        Z, n_dis, bundle["ref_pos_pairs"], query_pairs, aggregations=(agg,)
    )[agg]
    evi_logits, evi_probs = predict_additive_evidence_head(
        bundle["evidence_head_params"], evi_feats["e_disease"], evi_feats["e_drug"]
    )

    X_glow = compute_glow_edge_features(Z, n_dis, query_pairs, bundle["glow_operator"])
    scale = np.where(bundle["glow_scaler_scale"] > 0.0, bundle["glow_scaler_scale"], 1.0)
    X_glow_s = (X_glow - bundle["glow_scaler_mean"]) / scale
    glow_logits = X_glow_s @ bundle["glow_coef"] + float(bundle["glow_intercept"])
    glow_probs = expit(glow_logits)

    return {
        "evidence_logits": evi_logits,
        "evidence_probs": evi_probs,
        "e_disease": evi_feats["e_disease"],
        "e_drug": evi_feats["e_drug"],
        "empty_disease": evi_feats["empty_disease"],
        "empty_drug": evi_feats["empty_drug"],
        "glow_logits": glow_logits,
        "glow_probs": glow_probs,
    }
