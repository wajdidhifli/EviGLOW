"""Evaluation metrics: pooled AP / 0-anchored AUPRC / AUROC, Nguyen reference curves, and tie audits."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)


def compute_nguyen_full_matrix_metrics(
    y_true_dis_x_drg: np.ndarray,
    score_dis_x_drg: np.ndarray,
) -> dict[str, float]:
    """Exact Nguyen full-matrix column-sorted evaluation (Calculate_AUC_AUPR_func.R / mainDR.py).

    Transposes `(n_dis, n_drg)` -> `(n_drg, n_dis)` so each disease column sorts drugs descending
    via `kind='stable'`, sweeps row cutoff `k=1..n_drg`, and integrates `trapz` without (0, 0) anchor.
    """
    labels = np.asarray(y_true_dis_x_drg)
    scores = np.asarray(score_dis_x_drg, dtype=np.float64)
    if labels.ndim != 2 or scores.shape != labels.shape or 0 in labels.shape:
        raise ValueError("Nguyen metrics require nonempty, matching disease-by-drug matrices")
    if not np.isin(labels, (0, 1)).all() or not np.isfinite(scores).all():
        raise ValueError("Nguyen metrics require binary labels and a complete finite OOF score matrix")
    label_mat = labels.astype(np.int64).T
    score_mat = scores.T
    n_rows, n_cols = label_mat.shape

    label_sorted = np.empty_like(label_mat)
    for col in range(n_cols):
        order = np.argsort(-score_mat[:, col], kind="stable")
        label_sorted[:, col] = label_mat[order, col]

    total_pos = int((label_sorted > 0).sum())
    total_neg = int((label_sorted == 0).sum())
    if total_pos == 0 or total_neg == 0:
        raise ValueError("Nguyen metric requires both positive and negative entries")

    # Vectorized row cutoff sweep across k = 1..n_rows matching exact loop counts
    pos_per_row = (label_sorted > 0).sum(axis=1)
    neg_per_row = (label_sorted == 0).sum(axis=1)
    tp = np.cumsum(pos_per_row, dtype=np.float64)
    fp = np.cumsum(neg_per_row, dtype=np.float64)

    tpr = tp / float(total_pos)
    fpr = fp / float(total_neg)
    recall = tpr
    denom = tp + fp
    precision = np.divide(tp, denom, out=np.zeros_like(tp), where=denom > 0)

    auc_val = float(np.trapezoid(tpr, fpr))
    aupr_val = float(np.trapezoid(precision, recall))
    return {"nguyen_auc": auc_val, "nguyen_aupr": aupr_val}


def compute_heldout_nguyen_diagnostic(
    test_pairs: np.ndarray,
    test_labels: np.ndarray,
    test_scores: np.ndarray,
    n_diseases: int,
    *,
    tie_mode: str = "stable",
    rng_seed: int = 2026,
) -> dict[str, Any]:
    """Fold-1 held-out column-wise ranking diagnostic WITHOUT zero-filling unpredicted matrix entries.

    Each disease column contains only its actual held-out test drug candidates (skipping diseases
    with 0 held-out entries, if any), sorted descending with selectable tie handling:
    `stable`, `positive_first` (positives first on ties), `negative_first` (negatives first on ties),
    or `random`. These are sensitivity scenarios rather than guaranteed AUPR upper/lower bounds
    because unanchored k>=1 curve shifts can reverse their ordering.
    Explicitly a single-fold development diagnostic (NOT 10-fold full-matrix Table A).
    """
    by_col_labels: list[list[int]] = [[] for _ in range(n_diseases)]
    by_col_scores: list[list[float]] = [[] for _ in range(n_diseases)]
    by_col_drug_idx: list[list[int]] = [[] for _ in range(n_diseases)]

    for (d, r), y, s in zip(test_pairs, test_labels, test_scores):
        di = int(d)
        by_col_labels[di].append(int(y))
        by_col_scores[di].append(float(s))
        by_col_drug_idx[di].append(int(r))

    rng = np.random.default_rng(rng_seed)
    sorted_cols: list[np.ndarray] = []
    max_len = 0
    for d in range(n_diseases):
        if not by_col_labels[d]:
            continue
        y_col = np.asarray(by_col_labels[d], dtype=np.int64)
        s_col = np.asarray(by_col_scores[d], dtype=np.float64)
        r_col = np.asarray(by_col_drug_idx[d], dtype=np.int64)
        # Ensure canonical input drug-index ordering before sorting cleanly
        base_order = np.argsort(r_col, kind="stable")
        y_col, s_col = y_col[base_order], s_col[base_order]

        if tie_mode == "stable":
            order = np.argsort(-s_col, kind="stable")
        elif tie_mode == "positive_first":
            order = np.lexsort((-y_col, -s_col))
        elif tie_mode == "negative_first":
            order = np.lexsort((y_col, -s_col))
        elif tie_mode == "random":
            jitter = rng.random(len(s_col))
            order = np.lexsort((jitter, -s_col))
        else:
            raise ValueError(f"Unknown tie_mode={tie_mode!r}")

        sorted_cols.append(y_col[order])
        if len(y_col) > max_len:
            max_len = len(y_col)

    pos_at_row = np.zeros(max_len, dtype=np.float64)
    neg_at_row = np.zeros(max_len, dtype=np.float64)
    for col in sorted_cols:
        L = len(col)
        pos_at_row[:L] += (col > 0)
        neg_at_row[:L] += (col == 0)

    tp = np.cumsum(pos_at_row)
    fp = np.cumsum(neg_at_row)
    total_pos = float(pos_at_row.sum())
    total_neg = float(neg_at_row.sum())
    tpr = tp / total_pos
    fpr = fp / total_neg
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)

    return {
        "diag_nguyen_heldout_auc": float(np.trapezoid(tpr, fpr)),
        "diag_nguyen_heldout_aupr": float(np.trapezoid(precision, tpr)),
        "active_diseases_in_fold": len(sorted_cols),
        "max_candidates_per_disease": int(max_len),
    }


def _count_tied_entries_within_disease(
    test_pairs: np.ndarray,
    scores: np.ndarray,
    round_decimals: int | None = None,
) -> tuple[int, int]:
    """Return `(tied_entries, affected_diseases)` within each disease column."""
    by_dis: dict[int, list[float]] = {}
    for (d, _), s in zip(test_pairs, scores):
        val = round(float(s), round_decimals) if round_decimals is not None else float(s)
        by_dis.setdefault(int(d), []).append(val)
    tied_total = 0
    affected_dis = 0
    for vals in by_dis.values():
        _, counts = np.unique(np.asarray(vals, dtype=np.float64), return_counts=True)
        t = int(counts[counts > 1].sum())
        if t > 0:
            tied_total += t
            affected_dis += 1
    return tied_total, affected_dis


def evaluate_pilot_predictions(
    test_pairs: np.ndarray,
    test_labels: np.ndarray,
    test_probs: np.ndarray,
    n_diseases: int,
    n_tie_samples: int = 20,
    seed: int = 2026,
) -> dict[str, Any]:
    """Evaluate single-fold held-out predictions with strict separation of AP, AUPRC_trapezoid, and tie sensitivity."""
    y = np.asarray(test_labels, dtype=np.int64)
    p = np.asarray(test_probs, dtype=np.float64)
    if not (np.isfinite(p).all() and y.shape == p.shape):
        raise ValueError("Predictions must be finite and match label shape")

    prec_curve, rec_curve, _ = precision_recall_curve(y, p)
    # sklearn precision_recall_curve includes recall=0 endpoint (0-anchored)
    auprc_trapz = float(auc(rec_curve, prec_curve))
    ap = float(average_precision_score(y, p))
    auroc = float(roc_auc_score(y, p))

    # Global exact and rounded-1e-12 score ties vs within-disease ties
    _, exact_glob_counts = np.unique(p, return_counts=True)
    exact_glob_tied = int(exact_glob_counts[exact_glob_counts > 1].sum())
    _, round_glob_counts = np.unique(np.round(p, 12), return_counts=True)
    round_glob_tied = int(round_glob_counts[round_glob_counts > 1].sum())
    exact_within_tied, exact_within_dis = _count_tied_entries_within_disease(test_pairs, p, round_decimals=None)
    round_within_tied, round_within_dis = _count_tied_entries_within_disease(test_pairs, p, round_decimals=12)

    stable_diag = compute_heldout_nguyen_diagnostic(test_pairs, y, p, n_diseases, tie_mode="stable")
    pos_first_diag = compute_heldout_nguyen_diagnostic(test_pairs, y, p, n_diseases, tie_mode="positive_first")
    neg_first_diag = compute_heldout_nguyen_diagnostic(test_pairs, y, p, n_diseases, tie_mode="negative_first")
    rand_auprs = [
        compute_heldout_nguyen_diagnostic(test_pairs, y, p, n_diseases, tie_mode="random", rng_seed=seed + i)["diag_nguyen_heldout_aupr"]
        for i in range(n_tie_samples)
    ]

    return {
        "n_heldout_pairs": int(len(y)),
        "n_heldout_positives": int(y.sum()),
        "pooled_ap": ap,
        "pooled_auprc_trapezoid": auprc_trapz,
        "pooled_auroc": auroc,
        "diag_nguyen_heldout_aupr_stable": stable_diag["diag_nguyen_heldout_aupr"],
        "diag_nguyen_heldout_auc_stable": stable_diag["diag_nguyen_heldout_auc"],
        "tie_sensitivity": {
            "global_exact_tied_entries": exact_glob_tied,
            "global_rounded_1e12_tied_entries": round_glob_tied,
            "global_rounded_1e12_tied_fraction": float(round_glob_tied / len(y)),
            "exact_within_disease_tied_entries": exact_within_tied,
            "exact_within_disease_affected_diseases": exact_within_dis,
            "within_disease_rounded_1e12_tied_entries": round_within_tied,
            "within_disease_rounded_1e12_affected_diseases": round_within_dis,
            "diag_aupr_positive_first_tie": pos_first_diag["diag_nguyen_heldout_aupr"],
            "diag_aupr_negative_first_tie": neg_first_diag["diag_nguyen_heldout_aupr"],
            "diag_aupr_expected_random_tie": float(np.mean(rand_auprs)),
            "diag_aupr_std_random_tie": float(np.std(rand_auprs)),
        },
    }
