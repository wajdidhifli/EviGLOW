"""Source-faithful Python translation of Nguyen et al. OMC2 (BNNR.m / KNN_diseaseS.m / KNN_drugS.m).

Reuses `eviglow.bnnr.complete` on OMC2's two rectangular block matrices T1 and T2.
Note: MATLAB numerical parity remains unverified without a MATLAB/Octave fixture.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from eviglow.bnnr import SETTINGS as BNNR_SETTINGS, complete

OMC2_SETTINGS: dict[str, Any] = {
    **BNNR_SETTINGS,
    "knn_k": 10,
}


def knn_disease_impute(
    train_indications: np.ndarray,
    disease_similarity: np.ndarray,
    k: int = 10,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Impute zero-row diseases from top-k most similar diseases (stable tie order)."""
    P = np.asarray(train_indications, dtype=np.float64)
    D = np.asarray(disease_similarity, dtype=np.float64)
    nd, nr = P.shape
    if D.shape != (nd, nd):
        raise ValueError("Disease similarity shape mismatch")
    if k < 1 or k >= nd:
        raise ValueError(f"Invalid KNN neighbor count k={k} for n_diseases={nd}")

    row_no = np.flatnonzero(P.sum(axis=1) == 0.0)
    y_d = np.zeros((nd, nr), dtype=np.float64)
    tie_count = 0
    min_top_sum = float("inf")

    for r in row_no:
        sim_row = D[r].copy()
        sim_row[r] = 0.0
        order = np.argsort(-sim_row, kind="stable")
        if k < len(order) and sim_row[order[k - 1]] == sim_row[order[k]]:
            tie_count += 1
        top_idx = order[:k]
        w_top = sim_row[top_idx]
        sum_d = float(w_top.sum())
        if sum_d <= 0.0:
            raise ValueError(f"Disease row {r} has zero top-{k} neighbor similarity sum")
        min_top_sum = min(min_top_sum, sum_d)
        y_d[r, :] = (w_top @ P[top_idx, :]) / sum_d

    diag = {
        "n_zero_rows": int(len(row_no)),
        "zero_rows": row_no.tolist(),
        "boundary_ties": int(tie_count),
        "min_top_k_sum": None if len(row_no) == 0 else float(min_top_sum),
    }
    return y_d, diag


def knn_drug_impute(
    train_indications: np.ndarray,
    drug_similarity: np.ndarray,
    k: int = 10,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Impute zero-column drugs from top-k most similar drugs (stable tie order)."""
    P = np.asarray(train_indications, dtype=np.float64)
    R = np.asarray(drug_similarity, dtype=np.float64)
    nd, nr = P.shape
    if R.shape != (nr, nr):
        raise ValueError("Drug similarity shape mismatch")
    if k < 1 or k >= nr:
        raise ValueError(f"Invalid KNN neighbor count k={k} for n_drugs={nr}")

    col_no = np.flatnonzero(P.sum(axis=0) == 0.0)
    y_r = np.zeros((nd, nr), dtype=np.float64)
    tie_count = 0
    min_top_sum = float("inf")

    for c in col_no:
        sim_col = R[:, c].copy()
        sim_col[c] = 0.0
        order = np.argsort(-sim_col, kind="stable")
        if k < len(order) and sim_col[order[k - 1]] == sim_col[order[k]]:
            tie_count += 1
        top_idx = order[:k]
        w_top = sim_col[top_idx]
        sum_r = float(w_top.sum())
        if sum_r <= 0.0:
            raise ValueError(f"Drug column {c} has zero top-{k} neighbor similarity sum")
        min_top_sum = min(min_top_sum, sum_r)
        y_r[:, c] = (P[:, top_idx] @ w_top) / sum_r

    diag = {
        "n_zero_cols": int(len(col_no)),
        "zero_cols": col_no.tolist(),
        "boundary_ties": int(tie_count),
        "min_top_k_sum": None if len(col_no) == 0 else float(min_top_sum),
    }
    return y_r, diag


def prepare_omc2_fold(
    labels: np.ndarray,
    fold_matrix: np.ndarray,
    disease_sim: np.ndarray,
    drug_sim: np.ndarray,
    *,
    fold: int = 0,
    knn_k: int = 10,
) -> dict[str, Any]:
    """Mask held-out entries cleanly and build OMC2's two independent branch matrices T1 and T2."""
    labels_arr = np.asarray(labels, dtype=np.float64)
    assign = np.asarray(fold_matrix)
    dis_s = np.asarray(disease_sim, dtype=np.float64)
    drg_s = np.asarray(drug_sim, dtype=np.float64)
    if (
        labels_arr.ndim != 2
        or assign.shape != labels_arr.shape
        or not np.isin(labels_arr, (0.0, 1.0)).all()
    ):
        raise ValueError("Binary labels and matching fold assignment required")
    mask = assign == fold
    if not mask.any() or mask.all():
        raise ValueError("Fold must contain both training and held-out entries")

    nd, nr = labels_arr.shape
    if dis_s.shape != (nd, nd) or drg_s.shape != (nr, nr):
        raise ValueError("Similarity dimensions do not match indication matrix")
    if any(not np.isfinite(a).all() or np.any(a < 0) or np.any(a > 1) for a in (dis_s, drg_s)):
        raise ValueError("Finite [0, 1] similarity matrices required")

    p_tmat = np.where(mask, 0.0, labels_arr)

    y_d, dis_diag = knn_disease_impute(p_tmat, dis_s, k=knn_k)
    p_tmat_1 = p_tmat + y_d
    T1 = np.vstack([drg_s, p_tmat_1])
    obs1 = (T1 != 0.0).astype(np.float64)

    # Branch 2 starts again from unmodified p_tmat (per TestOMC2_CV10folds.m L101)
    y_r, drg_diag = knn_drug_impute(p_tmat, drg_s, k=knn_k)
    p_tmat_2 = p_tmat + y_r
    T2 = np.hstack([p_tmat_2, dis_s])
    obs2 = (T2 != 0.0).astype(np.float64)

    return {
        "train_indications": p_tmat,
        "test_mask": mask,
        "T1": T1,
        "obs1": obs1,
        "T2": T2,
        "obs2": obs2,
        "knn_disease_diag": dis_diag,
        "knn_drug_diag": drg_diag,
    }


def run_omc2_fold(
    prepared: dict[str, Any],
    *,
    alpha: float = 1.0,
    beta: float = 10.0,
    tol1: float = 2e-3,
    tol2: float = 1e-5,
    maxiter: int = 300,
    a: float = 0.0,
    b: float = 1.0,
    lapack_driver: str = "gesvd",
    max_wall_seconds: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve both OMC2 rectangular completion branches and average their recovery blocks."""
    nd, nr = prepared["train_indications"].shape
    W1, info1 = complete(
        prepared["T1"],
        prepared["obs1"],
        alpha=alpha,
        beta=beta,
        tol1=tol1,
        tol2=tol2,
        maxiter=maxiter,
        a=a,
        b=b,
        lapack_driver=lapack_driver,
        max_wall_seconds=max_wall_seconds,
    )
    W2, info2 = complete(
        prepared["T2"],
        prepared["obs2"],
        alpha=alpha,
        beta=beta,
        tol1=tol1,
        tol2=tol2,
        maxiter=maxiter,
        a=a,
        b=b,
        lapack_driver=lapack_driver,
        max_wall_seconds=max_wall_seconds,
    )
    M1 = W1[nr:, :nr]
    M2 = W2[:nd, :nr]
    M_recovery = 0.5 * (M1 + M2)
    return M_recovery, {
        "branch1_fit": {k: v for k, v in info1.items() if k != "trace"},
        "branch2_fit": {k: v for k, v in info2.items() if k != "trace"},
        "knn_disease_diag": prepared["knn_disease_diag"],
        "knn_drug_diag": prepared["knn_drug_diag"],
        "converged_both": bool(info1["converged"] and info2["converged"]),
    }
