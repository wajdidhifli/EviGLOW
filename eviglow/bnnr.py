"""Float64 translation of the pinned Nguyen BNNR.m/svt.m, without CV code.

This is source-faithful Python, not a claim of verified MATLAB numerical parity.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.linalg import svd

SETTINGS = {"alpha": 1., "beta": 10., "tol1": 2e-3, "tol2": 1e-5,
            "maxiter": 300, "a": 0., "b": 1., "lapack_driver": "gesvd"}


def svt(matrix, threshold, *, lapack_driver="gesvd"):
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2 or 0 in matrix.shape or not np.isfinite(matrix).all():
        raise ValueError("SVT requires a nonempty finite matrix")
    if not np.isfinite(threshold) or threshold < 0 or lapack_driver not in ("gesvd", "gesdd"):
        raise ValueError("Invalid shrinkage threshold or LAPACK driver")
    u, singular, vt = svd(matrix, full_matrices=False, lapack_driver=lapack_driver, check_finite=False)
    shrunk = np.where(singular > threshold, singular-threshold, 0.)
    return (u * shrunk) @ vt


def build_bnnr_input(train_indications, disease_similarity, drug_similarity):
    """Raw dense similarities retain diagonals; all zeros are unobserved.

    Callers must remove held-out labels BEFORE calling this function. It has no
    label or split generation logic. Disease rows follow drug rows in T.
    """
    train, disease, drug = (np.asarray(a, dtype=np.float64) for a in
                           (train_indications, disease_similarity, drug_similarity))
    if train.ndim != 2 or 0 in train.shape:
        raise ValueError("Nonempty disease-by-drug training matrix required")
    nd, nr = train.shape
    if disease.shape != (nd, nd) or drug.shape != (nr, nr):
        raise ValueError("Similarity dimensions do not match indication entity order")
    if any(not np.isfinite(a).all() or np.any(a < 0) or np.any(a > 1) for a in (train, disease, drug)):
        raise ValueError("Finite [0,1] inputs required")
    if not np.isin(train, (0, 1)).all():
        raise ValueError("BNNR driver expects binary training indications")
    if not np.allclose(disease, disease.T, atol=1e-12, rtol=0) or not np.allclose(drug, drug.T, atol=1e-12, rtol=0):
        raise ValueError("Symmetric supplied similarities required; no implicit preprocessing")
    T = np.block([[drug, train.T], [train, disease]])
    return T, (T != 0).astype(np.float64)


def complete(T, observed, *, alpha=1., beta=10., tol1=2e-3, tol2=1e-5,
             maxiter=300, a=0., b=1., lapack_driver="gesvd", max_wall_seconds=None, on_step=None):
    """Return clipped W and complete diagnostics; preserve original update order.

    The native counter starts at 1 and caps after maxiter-1 updates, reporting
    iter=maxiter when capped. A wall budget is a separate smoke-run safety limit,
    checked between SVDs; a budget-limited result is not a completed algorithm fit.
    """
    T, observed = np.asarray(T, dtype=np.float64), np.asarray(observed, dtype=np.float64)
    if (T.ndim != 2 or 0 in T.shape or observed.shape != T.shape or not np.isfinite(T).all()
            or not np.isin(observed, (0, 1)).all() or np.linalg.norm(T, "fro") <= 0):
        raise ValueError("Finite nonzero target matrix and matching binary observation mask required")
    if (not np.isfinite([alpha, beta, tol1, tol2, a, b]).all() or alpha <= 0 or beta <= 0
            or min(tol1, tol2) < 0 or a >= b or isinstance(maxiter, bool)
            or not isinstance(maxiter, (int, np.integer)) or maxiter < 2 or max(tol1, tol2) >= 1
            or lapack_driver not in ("gesvd", "gesdd")):
        raise ValueError("Invalid BNNR parameters")
    if max_wall_seconds is not None and (not np.isfinite(max_wall_seconds) or max_wall_seconds <= 0):
        raise ValueError("Positive wall-time budget required")
    X, W, Y = T.copy(), T.copy(), T.copy()  # The dual multiplier is T, not zero.
    stop1, stop2, updates, reported_iter = 1., 1., 0, 0
    trace = []
    start = time.perf_counter()
    status = "converged"
    while stop1 > tol1 or stop2 > tol2:
        if max_wall_seconds is not None and time.perf_counter()-start >= max_wall_seconds:
            status = "time_budget"
            break
        tran = (1./beta)*(Y + alpha*(T*observed)) + X
        W = tran - (alpha/(alpha+beta))*(tran*observed)
        W = np.clip(W, a, b)
        X_1 = svt(W-(1./beta)*Y, 1./beta, lapack_driver=lapack_driver)
        Y = Y + beta*(X_1-W)
        old_stop = stop1
        norm_X = float(np.linalg.norm(X, "fro"))
        if norm_X <= 0:
            raise RuntimeError("Zero iterate norm: upstream relative-change criterion is undefined")
        stop1 = float(np.linalg.norm(X_1-X, "fro")/norm_X)
        stop2 = float(abs(stop1-old_stop)/max(1., abs(old_stop)))
        if not np.isfinite([stop1, stop2]).all() or not np.isfinite(Y).all():
            raise RuntimeError("Non-finite BNNR iterate or stopping statistic")
        X = X_1
        updates += 1
        reported_iter = updates
        if updates+1 >= maxiter:
            status, reported_iter = "iteration_cap", int(maxiter)
        step = {"update": updates, "relative_X_change": stop1, "relative_change_delta": stop2,
                "primal_residual_fro": float(np.linalg.norm(X-W, "fro")),
                "elapsed_s": time.perf_counter()-start}
        trace.append(step)
        if on_step is not None:
            on_step(dict(step))
        if status == "iteration_cap":
            break
    return W, {"status": status, "recipe_completed": status != "time_budget", "converged": status == "converged",
               "actual_updates": updates, "matlab_reported_iter": reported_iter,
               "stop1": stop1, "stop2": stop2, "wall_s": time.perf_counter()-start,
               "trace": trace, "settings": {"alpha": alpha, "beta": beta, "tol1": tol1,
                    "tol2": tol2, "maxiter": int(maxiter), "a": a, "b": b, "lapack_driver": lapack_driver},
               "max_wall_seconds": max_wall_seconds, "numerical_parity": "MATLAB_reference_not_yet_verified"}
