"""Analytic and independent small-matrix checks, not MATLAB runtime parity."""

import numpy as np
import pytest

import eviglow.bnnr as bnnr


def test_svt_shrinks_known_rectangular_singular_values():
    matrix = np.zeros((3, 5)); matrix[0, 0] = 2.; matrix[1, 1] = .1; matrix[2, 2] = .05
    expected = np.zeros_like(matrix); expected[0, 0] = 1.9
    np.testing.assert_allclose(bnnr.svt(matrix, .1), expected, atol=1e-15)
    np.testing.assert_allclose(bnnr.svt(matrix.T, .1), expected.T, atol=1e-15)


def test_one_step_preserves_dual_initialization_clipping_and_returned_variable():
    T = np.diag([1., .5]); mask = (T != 0).astype(float)
    W, info = bnnr.complete(T, mask, maxiter=2)
    # Y=T => tran=1.2*T; observed entries multiplied by 10/11, then clipped.
    expected = np.diag([1., 6/11])
    np.testing.assert_allclose(W, expected, atol=1e-15)
    # X after shrinkage is different; the source returns W, not X.
    assert W[0, 0] != pytest.approx(.8)
    assert info['actual_updates'] == 1 and info['matlab_reported_iter'] == 2
    assert info['status'] == 'iteration_cap' and not info['converged']


def literal_reference(T, mask, *, maxiter, alpha=1., beta=10., tol1=0., tol2=0., a=0., b=1.):
    """Independent NumPy equations mirroring the supplied .m, for small fixtures."""
    X = T.copy(); W = X.copy(); Y = X.copy()
    i, stop1, stop2 = 1, 1., 1.
    records = []
    while stop1 > tol1 or stop2 > tol2:
        tran = (Y + alpha*T*mask)/beta + X
        W = tran - alpha/(alpha+beta)*tran*mask
        W[W < a] = a; W[W > b] = b
        u, s, vt = np.linalg.svd(W-Y/beta, full_matrices=False)
        X1 = u @ np.diag(np.maximum(s-1/beta, 0)) @ vt
        Y += beta*(X1-W)
        previous = stop1
        stop1 = np.linalg.norm(X1-X)/np.linalg.norm(X)
        stop2 = abs(stop1-previous)/max(1, abs(previous))
        X = X1; i += 1
        records.append((stop1, stop2))
        if i >= maxiter:
            return W, records, maxiter
    return W, records, i-1


@pytest.mark.parametrize('shape', [(4, 4), (5, 3), (3, 5)])
def test_solver_matches_independent_equations_and_counter(shape):
    rng = np.random.default_rng(18)
    T = rng.uniform(.2, .9, size=shape); mask = rng.integers(0, 2, size=shape).astype(float)
    actual, info = bnnr.complete(T, mask, maxiter=9, tol1=0., tol2=0.)
    expected, trace, count = literal_reference(T, mask, maxiter=9)
    np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=0)
    np.testing.assert_allclose([[r['relative_X_change'], r['relative_change_delta']] for r in info['trace']], trace, atol=1e-11)
    assert info['matlab_reported_iter'] == count and info['actual_updates'] == len(trace)


def test_stopping_requires_both_conditions_and_symmetric_output():
    T = np.diag([2., 3.]); mask = (T != 0).astype(float)
    W, info = bnnr.complete(T, mask, alpha=10., b=4., tol1=.3, tol2=.01, maxiter=100)
    assert info['converged'] and info['actual_updates'] > 1
    assert info['stop1'] <= .3 and info['stop2'] <= .01
    np.testing.assert_allclose(W, W.T, atol=1e-15)
    assert np.isfinite(W).all() and np.all((W >= 0) & (W <= 4))


def test_time_budget_is_distinct_from_algorithm_completion(monkeypatch):
    values = iter([0., 2., 2.])
    monkeypatch.setattr(bnnr.time, 'perf_counter', lambda: next(values))
    T = np.eye(2)
    _, info = bnnr.complete(T, T, max_wall_seconds=1.)
    assert info['status'] == 'time_budget' and info['actual_updates'] == 0
    assert not info['recipe_completed'] and not info['converged']


def test_inputs_keep_raw_diagonals_and_observe_nonzeros_only():
    Y = np.array([[1, 0, 0], [0, 0, 1]])
    disease = np.array([[1., 0.], [0., 1.]])
    drug = np.array([[1., .2, 0.], [.2, 1., .3], [0., .3, 1.]])
    T, mask = bnnr.build_bnnr_input(Y, disease, drug)
    np.testing.assert_array_equal(np.diag(T), np.ones(5))
    np.testing.assert_array_equal(T[3:, :3], Y)
    np.testing.assert_array_equal(T[:3, 3:], Y.T)
    np.testing.assert_array_equal(mask, T != 0)
    assert mask[0, 2] == 0  # Zero similarity is unobserved as in upstream.


def test_invalid_or_undefined_inputs_fail_instead_of_silent_repair():
    with pytest.raises(ValueError, match='nonzero'):
        bnnr.complete(np.zeros((2, 2)), np.zeros((2, 2)))
    with pytest.raises(ValueError, match='observation'):
        bnnr.complete(np.eye(2), np.full((2, 2), .5))
    with pytest.raises(ValueError, match='parameters'):
        bnnr.complete(np.eye(2), np.eye(2), maxiter=1)
