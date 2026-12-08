"""Unit tests for v6_spectral fold isolation, KNN imputation, cold gate, and tail transform."""

from __future__ import annotations

import numpy as np

from eviglow.v6_spectral import (
    compute_spectral_evidence_matrix,
    extract_spectral_pair_features,
    transform_spectral_tail,
)


def _synthetic_problem():
    nd, nr = 8, 10
    rng = np.random.default_rng(2026)
    Xd = rng.normal(size=(nd, 6))
    Xr = rng.normal(size=(nr, 6))
    Sd = np.clip((Xd @ Xd.T) / (np.linalg.norm(Xd, axis=1, keepdims=True) @ np.linalg.norm(Xd, axis=1, keepdims=True).T + 1e-8), 0.0, 1.0)
    Sr = np.clip((Xr @ Xr.T) / (np.linalg.norm(Xr, axis=1, keepdims=True) @ np.linalg.norm(Xr, axis=1, keepdims=True).T + 1e-8), 0.0, 1.0)
    np.fill_diagonal(Sd, 1.0)
    np.fill_diagonal(Sr, 1.0)
    # Leave disease 7 and drug 9 completely cold in train_pos
    train_pos = np.array([[0, 0], [0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7]], dtype=np.int64)
    return nd, nr, Sd, Sr, train_pos


def test_spectral_branch_ignores_heldout_and_unknown_test_pairs():
    nd, nr, Sd, Sr, train_pos = _synthetic_problem()
    out1 = compute_spectral_evidence_matrix(nd, nr, train_pos, Sd, Sr, k_knn=4, c_spec=0.04, n_glow_iters=0)
    # Duplicate train_pos order shuffled must yield bitwise-close identical results
    out2 = compute_spectral_evidence_matrix(nd, nr, train_pos[::-1], Sd, Sr, k_knn=4, c_spec=0.04, n_glow_iters=0)
    np.testing.assert_array_equal(out1["cold_mask"], out2["cold_mask"])
    np.testing.assert_allclose(out1["rel_x"], out2["rel_x"], atol=1e-12)

    assert bool(out1["cold_disease"][7])
    assert not bool(out1["cold_disease"][0])
    assert bool(out1["cold_drug"][8]) and bool(out1["cold_drug"][9])
    assert not bool(out1["cold_drug"][0])
    assert np.all(out1["tail_x"] >= 0.0) and np.all(out1["tail_x"] <= 1.0)
    assert out1["knn_audit"]["n_cold_diseases"] == 1
    assert out1["knn_audit"]["n_cold_drugs"] == 2


def test_cold_gate_tracks_reference_graph_edge_deletion():
    nd, nr, Sd, Sr, train_pos = _synthetic_problem()
    # Removing the sole positive edge (1, 2) flips disease 1 and drug 2 into cold state
    train_minus_edge = train_pos[train_pos[:, 0] != 1]
    out_full = compute_spectral_evidence_matrix(nd, nr, train_pos, Sd, Sr, k_knn=4)
    out_drop = compute_spectral_evidence_matrix(nd, nr, train_minus_edge, Sd, Sr, k_knn=4)

    q = np.array([[1, 2], [0, 0]], dtype=np.int64)
    f_full = extract_spectral_pair_features(out_full, q)
    f_drop = extract_spectral_pair_features(out_drop, q)
    assert list(f_full["cold_gate"]) == [False, False]
    assert list(f_drop["cold_gate"]) == [True, False]
    assert f_drop["gated_tail"][1] == 0.0
    assert f_drop["gated_tail"][0] == f_drop["tail_x"][0]


def test_tail_transform_monotone_and_bounded():
    xs = np.array([0.0, 1e-3, 0.05, 0.5, 1.0])
    ys = transform_spectral_tail(xs, scale=50.0)
    assert ys[0] == 0.0
    assert np.isclose(ys[-1], 1.0)
    assert np.all(np.diff(ys) > 0.0)
