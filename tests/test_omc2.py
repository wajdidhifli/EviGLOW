"""Unit tests for source-faithful OMC2 baseline."""

import numpy as np

from eviglow.omc2 import knn_disease_impute, knn_drug_impute, prepare_omc2_fold, run_omc2_fold


def test_omc2_stable_tie_breaking_and_heldout_isolation():
    # Row 0 has no training positives; rows 1, 2, 3 have equal similarity 0.5 to row 0.
    # Stable descending sort must pick earlier indices [1, 2] for k=2, ignoring index 3.
    Y = np.array([
        [1.0, 0.0, 0.0, 0.0],  # row 0 positive at col 0 will be held out in fold 0
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    fold_matrix = np.array([
        [0, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
    ])
    D = np.full((4, 4), 0.5)
    np.fill_diagonal(D, 1.0)
    R = np.full((4, 4), 0.4)
    np.fill_diagonal(R, 1.0)

    prep = prepare_omc2_fold(Y, fold_matrix, D, R, fold=0, knn_k=2)
    # Held-out (0, 0) must be zero in raw P_TMat and un-imputed from itself
    assert prep["train_indications"][0, 0] == 0.0
    # Imputed row 0 in T1 must average rows 1 and 2 only: [0, 0.5, 0.5, 0]
    np.testing.assert_allclose(prep["T1"][4, :], [0.0, 0.5, 0.5, 0.0])
    assert prep["knn_disease_diag"]["boundary_ties"] == 1

    # Branch 2 must NOT carry over Branch 1's imputed row 0!
    # Column 0 has sum 0 after masking (0, 0), so Branch 2 imputes column 0 from cols 1 and 2 of raw P_TMat:
    # row 0 of raw P_TMat is all zeros -> col 0 row 0 remains 0.0; rows 1 and 2 have 1.0 -> [0, 0.5, 0.5, 0]
    np.testing.assert_allclose(prep["T2"][:, 0], [0.0, 0.5, 0.5, 0.0])
    assert prep["knn_drug_diag"]["boundary_ties"] == 1


def test_omc2_end_to_end_synthetic_recovery():
    rng = np.random.default_rng(42)
    nd, nr = 12, 16
    U = rng.normal(size=(nd, 3))
    V = rng.normal(size=(nr, 3))
    D = np.clip((U @ U.T) / 10.0 + 0.5, 0.0, 1.0); D = 0.5 * (D + D.T); np.fill_diagonal(D, 1.0)
    R = np.clip((V @ V.T) / 10.0 + 0.5, 0.0, 1.0); R = 0.5 * (R + R.T); np.fill_diagonal(R, 1.0)
    Y = ((U @ V.T) > 0.5).astype(np.float64)
    fold_matrix = rng.integers(0, 5, size=(nd, nr))
    prep = prepare_omc2_fold(Y, fold_matrix, D, R, fold=0, knn_k=5)
    M, info = run_omc2_fold(prep)
    assert M.shape == (nd, nr)
    assert np.all(np.isfinite(M))
    assert np.all((M >= 0.0) & (M <= 1.0))
    assert info["converged_both"]
