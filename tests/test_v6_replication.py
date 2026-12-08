"""Unit tests for v6_replication split novelty audit, locked formula, bootstrap, and Fold-1 reuse."""

from __future__ import annotations

import numpy as np
import pytest

from eviglow.v6_replication import (
    apply_locked_spectral_formula,
    conditional_disease_bootstrap,
    verify_split_seed_unseen,
)


def test_verify_split_seed_unseen_rejects_used_and_accepts_fresh(tmp_path):
    didr = np.zeros((20, 30), dtype=np.uint8)
    for i in range(20):
        didr[i, i % 30] = 1
        didr[i, (i + 7) % 30] = 1

    # Mock artifact manifest showing seed 2026 was already evaluated
    man = tmp_path / "artifacts" / "old_run" / "run_manifest.json"
    man.parent.mkdir(parents=True)
    man.write_text('{"identity": {"config": {"seed": 2026}}}', encoding="utf-8")

    with pytest.raises(AssertionError, match="2026"):
        verify_split_seed_unseen(tmp_path, didr, split_seed=2026)

    audit = verify_split_seed_unseen(tmp_path, didr, split_seed=2027, prior_seed=2026)
    assert audit["unseen_verified"] is True
    assert audit["split_seed"] == 2027
    assert audit["fold_matrix_sha256"] != audit["prior_fold_matrix_sha256"]


def test_locked_spectral_formula_exact_coefficients():
    l0 = np.array([-4.0, -4.0, -4.0], dtype=np.float64)
    rx = np.array([0.2, 0.2, 0.0], dtype=np.float64)
    tx = np.array([0.5, 0.5, 0.0], dtype=np.float64)
    cg = np.array([False, True, True], dtype=bool)
    sc, pr, n_clip = apply_locked_spectral_formula(l0, rx, tx, cg)
    assert n_clip == 0
    # Warm: -4 + 2*0.2 + 2.5*0.5 = -2.35
    assert np.isclose(sc[0], -2.35)
    # Cold: -2.35 + 4*0.5 = -0.35
    assert np.isclose(sc[1], -0.35)
    # Zero spectral: unchanged -4.0
    assert np.isclose(sc[2], -4.0)
    assert np.allclose(pr, 1.0 / (1.0 + np.exp(-sc)))


def test_conditional_disease_bootstrap_structure():
    rng = np.random.default_rng(19)
    Y = np.zeros((12, 16), dtype=np.int64)
    for i in range(12):
        Y[i, i % 16] = 1
        Y[i, (i + 5) % 16] = 1
    mats = {
        "v5": np.clip(Y * 0.7 + rng.uniform(0, 0.3, size=Y.shape), 1e-4, 1 - 1e-4),
        "v6_spectral": np.clip(Y * 0.75 + rng.uniform(0, 0.25, size=Y.shape), 1e-4, 1 - 1e-4),
        "omc2": np.clip(Y * 0.65 + rng.uniform(0, 0.3, size=Y.shape), 1e-4, 1 - 1e-4),
    }
    boot = conditional_disease_bootstrap(Y, mats, n_rep=40, seed=2026)
    assert set(boot.keys()) == {"v6_spectral vs OMC2", "v6_spectral vs v5", "v5 vs OMC2"}
    for rec in boot.values():
        assert len(rec["nguyen_aupr_ci95"]) == 2
        assert len(rec["macro_ap_ci95"]) == 2
        assert len(rec["brier_ci95"]) == 2
        assert 0.0 <= rec["nguyen_aupr_p_gt_0"] <= 1.0
