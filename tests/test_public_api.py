"""Tests for the clean public `eviglow` API (`EviGLOW.fit`, `predict`, `explain_pair`)."""

from __future__ import annotations

import numpy as np

from eviglow import EviGLOW, __version__


def _synthetic_benchmark(seed: int = 7, n_dis: int = 18, n_drg: int = 22):
    rng = np.random.default_rng(seed)
    z_d = rng.normal(size=(n_dis, 6))
    z_r = rng.normal(size=(n_drg, 6))
    z_d /= np.linalg.norm(z_d, axis=1, keepdims=True)
    z_r /= np.linalg.norm(z_r, axis=1, keepdims=True)
    Sd = np.clip(0.5 * (z_d @ z_d.T + 1.0), 0.0, 1.0)
    Sr = np.clip(0.5 * (z_r @ z_r.T + 1.0), 0.0, 1.0)
    np.fill_diagonal(Sd, 1.0)
    np.fill_diagonal(Sr, 1.0)

    Y = np.zeros((n_dis, n_drg), dtype=np.int64)
    # Plant 45 positives leaving disease 0 and drug 0 cold
    for _ in range(45):
        d = int(rng.integers(1, n_dis))
        r = int(rng.integers(1, n_drg))
        Y[d, r] = 1
    return Y, Sd, Sr


def test_eviglow_public_api_fit_predict_explain():
    assert isinstance(__version__, str) and len(__version__) > 0
    Y, Sd, Sr = _synthetic_benchmark()

    model = EviGLOW(
        embedding_dim=16,
        n_landmarks_init=6,
        sparsify_k=4,
        num_walks=4,
        walk_length=10,
        w2v_epochs=2,
        joint_epochs=3,
        steps_per_epoch=4,
        batch_size=128,
        seed=42,
    ).fit(Y, Sd, Sr)

    probs = model.predict()
    logits = model.predict(return_logits=True)
    assert probs.shape == Y.shape
    assert logits.shape == Y.shape
    assert np.isfinite(probs).all() and np.all((probs >= 0.0) & (probs <= 1.0))

    # Explain both a cold pair (0, 1) and a warm pair (2, 3)
    for (d, r), expected_cold in [((0, 1), True), ((2, 3), False)]:
        exp = model.explain_pair(d, r, top_k=5)
        assert exp["cold_pair"] is expected_cold
        # Exact additive logit identity
        comp_sum = sum(exp["logit_components"].values())
        assert abs(comp_sum - exp["final_logit"]) < 1e-4
        assert abs(exp["final_logit"] - float(logits[d, r])) < 1e-4
        assert len(exp["top_landmarks"]) > 0
