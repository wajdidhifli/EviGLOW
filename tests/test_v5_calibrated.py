"""Unit tests for v5_calibrated: fixed landmarks, topk parity, exact additive explanation, and smoke fit."""

from __future__ import annotations

import numpy as np
import torch

from eviglow.task_evidence import features as sort_top3_features, kernels as top3_kernels, reference_index
from eviglow.v5_calibrated import (
    V5CalibratedModel,
    build_dense_diffusion_glow_prior,
    compute_raw_multihop_priors,
    explain_v5_pair,
    fast_top3_features,
)


def _toy_data(seed: int = 11):
    rng = np.random.default_rng(seed)
    nd, nr = 16, 22
    X = rng.normal(size=(nd, 8))
    Y_f = rng.normal(size=(nr, 8))
    Sd = np.clip((X @ X.T) / (np.linalg.norm(X, axis=1, keepdims=True) @ np.linalg.norm(X, axis=1, keepdims=True).T + 1e-8), 0.0, 1.0)
    Sr = np.clip((Y_f @ Y_f.T) / (np.linalg.norm(Y_f, axis=1, keepdims=True) @ np.linalg.norm(Y_f, axis=1, keepdims=True).T + 1e-8), 0.0, 1.0)
    np.fill_diagonal(Sd, 1.0)
    np.fill_diagonal(Sr, 1.0)
    supp = np.array([[0, 1], [0, 3], [1, 1], [2, 5], [3, 6], [4, 2], [5, 7], [6, 8], [7, 10]], dtype=np.int64)
    return nd, nr, Sd, Sr, supp


def test_fixed_landmarks_preserve_column_order_on_refresh():
    nd, nr, Sd, Sr, supp = _toy_data()
    T1, landmarks = build_dense_diffusion_glow_prior(nd, nr, supp, Sd, Sr, num_anchors=12)
    supp2 = np.vstack([supp, [[8, 4], [9, 2]]])
    T2, landmarks2 = build_dense_diffusion_glow_prior(nd, nr, supp2, Sd, Sr, num_anchors=12, fixed_landmarks=landmarks)
    assert landmarks2 == landmarks
    assert T1.shape == (nd + nr, 12)
    assert T2.shape == (nd + nr, 12)
    assert np.allclose(T2.sum(axis=1), 1.0, atol=1e-5)
    # Adding new edges genuinely updates diffusion profiles while holding slots fixed
    assert not np.allclose(T1, T2)


def test_fast_top3_matches_sort_top3_exactly():
    nd, nr, _, _, supp = _toy_data()
    torch.manual_seed(7)
    Z = torch.randn(nd + nr, 16)
    ri = reference_index(nd, nr, supp)
    queries = torch.tensor([[d, r] for d in range(nd) for r in range(nr)], dtype=torch.long)
    K = top3_kernels(Z, ri)
    f_sort = sort_top3_features(Z, ri, queries, precomputed=K)
    f_fast = fast_top3_features(Z, ri, queries, precomputed=K)
    assert torch.allclose(f_sort, f_fast, atol=1e-6)


def test_explain_v5_pair_additive_identity_and_nonnegativity():
    nd, nr, Sd, Sr, supp = _toy_data()
    T, landmarks = build_dense_diffusion_glow_prior(nd, nr, supp, Sd, Sr, num_anchors=12)
    kd, kr, m3, scale = compute_raw_multihop_priors(nd, nr, supp, Sd, Sr)
    assert scale >= 1.0
    Z_init = np.random.default_rng(5).normal(scale=0.2, size=(nd + nr, 16)).astype(np.float32)

    model = V5CalibratedModel(
        n_diseases=nd,
        n_drugs=nr,
        Z_init=Z_init,
        theta_init=(-3.5, 2.0, 1.8),
        S_dd_raw=Sd,
        S_rr_raw=Sr,
        T_diff=T,
        kd_raw=kd,
        kr_raw=kr,
        m3_raw=m3,
        use_global_bridge=True,
        use_glow_prior=True,
        use_density=True,
        use_motif3=True,
    )
    with torch.no_grad():
        model.theta[3:].copy_(torch.tensor([1.2, 1.1, 0.4, 0.3, 0.2, 0.25]))
        model.u_dis.copy_(torch.linspace(-0.3, 0.3, nd))
        model.v_drg.copy_(torch.linspace(-0.2, 0.2, nr))

    exp = explain_v5_pair(model, supp, 0, 5, landmarks=landmarks)
    assert abs(exp["total_logit"] - exp["reconstructed_logit"]) < 1e-5
    for key in (
        "local_top3_disease",
        "local_top3_drug",
        "density_z_disease",
        "density_z_drug",
        "density_raw_disease",
        "density_raw_drug",
        "motif3_z",
        "motif3_raw",
        "global_glow_bridge",
    ):
        assert exp["components"][key] >= 0.0
    assert len(exp["top_glow_anchors"]) == 5


def test_predict_v5_pairs_with_refresh():
    from eviglow.v5_calibrated import predict_v5_pairs

    nd, nr, Sd, Sr, supp = _toy_data()
    T, landmarks = build_dense_diffusion_glow_prior(nd, nr, supp, Sd, Sr, num_anchors=12)
    kd, kr, m3, scale = compute_raw_multihop_priors(nd, nr, supp, Sd, Sr)
    Z_init = np.random.default_rng(9).normal(scale=0.2, size=(nd + nr, 16)).astype(np.float32)
    model = V5CalibratedModel(
        n_diseases=nd, n_drugs=nr, Z_init=Z_init, theta_init=(-3.0, 1.5, 1.5),
        S_dd_raw=Sd, S_rr_raw=Sr, T_diff=T, kd_raw=kd, kr_raw=kr, m3_raw=m3,
        use_global_bridge=True, use_glow_prior=True, use_density=True, use_motif3=True,
    )
    ep_info = {
        "landmarks": landmarks,
        "m3_scale": scale,
        "glow_params": {"num_anchors": 12, "sim_power": 6.0, "alpha_ppr": 0.35, "diff_steps": 3},
    }
    full_ref = np.vstack([supp, [[8, 4], [9, 2]]])
    q_pairs = np.array([[0, 2], [8, 5], [10, 11]], dtype=np.int64)
    out = predict_v5_pairs(model, full_ref, q_pairs, disease_sim=Sd, drug_sim=Sr, ep_info=ep_info, refresh_glow=True)
    assert out.shape == (3,)
    assert np.isfinite(out).all()
