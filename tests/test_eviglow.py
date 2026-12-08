"""Focused correctness tests covering isolation, indexing, alignment, explanations, controls, and metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.sparse import csr_matrix

from eviglow.encoder import (
    compute_memberwise_min_cosine_distance,
    glow_kl_loss,
    normalize_graph_distances_asym,
    prepare_sgns_warm_start,
    resolve_device,
    train_joint_encoder,
    warm_start_word2vec,
)
from eviglow.graph import (
    build_training_graph,
    compute_group_distance_targets,
    edge_weights_to_lengths,
    generate_weighted_random_walks,
    select_farthest_landmarks_weighted,
    sparsify_similarity_union_topk,
)
from eviglow.heads import (
    compute_evidence_features,
    explain_pair,
    fit_additive_evidence_head,
    load_inference_bundle,
    predict_additive_evidence_head,
    predict_from_inference_bundle,
    save_inference_bundle,
    tune_and_fit_glow_head,
    tune_glow_head_on_split,
)
from eviglow.metrics import (
    compute_heldout_nguyen_diagnostic,
    compute_nguyen_full_matrix_metrics,
    evaluate_pilot_predictions,
)
from eviglow.ontology import (
    ORGANIZATIONAL_ROOTS,
    build_ontology_ward_groups,
    build_shuffled_ontology_groups,
)
from eviglow.provenance import (
    build_table_a_splits,
    collect_reproducibility_metadata,
    extract_fold_pairs,
    resolve_drug_names_pinned,
    stratified_holdout_split,
    stratified_kfold_pairs,
)


def _reference_nguyen_r_port(y_true_dis_x_drg: np.ndarray, score_dis_x_drg: np.ndarray) -> tuple[float, float]:
    """Direct line-by-line port of mainDR.py / Calculate_AUC_AUPR_func.R for differential testing."""
    label_mat = y_true_dis_x_drg.T
    score_mat = score_dis_x_drg.T
    n_rows, n_cols = label_mat.shape
    label_sorted = np.zeros_like(label_mat, dtype=np.int64)
    for j in range(n_cols):
        idx = np.argsort(-score_mat[:, j], kind="stable")
        label_sorted[:, j] = label_mat[idx, j]

    total_pos = int((label_sorted > 0).sum())
    total_neg = int((label_sorted == 0).sum())
    tpr_list, fpr_list, prec_list, rec_list = [], [], [], []
    for k in range(1, n_rows + 1):
        sub = label_sorted[:k, :]
        tp = float((sub > 0).sum())
        fp = float((sub == 0).sum())
        tpr_list.append(tp / total_pos)
        fpr_list.append(fp / total_neg)
        rec_list.append(tp / total_pos)
        prec_list.append(tp / (tp + fp) if (tp + fp) > 0 else 0.0)
    return float(np.trapezoid(tpr_list, fpr_list)), float(np.trapezoid(prec_list, rec_list))


def test_fold_isolation_and_no_heldout_graph_leakage() -> None:
    rng = np.random.default_rng(17)
    Y = np.zeros((16, 12), dtype=np.uint8)
    pos_idx = rng.choice(Y.size, size=40, replace=False)
    Y.reshape(-1)[pos_idx] = 1

    split_info = build_table_a_splits(Y, n_folds=10, seed=2026)
    fold1 = extract_fold_pairs(Y, split_info["fold_matrix"], test_fold=0)
    assert not np.any(fold1["train_mask"] & fold1["test_mask"])
    assert int((fold1["train_mask"] | fold1["test_mask"]).sum()) == Y.size

    # Held-out test positives must not appear in Outer_Train graph, walks, or evidence lookups
    train_pos = fold1["train_pairs"][fold1["train_labels"] == 1]
    test_pos_set = {(int(d), int(r)) for d, r in fold1["test_pairs"][fold1["test_labels"] == 1]}
    assert len(test_pos_set) > 0

    dis_sim = np.eye(16, dtype=np.float64)
    drg_sim = np.eye(12, dtype=np.float64)
    graph = build_training_graph(
        16,
        12,
        train_pos,
        sparsify_similarity_union_topk(dis_sim, k=3),
        sparsify_similarity_union_topk(drg_sim, k=3),
    )
    walk_csr = graph["walk_csr"]
    for d_test, r_test in test_pos_set:
        assert walk_csr[d_test, 16 + r_test] == 0.0
        assert walk_csr[16 + r_test, d_test] == 0.0

    walks = generate_weighted_random_walks(walk_csr, num_walks=8, walk_length=12, seed=42)
    forbidden_node_pairs = {(str(d), str(16 + r)) for d, r in test_pos_set} | {
        (str(16 + r), str(d)) for d, r in test_pos_set
    }
    for w in walks:
        for u, v in zip(w[:-1], w[1:]):
            assert (u, v) not in forbidden_node_pairs

    # Inner tuning holdout & 3-fold cross-fitting splits must also be disjoint
    tune_split = stratified_holdout_split(fold1["train_pairs"], fold1["train_labels"], val_fraction=0.2, seed=2026)
    tr_set = {(int(d), int(r)) for d, r in tune_split["tune_train_pairs"]}
    va_set = {(int(d), int(r)) for d, r in tune_split["tune_val_pairs"]}
    assert tr_set.isdisjoint(va_set)
    assert len(tr_set) + len(va_set) == len(fold1["train_pairs"])

    kfolds = stratified_kfold_pairs(tune_split["tune_train_pairs"], tune_split["tune_train_labels"], n_splits=3, seed=2026)
    seen_inner = set()
    for tr_idx, va_idx in kfolds:
        assert set(tr_idx.tolist()).isdisjoint(set(va_idx.tolist()))
        seen_inner.update(va_idx.tolist())
    assert seen_inner == set(range(len(tune_split["tune_train_pairs"])))


def test_canonical_node_index_alignment_in_word2vec_warmstart() -> None:
    # Deliberately make node 0 ultra-rare and node 4 ultra-frequent so Word2Vec frequency sort scrambles order
    walks = [["0", "1"]]
    for _ in range(40):
        walks.append(["4", "3", "2", "4", "3", "2", "3", "4"])

    Z_init, C_init = warm_start_word2vec(walks, n_nodes=5, embedding_dim=16, window=3, negative=3, epochs=5, seed=7)
    assert Z_init.shape == (5, 16)
    assert C_init.shape == (5, 16)
    assert np.isfinite(Z_init).all() and np.isfinite(C_init).all()

    # Re-run Gensim directly and assert row `i` matches key str(i), NOT wv.vectors[i]
    from gensim.models import Word2Vec

    w2v = Word2Vec(walks, min_count=1, vector_size=16, window=3, sg=1, hs=0, negative=3, workers=1, epochs=5, seed=7)
    # Frequency order in Gensim puts node "4" or "3" first, NOT "0"
    assert w2v.wv.index_to_key[0] != "0"
    for node_id in range(5):
        key = str(node_id)
        np.testing.assert_allclose(Z_init[node_id], w2v.wv[key], rtol=0, atol=0)
        vocab_pos = w2v.wv.key_to_index[key]
        np.testing.assert_allclose(C_init[node_id], w2v.syn1neg[vocab_pos], rtol=0, atol=0)


def test_structural_targets_singleton_equivalence_asym_norm_and_safeguards() -> None:
    # Edge length formula check
    lengths = edge_weights_to_lengths(np.array([1.0, 0.5, 1e-8], dtype=np.float64), eps_min=1e-4)
    np.testing.assert_allclose(lengths, [1.0, 1.0 - np.log(0.5), 1.0 - np.log(1e-4)], rtol=1e-12)

    # Disconnected 2-component graph: [0-1-2] and [3] isolated
    row = np.array([0, 1, 1, 2], dtype=np.int64)
    col = np.array([1, 0, 2, 1], dtype=np.int64)
    data = np.array([1.0, 1.0, 1.5, 1.5], dtype=np.float64)
    dist_csr = csr_matrix((data, (row, col)), shape=(4, 4), dtype=np.float64)

    groups_singletons = [np.array([0], dtype=np.int64), np.array([2], dtype=np.int64)]
    D_s, diag = compute_group_distance_targets(dist_csr, groups_singletons, unreach_penalty=30.0)
    assert diag["d_max_reach_train"] == 2.5
    assert diag["unreachable_ceiling"] == 32.5
    np.testing.assert_allclose(D_s[0], [0.0, 2.5], rtol=1e-6)
    np.testing.assert_allclose(D_s[3], [32.5, 32.5], rtol=1e-6)  # Isolated node gets training-graph ceiling

    # Singleton embedding cosine distance equivalence vs explicit member-wise formula
    Z_t = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]], dtype=torch.float32)  # Includes zero-norm row 3!
    t_groups = [torch.tensor([0, 2]), torch.tensor([1])]
    d_emb = compute_memberwise_min_cosine_distance(Z_t, t_groups)
    assert torch.isfinite(d_emb).all()
    assert d_emb.shape == (4, 2)

    # Manual check for node 0 vs G_0={0,2}: min(1-1, 1-1/sqrt(2)) = clamp(0)=1e-8; node 0 vs G_1={1}: 1-0 = 1.0
    assert np.isclose(d_emb[0, 0].item(), 1e-8, atol=1e-10)
    assert np.isclose(d_emb[0, 1].item(), 1.0, atol=1e-6)
    # Manual check for node 3 (zero norm guarded safely): normalized to 0, cos=0 => d=1.0
    assert np.isclose(d_emb[3, 0].item(), 1.0, atol=1e-6)

    # Asymmetric normalization check: constant matrix D safeguard + KL asymmetry against double-minmax
    p_const = normalize_graph_distances_asym(np.full((4, 2), 5.0, dtype=np.float32))
    np.testing.assert_allclose(p_const, np.full((4, 2), 1.0 / 8.0, dtype=np.float32), atol=1e-7)

    p_target = torch.tensor(normalize_graph_distances_asym(D_s), dtype=torch.float32)
    kl_asym = glow_kl_loss(p_target, d_emb)
    assert torch.isfinite(kl_asym) and kl_asym.item() >= 0.0

    # Verify sum-only normalization on d_emb differs substantially from hypothetical double min-max
    # when minimum distance in d_emb is bounded strictly above 0 (e.g., querying non-target nodes [0, 3])
    Z_away = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.8, 0.6], [0.6, 0.8]], dtype=torch.float32)
    d_sub = compute_memberwise_min_cosine_distance(Z_away, [torch.tensor([1])])[:1]  # wait use nodes 0,3 vs 1 -> [1.0, 0.2]
    d_pair = torch.tensor([[0.2], [1.0]], dtype=torch.float32)
    d_mm = (d_pair - d_pair.min()) / (d_pair.max() - d_pair.min())
    q_mm = d_mm / d_mm.sum()  # [0.0, 1.0]
    q_sum = d_pair / d_pair.sum()  # [0.1667, 0.8333]
    assert not torch.allclose(q_mm, q_sum, atol=1e-2)
    # Check glow_kl_loss uses q_sum (not q_mm): exact KL against uniform p=[0.5, 0.5]
    p_unif = torch.tensor([[0.5], [0.5]], dtype=torch.float32)
    expected_kl = torch.nn.functional.kl_div(torch.log((q_sum + 1e-10) / (q_sum + 1e-10).sum()), (p_unif + 1e-10) / (p_unif + 1e-10).sum(), reduction="sum")
    assert torch.isclose(glow_kl_loss(p_unif, d_pair), expected_kl, atol=1e-6)
    _ = d_sub  # unused smoke tensor checked above

    # Check landmark allocator sums exactly to requested count even across tiny disconnected components
    lms = select_farthest_landmarks_weighted(dist_csr, num_landmarks=3, seed=5)
    assert len(lms) == 3 and len(set(lms)) == 3

    # Verify joint training runs with finite gradients on active device (MPS if available)
    walks = generate_weighted_random_walks(
        csr_matrix((np.ones(4), (row, col)), shape=(4, 4)), num_walks=12, walk_length=8, seed=11
    )
    Z_out, info = train_joint_encoder(
        walks,
        n_nodes=4,
        target_groups=groups_singletons,
        D_graph_np=D_s,
        embedding_dim=8,
        window=3,
        negative=2,
        w2v_epochs=3,
        joint_epochs=3,
        steps_per_epoch=2,
        batch_size=16,
        seed=11,
        prefer_mps=True,
    )
    dev, _ = resolve_device(prefer_mps=True)
    assert info["selected_device"] == str(dev)
    assert info["device_actual"].startswith(dev.type)
    assert np.isfinite(Z_out).all()


def test_evidence_channels_self_exclusion_exact_explain_and_external_sim_isolation() -> None:
    # 4 diseases, 3 drugs -> Z has 7 nodes in R^3
    Z = np.array(
        [
            [1.0, 0.0, 0.0],  # d0
            [0.8, 0.6, 0.0],  # d1: cos(d0, d1) = 0.8
            [-0.5, 0.0, 0.8660254],  # d2: cos(d0, d2) = -0.5 -> clipped to 0.0
            [0.6, 0.0, 0.8],  # d3: cos(d0, d3) = 0.6
            # Drugs:
            [0.0, 1.0, 0.0],  # a0
            [0.0, 0.9, 0.4358899],  # a1: cos(a0, a1) = 0.9
            [0.0, -0.4, 0.9165151],  # a2: cos(a0, a2) = -0.4 -> clipped to 0.0
        ],
        dtype=np.float64,
    )
    # Suppose target candidate is (d0, a0).
    # Drug a0 treats d1, d2, d3 (and d0 itself to test self-exclusion!).
    # Disease d0 is treated by a1 (and a0 itself to test self-exclusion!).
    ref_pos_with_self = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [0, 1]], dtype=np.int64)
    ref_pos_no_self = np.array([[1, 0], [2, 0], [3, 0], [0, 1]], dtype=np.int64)
    q = np.array([[0, 0], [0, 2], [2, 1], [3, 2]], dtype=np.int64)

    f_with = compute_evidence_features(Z, 4, ref_pos_with_self, q, aggregations=("mean", "top3", "top5"))
    f_without = compute_evidence_features(Z, 4, ref_pos_no_self, q, aggregations=("mean", "top3", "top5"))

    # Self-exclusion invariant: toggling candidate (0, 0) in ref must leave q[0]=(0, 0) identical
    for agg in ("mean", "top3", "top5"):
        assert np.isclose(f_with[agg]["e_disease"][0], f_without[agg]["e_disease"][0], atol=1e-12)
        assert np.isclose(f_with[agg]["e_drug"][0], f_without[agg]["e_drug"][0], atol=1e-12)
        assert f_with[agg]["empty_disease"][0] == f_without[agg]["empty_disease"][0]
        assert f_with[agg]["empty_drug"][0] == f_without[agg]["empty_drug"][0]

    # Exhaustive brute-force parity check for every query pair in q and every aggregation
    Z_dis = Z[:4] / np.linalg.norm(Z[:4], axis=1, keepdims=True)
    Z_drg = Z[4:] / np.linalg.norm(Z[4:], axis=1, keepdims=True)
    for qi, (di, ai) in enumerate(q):
        dis_n = [int(d) for d, a in ref_pos_with_self if int(a) == int(ai) and int(d) != int(di)]
        drg_n = [int(a) for d, a in ref_pos_with_self if int(d) == int(di) and int(a) != int(ai)]
        dis_sims = sorted([float(np.clip(np.dot(Z_dis[di], Z_dis[dp]), 0.0, 1.0)) for dp in dis_n], reverse=True)
        drg_sims = sorted([float(np.clip(np.dot(Z_drg[ai], Z_drg[ap]), 0.0, 1.0)) for ap in drg_n], reverse=True)
        for agg, k_cap in (("mean", None), ("top3", 3), ("top5", 5)):
            sel_d = dis_sims if k_cap is None else dis_sims[:k_cap]
            sel_r = drg_sims if k_cap is None else drg_sims[:k_cap]
            exp_d = float(np.mean(sel_d)) if sel_d else 0.0
            exp_r = float(np.mean(sel_r)) if sel_r else 0.0
            assert np.isclose(f_with[agg]["e_disease"][qi], exp_d, atol=1e-12)
            assert np.isclose(f_with[agg]["e_drug"][qi], exp_r, atol=1e-12)

    # Manual check for (d0, a0):
    # Disease channel compares d0 against {d1, d2, d3}: similarities [0.8, 0.0, 0.6], mean = (0.8 + 0.0 + 0.6)/3
    # Drug channel compares a0 against {a1}: similarity 0.9, mean = 0.9
    expected_e_dis = (0.8 + 0.0 + 0.6) / 3.0
    expected_e_drg = 0.9
    assert np.isclose(f_with["mean"]["e_disease"][0], expected_e_dis, atol=1e-12)
    assert np.isclose(f_with["mean"]["e_drug"][0], expected_e_drg, atol=1e-12)

    # Channel separation (Correction 1): adding a drug neighbor (d0, a2) must ONLY change E_drug(a0, d0), NOT E_disease
    ref_more_drg = np.vstack([ref_pos_no_self, [0, 2]])
    f_more_drg = compute_evidence_features(Z, 4, ref_more_drg, q[:1], aggregations=("mean",))
    assert np.isclose(f_more_drg["mean"]["e_disease"][0], expected_e_dis, atol=1e-12)
    assert np.isclose(f_more_drg["mean"]["e_drug"][0], (0.9 + 0.0) / 2.0, atol=1e-12)

    # Fit evidence head and check nonnegativity + exact explain_pair parity
    fit_x = np.array([[0.9, 0.8], [0.8, 0.9], [0.1, 0.0], [0.0, 0.1]], dtype=np.float64)
    fit_y = np.array([1, 1, 0, 0], dtype=np.int64)
    head = fit_additive_evidence_head(fit_x[:, 0], fit_x[:, 1], fit_y, lambda_head=1e-4)
    assert head["alpha"] >= 0.0 and head["beta"] >= 0.0

    logits_vec, probs_vec = predict_additive_evidence_head(
        head, f_with["mean"]["e_disease"], f_with["mean"]["e_drug"]
    )
    ext_dis = np.eye(4)
    ext_drg = np.eye(3)
    ext_dis_perturbed = np.full((4, 4), 0.77)
    ext_drg_perturbed = np.full((3, 3), 0.13)

    # Check parity on ref_pos_with_self for q[0..2]:
    # (0, 0) -> BOTH_ACTIVE; (0, 2) -> DRUG_ONLY (d0 treated by a1, a2 treats nobody);
    # (2, 1) -> BOTH_ACTIVE (d2 treated by a0, a1 treats d0)
    for idx_q, (d_i, a_i), exp_status in zip(
        range(3), q[:3], ["BOTH_ACTIVE", "DRUG_ONLY", "BOTH_ACTIVE"]
    ):
        exp = explain_pair(
            Z,
            4,
            ref_pos_with_self,
            int(d_i),
            int(a_i),
            "mean",
            head,
            disease_ids=[f"D{k}" for k in range(4)],
            disease_names=[f"Dis {k}" for k in range(4)],
            drug_ids=[f"R{k}" for k in range(3)],
            drug_names=[f"Drug {k}" for k in range(3)],
            disease_sim=ext_dis,
            drug_sim=ext_drg,
            disease_mapping_status=["mapped"] * 4,
            mondo_ids=["MONDO:1", "MONDO:2", "MONDO:3", "MONDO:4"],
        )
        assert exp["evidence_status"] == exp_status
        assert np.isclose(exp["predicted_logit"], logits_vec[idx_q], atol=1e-12)
        assert np.isclose(exp["predicted_probability"], probs_vec[idx_q], atol=1e-12)

        # Perturbing external similarities MUST NOT change predicted logit or E channels
        exp2 = explain_pair(
            Z,
            4,
            ref_pos_with_self,
            int(d_i),
            int(a_i),
            "mean",
            head,
            disease_ids=[f"D{k}" for k in range(4)],
            disease_names=[f"Dis {k}" for k in range(4)],
            drug_ids=[f"R{k}" for k in range(3)],
            drug_names=[f"Drug {k}" for k in range(3)],
            disease_sim=ext_dis_perturbed,
            drug_sim=ext_drg_perturbed,
            disease_mapping_status=["mapped"] * 4,
            mondo_ids=["MONDO:1", "MONDO:2", "MONDO:3", "MONDO:4"],
        )
        assert exp["predicted_logit"] == exp2["predicted_logit"]
        assert exp["E_disease"] == exp2["E_disease"]
        assert exp["E_drug"] == exp2["E_drug"]

    # Check DISEASE_ONLY and INSUFFICIENT_EVIDENCE using a ref set where d2 is treated by nobody and a2 treats nobody
    ref_isolated_d2 = np.array([[1, 0], [3, 0], [0, 1]], dtype=np.int64)
    q_extra = np.array([[2, 1], [2, 2]], dtype=np.int64)
    f_extra = compute_evidence_features(Z, 4, ref_isolated_d2, q_extra, aggregations=("mean",))
    logits_extra, probs_extra = predict_additive_evidence_head(
        head, f_extra["mean"]["e_disease"], f_extra["mean"]["e_drug"]
    )
    exp_dis_only = explain_pair(
        Z,
        4,
        ref_isolated_d2,
        2,
        1,
        "mean",
        head,
        disease_ids=[f"D{k}" for k in range(4)],
        disease_names=[f"Dis {k}" for k in range(4)],
        drug_ids=[f"R{k}" for k in range(3)],
        drug_names=[f"Drug {k}" for k in range(3)],
        disease_sim=ext_dis,
        drug_sim=ext_drg,
        disease_mapping_status=["mapped"] * 4,
        mondo_ids=["MONDO:1", "MONDO:2", "MONDO:3", "MONDO:4"],
    )
    assert exp_dis_only["evidence_status"] == "DISEASE_ONLY"
    assert exp_dis_only["E_drug"] == 0.0 and exp_dis_only["drug_channel_logit"] == 0.0
    assert np.isclose(exp_dis_only["predicted_logit"], logits_extra[0], atol=1e-12)

    exp_empty = explain_pair(
        Z,
        4,
        ref_isolated_d2,
        2,
        2,
        "mean",
        head,
        disease_ids=[f"D{k}" for k in range(4)],
        disease_names=[f"Dis {k}" for k in range(4)],
        drug_ids=[f"R{k}" for k in range(3)],
        drug_names=[f"Drug {k}" for k in range(3)],
        disease_sim=ext_dis,
        drug_sim=ext_drg,
        disease_mapping_status=["mapped"] * 4,
        mondo_ids=["MONDO:1", "MONDO:2", "MONDO:3", "MONDO:4"],
    )
    assert exp_empty["evidence_status"] == "INSUFFICIENT_EVIDENCE"
    assert exp_empty["predicted_logit"] == head["b"]
    assert np.isclose(exp_empty["predicted_probability"], probs_extra[1], atol=1e-12)

    # Also smoke-check single-operator GLOW head tuning in consistent Z spaces
    Z_fake = rng_vec = np.random.default_rng(3).normal(size=(7, 8))
    tr_p = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [2, 0], [3, 1], [2, 2], [3, 2]])
    tr_y = np.array([1, 1, 1, 0, 0, 0, 1, 0])
    va_p = np.array([[1, 2], [3, 0], [0, 2], [2, 1]])
    va_y = np.array([1, 0, 1, 0])
    glow_res = tune_and_fit_glow_head(Z_fake, tr_p, tr_y, va_p, va_y, Z_fake, tr_p, tr_y, va_p, n_diseases=4, seed=3)
    assert glow_res["best_operator"] in ("hadamard", "L1", "L2", "cosine")
    assert glow_res["test_probs"].shape == (4,) and np.isfinite(glow_res["test_probs"]).all()


def test_shuffled_ontology_concept_invariance_and_empty_ancestor_guard() -> None:
    root = next(iter(ORGANIZATIONAL_ROOTS))
    obo_data = {
        "parents": {
            "MONDO:0000010": {root},
            "MONDO:0000011": {"MONDO:0000010"},
            "MONDO:0000012": {"MONDO:0000010"},
            "MONDO:0000020": {root},
            "MONDO:0000021": {"MONDO:0000020"},
            "MONDO:0000030": {root},
            "MONDO:0000031": {"MONDO:0000030"},
            "MONDO:ROOTONLY": set(),  # No non-root ancestors once root itself is stripped
        },
        "names": {},
    }
    # Force empty non-root ancestor for MONDO:ROOTONLY by making its ID an organizational root directly
    records = [
        {"disease_idx": 0, "disease_id": "D0", "status": "mapped", "mondo_id": "MONDO:0000011", "provenance_flag": "test"},
        {"disease_idx": 1, "disease_id": "D1", "status": "mapped", "mondo_id": "MONDO:0000011", "provenance_flag": "test"},  # shares concept!
        {"disease_idx": 2, "disease_id": "D2", "status": "mapped", "mondo_id": "MONDO:0000012", "provenance_flag": "test"},
        {"disease_idx": 3, "disease_id": "D3", "status": "mapped", "mondo_id": "MONDO:0000021", "provenance_flag": "test"},
        {"disease_idx": 4, "disease_id": "D4", "status": "mapped", "mondo_id": "MONDO:0000031", "provenance_flag": "test"},
        {"disease_idx": 5, "disease_id": "D5", "status": "unmapped_fallback", "mondo_id": None, "provenance_flag": "unmapped"},
        {"disease_idx": 6, "disease_id": "D6", "status": "mapped", "mondo_id": root, "provenance_flag": "root_test"},
    ]

    onto = build_ontology_ward_groups(records, obo_data, n_clusters=2)
    assert set(onto["unmapped_disease_indices"].tolist()) == {5, 6}
    assert root in onto["empty_vector_concepts"]
    assert onto["disease_to_group"][0] == onto["disease_to_group"][1]

    shuf = build_shuffled_ontology_groups(onto, seed=99)
    # 1) Shared-MONDO benchmark diseases (0 and 1) MUST stay in the same group
    assert shuf["disease_to_group"][0] == shuf["disease_to_group"][1]
    # 2) Unmapped disease indices MUST stay identical and None in disease_to_group
    assert np.array_equal(shuf["unmapped_disease_indices"], onto["unmapped_disease_indices"])
    assert shuf["disease_to_group"][5] is None and shuf["disease_to_group"][6] is None
    # 3) Concept-level group sizes (as a sorted multiset) MUST match exactly
    onto_csizes = sorted(len(g) for g in onto["concept_groups"])
    shuf_csizes = sorted(len(g) for g in shuf["concept_groups"])
    assert onto_csizes == shuf_csizes


def test_nguyen_metric_parity_ap_vs_auprc_distinction_and_tie_sensitivity() -> None:
    rng = np.random.default_rng(123)
    Y = (rng.random((12, 10)) > 0.78).astype(np.uint8)
    scores = np.round(rng.random((12, 10)), 2)  # Coarse rounding to induce real score ties

    ours = compute_nguyen_full_matrix_metrics(Y, scores)
    ref_auc, ref_aupr = _reference_nguyen_r_port(Y, scores)
    assert np.isclose(ours["nguyen_auc"], ref_auc, atol=1e-12)
    assert np.isclose(ours["nguyen_aupr"], ref_aupr, atol=1e-12)

    # Distinct pooled_ap vs pooled_auprc_trapezoid check on tied/short array where step AP != trapz
    pairs = np.array([[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]], dtype=np.int64)
    labels = np.array([1, 0, 1, 0, 1, 0], dtype=np.int64)
    tied_probs = np.array([0.8, 0.5, 0.5, 0.5, 0.2, 0.1], dtype=np.float64)

    eval_res = evaluate_pilot_predictions(pairs, labels, tied_probs, n_diseases=2, n_tie_samples=15, seed=7)
    assert not np.isclose(eval_res["pooled_ap"], eval_res["pooled_auprc_trapezoid"], atol=1e-4)

    ts = eval_res["tie_sensitivity"]
    assert ts["global_exact_tied_entries"] == 3
    assert ts["global_rounded_1e12_tied_entries"] == 3
    assert ts["exact_within_disease_tied_entries"] == 2
    assert ts["exact_within_disease_affected_diseases"] == 1
    assert ts["diag_aupr_positive_first_tie"] >= ts["diag_aupr_expected_random_tie"] >= ts["diag_aupr_negative_first_tie"]
    assert ts["diag_aupr_positive_first_tie"] >= eval_res["diag_nguyen_heldout_aupr_stable"] >= ts["diag_aupr_negative_first_tie"]

    # Check empty held-out disease column skipping does not crash or zero-fill and matches R-port on active columns
    diag_sparse = compute_heldout_nguyen_diagnostic(
        test_pairs=np.array(
            [[0, 0], [0, 1], [0, 2], [0, 3], [2, 0], [2, 1], [2, 2], [2, 3]], dtype=np.int64
        ),  # disease 1 absent!
        test_labels=np.array([1, 1, 0, 0, 0, 1, 0, 1], dtype=np.int64),
        test_scores=np.array([0.9, 0.7, 0.2, 0.1, 0.2, 0.8, 0.1, 0.4], dtype=np.float64),
        n_diseases=3,
    )
    Y_active = np.array([[1, 1, 0, 0], [0, 1, 0, 1]], dtype=np.uint8)
    S_active = np.array([[0.9, 0.7, 0.2, 0.1], [0.2, 0.8, 0.1, 0.4]], dtype=np.float64)
    exp_auc_sp, exp_aupr_sp = _reference_nguyen_r_port(Y_active, S_active)
    assert diag_sparse["active_diseases_in_fold"] == 2
    assert np.isclose(diag_sparse["diag_nguyen_heldout_auc"], exp_auc_sp, atol=1e-12)
    assert np.isclose(diag_sparse["diag_nguyen_heldout_aupr"], exp_aupr_sp, atol=1e-12)


def test_lambda_zero_structural_invariance_and_monitoring_traces() -> None:
    rng = np.random.default_rng(17)
    n_dis, n_drg = 6, 6
    sim_dis = np.eye(n_dis) + 0.5 * (1.0 - np.eye(n_dis))
    sim_drg = np.eye(n_drg) + 0.5 * (1.0 - np.eye(n_drg))
    pos = np.array([[i, i] for i in range(6)] + [[0, 1], [2, 3], [4, 5]], dtype=np.int64)

    graph = build_training_graph(
        n_dis,
        n_drg,
        pos,
        sparsify_similarity_union_topk(sim_dis, k=3),
        sparsify_similarity_union_topk(sim_drg, k=3),
    )
    n_nodes = graph["walk_csr"].shape[0]
    walks = generate_weighted_random_walks(graph["walk_csr"], num_walks=4, walk_length=12, seed=17)
    ws = prepare_sgns_warm_start(walks, n_nodes, embedding_dim=16, window=3, negative=3, w2v_epochs=3, seed=17)

    groups_a = [np.array([0, 1], dtype=np.int64), np.array([2, 3], dtype=np.int64)]
    groups_b = [np.array([3, 4], dtype=np.int64), np.array([5], dtype=np.int64)]
    D_a, _ = compute_group_distance_targets(graph["dist_csr"], groups_a)
    D_b, _ = compute_group_distance_targets(graph["dist_csr"], groups_b)

    Z_a, info_a = train_joint_encoder(
        walks,
        n_nodes=n_nodes,
        target_groups=groups_a,
        D_graph_np=D_a,
        embedding_dim=16,
        joint_epochs=4,
        lambda_struct=0.0,
        seed=17,
        prefer_mps=False,
        precomputed_warm_start=ws,
        monitor_checkpoints=(0, 3),
        monitor_sample_size=64,
    )
    Z_b, info_b = train_joint_encoder(
        walks,
        n_nodes=n_nodes,
        target_groups=groups_b,
        D_graph_np=D_b,
        embedding_dim=16,
        joint_epochs=4,
        lambda_struct=0.0,
        seed=17,
        prefer_mps=False,
        precomputed_warm_start=ws,
        monitor_checkpoints=(0, 3),
        monitor_sample_size=64,
    )
    # Multi-threaded CPU scatter-add backward in float32 can differ by 1-2 ULPs (~1e-8) even across identical inputs
    assert np.allclose(Z_a, Z_b, atol=1e-6, rtol=1e-6)
    assert all(e["kl"] == 0.0 and e["scaled_kl"] == 0.0 for e in info_a["epoch_losses"])
    assert all(
        np.isclose(ea["sgns"], eb["sgns"], atol=1e-6, rtol=1e-6)
        for ea, eb in zip(info_a["epoch_losses"], info_b["epoch_losses"])
    )
    assert len(info_a["epoch_losses"]) == 4
    mon_a = info_a["monitoring_trace"]
    assert mon_a[0]["checkpoint"] == "init"
    assert mon_a[-1]["checkpoint"] == "returned_best_ckpt"
    assert all(rec["grad_norm_Z_struct"] == 0.0 and rec["grad_cosine_Z"] is None for rec in mon_a)
    assert mon_a[0]["grad_norm_Z_sgns"] > 0.0

    Z_25, info_25 = train_joint_encoder(
        walks,
        n_nodes=n_nodes,
        target_groups=groups_a,
        D_graph_np=D_a,
        embedding_dim=16,
        joint_epochs=4,
        lambda_struct=25.0,
        seed=17,
        prefer_mps=False,
        precomputed_warm_start=ws,
        monitor_checkpoints=(0, 3),
        monitor_sample_size=64,
    )
    mon_25 = info_25["monitoring_trace"]
    assert mon_25[0]["grad_norm_Z_struct"] > 0.0
    assert mon_25[0]["grad_cosine_Z"] is not None
    assert -1.0 - 1e-6 <= float(mon_25[0]["grad_cosine_Z"]) <= 1.0 + 1e-6
    assert mon_25[-1]["rms_l2_shift_from_init"] > 0.0
    assert not np.allclose(Z_a, Z_25)


def test_inference_bundle_save_reload_exact_parity_and_drug_resolution(tmp_path: Path) -> None:
    rng = np.random.default_rng(101)
    n_dis, n_drg = 8, 8
    Z = rng.normal(size=(n_dis + n_drg, 16)).astype(np.float32)
    # Create balanced train and val pairs spanning all classes
    all_pairs = np.array([[d, r] for d in range(n_dis) for r in range(n_drg)], dtype=np.int64)
    labels = np.array([1 if (d % 2 == r % 2) else 0 for d, r in all_pairs], dtype=np.int64)
    perm = rng.permutation(len(all_pairs))
    tr_idx, va_idx = perm[:40], perm[40:]

    tr_pairs, tr_labels = all_pairs[tr_idx], labels[tr_idx]
    va_pairs, va_labels = all_pairs[va_idx], labels[va_idx]
    ref_pos = tr_pairs[tr_labels == 1]

    evi_feats_tr = compute_evidence_features(Z, n_dis, ref_pos, tr_pairs, aggregations=("mean",))["mean"]
    evi_head = fit_additive_evidence_head(evi_feats_tr["e_disease"], evi_feats_tr["e_drug"], tr_labels)
    evi_feats_va = compute_evidence_features(Z, n_dis, ref_pos, va_pairs, aggregations=("mean",))["mean"]
    direct_evi_logits, direct_evi_probs = predict_additive_evidence_head(
        evi_head, evi_feats_va["e_disease"], evi_feats_va["e_drug"]
    )

    glow_tune = tune_glow_head_on_split(Z, tr_pairs, tr_labels, va_pairs, va_labels, n_dis, seed=101)
    assert len(glow_tune["tuning_grid"]) == 20  # 4 operators x 5 C values

    bundle_dir = tmp_path / "bundle_test"
    save_inference_bundle(
        bundle_dir,
        Z=Z,
        n_diseases=n_dis,
        disease_ids=[f"D{i}" for i in range(n_dis)],
        drug_ids=[f"DB{i:05d}" for i in range(n_drg)],
        ref_pos_pairs=ref_pos,
        evidence_agg="mean",
        evidence_head_params=evi_head,
        glow_fitted_params=glow_tune["fitted_params"],
        metadata={"tag": "unit_test"},
    )
    reloaded = load_inference_bundle(bundle_dir)
    pred = predict_from_inference_bundle(reloaded, va_pairs)
    assert np.max(np.abs(pred["evidence_logits"] - direct_evi_logits)) < 1e-12
    assert np.max(np.abs(pred["evidence_probs"] - direct_evi_probs)) < 1e-12
    assert np.max(np.abs(pred["glow_logits"] - glow_tune["val_logits"])) < 1e-12
    assert np.max(np.abs(pred["glow_probs"] - glow_tune["val_probs"])) < 1e-12

    # Tamper checksum verification
    npz_path = bundle_dir / "bundle_arrays.npz"
    npz_path.write_bytes(npz_path.read_bytes() + b"x")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_inference_bundle(bundle_dir)

    # DrugBank pinned resolution check + reproducibility metadata
    data_dir = Path("/Users/wajdi.dhifli/Desktop/GitHub/EviGLOW/data")
    if (data_dir / "raw").exists():
        recs, summary = resolve_drug_names_pinned(["DB01124", "DB9999999"], data_dir)
        assert recs[0]["status"] == "resolved_pinned_chemInfo_DrugBank"
        assert recs[0]["drug_name"] == "Tolbutamide"
        assert recs[1]["status"] == "unresolved_explicit"
        assert recs[1]["drug_name"] is None
        assert summary["resolved_unique"] == 1
        assert summary["unresolved_explicit"] == 1

    repro = collect_reproducibility_metadata(Path("/Users/wajdi.dhifli/Desktop/GitHub/EviGLOW"))
    assert "PYTHONHASHSEED" in repro["randomness_settings"]
    assert "reproducibility_caveat" in repro["randomness_settings"]
