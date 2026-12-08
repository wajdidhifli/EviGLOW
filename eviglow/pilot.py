"""Development-fold pilot runner for Fdataset Outer Fold 1 (Table A protocol, D1-D11 & Corrections 1-6)."""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from eviglow.encoder import resolve_device, train_joint_encoder
from eviglow.graph import (
    build_training_graph,
    compute_group_distance_targets,
    generate_weighted_random_walks,
    select_farthest_landmarks_weighted,
    sparsify_similarity_union_topk,
)
from eviglow.heads import (
    AGGREGATIONS,
    compute_evidence_features,
    explain_pair,
    fit_additive_evidence_head,
    load_inference_bundle,
    predict_additive_evidence_head,
    predict_from_inference_bundle,
    save_inference_bundle,
    tune_and_fit_glow_head,
)
from eviglow.metrics import evaluate_pilot_predictions
from eviglow.ontology import (
    build_ontology_ward_groups,
    build_shuffled_ontology_groups,
    build_similarity_cluster_groups,
    parse_mondo_obo,
    resolve_diseases_to_mondo,
)
from eviglow.provenance import (
    DEFAULT_MONDO_OBO,
    PINNED_MONDO_SHA256,
    BenchmarkDataset,
    build_table_a_splits,
    collect_reproducibility_metadata,
    extract_fold_pairs,
    file_sha256,
    load_benchmark_dataset,
    resolve_drug_names_pinned,
    save_split_manifest,
    stratified_holdout_split,
    stratified_kfold_pairs,
    verify_mondo_obo,
)

PILOT_CONFIG: dict[str, Any] = {
    "dataset": "Fdataset",
    "protocol": "Table_A_full_candidate_10fold_dev_fold1",
    "outer_fold_zero_based": 0,
    "outer_fold_one_based": 1,
    "n_folds": 10,
    "tune_val_fraction": 0.20,
    "inner_cv_folds": 3,
    "seed": 2026,
    "prefer_mps": False,
    "sparsify_rule": "symmetric_union_topk",
    "sparsify_k": 10,
    "n_clusters_K": 32,
    "embedding_dim_d": 64,
    "walk_length": 30,
    "num_walks": 10,
    "eps_min_weight": 1e-4,
    "unreach_penalty": 30.0,
    "w2v_window": 10,
    "w2v_negative": 5,
    "w2v_epochs": 10,
    "joint_epochs": 25,
    "steps_per_epoch": 32,
    "batch_size": 4096,
    "lr": 2e-3,
    "weight_decay": 1e-4,
    "lambda_struct": 5.0,
    "grad_clip": 5.0,
    "evidence_head_lambda": 1e-4,
    "evidence_class_weight": None,
    "aggregations": list(AGGREGATIONS),
    "encoders": [
        "onto_glow",
        "shuffled_glow",
        "simcluster_glow",
        "adapted_landmark_glow",
    ],
}

STAGE_SEEDS: dict[str, int] = {
    "tune_cf_0": 202601,
    "tune_cf_1": 202602,
    "tune_cf_2": 202603,
    "tune_full": 202610,
    "outer_cf_0": 202621,
    "outer_cf_1": 202622,
    "outer_cf_2": 202623,
    "outer_full": 202630,
}


def _graph_degree_summary(n_nodes: int, u: np.ndarray, v: np.ndarray) -> dict[str, Any]:
    deg = np.zeros(n_nodes, dtype=np.int64)
    np.add.at(deg, u, 1)
    np.add.at(deg, v, 1)
    return {
        "n_nodes": int(n_nodes),
        "n_undirected_edges": int(len(u)),
        "min_degree": int(deg.min()),
        "median_degree": float(np.median(deg)),
        "mean_degree": float(deg.mean()),
        "max_degree": int(deg.max()),
        "isolated_nodes": int((deg == 0).sum()),
    }


def _pairs_signature(pairs: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    arr = np.column_stack([pairs, labels]).astype(np.int64)
    import hashlib

    return {
        "n_pairs": int(len(labels)),
        "n_positives": int((labels == 1).sum()),
        "n_negatives": int((labels == 0).sum()),
        "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
    }


def _fit_encoder_for_positives(
    pos_pairs: np.ndarray,
    *,
    encoder_name: str,
    fixed_disease_groups: list[np.ndarray] | None,
    n_diseases: int,
    n_drugs: int,
    dis_edges: tuple[np.ndarray, np.ndarray, np.ndarray],
    drg_edges: tuple[np.ndarray, np.ndarray, np.ndarray],
    stage_seed: int,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    t0 = time.perf_counter()
    graph = build_training_graph(
        n_diseases,
        n_drugs,
        pos_pairs,
        dis_edges,
        drg_edges,
        eps_min=float(cfg["eps_min_weight"]),
    )
    if encoder_name == "adapted_landmark_glow":
        landmarks = select_farthest_landmarks_weighted(
            graph["dist_csr"],
            num_landmarks=int(cfg["n_clusters_K"]),
            seed=int(cfg["seed"]),
        )
        target_groups = [np.array([lm], dtype=np.int64) for lm in landmarks]
        selected_landmarks = [int(lm) for lm in landmarks]
    else:
        assert fixed_disease_groups is not None
        target_groups = [np.asarray(g, dtype=np.int64) for g in fixed_disease_groups]
        selected_landmarks = None
    t_graph = time.perf_counter()

    D_graph, target_diag = compute_group_distance_targets(
        graph["dist_csr"],
        target_groups,
        unreach_penalty=float(cfg["unreach_penalty"]),
    )
    t_dijk = time.perf_counter()

    walks = generate_weighted_random_walks(
        graph["walk_csr"],
        num_walks=int(cfg["num_walks"]),
        walk_length=int(cfg["walk_length"]),
        seed=stage_seed,
    )
    t_walks = time.perf_counter()

    Z, enc_info = train_joint_encoder(
        walks,
        n_nodes=n_diseases + n_drugs,
        target_groups=target_groups,
        D_graph_np=D_graph,
        embedding_dim=int(cfg["embedding_dim_d"]),
        window=int(cfg["w2v_window"]),
        negative=int(cfg["w2v_negative"]),
        w2v_epochs=int(cfg["w2v_epochs"]),
        joint_epochs=int(cfg["joint_epochs"]),
        steps_per_epoch=int(cfg["steps_per_epoch"]),
        batch_size=int(cfg["batch_size"]),
        lr=float(cfg["lr"]),
        weight_decay=float(cfg["weight_decay"]),
        lambda_struct=float(cfg["lambda_struct"]),
        grad_clip=float(cfg["grad_clip"]),
        seed=stage_seed,
        prefer_mps=bool(cfg.get("prefer_mps", False)),
    )
    t_enc = time.perf_counter()

    stage_diag = {
        "stage_seed": int(stage_seed),
        "edge_counts": graph["edge_counts"],
        "target_diag": target_diag,
        "selected_landmarks": selected_landmarks,
        "encoder_info": enc_info,
        "timings_s": {
            "graph_and_landmarks_s": float(t_graph - t0),
            "dijkstra_targets_s": float(t_dijk - t_graph),
            "weighted_walks_s": float(t_walks - t_dijk),
            "w2v_plus_joint_s": float(t_enc - t_walks),
            "total_encoder_fit_s": float(t_enc - t0),
        },
    }
    return Z, stage_diag


def _select_explanation_examples(
    *,
    dataset: BenchmarkDataset,
    Z_outer: np.ndarray,
    outer_train_pos: np.ndarray,
    test_pairs: np.ndarray,
    test_labels: np.ndarray,
    evi_res: dict[str, Any],
    best_agg: str,
    head_params: dict[str, Any],
    mapping_records: list[dict[str, Any]],
    drug_records: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Select 8-10 informative named Fold-1 explanation examples across categories."""
    probs = evi_res["test_probs"]
    e_dis = evi_res["test_e_disease"]
    e_drg = evi_res["test_e_drug"]
    empty_dis = evi_res["test_empty_disease"]
    empty_drg = evi_res["test_empty_drug"]

    map_status = [r["status"] for r in mapping_records]
    mondo_ids = [r["mondo_id"] for r in mapping_records]
    # Replace Fdataset disease_name with MONDO label when mapped (while preserving Wdname as disease_id)
    rich_disease_names = [
        f"{r['mondo_name']} ({r['disease_id']})" if r.get("mondo_name") else f"Unmapped {r['disease_id']}"
        for r in mapping_records
    ]
    if drug_records is not None:
        rich_drug_names = [
            f"{r['drug_name']} ({r['drug_id']})" if r.get("drug_name") else f"Unresolved {r['drug_id']}"
            for r in drug_records
        ]
    else:
        rich_drug_names = list(dataset.drug_names)

    status_arr = []
    for ed_empty, er_empty in zip(empty_dis, empty_drg):
        if not ed_empty and not er_empty:
            status_arr.append("BOTH_ACTIVE")
        elif not ed_empty:
            status_arr.append("DISEASE_ONLY")
        elif not er_empty:
            status_arr.append("DRUG_ONLY")
        else:
            status_arr.append("INSUFFICIENT_EVIDENCE")

    chosen_indices: list[tuple[str, int]] = []
    used: set[int] = set()

    def _pick(tag: str, mask: np.ndarray, order_by: str = "prob_desc") -> None:
        cand = np.flatnonzero(mask)
        cand = np.array([i for i in cand if i not in used], dtype=np.int64)
        if cand.size == 0:
            return
        if order_by == "prob_desc":
            cand = cand[np.argsort(-probs[cand], kind="stable")]
        elif order_by == "prob_asc":
            cand = cand[np.argsort(probs[cand], kind="stable")]
        elif order_by == "channel_gap_desc":
            # Large positive difference between dominant channel score and low external sim check
            score = np.maximum(e_dis[cand], e_drg[cand])
            cand = cand[np.argsort(-score, kind="stable")]
        pick_i = int(cand[0])
        chosen_indices.append((tag, pick_i))
        used.add(pick_i)

    is_pos = test_labels == 1
    is_neg = test_labels == 0
    is_mapped = np.array([map_status[int(d)] == "mapped" for d in test_pairs[:, 0]], dtype=bool)
    is_unmapped = ~is_mapped
    is_both = np.array([s == "BOTH_ACTIVE" for s in status_arr], dtype=bool)
    is_dis_only = np.array([s == "DISEASE_ONLY" for s in status_arr], dtype=bool)
    is_drg_only = np.array([s == "DRUG_ONLY" for s in status_arr], dtype=bool)
    is_insuff = np.array([s == "INSUFFICIENT_EVIDENCE" for s in status_arr], dtype=bool)

    _pick("top_true_positive_mapped_1", is_pos & is_mapped & is_both, "prob_desc")
    _pick("top_true_positive_mapped_2", is_pos & is_mapped & is_both, "prob_desc")
    _pick("low_scoring_heldout_positive", is_pos & is_mapped & is_both, "prob_asc")
    _pick("top_false_positive_mapped", is_neg & is_mapped & is_both, "prob_desc")
    _pick("disease_only_channel", is_dis_only & is_pos, "prob_desc")
    if not any(t == "disease_only_channel" for t, _ in chosen_indices):
        _pick("disease_only_channel", is_dis_only, "prob_desc")
    _pick("drug_only_channel", is_drg_only & is_pos, "prob_desc")
    if not any(t == "drug_only_channel" for t, _ in chosen_indices):
        _pick("drug_only_channel", is_drg_only, "prob_desc")
    _pick("unmapped_fallback_disease_pos", is_unmapped & is_pos, "prob_desc")
    _pick("unmapped_fallback_disease_neg", is_unmapped & is_neg, "prob_desc")
    _pick("insufficient_evidence_baseline_only", is_insuff, "prob_desc")

    # Also explicitly seek a contrast example where external chemical/phenotype sim differs markedly from embedding channel
    examples: list[dict[str, Any]] = []
    for tag, idx in chosen_indices:
        d_idx = int(test_pairs[idx, 0])
        r_idx = int(test_pairs[idx, 1])
        exp = explain_pair(
            Z_outer,
            dataset.n_diseases,
            outer_train_pos,
            d_idx,
            r_idx,
            best_agg,
            head_params,
            disease_ids=dataset.disease_ids,
            disease_names=rich_disease_names,
            drug_ids=dataset.drug_ids,
            drug_names=rich_drug_names,
            disease_sim=dataset.disease_sim,
            drug_sim=dataset.drug_sim,
            disease_mapping_status=map_status,
            mondo_ids=mondo_ids,
        )
        # Keep top 5 supporting entities per channel in readable JSON alongside exact channel sums
        exp_compact = dict(exp)
        exp_compact["selection_category"] = tag
        exp_compact["true_label"] = int(test_labels[idx])
        exp_compact["supporting_diseases_total_count"] = len(exp["supporting_diseases"])
        exp_compact["supporting_drugs_total_count"] = len(exp["supporting_drugs"])
        exp_compact["supporting_diseases_top5_by_contrib"] = sorted(
            exp["supporting_diseases"], key=lambda x: (-x["logit_contribution"], x["disease_idx"])
        )[:5]
        exp_compact["supporting_drugs_top5_by_contrib"] = sorted(
            exp["supporting_drugs"], key=lambda x: (-x["logit_contribution"], x["drug_idx"])
        )[:5]
        # Verify full additive identity still holds strictly and preserve complete entity lists in JSON
        sum_all = sum(x["logit_contribution"] for x in exp["supporting_diseases"]) + sum(
            x["logit_contribution"] for x in exp["supporting_drugs"]
        )
        exp_compact["exact_logit_decomposition_abs_err"] = float(
            abs(exp["predicted_logit"] - (exp["baseline_intercept_b"] + sum_all))
        )
        examples.append(exp_compact)

    return examples


def _run_one_encoder_pipeline(
    *,
    encoder_name: str,
    fixed_disease_groups: list[np.ndarray] | None,
    dataset: BenchmarkDataset,
    dis_edges: tuple[np.ndarray, np.ndarray, np.ndarray],
    drg_edges: tuple[np.ndarray, np.ndarray, np.ndarray],
    outer_train_pairs: np.ndarray,
    outer_train_labels: np.ndarray,
    outer_test_pairs: np.ndarray,
    outer_test_labels: np.ndarray,
    tune_split: dict[str, np.ndarray],
    tune_folds: list[tuple[np.ndarray, np.ndarray]],
    outer_folds: list[tuple[np.ndarray, np.ndarray]],
    ckpt_dir: Path,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Execute strict nested validation, cross-fitting, final fitting, and outer-test evaluation for 1 encoder."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    t_enc_start = time.perf_counter()

    tune_train_pairs = tune_split["tune_train_pairs"]
    tune_train_labels = tune_split["tune_train_labels"]
    tune_val_pairs = tune_split["tune_val_pairs"]
    tune_val_labels = tune_split["tune_val_labels"]
    tune_train_pos = tune_train_pairs[tune_train_labels == 1]
    outer_train_pos = outer_train_pairs[outer_train_labels == 1]

    # ---- Stage A1: 3-fold cross-fitting strictly inside Tune_Train for candidate evidence heads ----
    n_tt = len(tune_train_pairs)
    oof_tt = {
        agg: {
            "e_disease": np.zeros(n_tt, dtype=np.float64),
            "e_drug": np.zeros(n_tt, dtype=np.float64),
        }
        for agg in AGGREGATIONS
    }
    tune_cf_diags: list[dict[str, Any]] = []
    for k_idx, (sub_tr_idx, sub_va_idx) in enumerate(tune_folds):
        sub_tr_pairs = tune_train_pairs[sub_tr_idx]
        sub_tr_labels = tune_train_labels[sub_tr_idx]
        sub_pos = sub_tr_pairs[sub_tr_labels == 1]

        Z_sub, s_diag = _fit_encoder_for_positives(
            sub_pos,
            encoder_name=encoder_name,
            fixed_disease_groups=fixed_disease_groups,
            n_diseases=dataset.n_diseases,
            n_drugs=dataset.n_drugs,
            dis_edges=dis_edges,
            drg_edges=drg_edges,
            stage_seed=STAGE_SEEDS[f"tune_cf_{k_idx}"],
            cfg=cfg,
        )
        tune_cf_diags.append(s_diag)
        feats_sub = compute_evidence_features(
            Z_sub,
            dataset.n_diseases,
            sub_pos,
            tune_train_pairs[sub_va_idx],
            aggregations=AGGREGATIONS,
        )
        for agg in AGGREGATIONS:
            oof_tt[agg]["e_disease"][sub_va_idx] = feats_sub[agg]["e_disease"]
            oof_tt[agg]["e_drug"][sub_va_idx] = feats_sub[agg]["e_drug"]

    cand_heads: dict[str, dict[str, Any]] = {}
    for agg in AGGREGATIONS:
        cand_heads[agg] = fit_additive_evidence_head(
            oof_tt[agg]["e_disease"],
            oof_tt[agg]["e_drug"],
            tune_train_labels,
            lambda_head=float(cfg["evidence_head_lambda"]),
        )

    # ---- Stage A2: Train isolated Z_tune on ALL Tune_Train positives -> select agg* & (op*, C*) on Tune_Val ----
    Z_tune, z_tune_diag = _fit_encoder_for_positives(
        tune_train_pos,
        encoder_name=encoder_name,
        fixed_disease_groups=fixed_disease_groups,
        n_diseases=dataset.n_diseases,
        n_drugs=dataset.n_drugs,
        dis_edges=dis_edges,
        drg_edges=drg_edges,
        stage_seed=STAGE_SEEDS["tune_full"],
        cfg=cfg,
    )
    feats_tune_val = compute_evidence_features(
        Z_tune,
        dataset.n_diseases,
        tune_train_pos,
        tune_val_pairs,
        aggregations=AGGREGATIONS,
    )
    from sklearn.metrics import average_precision_score

    evi_tune_records = []
    best_agg = None
    best_evi_val_ap = -1.0
    for agg in AGGREGATIONS:
        _, probs_va = predict_additive_evidence_head(
            cand_heads[agg],
            feats_tune_val[agg]["e_disease"],
            feats_tune_val[agg]["e_drug"],
        )
        val_ap = float(average_precision_score(tune_val_labels, probs_va))
        evi_tune_records.append({
            "aggregation": agg,
            "tune_val_ap": val_ap,
            "candidate_head_params": cand_heads[agg],
        })
        if val_ap > best_evi_val_ap:
            best_evi_val_ap = val_ap
            best_agg = agg
    assert best_agg is not None

    # ---- Stage B1: Freeze best_agg, 3-fold cross-fit on full Outer_Train -> fit FINAL evidence head ----
    n_ot = len(outer_train_pairs)
    oof_ot_e_dis = np.zeros(n_ot, dtype=np.float64)
    oof_ot_e_drg = np.zeros(n_ot, dtype=np.float64)
    outer_cf_diags: list[dict[str, Any]] = []
    for k_idx, (sub_tr_idx, sub_va_idx) in enumerate(outer_folds):
        sub_tr_pairs = outer_train_pairs[sub_tr_idx]
        sub_tr_labels = outer_train_labels[sub_tr_idx]
        sub_pos = sub_tr_pairs[sub_tr_labels == 1]

        Z_sub, s_diag = _fit_encoder_for_positives(
            sub_pos,
            encoder_name=encoder_name,
            fixed_disease_groups=fixed_disease_groups,
            n_diseases=dataset.n_diseases,
            n_drugs=dataset.n_drugs,
            dis_edges=dis_edges,
            drg_edges=drg_edges,
            stage_seed=STAGE_SEEDS[f"outer_cf_{k_idx}"],
            cfg=cfg,
        )
        outer_cf_diags.append(s_diag)
        feats_sub = compute_evidence_features(
            Z_sub,
            dataset.n_diseases,
            sub_pos,
            outer_train_pairs[sub_va_idx],
            aggregations=(best_agg,),
        )
        oof_ot_e_dis[sub_va_idx] = feats_sub[best_agg]["e_disease"]
        oof_ot_e_drg[sub_va_idx] = feats_sub[best_agg]["e_drug"]

    final_evi_head = fit_additive_evidence_head(
        oof_ot_e_dis,
        oof_ot_e_drg,
        outer_train_labels,
        lambda_head=float(cfg["evidence_head_lambda"]),
    )

    # ---- Stage B2: Train Z_outer on ALL Outer_Train positives -> score Outer_Test on both heads ----
    Z_outer, z_outer_diag = _fit_encoder_for_positives(
        outer_train_pos,
        encoder_name=encoder_name,
        fixed_disease_groups=fixed_disease_groups,
        n_diseases=dataset.n_diseases,
        n_drugs=dataset.n_drugs,
        dis_edges=dis_edges,
        drg_edges=drg_edges,
        stage_seed=STAGE_SEEDS["outer_full"],
        cfg=cfg,
    )

    t_eval_start = time.perf_counter()
    feats_test = compute_evidence_features(
        Z_outer,
        dataset.n_diseases,
        outer_train_pos,
        outer_test_pairs,
        aggregations=(best_agg,),
    )[best_agg]
    evi_test_logits, evi_test_probs = predict_additive_evidence_head(
        final_evi_head,
        feats_test["e_disease"],
        feats_test["e_drug"],
    )
    t_evi_eval = time.perf_counter()

    # Original GLOW head: tune (op*, C*) strictly in Z_tune space, then fit+predict strictly in Z_outer space
    glow_res = tune_and_fit_glow_head(
        Z_tune,
        tune_train_pairs,
        tune_train_labels,
        tune_val_pairs,
        tune_val_labels,
        Z_outer,
        outer_train_pairs,
        outer_train_labels,
        outer_test_pairs,
        dataset.n_diseases,
        seed=int(cfg["seed"]),
    )
    t_glow_eval = time.perf_counter()

    # Channel status distribution on Outer_Test (for Evidence Head audit)
    ed_empty = feats_test["empty_disease"]
    er_empty = feats_test["empty_drug"]
    channel_counts = {
        "BOTH_ACTIVE": int((~ed_empty & ~er_empty).sum()),
        "DISEASE_ONLY": int((~ed_empty & er_empty).sum()),
        "DRUG_ONLY": int((ed_empty & ~er_empty).sum()),
        "INSUFFICIENT_EVIDENCE": int((ed_empty & er_empty).sum()),
    }

    evi_metrics = evaluate_pilot_predictions(
        outer_test_pairs, outer_test_labels, evi_test_probs, dataset.n_diseases, seed=int(cfg["seed"])
    )
    glow_metrics = evaluate_pilot_predictions(
        outer_test_pairs, outer_test_labels, glow_res["test_probs"], dataset.n_diseases, seed=int(cfg["seed"])
    )

    # Save checkpoints and reloadable inference bundle cleanly
    np.savez_compressed(ckpt_dir / "tune_full_Z.npz", Z_tune=Z_tune)
    np.savez_compressed(ckpt_dir / "outer_full_Z.npz", Z_outer=Z_outer)
    bundle_dir = ckpt_dir / "inference_bundle"
    save_inference_bundle(
        bundle_dir,
        Z=Z_outer,
        n_diseases=dataset.n_diseases,
        disease_ids=dataset.disease_ids,
        drug_ids=dataset.drug_ids,
        ref_pos_pairs=outer_train_pos,
        evidence_agg=best_agg,
        evidence_head_params=final_evi_head,
        glow_fitted_params=glow_res["fitted_params"],
        metadata={"encoder": encoder_name, "config": cfg},
    )
    reloaded_bundle = load_inference_bundle(bundle_dir)
    reloaded_pred = predict_from_inference_bundle(reloaded_bundle, outer_test_pairs)
    bundle_parity = {
        "max_abs_evi_logit_diff": float(np.max(np.abs(reloaded_pred["evidence_logits"] - evi_test_logits))),
        "max_abs_evi_prob_diff": float(np.max(np.abs(reloaded_pred["evidence_probs"] - evi_test_probs))),
        "max_abs_glow_logit_diff": float(np.max(np.abs(reloaded_pred["glow_logits"] - glow_res["test_logits"]))),
        "max_abs_glow_prob_diff": float(np.max(np.abs(reloaded_pred["glow_probs"] - glow_res["test_probs"]))),
    }
    np.savez_compressed(
        ckpt_dir / "predictions_fold1.npz",
        test_pairs=outer_test_pairs,
        test_labels=outer_test_labels,
        evidence_probs=evi_test_probs,
        evidence_logits=evi_test_logits,
        evidence_e_disease=feats_test["e_disease"],
        evidence_e_drug=feats_test["e_drug"],
        evidence_empty_disease=feats_test["empty_disease"],
        evidence_empty_drug=feats_test["empty_drug"],
        glow_probs=glow_res["test_probs"],
        glow_logits=glow_res["test_logits"],
    )

    all_stage_diags = tune_cf_diags + [z_tune_diag] + outer_cf_diags + [z_outer_diag]
    sum_encoder_fit_s = sum(d["timings_s"]["total_encoder_fit_s"] for d in all_stage_diags)
    sum_w2v_plus_joint_s = sum(d["timings_s"]["w2v_plus_joint_s"] for d in all_stage_diags)
    device_set = sorted({d["encoder_info"]["device_actual"] for d in all_stage_diags})
    any_fallback = any(d["encoder_info"]["fallback_to_cpu"] for d in all_stage_diags)

    summary = {
        "encoder": encoder_name,
        "device_actual_across_8_fits": device_set,
        "any_mps_to_cpu_fallback": any_fallback,
        "total_pipeline_wall_s": float(time.perf_counter() - t_enc_start),
        "sum_8_encoder_fits_s": float(sum_encoder_fit_s),
        "sum_8_w2v_plus_joint_s": float(sum_w2v_plus_joint_s),
        "evidence_eval_s": float(t_evi_eval - t_eval_start),
        "glow_head_tune_and_eval_s": float(t_glow_eval - t_evi_eval),
        "evidence_head": {
            "selected_aggregation": best_agg,
            "best_tune_val_ap": float(best_evi_val_ap),
            "tune_val_records": evi_tune_records,
            "final_params": final_evi_head,
            "test_channel_status_counts": channel_counts,
            "metrics": evi_metrics,
        },
        "original_glow_head": {
            "selected_operator": glow_res["best_operator"],
            "selected_C": glow_res["best_C"],
            "best_tune_val_ap": glow_res["best_tune_val_ap"],
            "tuning_grid": glow_res["tuning_grid"],
            "metrics": glow_metrics,
        },
        "outer_full_target_diagnostics": z_outer_diag["target_diag"],
        "outer_full_selected_landmarks": z_outer_diag["selected_landmarks"],
        "outer_full_encoder_info": z_outer_diag["encoder_info"],
        "inference_bundle_parity": bundle_parity,
    }
    (ckpt_dir / "model_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {
        "summary": summary,
        "Z_outer": Z_outer,
        "evi_eval_bundle": {
            "test_probs": evi_test_probs,
            "test_logits": evi_test_logits,
            "test_e_disease": feats_test["e_disease"],
            "test_e_drug": feats_test["e_drug"],
            "test_empty_disease": feats_test["empty_disease"],
            "test_empty_drug": feats_test["empty_drug"],
        },
    }


def _render_pilot_markdown(
    *,
    dataset: BenchmarkDataset,
    device_probe: dict[str, Any],
    grouping_summaries: dict[str, Any],
    sparsify_stats: dict[str, Any],
    results_by_encoder: dict[str, dict[str, Any]],
    explanations: list[dict[str, Any]],
    total_wall_s: float,
) -> str:
    lines = [
        "# Fdataset Outer Fold 1 Development Pilot Report",
        "",
        "> **Scope notice (Correction 5):** Single held-out fold (`Fdataset`, Outer Fold 1 / 10 under Table A). Metrics are **held-out Fold-1 pooled metrics** plus an explicitly labeled Fold-1 column-wise held-out diagnostic without zero-filling unpredicted matrix entries. **Do NOT treat as full 10-fold Nguyen Table A OOF results, and do NOT apply the 0.02 Table A pilot gate here.**",
        "",
        "## 1. Environment, Hardware, and Provenance",
        "",
        f"- **Platform / Python / PyTorch**: `{platform.platform()}` | Python `{platform.python_version()}` | PyTorch `{torch.__version__}`",
        f"- **PyTorch MPS probe**: built=`{device_probe['mps_built']}`, available=`{device_probe['mps_available']}`, selected=`{device_probe['selected_device']}`",
        "- **CPU vs MPS component split**: Gensim `Word2Vec` warm-start (`workers=1`), SciPy `dijkstra` / `ward`, weighted random walks, SGNS dynamic-window extraction, `L-BFGS-B` evidence head, and scikit-learn `LogisticRegression` (`StandardScaler`) run on **CPU**; joint PyTorch `SGNS + lambda_struct * KL(p_struct || q_emb)` optimization runs in `float32` on **MPS** (fallback logged per encoder if any).",
        f"- **Pinned Dataset**: `{dataset.name}` (`n_diseases={dataset.n_diseases}`, `n_drugs={dataset.n_drugs}`, `positives={int(dataset.didr.sum())}`, SHA-256 `{dataset.provenance['sha256']}`)",
        f"- **Similarity Provenance**: {dataset.provenance['similarity_provenance']}",
        f"- **Pinned MONDO OBO**: `{DEFAULT_MONDO_OBO}` (SHA-256 `{PINNED_MONDO_SHA256}`)",
        f"- **Total Pilot Wall Time**: `{total_wall_s:.2f} s` (`{total_wall_s / 60.0:.2f} min`)",
        "",
        "## 2. Sparsification & Grouping Summaries (K = 32, d = 64)",
        "",
        f"- **Disease similarity union top-10**: `{sparsify_stats['disease']['n_undirected_edges']}` undirected edges, degree min/median/mean/max = `{sparsify_stats['disease']['min_degree']}` / `{sparsify_stats['disease']['median_degree']:.1f}` / `{sparsify_stats['disease']['mean_degree']:.2f}` / `{sparsify_stats['disease']['max_degree']}`",
        f"- **Drug similarity union top-10**: `{sparsify_stats['drug']['n_undirected_edges']}` undirected edges, degree min/median/mean/max = `{sparsify_stats['drug']['min_degree']}` / `{sparsify_stats['drug']['median_degree']:.1f}` / `{sparsify_stats['drug']['mean_degree']:.2f}` / `{sparsify_stats['drug']['max_degree']}`",
        f"- **MONDO Mapping (`Fdataset` unique `xref: OMIM:` incl. `equivalentObsolete`)**: mapped = `{grouping_summaries['onto_glow']['stats']['mapped_benchmark_diseases']}` / `{dataset.n_diseases}`, `unmapped_fallback` = `{grouping_summaries['onto_glow']['stats']['unmapped_benchmark_diseases']}` (`Rule U2`: retained everywhere, excluded from ontology target groups).",
        "",
        "| Grouping / Target Variant | Concept Sizes (min / med / max / sing.) | Benchmark Disease Sizes (min / med / max / sing.) | Unreachable Fraction (Outer Full) |",
        "| --- | --- | --- | --- |",
    ]
    for enc_name, label in (
        ("onto_glow", "Ontology-Group (`onto_glow`)"),
        ("shuffled_glow", "Shuffled-Ontology (`shuffled_glow`)"),
        ("simcluster_glow", "Similarity-Cluster (`simcluster_glow`)"),
    ):
        st = grouping_summaries[enc_name]["stats"]
        cs = st.get("concept_group_sizes_summary")
        cs_str = (
            f"{cs['min']} / {cs['median']:.1f} / {cs['max']} / {cs['singletons']}" if cs else "N/A (similarity Ward)"
        )
        bs = st["benchmark_group_sizes_summary"]
        bs_str = f"{bs['min']} / {bs['median']:.1f} / {bs['max']} / {bs['singletons']}"
        uf = results_by_encoder[enc_name]["summary"]["outer_full_target_diagnostics"]["unreachable_fraction"]
        lines.append(f"| {label} | {cs_str} | {bs_str} | {uf:.4f} |")

    lm_uf = results_by_encoder["adapted_landmark_glow"]["summary"]["outer_full_target_diagnostics"][
        "unreachable_fraction"
    ]
    lines.append(
        f"| Adapted Individual-Landmark (`adapted_landmark_glow`) | N/A (32 farthest nodes) | 32 singletons (1 / 1.0 / 1 / 32) | {lm_uf:.4f} |"
    )

    lines.extend([
        "",
        "## 3. Fdataset Outer Fold 1 Results (8 Configurations: 4 Encoders x 2 Heads)",
        "",
        "| Encoder | Head | Hyperparams (`agg*` or `op*, C*`) | Pooled AP | Pooled AUPRC (0-trapz) | Pooled AUROC | Fold-1 Nguyen Diag AUPR (stable) | Ties (`positive_first` / `negative_first` Diag AUPR) | Device (`fit / total wall s`) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ])
    for enc_name in PILOT_CONFIG["encoders"]:
        s = results_by_encoder[enc_name]["summary"]
        dev_str = ",".join(s["device_actual_across_8_fits"])
        if s["any_mps_to_cpu_fallback"]:
            dev_str += " (FALLBACK)"

        # Evidence head row
        eh = s["evidence_head"]
        em = eh["metrics"]
        ets = em["tie_sensitivity"]
        p = eh["final_params"]
        eh_hp = f"`{eh['selected_aggregation']}` (b={p['b']:.3f}, a={p['alpha']:.3f}, B={p['beta']:.3f})"
        lines.append(
            f"| `{enc_name}` | `evidence_head` | {eh_hp} | "
            f"{em['pooled_ap']:.4f} | {em['pooled_auprc_trapezoid']:.4f} | {em['pooled_auroc']:.4f} | "
            f"{em['diag_nguyen_heldout_aupr_stable']:.4f} | "
            f"{ets['diag_aupr_positive_first_tie']:.4f} / {ets['diag_aupr_negative_first_tie']:.4f} (within={ets['exact_within_disease_tied_entries']}, glob1e-12={ets['global_rounded_1e12_tied_entries']}) | "
            f"{dev_str} (`{s['sum_8_encoder_fits_s']:.1f}s` / `{s['total_pipeline_wall_s']:.1f}s`) |"
        )

        # Original GLOW head row
        gh = s["original_glow_head"]
        gm = gh["metrics"]
        gts = gm["tie_sensitivity"]
        gh_hp = f"`{gh['selected_operator']}`, `C={gh['selected_C']}`"
        lines.append(
            f"| `{enc_name}` | `original_glow_head` | {gh_hp} | "
            f"{gm['pooled_ap']:.4f} | {gm['pooled_auprc_trapezoid']:.4f} | {gm['pooled_auroc']:.4f} | "
            f"{gm['diag_nguyen_heldout_aupr_stable']:.4f} | "
            f"{gts['diag_aupr_positive_first_tie']:.4f} / {gts['diag_aupr_negative_first_tie']:.4f} (within={gts['exact_within_disease_tied_entries']}, glob1e-12={gts['global_rounded_1e12_tied_entries']}) | "
            f"{dev_str} (eval `{s['glow_head_tune_and_eval_s']:.2f}s`) |"
        )

    lines.extend([
        "",
        "## 4. Evidence Channel Coverage on Fdataset Outer Fold 1 Test (`18,561` pairs)",
        "",
        "| Encoder | BOTH_ACTIVE | DISEASE_ONLY | DRUG_ONLY | INSUFFICIENT_EVIDENCE |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for enc_name in PILOT_CONFIG["encoders"]:
        cc = results_by_encoder[enc_name]["summary"]["evidence_head"]["test_channel_status_counts"]
        lines.append(
            f"| `{enc_name}` | {cc['BOTH_ACTIVE']} | {cc['DISEASE_ONLY']} | {cc['DRUG_ONLY']} | {cc['INSUFFICIENT_EVIDENCE']} |"
        )

    lines.extend([
        "",
        "## 5. Selected Pair Explanations (`onto_glow` + `evidence_head`)",
        "",
    ])
    for ex in explanations:
        lines.append(
            f"### `{ex['selection_category']}` — ({ex['drug_name']}, `{ex['disease_id']}`: {ex['disease_name']})"
        )
        lines.append(
            f"- **Label / Mapping / Status**: `y={ex['true_label']}` | `{ex['disease_mapping_status']}` ({ex['disease_mondo_id']}) | `{ex['evidence_status']}` | `agg={ex['aggregation']}`"
        )
        lines.append(
            f"- **Prediction**: prob=`{ex['predicted_probability']:.4f}`, logit=`{ex['predicted_logit']:.4f}` = `b({ex['baseline_intercept_b']:.4f}) + disease({ex['disease_channel_logit']:.4f}) + drug({ex['drug_channel_logit']:.4f})` | exact decomposition abs err=`{ex['exact_logit_decomposition_abs_err']:.2e}`"
        )
        lines.append(
            f"- **Channel Averages**: `E_disease={ex['E_disease']:.4f}` (over {ex['n_ref_diseases_treated_by_drug_excl_target']} ref diseases of drug), `E_drug={ex['E_drug']:.4f}` (over {ex['n_ref_drugs_treating_disease_excl_target']} ref drugs of disease)"
        )
        if ex["supporting_diseases_top5_by_contrib"]:
            dis_str = "; ".join(
                f"{sd['disease_id']} (cos={sd['embedding_cosine_nonneg']:.3f}, delta=+{sd['logit_contribution']:.4f}, extPhS={sd['external_phenotype_similarity']:.3f})"
                for sd in ex["supporting_diseases_top5_by_contrib"][:3]
            )
            lines.append(f"- **Top Supporting Diseases ($d' \\neq d$ treated by drug)**: {dis_str}")
        if ex["supporting_drugs_top5_by_contrib"]:
            drg_str = "; ".join(
                f"{sr['drug_id']} (cos={sr['embedding_cosine_nonneg']:.3f}, delta=+{sr['logit_contribution']:.4f}, extChemS={sr['external_chemical_similarity']:.3f})"
                for sr in ex["supporting_drugs_top5_by_contrib"][:3]
            )
            lines.append(f"- **Top Supporting Drugs ($a' \\neq a$ used for disease)**: {drg_str}")
        lines.append("")

    return "\n".join(lines) + "\n"


def run_fdataset_fold1_pilot(
    repo_root: Path = Path("/Users/wajdi.dhifli/Desktop/GitHub/EviGLOW"),
    out_dir: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Execute the complete Fdataset Outer Fold 1 development pilot and write artifacts."""
    t_pilot_start = time.perf_counter()
    data_dir = repo_root / "data"
    immutable_pilot_dir = repo_root / "artifacts" / "pilot_fdataset_fold1"
    target_out_dir = immutable_pilot_dir if out_dir is None else Path(out_dir)
    if target_out_dir.resolve() == immutable_pilot_dir.resolve() and target_out_dir.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite preserved pilot directory {target_out_dir}; "
            "pass a separate out_dir or overwrite=True."
        )
    out_dir = target_out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    _, device_probe = resolve_device(prefer_mps=True)
    repro_meta = collect_reproducibility_metadata(repo_root)
    dataset = load_benchmark_dataset("Fdataset", data_dir=data_dir, verify_mondo=True)
    verify_mondo_obo(DEFAULT_MONDO_OBO)
    drug_records, drug_name_summary = resolve_drug_names_pinned(dataset.drug_ids, data_dir)

    # 1. MONDO mapping + audit + Ontology/Shuffled/Similarity groupings
    obo_data = parse_mondo_obo(DEFAULT_MONDO_OBO)
    mapping_records, mapping_summary = resolve_diseases_to_mondo(
        "Fdataset", dataset.disease_ids, dataset.disease_names, obo_data
    )
    onto_grouping = build_ontology_ward_groups(
        mapping_records, obo_data, n_clusters=int(PILOT_CONFIG["n_clusters_K"])
    )
    shuffled_grouping = build_shuffled_ontology_groups(onto_grouping, seed=int(PILOT_CONFIG["seed"]))
    sim_grouping = build_similarity_cluster_groups(
        dataset.disease_sim,
        onto_grouping["mapped_disease_indices"],
        n_clusters=int(PILOT_CONFIG["n_clusters_K"]),
    )

    (out_dir / "mapping_audit.json").write_text(
        json.dumps({"summary": mapping_summary, "records": onto_grouping["records"]}, indent=2),
        encoding="utf-8",
    )

    grouping_summaries = {
        "onto_glow": {
            "stats": onto_grouping["stats"],
            "empty_vector_concepts": onto_grouping["empty_vector_concepts"],
            "unmapped_disease_indices": onto_grouping["unmapped_disease_indices"].tolist(),
            "disease_groups": [g.tolist() for g in onto_grouping["disease_groups"]],
        },
        "shuffled_glow": {
            "stats": shuffled_grouping["stats"],
            "unmapped_disease_indices": shuffled_grouping["unmapped_disease_indices"].tolist(),
            "disease_groups": [g.tolist() for g in shuffled_grouping["disease_groups"]],
        },
        "simcluster_glow": {
            "stats": sim_grouping["stats"],
            "unmapped_disease_indices": onto_grouping["unmapped_disease_indices"].tolist(),
            "disease_groups": [g.tolist() for g in sim_grouping["disease_groups"]],
        },
    }
    (out_dir / "grouping_summaries.json").write_text(json.dumps(grouping_summaries, indent=2), encoding="utf-8")

    # 2. Splits (Outer 10-fold Table A -> Fold 1 -> 20% Tune Holdout -> 3-fold inner splits)
    split_info = build_table_a_splits(
        dataset.didr, n_folds=int(PILOT_CONFIG["n_folds"]), seed=int(PILOT_CONFIG["seed"])
    )
    fold1 = extract_fold_pairs(
        dataset.didr, split_info["fold_matrix"], test_fold=int(PILOT_CONFIG["outer_fold_zero_based"])
    )
    tune_split = stratified_holdout_split(
        fold1["train_pairs"],
        fold1["train_labels"],
        val_fraction=float(PILOT_CONFIG["tune_val_fraction"]),
        seed=int(PILOT_CONFIG["seed"]),
    )
    tune_folds = stratified_kfold_pairs(
        tune_split["tune_train_pairs"],
        tune_split["tune_train_labels"],
        n_splits=int(PILOT_CONFIG["inner_cv_folds"]),
        seed=int(PILOT_CONFIG["seed"]),
    )
    outer_folds = stratified_kfold_pairs(
        fold1["train_pairs"],
        fold1["train_labels"],
        n_splits=int(PILOT_CONFIG["inner_cv_folds"]),
        seed=int(PILOT_CONFIG["seed"]),
    )

    # 3. Shared similarity union top-k sparsification (k=10)
    dis_edges = sparsify_similarity_union_topk(dataset.disease_sim, k=int(PILOT_CONFIG["sparsify_k"]))
    drg_edges = sparsify_similarity_union_topk(dataset.drug_sim, k=int(PILOT_CONFIG["sparsify_k"]))
    sparsify_stats = {
        "disease": _graph_degree_summary(dataset.n_diseases, dis_edges[0], dis_edges[1]),
        "drug": _graph_degree_summary(dataset.n_drugs, drg_edges[0], drg_edges[1]),
    }

    save_split_manifest(
        out_dir / "fdataset_table_a_split_manifest.json",
        dataset,
        split_info,
        extra={
            "config": PILOT_CONFIG,
            "stage_seeds": STAGE_SEEDS,
            "mondo_obo": {"path": str(DEFAULT_MONDO_OBO), "sha256": PINNED_MONDO_SHA256},
            "sparsify_stats": sparsify_stats,
            "fold1_partitions": {
                "outer_train": _pairs_signature(fold1["train_pairs"], fold1["train_labels"]),
                "outer_test": _pairs_signature(fold1["test_pairs"], fold1["test_labels"]),
                "tune_train": _pairs_signature(tune_split["tune_train_pairs"], tune_split["tune_train_labels"]),
                "tune_val": _pairs_signature(tune_split["tune_val_pairs"], tune_split["tune_val_labels"]),
            },
        },
    )

    # 4. Run all 4 matched adapted encoders
    encoder_targets: dict[str, list[np.ndarray] | None] = {
        "onto_glow": onto_grouping["disease_groups"],
        "shuffled_glow": shuffled_grouping["disease_groups"],
        "simcluster_glow": sim_grouping["disease_groups"],
        "adapted_landmark_glow": None,
    }
    results_by_encoder: dict[str, dict[str, Any]] = {}
    for enc_name in PILOT_CONFIG["encoders"]:
        print(f"[pilot] Running encoder: {enc_name} ...", flush=True)
        res = _run_one_encoder_pipeline(
            encoder_name=enc_name,
            fixed_disease_groups=encoder_targets[enc_name],
            dataset=dataset,
            dis_edges=dis_edges,
            drg_edges=drg_edges,
            outer_train_pairs=fold1["train_pairs"],
            outer_train_labels=fold1["train_labels"],
            outer_test_pairs=fold1["test_pairs"],
            outer_test_labels=fold1["test_labels"],
            tune_split=tune_split,
            tune_folds=tune_folds,
            outer_folds=outer_folds,
            ckpt_dir=out_dir / "checkpoints" / enc_name,
            cfg=PILOT_CONFIG,
        )
        results_by_encoder[enc_name] = res
        s = res["summary"]
        em = s["evidence_head"]["metrics"]
        gm = s["original_glow_head"]["metrics"]
        print(
            f"[pilot] Done {enc_name} in {s['total_pipeline_wall_s']:.1f}s | "
            f"evidence_head(agg={s['evidence_head']['selected_aggregation']}): AP={em['pooled_ap']:.4f}, AUROC={em['pooled_auroc']:.4f} | "
            f"glow_head(op={s['original_glow_head']['selected_operator']}, C={s['original_glow_head']['selected_C']}): AP={gm['pooled_ap']:.4f}, AUROC={gm['pooled_auroc']:.4f}",
            flush=True,
        )

    # 5. Generate named pair explanations on onto_glow + evidence_head
    onto_res = results_by_encoder["onto_glow"]
    onto_eh = onto_res["summary"]["evidence_head"]
    outer_train_pos = fold1["train_pairs"][fold1["train_labels"] == 1]
    explanations = _select_explanation_examples(
        dataset=dataset,
        Z_outer=onto_res["Z_outer"],
        outer_train_pos=outer_train_pos,
        test_pairs=fold1["test_pairs"],
        test_labels=fold1["test_labels"],
        evi_res=onto_res["evi_eval_bundle"],
        best_agg=onto_eh["selected_aggregation"],
        head_params=onto_eh["final_params"],
        mapping_records=onto_grouping["records"],
        drug_records=drug_records,
    )
    (out_dir / "explanations_examples.json").write_text(json.dumps(explanations, indent=2), encoding="utf-8")

    # 6. Write pilot_metrics.json & pilot_report.md
    total_wall_s = float(time.perf_counter() - t_pilot_start)
    metrics_payload = {
        "config": PILOT_CONFIG,
        "device_probe": device_probe,
        "reproducibility": repro_meta,
        "drug_name_resolution": drug_name_summary,
        "sparsify_stats": sparsify_stats,
        "total_wall_s": total_wall_s,
        "encoders": {k: v["summary"] for k, v in results_by_encoder.items()},
        "n_explanations_saved": len(explanations),
    }
    (out_dir / "pilot_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    md = _render_pilot_markdown(
        dataset=dataset,
        device_probe=device_probe,
        grouping_summaries=grouping_summaries,
        sparsify_stats=sparsify_stats,
        results_by_encoder=results_by_encoder,
        explanations=explanations,
        total_wall_s=total_wall_s,
    )
    (out_dir / "pilot_report.md").write_text(md, encoding="utf-8")
    print(f"[pilot] Complete in {total_wall_s:.2f}s. Artifacts written to {out_dir}", flush=True)
    return metrics_payload


if __name__ == "__main__":
    run_fdataset_fold1_pilot()
