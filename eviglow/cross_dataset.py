"""Isolated, dataset-generalized runner for fixed BCE-only EviGLOW, walk-only, and matched BNNR."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from eviglow.availability_head import fit_head
from eviglow.bnnr import SETTINGS as BNNR_SETTINGS, complete as bnnr_complete
from eviglow.bnnr_full import full_ranking_metrics
from eviglow.bnnr_smoke import prepare_fold as prepare_bnnr_fold
from eviglow.checkpoints import StageStore, array_fingerprint, atomic_json, file_hash, fingerprint
from eviglow.cross_dataset_report import write_full_report, write_smoke_report
from eviglow.encoder import prepare_sgns_warm_start, train_joint_encoder
from eviglow.gensim_check import assert_word2vec_backend
from eviglow.graph import (
    build_training_graph,
    compute_group_distance_targets,
    generate_weighted_random_walks,
    select_farthest_landmarks_weighted,
    sparsify_similarity_union_topk,
)
from eviglow.heads import compute_evidence_features
from eviglow.provenance import (
    BenchmarkDataset,
    build_table_a_splits,
    collect_reproducibility_metadata,
    extract_fold_pairs,
    load_benchmark_dataset,
)
from eviglow.semantic_study import validation_metrics
from eviglow.table_a import fold_seed_schedule
from eviglow.task_ablation_encoder import train as train_task_kl_free
from eviglow.task_pipeline import (
    ARMS,
    calibrate_episode,
    ensemble_examples,
    episode_partitions,
    mean_logits,
    predict_episode,
    predict_saved_ensemble,
)
from eviglow.task_study import head_from_theta, load as load_stage, read as read_json

CROSS_DATASETS = ("Cdataset", "LRSSL")
METHOD_NAMES = ("glow_task", "walk_task", "bnnr_python")
INIT_LAMBDAS = {"glow_task": 5.0, "walk_task": 0.0}
FDATASET_MANIFEST = "artifacts/table_a_fdataset_sdotfix_seed2026/run_manifest.json"

DEPENDENCY_MODULES = (
    "provenance", "checkpoints", "gensim_check", "graph", "encoder", "heads",
    "availability_head", "task_evidence", "task_ablation_encoder", "task_pipeline",
    "task_study", "semantic_study", "bnnr", "bnnr_smoke", "bnnr_full",
    "metrics", "table_a", "cross_dataset", "cross_dataset_report",
)

LOCKED_FDATASET_CONFIG: dict[str, Any] = {
    "aggregations": ["mean", "top3", "top5"],
    "batch_size": 4096,
    "checkpoint_selection": "fixed_training_monitor_sgns_plus_lambda_kl",
    "embedding_dim_d": 64,
    "eps_min_weight": 0.0001,
    "evidence_aggregation": "top3",
    "availability_mode": "available_rescaled",
    "evidence_class_weight": None,
    "evidence_head_lambda": 0.0001,
    "grad_clip": 5.0,
    "inner_cv_folds": 3,
    "joint_epochs": 25,
    "lambda_struct": 5.0,
    "lambda_struct_grid": [0.0, 5.0],
    "lr": 0.002,
    "monitor_checkpoints": [0, 4, 9, 14, 19, 24],
    "monitor_sample_size": 16384,
    "n_clusters_K": 32,
    "n_folds": 10,
    "n_tie_samples": 10,
    "num_walks": 10,
    "prefer_mps": False,
    "protocol": "Table_A_full_candidate_10fold",
    "seed": 2026,
    "seed_schedules": [
        {
            "head_seed": 2026,
            "seed_name": "s1_seed2026",
            "stage_seeds": {
                "tune_cf_0": 202601,
                "tune_cf_1": 202602,
                "tune_cf_2": 202603,
                "tune_full": 202610,
            },
        }
    ],
    "sparsify_k": 10,
    "sparsify_rule": "symmetric_union_topk",
    "steps_per_epoch": 32,
    "torch_threads": 1,
    "unreach_penalty": 30.0,
    "w2v_epochs": 10,
    "w2v_negative": 5,
    "w2v_window": 10,
    "walk_length": 30,
    "weight_decay": 0.0001,
}


def default_output_dir(repo_root: Path, dataset_name: str, *, full: bool) -> Path:
    """Return isolated default output directory for smoke or full OOF."""
    slug = dataset_name.lower()
    suffix = "full_oof_seed2026" if full else "fold1_smoke"
    return repo_root / "artifacts" / f"cross_dataset_{slug}_{suffix}"


def locked_config(dataset_name: str, repo_root: Path | None = None) -> dict[str, Any]:
    """Return frozen Fdataset configuration adapted only for dataset name and verified against Fdataset manifest."""
    if repo_root is not None:
        manifest_path = repo_root / FDATASET_MANIFEST
        if manifest_path.exists():
            ref = read_json(manifest_path)["identity"]["config"]
            for key, value in LOCKED_FDATASET_PARAMS_FOR_CHECK().items():
                if ref.get(key) != value:
                    raise ValueError(f"Fdataset manifest config mismatch on {key!r}: {ref.get(key)} vs {value}")
    return {**LOCKED_FDATASET_CONFIG, "dataset": dataset_name}


def LOCKED_FDATASET_PARAMS_FOR_CHECK() -> dict[str, Any]:
    """Subset of LOCKED_FDATASET_CONFIG present verbatim in Table A manifest."""
    excluded = {"evidence_aggregation", "availability_mode"}
    return {k: v for k, v in LOCKED_FDATASET_CONFIG.items() if k not in excluded}


def dependency_sources(repo_root: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Return relative paths -> sha256 and source text for all dependency modules."""
    texts = {
        f"eviglow/{name}.py": (repo_root / "eviglow" / f"{name}.py").read_text(encoding="utf-8")
        for name in DEPENDENCY_MODULES
    }
    hashes = {path: hashlib.sha256(text.encode("utf-8")).hexdigest() for path, text in texts.items()}
    return hashes, texts


def dataset_identity(data: BenchmarkDataset, splits: dict[str, Any], cfg: dict[str, Any],
                     source_hashes: dict[str, str], runtime_versions: dict[str, str]) -> dict[str, Any]:
    """Construct complete manifest identity isolating datasets, entities, splits, and code."""
    return {
        "study": "cross_dataset_fixed_bce_v1",
        "dataset": data.name,
        "dataset_provenance": data.provenance,
        "entity_order_hashes": {
            "disease_ids": fingerprint(data.disease_ids),
            "disease_names": fingerprint(data.disease_names),
            "drug_ids": fingerprint(data.drug_ids),
            "drug_names": fingerprint(data.drug_names),
        },
        "fold_assignment": array_fingerprint(splits["fold_matrix"]),
        "config": cfg,
        "bnnr_settings": {**BNNR_SETTINGS, "max_wall_seconds": None},
        "word2vec_backend": assert_word2vec_backend(),
        "sources": source_hashes,
        "package_versions": runtime_versions,
        "aggregation": "mean_logits_then_sigmoid",
        "gamma_rule": "GLOW_initial_gradient_norm_SGNS_plus_5KL_ratio_0.1_shared_between_arms",
    }


def prepare_fold_episodes(
    data: BenchmarkDataset,
    splits: dict[str, Any],
    cfg: dict[str, Any],
    fold: int,
    *,
    dis_edges: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    drg_edges: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """Construct S-only episode graphs, landmarks, distance targets, and query sets for one outer fold."""
    if dis_edges is None:
        dis_edges = sparsify_similarity_union_topk(data.disease_sim, k=int(cfg["sparsify_k"]))
    if drg_edges is None:
        drg_edges = sparsify_similarity_union_topk(data.drug_sim, k=int(cfg["sparsify_k"]))
    outer = extract_fold_pairs(data.didr, splits["fold_matrix"], fold)
    schedule = fold_seed_schedule(cfg, fold)
    parts = episode_partitions(
        outer["train_pairs"], outer["train_labels"], outer["test_pairs"], seed=int(schedule["head_seed"]),
    )
    points: list[dict[str, Any]] = []
    for e, (support, queries, labels) in enumerate(parts):
        if len(support) == 0 or len(np.unique(labels)) != 2:
            raise ValueError(f"Fold {fold} episode {e} lacks support positives or both query classes")
        graph = build_training_graph(
            data.n_diseases, data.n_drugs, support, dis_edges, drg_edges, eps_min=float(cfg["eps_min_weight"]),
        )
        landmarks = select_farthest_landmarks_weighted(
            graph["dist_csr"], num_landmarks=int(cfg["n_clusters_K"]), seed=int(cfg["seed"]),
        )
        groups = [np.array([int(lm)], dtype=np.int64) for lm in landmarks]
        D_graph, _ = compute_group_distance_targets(
            graph["dist_csr"], groups, unreach_penalty=float(cfg["unreach_penalty"]),
        )
        points.append({
            "episode": e,
            "support": support,
            "queries": queries,
            "labels": labels,
            "walk_csr": graph["walk_csr"],
            "groups": groups,
            "D": D_graph,
            "seed": int(schedule["stage_seeds"][f"outer_cf_{e}"]),
        })
    return outer, points


def _warm_start_episode(store: StageStore, point: dict[str, Any], cfg: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    e = point["episode"]
    walk_csr = point["walk_csr"]
    inputs = {
        "stage_seed": point["seed"],
        "training_positives": array_fingerprint(point["support"]),
        "graph_indptr": array_fingerprint(walk_csr.indptr),
        "graph_indices": array_fingerprint(walk_csr.indices),
        "graph_weights": array_fingerprint(walk_csr.data),
    }
    key = f"warm_starts/episode{e}"
    saved = store.load(key, inputs)
    if saved is not None:
        return saved
    t0 = time.perf_counter()
    walks = generate_weighted_random_walks(
        walk_csr, num_walks=int(cfg["num_walks"]), walk_length=int(cfg["walk_length"]), seed=point["seed"],
    )
    ws = prepare_sgns_warm_start(
        walks,
        walk_csr.shape[0],
        embedding_dim=int(cfg["embedding_dim_d"]),
        window=int(cfg["w2v_window"]),
        negative=int(cfg["w2v_negative"]),
        w2v_epochs=int(cfg["w2v_epochs"]),
        seed=point["seed"],
    )
    info = {"stage_seed": point["seed"], "wall_s": time.perf_counter() - t0}
    store.save(key, inputs, ws, info)
    return ws, info


def _init_episode_arm(
    store: StageStore,
    point: dict[str, Any],
    ws: dict[str, np.ndarray],
    arm: str,
    cfg: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    e = point["episode"]
    lam = INIT_LAMBDAS[arm]
    inputs = {
        "arm": arm,
        "lambda_struct": lam,
        "stage_seed": point["seed"],
        "training_positives": array_fingerprint(point["support"]),
        "warm_start": {k: array_fingerprint(v) for k, v in ws.items()},
        "groups": [g.tolist() for g in point["groups"]],
        "distances": array_fingerprint(point["D"]),
    }
    key = f"inits/episode{e}/{arm}"
    saved = store.load(key, inputs)
    if saved is not None:
        return saved
    t0 = time.perf_counter()
    selected: dict[str, np.ndarray] = {}
    train_joint_encoder(
        [],
        point["walk_csr"].shape[0],
        point["groups"],
        point["D"],
        embedding_dim=int(cfg["embedding_dim_d"]),
        window=int(cfg["w2v_window"]),
        negative=int(cfg["w2v_negative"]),
        w2v_epochs=int(cfg["w2v_epochs"]),
        joint_epochs=int(cfg["joint_epochs"]),
        steps_per_epoch=int(cfg["steps_per_epoch"]),
        batch_size=int(cfg["batch_size"]),
        lr=float(cfg["lr"]),
        weight_decay=float(cfg["weight_decay"]),
        lambda_struct=lam,
        grad_clip=float(cfg["grad_clip"]),
        seed=point["seed"],
        prefer_mps=False,
        precomputed_warm_start=ws,
        monitor_checkpoints=tuple(cfg["monitor_checkpoints"]),
        monitor_sample_size=int(cfg["monitor_sample_size"]),
        selected_state=selected,
    )
    if set(selected) != {"Z", "C"}:
        raise RuntimeError(f"Expected Z and C from encoder init, got {set(selected)}")
    info = {
        "arm": arm,
        "lambda_struct": lam,
        "stage_seed": point["seed"],
        "training_positives_signature": inputs["training_positives"],
        "joint_epochs": int(cfg["joint_epochs"]),
        "steps_per_epoch": int(cfg["steps_per_epoch"]),
        "wall_s": time.perf_counter() - t0,
    }
    store.save(key, inputs, selected, info)
    return selected, info


def _fit_initial_head(
    store: StageStore,
    point: dict[str, Any],
    init_state: dict[str, np.ndarray],
    arm: str,
    n_diseases: int,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    e = point["episode"]
    sig = {
        "initial": {k: array_fingerprint(v) for k, v in init_state.items()},
        "support": array_fingerprint(point["support"]),
        "queries": array_fingerprint(point["queries"]),
        "labels": array_fingerprint(point["labels"]),
        "head_penalty": float(cfg["evidence_head_lambda"]),
    }
    key = f"initial_heads/episode{e}/{arm}"
    saved = store.load(key, sig)
    if saved is not None:
        return saved[1]["head"]
    f = compute_evidence_features(
        init_state["Z"], n_diseases, point["support"], point["queries"], aggregations=("top3",),
    )["top3"]
    head = fit_head(f, point["labels"], "available_rescaled", lambda_head=float(cfg["evidence_head_lambda"]))
    store.save(key, sig, {}, {"head": head})
    return head


def _calibrate_glow_gamma(
    store: StageStore,
    point: dict[str, Any],
    glow_init: dict[str, np.ndarray],
    glow_head: dict[str, Any],
    ws: dict[str, np.ndarray],
    n_diseases: int,
    cfg: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    e = point["episode"]
    cal_inputs = {
        "initial": array_fingerprint(glow_init["Z"]),
        "head": glow_head,
        "support": array_fingerprint(point["support"]),
        "queries": array_fingerprint(point["queries"]),
        "labels": array_fingerprint(point["labels"]),
        "seed": point["seed"],
        "D": array_fingerprint(point["D"]),
    }
    key = f"calibrations/episode{e}"
    saved = store.load(key, cal_inputs)
    if saved is not None:
        return saved[1], cal_inputs
    calibration = calibrate_episode(
        glow_init,
        glow_head,
        point["support"],
        point["queries"],
        point["labels"],
        ws,
        point["groups"],
        point["D"],
        nd=n_diseases,
        cfg=cfg,
        seed=point["seed"],
    )
    store.save(key, cal_inputs, {}, calibration)
    return calibration, cal_inputs


def run_fold_bnnr(
    store: StageStore,
    data: BenchmarkDataset,
    fold_matrix: np.ndarray,
    outer_test_pairs: np.ndarray,
    fold: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run or resume fixed-settings BNNR solver with no wall-time cap on one outer fold."""
    prepared = prepare_bnnr_fold(data.didr, fold_matrix, data.disease_sim, data.drug_sim, fold=fold)
    inputs = {
        "fold_zero_based": fold,
        "T": array_fingerprint(prepared["T"]),
        "observed": array_fingerprint(prepared["observed"]),
        "queries": array_fingerprint(outer_test_pairs),
        "settings": {**BNNR_SETTINGS, "max_wall_seconds": None},
    }
    key = f"bnnr/fold{fold + 1:02d}"
    saved = store.load(key, inputs)
    if saved is not None:
        return saved[0]["scores"], saved[1]
    W, info = bnnr_complete(prepared["T"], prepared["observed"], **BNNR_SETTINGS, max_wall_seconds=None)
    if not info["recipe_completed"]:
        raise RuntimeError(f"BNNR did not complete native stopping criteria on fold {fold + 1}: {info['status']}")
    d, r = outer_test_pairs.T
    scores = W[data.n_drugs:, :data.n_drugs][d, r]
    if not np.isfinite(scores).all() or np.any(scores < 0.0) or np.any(scores > 1.0):
        raise RuntimeError(f"Invalid BNNR held-out scores on fold {fold + 1}")
    record = {"fold": fold, "fit": info}
    store.save(key, inputs, {"pairs": outer_test_pairs, "scores": scores, "completion_W": W}, record)
    print(f"[cross-dataset:{data.name}] fold {fold + 1} bnnr status={info['status']} updates={info['actual_updates']}", flush=True)
    return scores, record


def run_fold_models(
    store: StageStore,
    data: BenchmarkDataset,
    points: list[dict[str, Any]],
    fold_matrix: np.ndarray,
    test_pairs: np.ndarray,
    fold: int,
    cfg: dict[str, Any],
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Train/resume all warm starts, initializations, task fits, ensembles, explanations, and BNNR for one fold."""
    keys = {arm: [] for arm in ARMS}
    vectors = {arm: [] for arm in ARMS}
    episode_records = []
    for p in points:
        e = p["episode"]
        ws, ws_info = _warm_start_episode(store, p, cfg)
        inits, heads = {}, {}
        for arm in ARMS:
            inits[arm], _ = _init_episode_arm(store, p, ws, arm, cfg)
            heads[arm] = _fit_initial_head(store, p, inits[arm], arm, data.n_diseases, cfg)
        calibration, cal_inputs = _calibrate_glow_gamma(store, p, inits["glow_task"], heads["glow_task"], ws, data.n_diseases, cfg)
        for arm in ARMS:
            sig = {
                **cal_inputs,
                "arm": arm,
                "initial": {k: array_fingerprint(v) for k, v in inits[arm].items()},
                "head": heads[arm],
                "calibration": calibration,
                "landmark_weight": 0.0,
            }
            fit_key = f"fits/episode{e}/{arm}"
            cached = store.load(fit_key, sig)
            if cached is None:
                t0 = time.perf_counter()
                state, info = train_task_kl_free(
                    inits[arm], heads[arm], p["support"], p["queries"], p["labels"],
                    ws, p["groups"], p["D"], n_diseases=data.n_diseases, cfg=cfg,
                    seed=p["seed"], fixed_calibration=calibration, landmark_weight=0.0,
                )
                info.update(fit_wall_s=time.perf_counter() - t0, head_penalty_lambda=float(cfg["evidence_head_lambda"]))
                store.save(fit_key, sig, {**state, "support": p["support"]}, info)
                print(f"[cross-dataset:{data.name}] fold {fold + 1} committed ep{e}/{arm}", flush=True)
            else:
                state, info = cached
            keys[arm].append(fit_key)
            head = head_from_theta(state["theta"], cfg["evidence_head_lambda"])
            pred_key = f"episode_predictions/episode{e}/{arm}"
            pred_sig = {"fit_key": fit_key, "state": {k: array_fingerprint(state[k]) for k in ("Z", "theta")}, "queries": array_fingerprint(test_pairs)}
            pred_cached = store.load(pred_key, pred_sig)
            if pred_cached is None:
                logits, probs, error = predict_episode(state, head, p["support"], test_pairs, data.n_diseases)
                rec = {"episode": e, "arm": arm, "feature_logit_parity_error": error, "warm_start_wall_s": ws_info.get("wall_s"), "fit_info": info}
                store.save(pred_key, pred_sig, {"logits": logits, "probs": probs}, rec)
            else:
                arrays, rec = pred_cached
                logits = arrays["logits"]
            episode_records.append(rec)
            vectors[arm].append(logits)

    predictions: dict[str, dict[str, np.ndarray]] = {}
    for arm in ARMS:
        logits, probs = mean_logits(vectors[arm])
        reloaded = predict_saved_ensemble(store, keys[arm], test_pairs, data.n_diseases)
        if not np.array_equal(logits, reloaded[0]) or not np.array_equal(probs, reloaded[1]):
            raise AssertionError(f"Saved ensemble reload differs from inference on fold {fold + 1}/{arm}")
        examples = ensemble_examples(store, keys[arm], test_pairs, data, logits)
        atomic_json(store.root / "explanations" / f"{arm}.json", examples)
        ens_sig = {"episode_fit_keys": keys[arm], "queries": array_fingerprint(test_pairs), "aggregation": "mean_logits_then_sigmoid"}
        ens_arrays = {"pairs": test_pairs, "logits": logits, "probs": probs}
        if store.load(f"ensemble/{arm}", ens_sig) is None:
            store.save(f"ensemble/{arm}", ens_sig, ens_arrays, {"episode_fit_keys": keys[arm], "explanation_examples": len(examples)})
        predictions[arm] = ens_arrays

    bnnr_scores, bnnr_record = run_fold_bnnr(store, data, fold_matrix, test_pairs, fold)
    predictions["bnnr_python"] = {"pairs": test_pairs, "probs": bnnr_scores}
    return predictions, {"episode_records": episode_records, "bnnr": bnnr_record}


def assemble_oof_matrices(
    shape: tuple[int, int],
    fold_matrix: np.ndarray,
    predictions: list[tuple[int, dict[str, dict[str, np.ndarray]]]],
    method_names: tuple[str, ...] = METHOD_NAMES,
) -> dict[str, np.ndarray]:
    """Assemble full OOF probability matrices, rejecting gaps, duplicates, wrong folds, or invalid values."""
    if np.asarray(fold_matrix).shape != tuple(shape):
        raise ValueError("Fold matrix shape does not match OOF matrix shape")
    matrices = {name: np.full(shape, np.nan, dtype=np.float64) for name in method_names}
    coverage = np.zeros(shape, dtype=np.int8)
    valid_folds = set(np.unique(fold_matrix).tolist())
    seen_folds: set[int] = set()
    for fold, method_dict in predictions:
        if fold not in valid_folds:
            raise ValueError(f"Unknown OOF fold: {fold}")
        if fold in seen_folds:
            raise ValueError(f"Duplicate OOF fold: {fold}")
        seen_folds.add(fold)
        ref_pairs = np.asarray(method_dict[method_names[0]]["pairs"])
        if ref_pairs.ndim != 2 or ref_pairs.shape[1] != 2 or not np.issubdtype(ref_pairs.dtype, np.integer):
            raise ValueError("Invalid OOF pair indices")
        if (ref_pairs < 0).any() or (ref_pairs[:, 0] >= shape[0]).any() or (ref_pairs[:, 1] >= shape[1]).any():
            raise ValueError("OOF pair indices outside matrix bounds")
        flat = ref_pairs[:, 0] * shape[1] + ref_pairs[:, 1]
        expected = np.flatnonzero(fold_matrix.reshape(-1) == fold)
        if not np.array_equal(np.sort(flat), expected):
            raise ValueError("OOF fold predictions have duplicate, missing, or wrong-fold entries")
        coverage[ref_pairs[:, 0], ref_pairs[:, 1]] += 1
        for name in method_names:
            pairs = np.asarray(method_dict[name]["pairs"])
            if not np.array_equal(pairs, ref_pairs):
                raise ValueError(f"Method {name} pair order mismatch on fold {fold}")
            scores = np.asarray(method_dict[name]["probs"], dtype=np.float64)
            if scores.shape != (len(ref_pairs),) or not np.isfinite(scores).all() or np.any(scores < 0.0) or np.any(scores > 1.0):
                raise ValueError(f"Invalid OOF probability vector for {name} on fold {fold}")
            matrices[name][ref_pairs[:, 0], ref_pairs[:, 1]] = scores
    if not np.all(coverage == 1):
        raise ValueError("OOF matrix is incomplete or entries were predicted multiple times")
    return matrices


def _try_load_reusable_smoke(
    smoke_dir: Path | None,
    expected_identity_core: dict[str, Any],
    outer0_pairs: np.ndarray,
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]], dict[str, Any]] | None:
    """Verify completed fold-1 smoke run for reuse by full 10-fold continuation."""
    if smoke_dir is None or not (smoke_dir / "run_manifest.json").exists() or not (smoke_dir / "results.json").exists():
        return None
    manifest = read_json(smoke_dir / "run_manifest.json")
    results = read_json(smoke_dir / "results.json")
    if not results.get("complete") or fingerprint(manifest["identity"].get("study_core")) != fingerprint(expected_identity_core):
        return None
    smoke_store = StageStore(smoke_dir, manifest["identity"])
    for e in range(3):
        load_stage(smoke_store, f"warm_starts/episode{e}")
        load_stage(smoke_store, f"calibrations/episode{e}")
        for arm in ARMS:
            load_stage(smoke_store, f"inits/episode{e}/{arm}")
            load_stage(smoke_store, f"initial_heads/episode{e}/{arm}")
            load_stage(smoke_store, f"fits/episode{e}/{arm}")
            load_stage(smoke_store, f"episode_predictions/episode{e}/{arm}")
    predictions: dict[str, dict[str, np.ndarray]] = {}
    for arm in ARMS:
        (arr, _), _ = load_stage(smoke_store, f"ensemble/{arm}")
        np.testing.assert_array_equal(arr["pairs"], outer0_pairs)
        predictions[arm] = arr
    (bnnr_arr, bnnr_rec), _ = load_stage(smoke_store, "bnnr/fold01")
    np.testing.assert_array_equal(bnnr_arr["pairs"], outer0_pairs)
    predictions["bnnr_python"] = {"pairs": bnnr_arr["pairs"], "probs": bnnr_arr["scores"]}
    return manifest, predictions, {"bnnr": bnnr_rec}


def run_smoke(
    repo_root: Path,
    dataset_name: str,
    out_dir: Path,
    *,
    preflight_only: bool = False,
) -> dict[str, Any]:
    """Run or preflight bounded outer fold 1 smoke for one pinned dataset."""
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        data = load_benchmark_dataset(dataset_name, repo_root / "data", verify_mondo=False)
        cfg = locked_config(dataset_name, repo_root)
        splits = build_table_a_splits(data.didr, n_folds=int(cfg["n_folds"]), seed=int(cfg["seed"]))
        outer, points = prepare_fold_episodes(data, splits, cfg, 0)
        source_hashes, source_texts = dependency_sources(repo_root)
        runtime_versions = collect_reproducibility_metadata(repo_root)["package_versions"]
        core_id = dataset_identity(data, splits, cfg, source_hashes, runtime_versions)
        if preflight_only:
            return {
                "preflight_passed": True,
                "dataset": data.name,
                "shape": [data.n_diseases, data.n_drugs],
                "positives": int(data.didr.sum()),
                "fold_1_test_pairs": len(outer["test_pairs"]),
                "fold_1_test_positives": int(outer["test_labels"].sum()),
                "episode_supports": [len(p["support"]) for p in points],
                "new_fits": 0,
                "output_directory_created": False,
            }
        identity = {"study": "cross_dataset_fold1_smoke_v1", "outer_fold": 0, "study_core": core_id}
        store = StageStore(out_dir, identity, source_snapshot=source_texts)
        with store.exclusive():
            t0 = time.perf_counter()
            predictions, records = run_fold_models(store, data, points, splits["fold_matrix"], outer["test_pairs"], 0, cfg)
            split = {
                "tune_train_pairs": outer["train_pairs"],
                "tune_train_labels": outer["train_labels"],
                "tune_val_pairs": outer["test_pairs"],
                "tune_val_labels": outer["test_labels"],
            }
            (state0, _), _ = load_stage(store, "fits/episode0/glow_task")
            ref_features = compute_evidence_features(
                state0["Z"], data.n_diseases, state0["support"], outer["test_pairs"], aggregations=("top3",),
            )["top3"]
            diagnostics = {}
            for method in METHOD_NAMES:
                diag = validation_metrics(data, split, predictions[method]["probs"], ref_features)
                diag.pop("availability_strata", None)
                diagnostics[method] = diag
            result = {
                "complete": True,
                "run_id": store.run_id,
                "dataset": data.name,
                "outer_fold": 0,
                "outer_predictions": len(outer["test_pairs"]),
                "planned_warm_starts": 3,
                "planned_init_fits": 6,
                "planned_initial_head_fits": 6,
                "planned_task_fits": 6,
                "planned_bnnr_fits": 1,
                "diagnostics": diagnostics,
                "episode_records": records["episode_records"],
                "bnnr_record": records["bnnr"],
                "last_invocation_wall_s": time.perf_counter() - t0,
            }
            atomic_json(out_dir / "results.json", result)
            write_smoke_report(out_dir)
            return result


def run_full(
    repo_root: Path,
    dataset_name: str,
    out_dir: Path,
    *,
    smoke_dir: Path | None = None,
    preflight_only: bool = False,
) -> dict[str, Any]:
    """Run or preflight matched ten-fold OOF evaluation for one pinned dataset."""
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        data = load_benchmark_dataset(dataset_name, repo_root / "data", verify_mondo=False)
        cfg = locked_config(dataset_name, repo_root)
        splits = build_table_a_splits(data.didr, n_folds=int(cfg["n_folds"]), seed=int(cfg["seed"]))
        dis_edges = sparsify_similarity_union_topk(data.disease_sim, k=int(cfg["sparsify_k"]))
        drg_edges = sparsify_similarity_union_topk(data.drug_sim, k=int(cfg["sparsify_k"]))
        folds = [
            prepare_fold_episodes(data, splits, cfg, f, dis_edges=dis_edges, drg_edges=drg_edges)
            for f in range(int(cfg["n_folds"]))
        ]
        source_hashes, source_texts = dependency_sources(repo_root)
        runtime_versions = collect_reproducibility_metadata(repo_root)["package_versions"]
        core_id = dataset_identity(data, splits, cfg, source_hashes, runtime_versions)
        smoke_path = smoke_dir if smoke_dir is not None else default_output_dir(repo_root, dataset_name, full=False)
        reusable = _try_load_reusable_smoke(smoke_path, core_id, folds[0][0]["test_pairs"])
        if preflight_only:
            n_rem = 9 if reusable is not None else 10
            return {
                "preflight_passed": True,
                "dataset": data.name,
                "shape": [data.n_diseases, data.n_drugs],
                "positives": int(data.didr.sum()),
                "reusable_smoke_fold1": reusable is not None,
                "remaining_warm_starts": 3 * n_rem,
                "remaining_init_fits": 6 * n_rem,
                "remaining_initial_heads": 6 * n_rem,
                "remaining_task_fits": 6 * n_rem,
                "remaining_bnnr_fits": n_rem,
                "new_fits": 0,
                "output_directory_created": False,
            }
        identity = {
            "study": "cross_dataset_full_oof_v1",
            "study_core": core_id,
            "smoke_run_id": reusable[0]["run_id"] if reusable is not None else None,
        }
        store = StageStore(out_dir, identity, source_snapshot=source_texts)
        with store.exclusive():
            t0 = time.perf_counter()
            predictions: list[tuple[int, dict[str, dict[str, np.ndarray]]]] = []
            fold_records: list[dict[str, Any]] = []
            for fold, (outer, points) in enumerate(folds):
                sig = {"fold": fold, "pairs": array_fingerprint(outer["test_pairs"])}
                key = f"fold_predictions/fold{fold + 1:02d}"
                cached = store.load(key, sig)
                if cached is None:
                    if fold == 0 and reusable is not None:
                        arms = reusable[1]
                        rec = {"fold": 0, "reused_smoke": True, "smoke_run_id": reusable[0]["run_id"], **reusable[2]}
                    else:
                        child = StageStore(store.root / "folds" / f"fold{fold + 1:02d}", {**identity, "child_fold": fold})
                        with child.exclusive():
                            arms, detail = run_fold_models(child, data, points, splits["fold_matrix"], outer["test_pairs"], fold, cfg)
                        rec = {"fold": fold, "reused_smoke": False, "child_run_id": child.run_id, **detail}
                    arrays = {"pairs": outer["test_pairs"]}
                    for method in METHOD_NAMES:
                        arrays[f"{method}_probs"] = arms[method]["probs"]
                        if "logits" in arms[method]:
                            arrays[f"{method}_logits"] = arms[method]["logits"]
                    store.save(key, sig, arrays, rec)
                (arrays, rec) = store.load(key, sig)
                loaded_arms = {m: {"pairs": arrays["pairs"], "probs": arrays[f"{m}_probs"]} for m in METHOD_NAMES}
                predictions.append((fold, loaded_arms))
                fold_records.append(rec)
                atomic_json(store.root / "progress.json", {"complete": False, "completed_folds": len(fold_records)})
                print(f"[cross-dataset:{data.name}] verified fold {fold + 1}/{cfg['n_folds']}", flush=True)

            matrices = assemble_oof_matrices(data.didr.shape, splits["fold_matrix"], predictions, METHOD_NAMES)
            metrics = {m: full_ranking_metrics(data.didr, matrices[m]) for m in METHOD_NAMES}
            oof_sig = {"fold_assignment": array_fingerprint(splits["fold_matrix"])}
            if store.load("full_oof", oof_sig) is None:
                store.save("full_oof", oof_sig, {**matrices, "coverage": np.ones(data.didr.shape, np.int8)}, {"metrics": metrics})
            primary = {m: metrics[m]["nguyen_aupr"] for m in METHOD_NAMES}
            result = {
                "complete": True,
                "run_id": store.run_id,
                "dataset": data.name,
                "folds": int(cfg["n_folds"]),
                "entries": int(data.didr.size),
                "reused_smoke_fold1": reusable is not None,
                "metrics": metrics,
                "primary_differences": {
                    "glow_minus_walk": primary["glow_task"] - primary["walk_task"],
                    "glow_minus_bnnr": primary["glow_task"] - primary["bnnr_python"],
                    "walk_minus_bnnr": primary["walk_task"] - primary["bnnr_python"],
                },
                "fold_records": fold_records,
                "last_invocation_wall_s": time.perf_counter() - t0,
            }
            atomic_json(out_dir / "results.json", result)
            atomic_json(out_dir / "progress.json", {"complete": True, "completed_folds": int(cfg["n_folds"])})
            write_full_report(out_dir)
            return result


def plan_payload(dataset_name: str, out_dir: Path, *, full: bool) -> dict[str, Any]:
    """Return non-executing fit-budget plan dictionary."""
    if not full:
        return {
            "dataset": dataset_name,
            "mode": "fold1_smoke",
            "outer_folds": [1],
            "episodes": 3,
            "arms": list(ARMS),
            "warm_starts": 3,
            "initialization_fits": 6,
            "initial_heads": 6,
            "task_fine_tunes": 6,
            "bnnr_fits": 1,
            "output": str(out_dir),
        }
    return {
        "dataset": dataset_name,
        "mode": "full_tenfold_oof",
        "folds": 10,
        "reuses_completed_smoke_fold1_if_compatible": True,
        "total_warm_starts": 30,
        "total_initialization_fits": 60,
        "total_initial_heads": 60,
        "total_task_fine_tunes": 60,
        "total_bnnr_fits": 10,
        "bnnr_wall_cap": None,
        "output": str(out_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=CROSS_DATASETS)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--outdir", type=Path)
    parser.add_argument("--smoke-dir", type=Path)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--smoke", action="store_true")
    scope.add_argument("--full", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    out = args.outdir or default_output_dir(args.repo_root, args.dataset, full=args.full)
    if args.plan:
        print(json.dumps(plan_payload(args.dataset, out, full=args.full), indent=2))
    elif args.preflight:
        res = (
            run_full(args.repo_root, args.dataset, out, smoke_dir=args.smoke_dir, preflight_only=True)
            if args.full else run_smoke(args.repo_root, args.dataset, out, preflight_only=True)
        )
        print(json.dumps(res, indent=2))
    elif args.report_only:
        if args.full:
            write_full_report(out)
        else:
            write_smoke_report(out)
    else:
        if args.full:
            run_full(args.repo_root, args.dataset, out, smoke_dir=args.smoke_dir)
        else:
            run_smoke(args.repo_root, args.dataset, out)


if __name__ == "__main__":
    main()
