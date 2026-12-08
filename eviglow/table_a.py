"""One repaired-runtime Fdataset Table A run: fixed recipe, full ten-fold OOF scores."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from eviglow.checkpoints import StageStore, array_fingerprint, atomic_json, file_hash
from eviglow.corrected_study import (
    PARTITIONS, _evaluate_point, _fit_stage, _input_signature, _training_sources,
    _warm_start, configurations, study_config,
)
from eviglow.gensim_check import assert_word2vec_backend
from eviglow.heads import (
    _fit_glow_head_single, compute_evidence_features, explain_pair,
    fit_additive_evidence_head, load_inference_bundle,
    predict_additive_evidence_head, predict_from_inference_bundle, save_inference_bundle,
)
from eviglow.metrics import compute_nguyen_full_matrix_metrics, evaluate_pilot_predictions
from eviglow.ontology import (
    build_ontology_ward_groups, build_shuffled_ontology_groups,
    build_similarity_cluster_groups, parse_mondo_obo, resolve_diseases_to_mondo,
)
from eviglow.provenance import (
    DEFAULT_MONDO_OBO, build_table_a_splits, collect_reproducibility_metadata,
    extract_fold_pairs, load_benchmark_dataset, resolve_drug_names_pinned,
    stratified_holdout_split, stratified_kfold_pairs,
)
from eviglow.reference import reference_graph_targets
from eviglow.sensitivity import _build_partition_structures

DEFAULT_OUTDIR = "artifacts/table_a_fdataset_sdotfix_seed2026"
OUTER_PARTITIONS = ("outer_cf_0", "outer_cf_1", "outer_cf_2", "outer_full")


def table_a_config() -> dict[str, Any]:
    cfg = copy.deepcopy(study_config())
    cfg.update(study="fdataset_Table_A_single_run_v1", protocol="Table_A_full_candidate_10fold",
               evaluation_scope="full_matrix_out_of_fold_only", n_folds=10,
               seed_schedules=[cfg["seed_schedules"][0]], n_tie_samples=10)
    cfg.pop("outer_fold_zero_based", None)
    cfg.pop("outer_fold_one_based", None)
    return cfg


def fold_seed_schedule(cfg: dict[str, Any], fold: int) -> dict[str, Any]:
    base = cfg["seed_schedules"][0]
    offset = 10000 * fold
    return {
        "seed_name": f"fold{fold + 1:02d}_{base['seed_name']}",
        "head_seed": int(base["head_seed"]) + offset,
        "stage_seeds": {
            **{name: int(value) + offset for name, value in base["stage_seeds"].items()},
            "outer_cf_0": 202621 + offset, "outer_cf_1": 202622 + offset,
            "outer_cf_2": 202623 + offset, "outer_full": 202630 + offset,
        },
    }


def _build_parts(dataset, edges, pairs, labels, folds, group_map, cfg, forbidden, *, outer=False):
    parts = _build_partition_structures(
        dataset=dataset, dis_edges=edges[0], drg_edges=edges[1],
        tune_split={"tune_train_pairs": pairs, "tune_train_labels": labels},
        tune_folds=folds, fixed_group_map=group_map, cfg=cfg,
    )
    if outer:
        parts = {name.replace("tune_", "outer_", 1): value for name, value in parts.items()}
    excluded = {tuple(p) for p in forbidden.tolist()}
    for name, part in parts.items():
        if excluded.intersection(map(tuple, part["pos_pairs"].tolist())):
            raise AssertionError(f"Held-out indication entered {name}")
        hops, landmarks, D, diag = reference_graph_targets(
            part["graph"]["walk_csr"], num_landmarks=int(cfg["n_clusters_K"]),
            walk_length=int(cfg["walk_length"]), seed=int(cfg["seed"]),
            candidate_landmarks=int(cfg["reference"]["candidate_landmarks"]),
        )
        part.update(reference_hops=hops, reference_landmarks=landmarks,
                    reference_targets={"target_groups": [np.array([v]) for v in landmarks],
                                       "D_graph": D, "diagnostics": diag})
    return parts


def _predict_outer(store, dataset, train_pairs, train_labels, query_pairs, folds,
                   stage_Z, selection, tag, seed, cfg):
    """No outer-test labels are accepted here; all head fitting uses train_labels."""
    inputs = {
        "train": _input_signature(train_pairs, train_labels),
        "queries": array_fingerprint(query_pairs),
        "embeddings": {k: array_fingerprint(v) for k, v in stage_Z.items()},
        "aggregation": selection["selected_evidence_agg"],
        "operator": selection["glow_head"]["selected_operator"],
        "C": selection["glow_head"]["selected_C"],
    }
    key = f"outer_predictions/{seed['seed_name']}/{tag}"
    cached = store.load(key, inputs)
    if cached is not None:
        arrays, record = cached
        bundle_dir = Path(record["bundle_dir"])
        if file_hash(bundle_dir / "bundle_manifest.json") != record["bundle_manifest_sha256"]:
            raise ValueError("Outer inference bundle metadata changed")
        load_inference_bundle(bundle_dir)
        return arrays, record
    agg = selection["selected_evidence_agg"]
    cross_features = np.full((len(train_pairs), 2), np.nan)
    coverage = np.zeros(len(train_pairs), dtype=np.int8)
    for k, (tr, heldout) in enumerate(folds):
        reference = train_pairs[tr][train_labels[tr] == 1]
        features = compute_evidence_features(stage_Z[f"outer_cf_{k}"], dataset.n_diseases,
                                              reference, train_pairs[heldout], aggregations=(agg,))[agg]
        cross_features[heldout, 0] = features["e_disease"]
        cross_features[heldout, 1] = features["e_drug"]
        coverage[heldout] += 1
    if not np.all(coverage == 1) or not np.isfinite(cross_features).all():
        raise AssertionError("Outer-training cross-fitting coverage is invalid")
    head = fit_additive_evidence_head(cross_features[:, 0], cross_features[:, 1], train_labels,
                                     lambda_head=float(cfg["evidence_head_lambda"]))
    if not head["converged"]:
        raise RuntimeError("Final evidence head did not converge")
    Z = stage_Z["outer_full"]
    ref = train_pairs[train_labels == 1]
    features = compute_evidence_features(Z, dataset.n_diseases, ref, query_pairs, aggregations=(agg,))[agg]
    e_logits, e_probs = predict_additive_evidence_head(head, features["e_disease"], features["e_drug"])
    glow = _fit_glow_head_single(
        Z, dataset.n_diseases, train_pairs, train_labels, query_pairs,
        operator=inputs["operator"], C=float(inputs["C"]), seed=int(seed["head_seed"]),
    )
    bundle_dir = store.root / "outer_bundles" / seed["seed_name"] / tag
    save_inference_bundle(
        bundle_dir, Z=Z, n_diseases=dataset.n_diseases,
        disease_ids=dataset.disease_ids, drug_ids=dataset.drug_ids,
        ref_pos_pairs=ref, evidence_agg=agg, evidence_head_params=head,
        glow_fitted_params=glow["fitted_params"],
        metadata={"scope": "outer_train_only", "seed_schedule": seed, "tag": tag},
    )
    restored = predict_from_inference_bundle(load_inference_bundle(bundle_dir), query_pairs)
    direct = {"evidence_logits": e_logits, "evidence_probs": e_probs,
              "glow_logits": glow["eval_logits"], "glow_probs": glow["eval_probs"]}
    parity = {name: float(np.max(np.abs(restored[name] - value))) for name, value in direct.items()}
    if max(parity.values()) >= 1e-12:
        raise AssertionError("Outer bundle reload does not reproduce inference")
    arrays = {"pairs": query_pairs, **direct}
    record = {"bundle_dir": str(bundle_dir), "bundle_manifest_sha256": file_hash(bundle_dir / "bundle_manifest.json"),
              "aggregation": agg, "evidence_head": head, "glow_operator": inputs["operator"],
              "glow_C": float(inputs["C"]), "reload_max_abs_differences": parity}
    store.save(key, inputs, arrays, record)
    return arrays, record


def assemble_oof(shape, fold_matrix, predictions):
    """Reject duplicates, gaps, wrong-fold candidates and non-finite predictions."""
    if np.asarray(fold_matrix).shape != tuple(shape):
        raise ValueError("Fold matrix shape does not match the OOF matrix")
    matrices = {name: np.full(shape, np.nan) for name in ("evidence_probs", "glow_probs")}
    coverage = np.zeros(shape, dtype=np.int8)
    seen_folds = set()
    for fold, arrays in predictions:
        if fold not in np.unique(fold_matrix):
            raise ValueError("Unknown OOF fold")
        if fold in seen_folds:
            raise ValueError("Duplicate OOF fold")
        seen_folds.add(fold)
        pairs = np.asarray(arrays["pairs"])
        if pairs.ndim != 2 or pairs.shape[1] != 2 or not np.issubdtype(pairs.dtype, np.integer):
            raise ValueError("Invalid OOF pair indices")
        if (pairs < 0).any() or (pairs[:, 0] >= shape[0]).any() or (pairs[:, 1] >= shape[1]).any():
            raise ValueError("OOF pair indices outside the matrix")
        flat = pairs[:, 0] * shape[1] + pairs[:, 1]
        expected = np.flatnonzero(fold_matrix.reshape(-1) == fold)
        if not np.array_equal(np.sort(flat), expected):
            raise ValueError("OOF fold predictions have duplicate, missing, or wrong-fold entries")
        coverage[pairs[:, 0], pairs[:, 1]] += 1
        for name, matrix in matrices.items():
            scores = np.asarray(arrays[name])
            if scores.shape != (len(pairs),) or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
                raise ValueError("Invalid OOF probability vector")
            matrix[pairs[:, 0], pairs[:, 1]] = scores
    if not np.all(coverage == 1):
        raise ValueError("OOF matrix is incomplete or entries were predicted multiple times")
    return matrices


def _explanation_examples(dataset, mapping, outer, arrays, record):
    """Select examples after inference; labels never feed into fitting or tuning."""
    y, p = outer["test_labels"], arrays["evidence_probs"]
    chosen = []
    masks = [("known_positive_high", y == 1, True), ("known_positive_low", y == 1, False),
             ("benchmark_zero_high", y == 0, True)]
    bundle = load_inference_bundle(Path(record["bundle_dir"]))
    ref = bundle["ref_pos_pairs"]
    dis_counts = np.bincount(ref[:, 0], minlength=dataset.n_diseases)
    drug_counts = np.bincount(ref[:, 1], minlength=dataset.n_drugs)
    qd, qr = arrays["pairs"].T
    empty_dis, empty_drg = drug_counts[qr] == 0, dis_counts[qd] == 0
    masks += [("both_empty", empty_dis & empty_drg, True),
              ("disease_only", ~empty_dis & empty_drg, True),
              ("drug_only", empty_dis & ~empty_drg, True),
              ("unmapped", np.array([mapping[int(d)]["status"] != "mapped" for d in qd]), True)]
    for category, mask, descending in masks:
        indexes = np.flatnonzero(mask)
        if not len(indexes):
            continue
        i = int(indexes[np.argmax(p[indexes]) if descending else np.argmin(p[indexes])])
        if i in [v[1] for v in chosen]:
            continue
        chosen.append((category, i))
    result = []
    for category, i in chosen:
        d, r = map(int, arrays["pairs"][i])
        example = explain_pair(
            bundle["Z"], dataset.n_diseases, ref, d, r, bundle["evidence_agg"], bundle["evidence_head_params"],
            disease_ids=dataset.disease_ids,
            disease_names=[v.get("mondo_name") or v["disease_id"] for v in mapping],
            drug_ids=dataset.drug_ids, drug_names=dataset.drug_names,
            disease_sim=dataset.disease_sim, drug_sim=dataset.drug_sim,
            disease_mapping_status=[v["status"] for v in mapping], mondo_ids=[v["mondo_id"] for v in mapping],
        )
        if abs(example["predicted_logit"] - arrays["evidence_logits"][i]) > 1e-9:
            raise AssertionError("Explanation does not reproduce the stored prediction")
        example.update(selection_category=category, benchmark_label=int(y[i]))
        result.append(example)
    return result


def run_table_a(repo_root: Path, out_dir: Path, *, cfg=None):
    from dataclasses import replace
    from eviglow.graph import sparsify_similarity_union_topk
    cfg = table_a_config() if cfg is None else cfg
    if len(cfg["seed_schedules"]) != 1:
        raise ValueError("This approved run has exactly one training schedule")
    if os.environ.get("PYTHONHASHSEED") in (None, "random"):
        raise ValueError("Start Python with PYTHONHASHSEED=2026")
    backend = assert_word2vec_backend()
    torch.set_num_threads(int(cfg["torch_threads"]))
    dataset = load_benchmark_dataset("Fdataset", repo_root / "data", verify_mondo=True)
    names, name_provenance = resolve_drug_names_pinned(dataset.drug_ids, repo_root / "data")
    dataset = replace(dataset, drug_names=[v["display_name"] for v in names])
    obo = parse_mondo_obo(DEFAULT_MONDO_OBO)
    mapping, _ = resolve_diseases_to_mondo("Fdataset", dataset.disease_ids, dataset.disease_names, obo)
    onto = build_ontology_ward_groups(mapping, obo, n_clusters=int(cfg["n_clusters_K"]))
    shuffled = build_shuffled_ontology_groups(onto, seed=int(cfg["seed"]))
    similar = build_similarity_cluster_groups(dataset.disease_sim, onto["mapped_disease_indices"], n_clusters=int(cfg["n_clusters_K"]))
    mapping = onto["records"]
    group_map = {"onto_glow": onto["disease_groups"], "shuffled_glow": shuffled["disease_groups"], "simcluster_glow": similar["disease_groups"]}
    splits = build_table_a_splits(dataset.didr, n_folds=int(cfg["n_folds"]), seed=int(cfg["seed"]))
    sources = {**_training_sources(repo_root), "eviglow/table_a.py": Path(__file__).read_text()}
    repro = collect_reproducibility_metadata(repo_root)
    identity = {
        "schema": 1, "config": cfg, "dataset": dataset.provenance,
        "fold_assignment": array_fingerprint(splits["fold_matrix"]), "word2vec_backend": backend,
        "groups": {k: [v.tolist() for v in values] for k, values in group_map.items()},
        "training_source_sha256": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in sources.items()},
        "package_versions": repro["package_versions"], "python_version": repro["python_version"],
        "platform": repro["platform"], "PYTHONHASHSEED": os.environ["PYTHONHASHSEED"],
        "torch_threads": torch.get_num_threads(), "drug_name_source": name_provenance,
    }
    store = StageStore(out_dir, identity, source_snapshot=sources)
    with store.exclusive(), threadpool_limits(limits=1):
        if store.load("split_manifest", {}) is None:
            store.save("split_manifest", {}, {"fold_matrix": splits["fold_matrix"]},
                       {"disease_ids": dataset.disease_ids, "drug_ids": dataset.drug_ids, "mapping": mapping})
        return _run_folds(store, dataset, splits, group_map, mapping, cfg)


def _run_folds(store, dataset, splits, group_map, mapping, cfg):
    from eviglow.graph import sparsify_similarity_union_topk
    edges = (sparsify_similarity_union_topk(dataset.disease_sim, int(cfg["sparsify_k"])),
             sparsify_similarity_union_topk(dataset.drug_sim, int(cfg["sparsify_k"])))
    predictions = {tag: [] for tag, _, _ in configurations(cfg)}
    completed = []
    t0 = time.perf_counter()
    for fold in range(int(cfg["n_folds"])):
        outer = extract_fold_pairs(dataset.didr, splits["fold_matrix"], fold)
        seed = fold_seed_schedule(cfg, fold)
        tune = stratified_holdout_split(outer["train_pairs"], outer["train_labels"], val_fraction=float(cfg["tune_val_fraction"]), seed=int(seed["head_seed"]))
        tune_folds = stratified_kfold_pairs(tune["tune_train_pairs"], tune["tune_train_labels"], n_splits=3, seed=int(seed["head_seed"]))
        outer_folds = stratified_kfold_pairs(outer["train_pairs"], outer["train_labels"], n_splits=3, seed=int(seed["head_seed"]))
        tuning_parts = _build_parts(dataset, edges, tune["tune_train_pairs"], tune["tune_train_labels"], tune_folds, group_map, cfg,
                                    np.vstack((outer["test_pairs"], tune["tune_val_pairs"])))
        full_parts = _build_parts(dataset, edges, outer["train_pairs"], outer["train_labels"], outer_folds, group_map, cfg,
                                  outer["test_pairs"], outer=True)
        part_map = {**tuning_parts, **full_parts}
        warm_cache = {False: {}, True: {}}
        for tag, encoder, lam in configurations(cfg):
            reference = encoder == "original_glow_sequential"
            stage_Z, infos = {}, {}
            for part_name in PARTITIONS + OUTER_PARTITIONS:
                if part_name not in warm_cache[reference]:
                    warm_cache[reference][part_name] = _warm_start(store, part_map[part_name], part_name, seed, cfg, reference=reference)
                stage_Z[part_name], infos[part_name] = _fit_stage(store, part_map[part_name], warm_cache[reference][part_name], part_name, seed, cfg, tag, encoder, lam)
                if part_name == "tune_full":
                    # Freeze choices before producing any outer-training cross-fitted features.
                    selection = _evaluate_point(
                        store, stage_Z=stage_Z, stage_infos=infos, tag=tag, encoder=encoder, lam=lam,
                        seed=seed, dataset=dataset, split=tune, folds=tune_folds, cfg=cfg,
                    )
            arrays, record = _predict_outer(
                store, dataset, outer["train_pairs"], outer["train_labels"], outer["test_pairs"], outer_folds,
                {k: stage_Z[k] for k in OUTER_PARTITIONS}, selection, tag, seed, cfg,
            )
            predictions[tag].append((fold, arrays))
            completed.append({"fold": fold + 1, "encoder": encoder, "tag": tag, "selection": selection,
                              "outer_bundle": record})
            atomic_json(store.root / "progress.json", {"complete": False, "run_id": store.run_id, "completed": completed,
                                                         "last_invocation_wall_s": time.perf_counter() - t0})
            if encoder == "onto_glow":
                examples = _explanation_examples(dataset, mapping, outer, arrays, record)
                atomic_json(store.root / "explanations" / f"fold{fold+1:02d}.json", examples)
            print(f"[Table A] fold {fold + 1}/{cfg['n_folds']} {encoder}: held-out predictions saved", flush=True)
    results = []
    all_pairs = np.column_stack(np.unravel_index(np.arange(dataset.didr.size), dataset.didr.shape))
    for tag, encoder, lam in configurations(cfg):
        matrices = assemble_oof(dataset.didr.shape, splits["fold_matrix"], predictions[tag])
        metrics = {}
        for head, name in (("evidence", "evidence_probs"), ("glow", "glow_probs")):
            matrix = matrices[name]
            metrics[head] = {
                **compute_nguyen_full_matrix_metrics(dataset.didr, matrix),
                "secondary_diagnostics": evaluate_pilot_predictions(
                    all_pairs, dataset.didr.reshape(-1), matrix.reshape(-1), dataset.n_diseases,
                    n_tie_samples=int(cfg["n_tie_samples"]), seed=int(cfg["seed"]),
                ),
            }
        record = {"tag": tag, "encoder": encoder, "lambda_struct": lam, "metrics": metrics}
        if store.load(f"full_oof/{tag}", {}) is None:
            store.save(f"full_oof/{tag}", {}, matrices, record)
        results.append(record)
    ontology = next(r for r in results if r["encoder"] == "onto_glow")
    gap = ontology["metrics"]["evidence"]["nguyen_aupr"] - ontology["metrics"]["glow"]["nguyen_aupr"]
    payload = {
        "complete": True, "run_id": store.run_id, "config": cfg, "results": results,
        "entries": int(dataset.didr.size), "outer_folds": int(cfg["n_folds"]),
        "Table_A_head_gap": {"evidence_minus_glow_nguyen_aupr": gap, "within_0_02": bool(gap >= -.02), "is_significance_test": False},
        "Fdataset_is_development_data": True, "repeated_cv_runs": 1,
        "last_invocation_wall_s": time.perf_counter() - t0,
    }
    atomic_json(store.root / "results.json", payload)
    atomic_json(store.root / "progress.json", {"complete": True, "run_id": store.run_id, "completed": completed})
    from eviglow.table_a_report import write_table_a_report
    write_table_a_report(store.root)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--outdir", type=Path)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    out = args.outdir or args.repo_root / DEFAULT_OUTDIR
    if args.report_only:
        from eviglow.table_a_report import write_table_a_report
        write_table_a_report(out)
    elif args.plan:
        cfg = table_a_config()
        print(json.dumps({"dataset": "Fdataset", "output": str(out), "folds": cfg["n_folds"],
                          "training_schedules": 1, "encoders": configurations(cfg),
                          "encoder_fits": cfg["n_folds"] * 8 * len(configurations(cfg)),
                          "recipe": "lambda 5 for adapted encoders; separate walk-only and sequential references",
                          "primary_metric": "Nguyen ranking AUPR on complete full-matrix OOF predictions",
                          "additional_datasets": [], "Table_B": False}, indent=2))
    else:
        run_table_a(args.repo_root, out)


if __name__ == "__main__":
    main()
