"""One fixed, two-seed semantic-objective screen. Never predicts outer-test pairs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from eviglow.availability_head import explain_availability_pair, fit_head, predict_head
from eviglow.availability_study import _metrics, _strata, frozen_features
from eviglow.checkpoints import StageStore, array_fingerprint, atomic_json, file_hash
from eviglow.gensim_check import assert_word2vec_backend
from eviglow.graph import build_training_graph, compute_group_distance_targets, sparsify_similarity_union_topk
from eviglow.heads import compute_evidence_features
from eviglow.ontology import parse_mondo_obo, resolve_diseases_to_mondo
from eviglow.provenance import (
    DEFAULT_MONDO_OBO, build_table_a_splits, collect_reproducibility_metadata,
    extract_fold_pairs, load_benchmark_dataset, stratified_holdout_split,
    stratified_kfold_pairs, verify_mondo_obo,
)
from eviglow.semantic_encoder import build_semantic_targets, semantic_loss, train_semantic_encoder

PARENT = "artifacts/corrected_fdataset_fold1_sdotfix"
BASELINES = "artifacts/availability_head_development"
OUTPUT = "artifacts/semantic_objective_development"
PARTS = ("tune_cf_0", "tune_cf_1", "tune_cf_2", "tune_full")
CONTROLS = ("shared_walk_only_lambda0", "onto_glow_lambda5", "shuffled_glow_lambda5", "adapted_landmark_glow_lambda5")


def _read(path):
    return json.loads(Path(path).read_text())


def _load(store, key):
    marker = _read(store.root / "stages" / key / "stage.json")
    return store.load(key, marker["inputs"]), marker["inputs"]


def partition_references(split, folds):
    pairs, labels = split["tune_train_pairs"], split["tune_train_labels"]
    refs = {f"tune_cf_{k}": pairs[tr][labels[tr] == 1] for k, (tr, _) in enumerate(folds)}
    refs["tune_full"] = pairs[labels == 1]
    forbidden = {tuple(p) for p in split["tune_val_pairs"]}
    if any(forbidden.intersection(map(tuple, ref)) for ref in refs.values()):
        raise AssertionError("Validation query reached encoder training references")
    return refs


def preflight_fits(parent, data, refs, cfg, targets):
    """Verify every warm start/partition before starting any expensive work."""
    de = sparsify_similarity_union_topk(data.disease_sim, k=int(cfg["sparsify_k"]))
    re = sparsify_similarity_union_topk(data.drug_sim, k=int(cfg["sparsify_k"]))
    graphs = {name: build_training_graph(data.n_diseases, data.n_drugs, ref, de, re,
                                       eps_min=float(cfg["eps_min_weight"])) for name, ref in refs.items()}
    prepared = {}
    for seed in cfg["seed_schedules"]:
        for name in PARTS:
            graph = graphs[name]
            (old, info), old_inputs = _load(parent, f"fits/{seed['seed_name']}/onto_glow_lambda5/{name}")
            signature = array_fingerprint(refs[name])
            if info["training_positives_signature"] != signature or old_inputs["training_positives"] != signature:
                raise ValueError("Parent training reference partition differs")
            if not np.array_equal(np.sort(np.concatenate(old_inputs["groups"])), targets["mapped_indices"]):
                raise ValueError("MONDO mapped population differs from parent ontology groups")
            D, _ = compute_group_distance_targets(graph["dist_csr"], [np.array(g) for g in old_inputs["groups"]],
                                                   unreach_penalty=float(cfg["unreach_penalty"]))
            if array_fingerprint(D) != old_inputs["distances"]:
                raise ValueError("Training graph targets differ from the parent")
            (ws, _), inputs = _load(parent, f"warm_starts/{seed['seed_name']}/weighted/{name}")
            walk = graph["walk_csr"]
            expected = {"stage_seed": int(seed["stage_seeds"][name]), "reference": False,
                        "graph_indptr": array_fingerprint(walk.indptr), "graph_indices": array_fingerprint(walk.indices),
                        "graph_weights": array_fingerprint(walk.data)}
            if inputs != expected or {k: array_fingerprint(v) for k, v in ws.items()} != old_inputs["warm_start"]:
                raise ValueError("Cached warm start does not match exact training graph")
            prepared[(seed["seed_name"], name)] = (f"warm_starts/{seed['seed_name']}/weighted/{name}", old_inputs["groups"], D)
    return prepared


def candidate_features(stage_Z, data, split, folds, refs):
    pairs = split["tune_train_pairs"]
    oof = {"e_disease": np.full(len(pairs), np.nan), "e_drug": np.full(len(pairs), np.nan),
           "empty_disease": np.ones(len(pairs), bool), "empty_drug": np.ones(len(pairs), bool)}
    seen = np.zeros(len(pairs), np.int8)
    for k, (_, heldout) in enumerate(folds):
        name = f"tune_cf_{k}"
        features = compute_evidence_features(stage_Z[name], data.n_diseases, refs[name], pairs[heldout], aggregations=("top3",))["top3"]
        for key in oof:
            oof[key][heldout] = features[key]
        seen[heldout] += 1
    if not np.all(seen == 1) or not np.isfinite(oof["e_disease"]).all() or not np.isfinite(oof["e_drug"]).all():
        raise AssertionError("Candidate head features are not exactly cross-fitted")
    val = compute_evidence_features(stage_Z["tune_full"], data.n_diseases, refs["tune_full"],
                                    split["tune_val_pairs"], aggregations=("top3",))["top3"]
    return oof, val


def validation_metrics(data, split, probs, features):
    pairs, labels = split["tune_val_pairs"], split["tune_val_labels"]
    metrics = _metrics(pairs, labels, probs, data.n_diseases, probabilities=True)
    degree = np.bincount(split["tune_train_pairs"][split["tune_train_labels"] == 1, 0], minlength=data.n_diseases)
    masks = {"all": np.ones(data.n_diseases, bool), "training_degree_0": degree == 0,
             "training_degree_1": degree == 1, "training_degree_2_5": (degree >= 2) & (degree <= 5),
             "training_degree_6_plus": degree >= 6}
    retrieval = {}
    for name, mask in masks.items():
        ap, recall, p1 = [], [], []
        for d in np.flatnonzero(mask):
            ix = np.flatnonzero(pairs[:, 0] == d)
            ix = ix[np.argsort(pairs[ix, 1], kind="stable")]
            if len(ix) == 0 or labels[ix].sum() == 0:
                continue
            ranked = labels[ix[np.argsort(-probs[ix], kind="stable")]]
            ap.append(average_precision_score(labels[ix], probs[ix]))
            recall.append(ranked[:10].sum()/ranked.sum())
            p1.append(ranked[0])
        retrieval[name] = {"eligible_diseases_with_validation_positives": len(ap),
                           "macro_ap": float(np.mean(ap)) if ap else None,
                           "macro_recall_at_10": float(np.mean(recall)) if recall else None,
                           "precision_at_1": float(np.mean(p1)) if p1 else None}
    return {"metrics": metrics, "heldout_candidates_only_retrieval": retrieval,
            "availability_strata": _strata(labels, probs, features)}


def run_comparison(store, parent, baselines, old_results, data, split, folds, cfg, targets, prepared):
    start = time.perf_counter()
    refs = partition_references(split, folds)
    records = []
    target_sig = {k: array_fingerprint(targets[k]) for k in ("mapped_indices", "similarity")}
    for seed in cfg["seed_schedules"]:
        for tag in (*CONTROLS, "direct_mondo_cosine"):
            key = f"evaluations/{seed['seed_name']}/{tag}"
            inputs = {"seed": seed, "tag": tag}
            saved = store.load(key, inputs)
            if saved is not None:
                records.append(saved[1])
                continue
            if tag in CONTROLS:
                point = next(r for r in old_results["records"] if r["seed_name"] == seed["seed_name"] and r["tag"] == tag)
                (arrays_base, base), _ = _load(baselines, f"head_comparisons/{seed['seed_name']}/{tag}")
                np.testing.assert_array_equal(arrays_base["validation_labels"], split["tune_val_labels"])
                _, val, _ = frozen_features(parent, point, data, split, folds)
                head = base["modes"]["available_rescaled"]["head"]
                logits, probs = predict_head(head, val)
                error = float(np.max(abs(logits - arrays_base["available_rescaled_logits"])))
                if error > 1e-10:
                    raise AssertionError("Cached R1a control reproduction failed")
                encoder_info = {"encoder_fits": 0, "baseline_logit_max_error": error}
                full_Z = _load(parent, f"fits/{seed['seed_name']}/{tag}/tune_full")[0][0]["Z"]
            else:
                stage_Z, infos = {}, {}
                for name in PARTS:
                    fit_inputs = {"seed": int(seed["stage_seeds"][name]), "training_positives": array_fingerprint(refs[name]),
                                  "semantic_targets": target_sig}
                    fit_key = f"fits/{seed['seed_name']}/{name}"
                    fit = store.load(fit_key, fit_inputs)
                    if fit is None:
                        ws, groups, D = prepared[(seed["seed_name"], name)]
                        if isinstance(ws, str):
                            ws = _load(parent, ws)[0][0]
                        arrays, info = train_semantic_encoder(ws, targets, groups, D, cfg=cfg,
                                                             seed=fit_inputs["seed"], reference_weight=5.)
                        info["training_positives_signature"] = fit_inputs["training_positives"]
                        store.save(fit_key, fit_inputs, arrays, info)
                        fit = (arrays, info)
                        print(f"[semantic] committed {seed['seed_name']}/{name}", flush=True)
                    stage_Z[name], infos[name] = fit[0]["Z"], fit[1]
                oof, val = candidate_features(stage_Z, data, split, folds, refs)
                head = fit_head(oof, split["tune_train_labels"], "available_rescaled", lambda_head=float(cfg["evidence_head_lambda"]))
                logits, probs = predict_head(head, val)
                encoder_info = {"encoder_fits": 4, "fits": infos}
                full_Z = stage_Z["tune_full"]
                # Deterministic query selection uses availability only, never y or p.
                examples = []
                for missing_d, missing_r in ((False, False), (False, True), (True, False), (True, True)):
                    choices = np.flatnonzero((val["empty_disease"] == missing_d) & (val["empty_drug"] == missing_r))
                    if not len(choices):
                        continue
                    ix = int(choices[0]); d, r = split["tune_val_pairs"][ix]
                    example = explain_availability_pair(
                        stage_Z["tune_full"], data.n_diseases, refs["tune_full"], int(d), int(r), "top3", head,
                        mode="available_rescaled", disease_ids=data.disease_ids, disease_names=data.disease_names,
                        drug_ids=data.drug_ids, drug_names=data.drug_names, disease_sim=data.disease_sim,
                        drug_sim=data.drug_sim, disease_mapping_status=[r["status"] for r in targets["records"]],
                        mondo_ids=[r["mondo_id"] for r in targets["records"]])
                    if abs(example["predicted_logit"] - logits[ix]) > 1e-9:
                        raise AssertionError("Semantic candidate explanation/inference mismatch")
                    examples.append(example)
                atomic_json(store.root / "explanations" / f"{seed['seed_name']}.json", examples)
            encoder_info["mapped_pair_cosine_mse_to_MONDO"] = float(semantic_loss(
                torch.tensor(full_Z, dtype=torch.float32), torch.tensor(targets["mapped_indices"], dtype=torch.long),
                torch.tensor(targets["similarity"], dtype=torch.float32)))
            record = {"seed": seed["seed_name"], "tag": tag, "head": head, "encoder_info": encoder_info,
                      **validation_metrics(data, split, probs, val)}
            arrays = {"validation_pairs": split["tune_val_pairs"], "validation_labels": split["tune_val_labels"],
                      "logits": logits, "probs": probs, "e_disease": val["e_disease"], "e_drug": val["e_drug"],
                      "empty_disease": val["empty_disease"].astype(np.uint8), "empty_drug": val["empty_drug"].astype(np.uint8)}
            store.save(key, inputs, arrays, record)
            records.append(record)
            atomic_json(store.root / "progress.json", {"complete": False, "records": records})
    result = {"run_id": store.run_id, "complete": True, "scope": "exposed_development_validation_only_no_outer_predictions",
              "encoder_fits_planned": 4*len(cfg["seed_schedules"]), "new_head_fits_planned": len(cfg["seed_schedules"]),
              "word2vec_fits": 0, "outer_test_predictions": 0,
              "selection_metric": "partial_ranking_aupr_not_full_Table_A", "records": records,
              "last_invocation_wall_s": time.perf_counter()-start}
    atomic_json(store.root / "results.json", result)
    atomic_json(store.root / "progress.json", {"complete": True, "records": records})
    return result


def run_study(repo_root, out_dir, *, preflight_only=False):
    parent_root, base_root = repo_root / PARENT, repo_root / BASELINES
    manifest, baseline_manifest = (_read(p / "run_manifest.json") for p in (parent_root, base_root))
    old, baseline_results = (_read(p / "results.json") for p in (parent_root, base_root))
    if not old["complete"] or not baseline_results["complete"]:
        raise ValueError("Completed parent and cached R1a controls required")
    backend = assert_word2vec_backend()
    if (backend != manifest["identity"]["word2vec_backend"]
            or baseline_manifest["identity"]["parent_run_id"] != manifest["run_id"]):
        raise ValueError("Repaired parent/backend identity mismatch")
    for name, digest in manifest["identity"]["training_source_sha256"].items():
        # metrics.py gained input validation after encoder training. It does not
        # produce embeddings; require its exact later R1a source below instead.
        # All scores here are recomputed, rather than reusing old metric values.
        if name == "eviglow/metrics.py":
            continue
        if name.startswith("eviglow/") and file_hash(repo_root / name) != digest:
            raise ValueError(f"Frozen parent implementation changed: {name}")
    for name, digest in baseline_manifest["identity"]["sources"].items():
        if file_hash(repo_root / "eviglow" / name) != digest:
            raise ValueError(f"Frozen R1a implementation changed: {name}")
    cfg = old["config"]
    if len(cfg["seed_schedules"]) != 2 or cfg["inner_cv_folds"] != 3 or cfg["outer_fold_zero_based"] != 0:
        raise ValueError("Only the fixed two-seed Fold-1 screen is supported")
    data = load_benchmark_dataset("Fdataset", repo_root / "data")
    if data.provenance["sha256"] != manifest["identity"]["dataset"]["sha256"]:
        raise ValueError("Dataset differs from repaired parent")
    ontology = verify_mondo_obo()
    obo = parse_mondo_obo(DEFAULT_MONDO_OBO)
    mapping, _ = resolve_diseases_to_mondo("Fdataset", data.disease_ids, data.disease_names, obo)
    targets = build_semantic_targets(mapping, obo)
    targets["records"] = mapping
    split_info = build_table_a_splits(data.didr, n_folds=int(cfg["n_folds"]), seed=int(cfg["seed"]))
    outer = extract_fold_pairs(data.didr, split_info["fold_matrix"], int(cfg["outer_fold_zero_based"]))
    split = stratified_holdout_split(outer["train_pairs"], outer["train_labels"], val_fraction=float(cfg["tune_val_fraction"]), seed=int(cfg["seed"]))
    for key, alias in (("tune_train", "tune_train"), ("tune_val", "tune_val")):
        value = array_fingerprint(np.column_stack((split[key+"_pairs"], split[key+"_labels"])).astype(np.int64))
        if value != manifest["identity"][alias]:
            raise ValueError("Development split differs from repaired parent")
    folds = stratified_kfold_pairs(split["tune_train_pairs"], split["tune_train_labels"], n_splits=3, seed=int(cfg["seed"]))
    fold_sig = [{"train": array_fingerprint(tr), "heldout": array_fingerprint(va)} for tr, va in folds]
    if fold_sig != manifest["identity"]["cross_fitting"]:
        raise ValueError("Cross-fitting differs from repaired parent")
    for key, value in split.items():
        if array_fingerprint(value) != baseline_manifest["identity"]["partitions"][key]:
            raise ValueError("Cached R1a split differs")
    parent, baseline = StageStore(parent_root, manifest["identity"]), StageStore(base_root, baseline_manifest["identity"])
    torch.set_num_threads(1)
    refs = partition_references(split, folds)
    # Verify every candidate input and every reused control before any new fit.
    # Keep only checkpoint keys, groups and small distance matrices in prepared;
    # SGNS warm-start arrays are reloaded one fit at a time to bound memory.
    with threadpool_limits(limits=1):
        prepared = preflight_fits(parent, data, refs, cfg, targets)
        errors = []
        for seed in cfg["seed_schedules"]:
            for tag in CONTROLS:
                point = next(r for r in old["records"] if r["seed_name"] == seed["seed_name"] and r["tag"] == tag)
                (arrays, record), _ = _load(baseline, f"head_comparisons/{seed['seed_name']}/{tag}")
                np.testing.assert_array_equal(arrays["validation_labels"], split["tune_val_labels"])
                _, val, _ = frozen_features(parent, point, data, split, folds)
                logits, probs = predict_head(record["modes"]["available_rescaled"]["head"], val)
                error = float(np.max(abs(logits-arrays["available_rescaled_logits"])))
                if error > 1e-10 or not np.allclose(probs, arrays["available_rescaled_probs"], atol=1e-12, rtol=0):
                    raise AssertionError("R1a control prediction reproduction failed before fitting")
                errors.append(error)
    if preflight_only:
        return {"preflight_passed": True, "encoder_fits": 0, "head_fits": 0, "word2vec_fits": 0,
                "output_directory_created": False, "verified_candidate_fit_inputs": len(prepared),
                "verified_R1a_controls": len(errors), "baseline_logit_max_error": max(errors),
                "semantic_targets": {k: v for k, v in targets["metadata"].items()
                                     if k not in ("concept_order", "ancestor_vocabulary")},
                "unique_concepts": len(targets["metadata"]["concept_order"]),
                "ancestor_features": len(targets["metadata"]["ancestor_vocabulary"]),
                "validation_pairs": len(split["tune_val_labels"]),
                "validation_positives": int(split["tune_val_labels"].sum())}
    sources = {f"eviglow/{n}.py": (repo_root / "eviglow" / f"{n}.py").read_text() for n in (
        "semantic_encoder", "semantic_study", "encoder", "ontology", "graph", "heads", "availability_head",
        "availability_study", "checkpoints", "metrics", "provenance", "gensim_check")}
    repro = collect_reproducibility_metadata(repo_root)
    identity = {"study": "fixed_direct_MONDO_cosine_screen_v1", "config": cfg,
                "parent_run": manifest["run_id"], "baseline_run": baseline_manifest["run_id"],
                "parent_manifest_sha256": file_hash(parent_root / "run_manifest.json"),
                "baseline_manifest_sha256": file_hash(base_root / "run_manifest.json"),
                "backend": backend, "ontology": ontology, "package_versions": repro["package_versions"],
                "sources": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in sources.items()},
                "target_signatures": {k: array_fingerprint(targets[k]) for k in ("mapped_indices", "similarity")},
                "aggregation": "fixed_top3", "head": "R1a_available_rescaled",
                "scale": "initial_training_only_gradient_norm_match_to_old_KL_weight5"}
    store = StageStore(out_dir, identity, source_snapshot=sources)
    with store.exclusive(), threadpool_limits(limits=1):
        if store.load("semantic_targets", {}) is None:
            store.save("semantic_targets", {}, {k: targets[k] for k in ("mapped_indices", "similarity", "concept_features", "idf")},
                       {"ontology": ontology, "mapping": mapping, **targets["metadata"]})
        result = run_comparison(store, parent, baseline, old, data, split, folds, cfg, targets, prepared)
    from eviglow.semantic_report import write_report
    write_report(store.root)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--outdir", type=Path)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--preflight", action="store_true", help="Verify real cached inputs and controls without fitting or creating output")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    out = args.outdir or args.repo_root / OUTPUT
    if args.plan:
        print(json.dumps({"output": str(out), "scope": "existing_Fold1_TuneTrain_to_TuneVal_only",
                          "new_encoder_fits": 8, "new_logistic_head_fits": 2, "new_word2vec_fits": 0,
                          "cached_control_encoders": list(CONTROLS), "training_seeds": 2,
                          "outer_test_predictions": 0, "aggregation": "fixed_top3_R1a",
                          "loss": "SGNS_plus_MONDO_pair_cosine_MSE_replaces_group_KL",
                          "scale": "fixed_per_fit_initial_gradient_norm_match_to_KL_weight5",
                          "selection_metric": "partial_ranking_aupr_NOT_full_TableA", "hyperparameter_search": False}, indent=2))
    elif args.preflight:
        print(json.dumps(run_study(args.repo_root, out, preflight_only=True), indent=2))
    elif args.report_only:
        from eviglow.semantic_report import write_report
        write_report(out)
    else:
        run_study(args.repo_root, out)


if __name__ == "__main__":
    main()
