"""R1a development validation using frozen repaired pilot embeddings; zero encoder fits."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from eviglow.availability_head import MODES, fit_head, predict_head
from eviglow.checkpoints import StageStore, array_fingerprint, atomic_json, file_hash
from eviglow.gensim_check import assert_word2vec_backend
from eviglow.heads import compute_evidence_features, load_inference_bundle, predict_from_inference_bundle
from eviglow.metrics import compute_heldout_nguyen_diagnostic
from eviglow.provenance import (
    build_table_a_splits, collect_reproducibility_metadata, extract_fold_pairs,
    load_benchmark_dataset, stratified_holdout_split, stratified_kfold_pairs,
)

PARENT = "artifacts/corrected_fdataset_fold1_sdotfix"
OUTPUT = "artifacts/availability_head_development"


def _metrics(pairs, labels, scores, n_diseases, *, probabilities):
    out = {
        "validation_pooled_ap": float(average_precision_score(labels, scores)),
        "validation_pooled_auroc": float(roc_auc_score(labels, scores)),
        "partial_ranking_aupr": compute_heldout_nguyen_diagnostic(pairs, labels, scores, n_diseases)["diag_nguyen_heldout_aupr"],
    }
    if probabilities:
        out.update(brier=float(brier_score_loss(labels, scores)), log_loss=float(log_loss(labels, scores, labels=[0, 1])))
    return out


def _strata(labels, probs, features):
    d, r = features["empty_disease"], features["empty_drug"]
    masks = {"BOTH_ACTIVE": ~d & ~r, "DISEASE_ONLY": ~d & r, "DRUG_ONLY": d & ~r, "INSUFFICIENT_EVIDENCE": d & r}
    result = {}
    for name, mask in masks.items():
        y, p = labels[mask], probs[mask]
        result[name] = {
            "pairs": int(mask.sum()), "positives": int(y.sum()),
            "mean_probability": float(p.mean()) if len(p) else None,
            "mean_probability_positive": float(p[y == 1].mean()) if (y == 1).any() else None,
            "mean_probability_negative": float(p[y == 0].mean()) if (y == 0).any() else None,
            "brier": float(brier_score_loss(y, p)) if len(y) else None,
        }
    return result


def frozen_features(parent, point, dataset, split, folds):
    """Verify training references before reading each cached, fold-isolated Z."""
    pairs, labels = split["tune_train_pairs"], split["tune_train_labels"]
    oof = {"e_disease": np.full(len(pairs), np.nan), "e_drug": np.full(len(pairs), np.nan),
           "empty_disease": np.ones(len(pairs), dtype=bool), "empty_drug": np.ones(len(pairs), dtype=bool)}
    coverage = np.zeros(len(pairs), dtype=np.int8)
    signatures = {}
    full_Z = None
    for k, name in enumerate(("tune_cf_0", "tune_cf_1", "tune_cf_2", "tune_full")):
        key = f"fits/{point['seed_name']}/{point['tag']}/{name}"
        marker = json.loads((parent.root / "stages" / key / "stage.json").read_text())
        arrays, info = parent.load(key, marker["inputs"])
        if name == "tune_full":
            ref = pairs[labels == 1]
        else:
            tr, heldout = folds[k]
            ref = pairs[tr][labels[tr] == 1]
        if info["training_positives_signature"] != array_fingerprint(ref):
            raise ValueError(f"Cached encoder reference partition mismatch: {key}")
        signatures[name] = array_fingerprint(arrays["Z"])
        if name == "tune_full":
            full_Z = arrays["Z"]
        else:
            features = compute_evidence_features(arrays["Z"], dataset.n_diseases, ref, pairs[heldout], aggregations=("top3",))["top3"]
            for field in oof:
                oof[field][heldout] = features[field]
            coverage[heldout] += 1
    if not np.all(coverage == 1) or not np.isfinite(oof["e_disease"]).all() or not np.isfinite(oof["e_drug"]).all():
        raise AssertionError("Decoder training features lack exact cross-fitted coverage")
    val = compute_evidence_features(full_Z, dataset.n_diseases, pairs[labels == 1], split["tune_val_pairs"], aggregations=("top3",))["top3"]
    return oof, val, signatures


def run_study(repo_root, out_dir):
    t0 = time.perf_counter()
    parent_root = repo_root / PARENT
    manifest = json.loads((parent_root / "run_manifest.json").read_text())
    old_results = json.loads((parent_root / "results.json").read_text())
    if not old_results["complete"]:
        raise ValueError("Parent repaired pilot is not complete")
    backend = assert_word2vec_backend()
    if backend != manifest["identity"]["word2vec_backend"]:
        raise ValueError("Backend differs from the verified frozen-embedding parent")
    if file_hash(repo_root / "eviglow/heads.py") != manifest["identity"]["training_source_sha256"]["eviglow/heads.py"]:
        raise ValueError("Original feature/head implementation changed since the parent run")
    parent = StageStore(parent_root, manifest["identity"])
    data = load_benchmark_dataset("Fdataset", repo_root / "data")
    cfg = old_results["config"]
    if data.provenance["sha256"] != manifest["identity"]["dataset"]["sha256"]:
        raise ValueError("Dataset differs from the parent")
    partition = build_table_a_splits(data.didr, n_folds=int(cfg["n_folds"]), seed=int(cfg["seed"]))
    outer = extract_fold_pairs(data.didr, partition["fold_matrix"], int(cfg["outer_fold_zero_based"]))
    split = stratified_holdout_split(outer["train_pairs"], outer["train_labels"], val_fraction=float(cfg["tune_val_fraction"]), seed=int(cfg["seed"]))
    folds = stratified_kfold_pairs(split["tune_train_pairs"], split["tune_train_labels"], n_splits=3, seed=int(cfg["seed"]))
    sources = {name: (repo_root / "eviglow" / name).read_text() for name in ("availability_head.py", "availability_study.py", "heads.py", "checkpoints.py", "metrics.py", "provenance.py")}
    repro = collect_reproducibility_metadata(repo_root)
    identity = {
        "study": "R1a_frozen_embeddings_training_validation_only", "parent_run_id": manifest["run_id"],
        "parent_manifest_sha256": file_hash(parent_root / "run_manifest.json"),
        "sources": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in sources.items()},
        "backend": backend, "package_versions": repro["package_versions"], "aggregation": "top3",
        "lambda_head": float(cfg["evidence_head_lambda"]),
        "partitions": {k: array_fingerprint(v) for k, v in split.items()},
    }
    store = StageStore(out_dir, identity, source_snapshot=sources)
    records = []
    with store.exclusive(), threadpool_limits(limits=1):
        for point in old_results["records"]:
            if point["selected_evidence_agg"] != "top3":
                raise ValueError("This controlled study requires the parent's fixed top3 aggregation")
            key = f"head_comparisons/{point['seed_name']}/{point['tag']}"
            inputs = {"parent": manifest["run_id"], "seed": point["seed_name"], "tag": point["tag"]}
            cached = store.load(key, inputs)
            if cached is not None:
                record = cached[1]
            else:
                oof, val, signatures = frozen_features(parent, point, data, split, folds)
                record = {"encoder": point["encoder"], "seed": point["seed_name"], "tag": point["tag"], "embedding_signatures": signatures, "modes": {}}
                arrays = {}
                for mode in MODES:
                    head = fit_head(oof, split["tune_train_labels"], mode, lambda_head=float(cfg["evidence_head_lambda"]))
                    logits, probs = predict_head(head, val)
                    record["modes"][mode] = {"head": head,
                        "metrics": _metrics(split["tune_val_pairs"], split["tune_val_labels"], probs, data.n_diseases, probabilities=True),
                        "strata": _strata(split["tune_val_labels"], probs, val)}
                    arrays[mode + "_logits"], arrays[mode + "_probs"] = logits, probs
                baseline = predict_from_inference_bundle(load_inference_bundle(Path(point["bundle_parity"]["bundle_dir"])), split["tune_val_pairs"])
                error = float(np.max(np.abs(baseline["evidence_logits"] - arrays["sum_logits"])))
                if error > 1e-8:
                    raise AssertionError(f"Original head reproduction failed: {error}")
                record["baseline_logit_max_error"] = error
                active = (~val["empty_disease"]).astype(int) + (~val["empty_drug"]).astype(int)
                raw = np.divide(val["e_disease"] + val["e_drug"], active, out=np.zeros(len(active)), where=active > 0)
                record["unfitted_equal_active_mean_ranking_control"] = _metrics(split["tune_val_pairs"], split["tune_val_labels"], raw, data.n_diseases, probabilities=False)
                arrays.update(validation_labels=split["tune_val_labels"], raw_equal_active_score=raw,
                              empty_disease=val["empty_disease"].astype(np.uint8), empty_drug=val["empty_drug"].astype(np.uint8))
                store.save(key, inputs, arrays, record)
            records.append(record)
            atomic_json(store.root / "results.json", {"run_id": store.run_id, "complete": len(records) == len(old_results["records"]),
                "scope": "development_validation_only__zero_encoder_fits__zero_outer_test_predictions",
                "validation_pairs": len(split["tune_val_pairs"]), "validation_positives": int(split["tune_val_labels"].sum()),
                "last_invocation_wall_s": time.perf_counter() - t0, "records": records})
            print(f"[R1a] {point['seed_name']} {point['encoder']}: decoder comparison saved", flush=True)
    from eviglow.availability_report import write_report
    write_report(store.root)
    return json.loads((store.root / "results.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--outdir", type=Path)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    out = args.outdir or args.repo_root / OUTPUT
    if args.plan:
        print(json.dumps({"scope": "Fold-1 Tune_Train -> Tune_Val", "parent": PARENT, "output": str(out),
                          "encoders": 6, "training_seeds": 2, "decoder_fits": 24, "encoder_fits": 0,
                          "outer_test_predictions": 0, "aggregation": "fixed top3", "variants": MODES}, indent=2))
    elif args.report_only:
        from eviglow.availability_report import write_report
        write_report(out)
    else:
        run_study(args.repo_root, out)


if __name__ == "__main__":
    main()
