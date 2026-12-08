"""Fixed matched ten-fold BNNR comparison, reusing the verified smoke fold."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_info, threadpool_limits

from eviglow.bnnr import SETTINGS, complete
from eviglow.bnnr_smoke import (
    CONTROL_TAGS, CONTROLS, SOURCE_PINS, WALL_BUDGET_SECONDS,
    _load, _read, load_inputs, prepare_fold,
)
from eviglow.checkpoints import StageStore, array_fingerprint, atomic_json, file_hash
from eviglow.metrics import compute_nguyen_full_matrix_metrics
from eviglow.provenance import collect_reproducibility_metadata, extract_fold_pairs

SMOKE = "artifacts/bnnr_fdataset_fold1_smoke"
OUTPUT = "artifacts/bnnr_fdataset_matched_full_oof"


def full_ranking_metrics(labels, scores):
    result = compute_nguyen_full_matrix_metrics(labels, scores)
    order = np.argsort(-scores, axis=1, kind="stable")
    ranked = np.take_along_axis(labels, order, axis=1)
    total = labels.sum(axis=1)
    if not np.all(total > 0):
        raise ValueError("Per-disease diagnostics require positive diseases")
    result.update(pooled_ap=float(average_precision_score(labels.ravel(), scores.ravel())),
                  pooled_auroc=float(roc_auc_score(labels.ravel(), scores.ravel())),
                  macro_disease_ap=float(np.mean([average_precision_score(y, s) for y, s in zip(labels, scores)])))
    retrieval = {}
    for k in (1, 5, 10, 20):
        cutoff = min(k, labels.shape[1]); hits = ranked[:, :cutoff].sum(axis=1)
        retrieval[str(k)] = {"precision": float(hits.mean()/cutoff),
                             "macro_recall": float((hits/total).mean()),
                             "micro_recall": float(hits.sum()/total.sum())}
    return {**result, "retrieval": retrieval}


def preflight(repo_root):
    data, assignment, _, prepared, _, pm, cm = load_inputs(repo_root)
    smoke_root = repo_root / SMOKE
    sm = _read(smoke_root / "run_manifest.json")
    if sm["identity"]["parent_run"] != pm["run_id"] or sm["identity"]["control_run"] != cm["run_id"]:
        raise ValueError("Smoke fit has different matched inputs")
    if sm["identity"]["settings"] != SETTINGS or sm["identity"]["upstream_source_pins"] != SOURCE_PINS:
        raise ValueError("Smoke algorithm/settings differ")
    for path, digest in sm["identity"]["source_sha256"].items():
        if file_hash(repo_root / path) != digest:
            raise ValueError(f"Smoke implementation changed: {path}")
    smoke = StageStore(smoke_root, sm["identity"])
    arrays, record = _load(smoke, "smoke/fold1")
    if record != _read(smoke_root / "results.json") or not record["fit"]["recipe_completed"]:
        raise ValueError("A complete compatible smoke fit is required")
    if not record["fit"]["converged"] or record["fit"]["settings"] != SETTINGS:
        raise ValueError("Expected the reviewed converged fixed-settings smoke result")
    marker = _read(smoke_root / "stages/smoke/fold1/stage.json")
    if (marker["inputs"]["T"] != array_fingerprint(prepared["T"])
            or marker["inputs"]["observed"] != array_fingerprint(prepared["observed"])):
        raise ValueError("Smoke training tensor differs")
    outer = extract_fold_pairs(data.didr, assignment, 0)
    np.testing.assert_array_equal(arrays["test_pairs"], outer["test_pairs"])
    np.testing.assert_array_equal(arrays["test_labels"], outer["test_labels"])
    d, r = outer["test_pairs"].T
    np.testing.assert_array_equal(arrays["completion_W"][data.n_drugs:, :data.n_drugs][d, r], arrays["bnnr_scores"])
    native = collect_reproducibility_metadata(repo_root)
    for package in ("numpy", "scipy", "scikit_learn"):
        if native["package_versions"][package] != sm["identity"]["package_versions"][package]:
            raise ValueError(f"Numerical runtime differs from smoke: {package}")
    control_root = repo_root / CONTROLS
    control_store = StageStore(control_root, cm["identity"])
    references = {}
    for tag in CONTROL_TAGS:
        saved, _ = _load(control_store, f"full_oof/{tag}")
        references[tag] = saved["available_rescaled"]
        if references[tag].shape != data.didr.shape or not np.isfinite(references[tag]).all():
            raise ValueError("Incomplete full-OOF control")
    return data, assignment, references, arrays, record, pm, cm, sm


def run_full(store, data, assignment, references, smoke_arrays, smoke_record, *, n_folds=10,
             wall_budget=WALL_BUDGET_SECONDS):
    started = time.perf_counter(); new_fits = 0
    scores = np.full(data.didr.shape, np.nan); coverage = np.zeros(data.didr.shape, np.int8)
    completed = []
    for fold in range(n_folds):
        outer = extract_fold_pairs(data.didr, assignment, fold)
        prepared = prepare_fold(data.didr, assignment, data.disease_sim, data.drug_sim, fold=fold)
        inputs = {"fold_zero_based": fold, "T": array_fingerprint(prepared["T"]),
                  "observed": array_fingerprint(prepared["observed"]),
                  "queries": array_fingerprint(outer["test_pairs"]), "settings": SETTINGS,
                  "wall_budget_seconds": wall_budget}
        key = f"predictions/fold{fold+1:02d}"
        saved = store.load(key, inputs)
        if saved is None:
            if fold == 0:
                np.testing.assert_array_equal(smoke_arrays["test_pairs"], outer["test_pairs"])
                np.testing.assert_array_equal(smoke_arrays["test_labels"], outer["test_labels"])
                p = smoke_arrays["bnnr_scores"]
                info = smoke_record["fit"]
                W = smoke_arrays["completion_W"]
                reused = True
            else:
                def progress(step):
                    atomic_json(store.root / "progress.json", {"complete": False, "fold_one_based": fold+1,
                                                              "completed_folds": len(completed), **step})
                    if step["update"] == 1 or step["update"] % 25 == 0:
                        print(f"[BNNR full] fold={fold+1} update={step['update']} elapsed={step['elapsed_s']:.1f}s", flush=True)
                W, info = complete(prepared["T"], prepared["observed"], **SETTINGS,
                                   max_wall_seconds=wall_budget, on_step=progress)
                d, r = outer["test_pairs"].T
                p = W[data.n_drugs:, :data.n_drugs][d, r]
                new_fits += 1; reused = False
            if not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1):
                raise RuntimeError("Invalid BNNR held-out scores")
            arrays = {"pairs": outer["test_pairs"], "labels": outer["test_labels"], "scores": p, "completion_W": W}
            record = {"fold_one_based": fold+1, "reused_smoke": reused, "fit": info}
            # Save budget-limited attempts too. Resume will reuse the attempt and
            # stop for review, without silently retrying or changing the recipe.
            store.save(key, inputs, arrays, record)
            saved = arrays, record
        arrays, record = saved
        np.testing.assert_array_equal(arrays["pairs"], outer["test_pairs"])
        np.testing.assert_array_equal(arrays["labels"], outer["test_labels"])
        completed.append(record)
        if not record["fit"]["recipe_completed"]:
            result = {"complete": False, "run_id": store.run_id, "status": "time_budget_stop_for_review",
                      "blocked_fold_one_based": fold+1, "fold_records": completed,
                      "new_fits_this_invocation": new_fits, "full_metrics": {},
                      "last_invocation_wall_s": time.perf_counter()-started}
            atomic_json(store.root / "results.json", result)
            return result
        d, r = arrays["pairs"].T
        scores[d, r] = arrays["scores"]; coverage[d, r] += 1
        atomic_json(store.root / "progress.json", {"complete": False, "completed_folds": len(completed),
                                                  "fold_records": completed})
    if not np.all(coverage == 1) or not np.isfinite(scores).all():
        raise AssertionError("Full OOF scores require exactly one held-out prediction per entry")
    metric_results = {"bnnr_python": full_ranking_metrics(data.didr, scores),
                      **{tag: full_ranking_metrics(data.didr, p) for tag, p in references.items()}}
    cached = store.load("full_oof", {})
    if cached is None:
        store.save("full_oof", {}, {"scores": scores, "coverage": coverage}, {"metrics": metric_results["bnnr_python"]})
    else:
        np.testing.assert_array_equal(cached[0]["scores"], scores)
        np.testing.assert_array_equal(cached[0]["coverage"], coverage)
    result = {"complete": True, "run_id": store.run_id, "scope": "matched_fixed_partition_full_OOF_development_comparison",
              "fold_records": completed, "entries": int(data.didr.size), "positives": int(data.didr.sum()),
              "new_fits_this_invocation": new_fits, "smoke_fold_reused": True,
              "total_recorded_solver_wall_s": sum(r["fit"]["wall_s"] for r in completed),
              "last_invocation_wall_s": time.perf_counter()-started,
              "capped_folds": [r["fold_one_based"] for r in completed if not r["fit"]["converged"]],
              "MATLAB_numerical_parity": "unverified", "full_metrics": metric_results}
    atomic_json(store.root / "results.json", result)
    atomic_json(store.root / "progress.json", {"complete": True, "completed_folds": len(completed)})
    return result


def run_study(repo_root, out_dir, *, preflight_only=False):
    data, assignment, references, arrays, record, pm, cm, sm = preflight(repo_root)
    if preflight_only:
        return {"preflight_passed": True, "new_fits": 0, "output_directory_created": False,
                "smoke_fit_reusable": True, "remaining_baseline_fits": 9, "new_encoder_fits": 0,
                "entries": int(data.didr.size), "positives": int(data.didr.sum()),
                "controls": list(references), "MATLAB_numerical_parity": "unverified"}
    sources = {f"eviglow/{name}.py": (repo_root / "eviglow" / f"{name}.py").read_text()
               for name in ("bnnr", "bnnr_full", "bnnr_smoke", "checkpoints", "metrics", "provenance")}
    native = collect_reproducibility_metadata(repo_root)
    with threadpool_limits(limits=1):
        identity = {"study": "fixed_BNNR_matched_full_OOF_v1", "parent_run": pm["run_id"],
                    "control_run": cm["run_id"], "smoke_run": sm["run_id"],
                    "smoke_manifest_sha256": file_hash(repo_root / SMOKE / "run_manifest.json"),
                    "dataset_sha256": data.provenance["sha256"], "fold_assignment": array_fingerprint(assignment),
                    "settings": SETTINGS, "wall_budget_per_fit": WALL_BUDGET_SECONDS, "upstream_source_pins": SOURCE_PINS,
                    "source_sha256": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in sources.items()},
                    "package_versions": native["package_versions"], "threadpools": threadpool_info()}
        store = StageStore(out_dir, identity, source_snapshot=sources)
        with store.exclusive():
            result = run_full(store, data, assignment, references, arrays, record)
    from eviglow.bnnr_full_report import write_report
    write_report(store.root)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--outdir", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--plan", action="store_true")
    group.add_argument("--preflight", action="store_true")
    group.add_argument("--report-only", action="store_true")
    args = parser.parse_args(); out = args.outdir or args.repo_root / OUTPUT
    if args.plan:
        print(json.dumps({"output": str(out), "total_folds": 10, "reused_smoke_folds": [1],
                          "new_baseline_fits": 9, "new_encoder_fits": 0, "hyperparameter_search": False,
                          "max_updates_per_fit": 299, "wall_budget_seconds_per_fit": WALL_BUDGET_SECONDS,
                          "settings": SETTINGS, "full_Table_A": True, "MATLAB_numerical_parity": "unverified"}, indent=2))
    elif args.preflight:
        print(json.dumps(run_study(args.repo_root, out, preflight_only=True), indent=2))
    elif args.report_only:
        from eviglow.bnnr_full_report import write_report
        write_report(out)
    else:
        run_study(args.repo_root, out)


if __name__ == "__main__":
    main()
