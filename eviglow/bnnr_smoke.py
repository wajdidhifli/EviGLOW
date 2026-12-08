"""One fixed matched-partition BNNR smoke fit; no ten-fold execution option."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import savemat
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_info, threadpool_limits

from eviglow.bnnr import SETTINGS, build_bnnr_input, complete
from eviglow.checkpoints import StageStore, array_fingerprint, atomic_json, atomic_write, file_hash
from eviglow.metrics import compute_heldout_nguyen_diagnostic
from eviglow.provenance import collect_reproducibility_metadata, extract_fold_pairs, load_benchmark_dataset

PARENT = "artifacts/table_a_fdataset_sdotfix_seed2026"
CONTROLS = "artifacts/availability_head_full_oof_development"
OUTPUT = "artifacts/bnnr_fdataset_fold1_smoke"
WALL_BUDGET_SECONDS = 180.
SOURCE_ROOT = ".deps/matched_baseline_sources/nguyen_Drug-Repurposing/Codes/BNNR"
SOURCE_PINS = {
    "BNNR.m": "458ea9ee039ac8045e43cf014834ee1eb26cc6f0d7077a80d98d37d043da4ed3",
    "svt.m": "6cbbf0c4b148cda403db4f664ee087e8269513e5ba3d14e641c9051196505312",
    "TestBNNR_CV10fold.m": "0c5c0c33e9095bc50519c7d1d13ce5a1dd84cc0cadcc709c5e5a94629729a09e",
}
CONTROL_TAGS = ("shared_walk_only_lambda0", "onto_glow_lambda5", "adapted_landmark_glow_lambda5")


def _read(path):
    return json.loads(Path(path).read_text())


def _load(store, key):
    marker = _read(store.root / "stages" / key / "stage.json")
    return store.load(key, marker["inputs"])


def prepare_fold(labels, fold_matrix, disease, drug, *, fold=0):
    """Mask hidden positives and zeros identically before constructing any input."""
    labels, assignment = np.asarray(labels), np.asarray(fold_matrix)
    if (labels.ndim != 2 or assignment.shape != labels.shape or not np.isin(labels, (0, 1)).all()
            or not np.issubdtype(assignment.dtype, np.integer) or np.any(assignment < 0)):
        raise ValueError("Binary labels and matching integer fold matrix required")
    mask = assignment == fold
    if not mask.any() or mask.all():
        raise ValueError("Fold must have both training and held-out entries")
    train = np.where(mask, 0., labels.astype(np.float64))
    T, observed = build_bnnr_input(train, disease, drug)
    nd, nr = labels.shape
    if np.any(T[nr:, :nr][mask] != 0) or np.any(observed[nr:, :nr][mask] != 0):
        raise AssertionError("Held-out indications reached the BNNR observations")
    return {"T": T, "observed": observed, "train_indications": train, "test_mask": mask}


def load_inputs(repo_root):
    for name, digest in SOURCE_PINS.items():
        if file_hash(repo_root / SOURCE_ROOT / name) != digest:
            raise ValueError(f"Pinned BNNR source mismatch: {name}")
    parent_root, control_root = repo_root / PARENT, repo_root / CONTROLS
    pm, cm = (_read(p / "run_manifest.json") for p in (parent_root, control_root))
    if not _read(parent_root / "results.json")["complete"] or not _read(control_root / "results.json")["complete"]:
        raise ValueError("Completed matched encoder and R1a runs required")
    if cm["identity"]["parent_run_id"] != pm["run_id"] or cm["identity"]["parent_manifest_sha256"] != file_hash(parent_root / "run_manifest.json"):
        raise ValueError("R1a controls have a different parent")
    parent, controls = StageStore(parent_root, pm["identity"]), StageStore(control_root, cm["identity"])
    data = load_benchmark_dataset("Fdataset", repo_root / "data", verify_mondo=False)
    if data.provenance["sha256"] != pm["identity"]["dataset"]["sha256"]:
        raise ValueError("Fdataset checksum differs from matched parent")
    arrays, info = _load(parent, "split_manifest")
    assignment = arrays["fold_matrix"]
    if assignment.shape != data.didr.shape or set(np.unique(assignment)) != set(range(10)):
        raise ValueError("Expected original complete ten-fold assignment")
    if array_fingerprint(assignment) != pm["identity"]["fold_assignment"]:
        raise ValueError("Saved fold assignment fingerprint differs")
    if info["disease_ids"] != data.disease_ids or info["drug_ids"] != data.drug_ids:
        raise ValueError("Entity order differs from matched parent")
    prepared = prepare_fold(data.didr, assignment, data.disease_sim, data.drug_sim)
    outer = extract_fold_pairs(data.didr, assignment, 0)
    reference = {}
    d, r = outer["test_pairs"].T
    for tag in CONTROL_TAGS:
        saved, _ = _load(controls, f"full_oof/{tag}")
        if saved["available_rescaled"].shape != data.didr.shape:
            raise ValueError("Incomplete control score matrix")
        reference[tag] = saved["available_rescaled"][d, r]
    return data, assignment, outer, prepared, reference, pm, cm


def ranking_diagnostics(pairs, labels, scores, n_diseases):
    if scores.shape != labels.shape or not np.isfinite(scores).all():
        raise ValueError("Complete finite held-out scores required")
    diagnostic = compute_heldout_nguyen_diagnostic(pairs, labels, scores, n_diseases)
    ap, recall = [], []
    for d in range(n_diseases):
        ix = np.flatnonzero(pairs[:, 0] == d)
        ix = ix[np.argsort(pairs[ix, 1], kind="stable")]
        if not len(ix) or labels[ix].sum() == 0:
            continue
        ap.append(average_precision_score(labels[ix], scores[ix]))
        order = ix[np.argsort(-scores[ix], kind="stable")]
        recall.append(labels[order[:10]].sum()/labels[ix].sum())
    return {"partial_ranking_aupr": diagnostic["diag_nguyen_heldout_aupr"],
            "partial_ranking_auc": diagnostic["diag_nguyen_heldout_auc"],
            "pooled_ap": float(average_precision_score(labels, scores)),
            "pooled_auroc": float(roc_auc_score(labels, scores)),
            "macro_ap_heldout_candidates": float(np.mean(ap)),
            "macro_recall_at_10_heldout_candidates": float(np.mean(recall)),
            "diseases_with_heldout_positives": len(ap)}


def export_parity_inputs(root, T, observed, source_dir):
    """Create a fixture and thin reference wrapper; never execute MATLAB code."""
    directory = root / "parity"
    directory.mkdir(exist_ok=True)
    savemat(directory / "fold1_inputs.mat", {"T": T, "trIndex": observed,
                                           **{k: v for k, v in SETTINGS.items() if k != "lapack_driver"}})
    path = str(source_dir.resolve()).replace("'", "''")
    script = ("% Run only in MATLAB/Octave when a reference runtime is available.\n"
              "% Adjust source_dir if moving these files to a different host.\n"
              f"source_dir = '{path}';\n"
              "fixture_dir = fileparts(mfilename('fullpath'));\n"
              "addpath(source_dir);\nload(fullfile(fixture_dir, 'fold1_inputs.mat'));\n"
              "[T_recovery, iter] = BNNR(alpha, beta, T, trIndex, tol1, tol2, maxiter, a, b);\n"
              "save(fullfile(fixture_dir, 'matlab_reference.mat'), 'T_recovery', 'iter', '-v7');\n")
    atomic_write(directory / "run_reference.m", script.encode())


def run_smoke(store, prepared, outer, reference, *, n_diseases, n_drugs, wall_budget=WALL_BUDGET_SECONDS):
    inputs = {"T": array_fingerprint(prepared["T"]), "observed": array_fingerprint(prepared["observed"]),
              "heldout_pairs": array_fingerprint(outer["test_pairs"]), "settings": SETTINGS,
              "wall_budget_seconds": wall_budget}
    saved = store.load("smoke/fold1", inputs)
    if saved is not None:
        # The smoke attempt is committed even when its time budget was exhausted.
        # Do not spend the budget repeatedly without a supervisor decision.
        atomic_json(store.root / "results.json", saved[1])
        return saved[1]
    def progress(step):
        atomic_json(store.root / "progress.json", {"complete": False, **step})
        if step["update"] == 1 or step["update"] % 25 == 0:
            print(f"[BNNR smoke] update={step['update']} change={step['relative_X_change']:.6g} elapsed={step['elapsed_s']:.1f}s", flush=True)
    W, info = complete(prepared["T"], prepared["observed"], **SETTINGS,
                       max_wall_seconds=wall_budget, on_step=progress)
    recovery = W[n_drugs:n_drugs+n_diseases, :n_drugs]
    d, r = outer["test_pairs"].T
    scores = recovery[d, r]
    if not np.isfinite(scores).all() or np.any(scores < 0) or np.any(scores > 1):
        raise RuntimeError("Invalid BNNR recovery scores")
    result = {"run_id": store.run_id, "smoke_complete": True, "scope": "one_outer_fold_only_no_full_Table_A",
              "outer_fold_one_based": 1, "test_pairs": len(scores), "test_positives": int(outer["test_labels"].sum()),
              "fit": info, "ranking_diagnostics": {},
              "reference_parity": "source_translation_tested_MATLAB_numerical_parity_unverified",
              "followup": "stop_for_supervisor_review_no_automatic_more_folds"}
    if info["recipe_completed"]:
        result["ranking_diagnostics"] = {"bnnr_python": ranking_diagnostics(outer["test_pairs"], outer["test_labels"], scores, n_diseases),
                                         **{tag: ranking_diagnostics(outer["test_pairs"], outer["test_labels"], p, n_diseases) for tag, p in reference.items()}}
    arrays = {"completion_W": W, "test_pairs": outer["test_pairs"], "test_labels": outer["test_labels"],
              "bnnr_scores": scores, **{f"control_{tag}": p for tag, p in reference.items()}}
    store.save("smoke/fold1", inputs, arrays, result)
    atomic_json(store.root / "results.json", result)
    atomic_json(store.root / "progress.json", {"complete": True, "status": info["status"], "actual_updates": info["actual_updates"]})
    return result


def run_study(repo_root, out_dir, *, preflight_only=False):
    data, assignment, outer, prepared, reference, pm, cm = load_inputs(repo_root)
    if preflight_only:
        return {"preflight_passed": True, "fits": 0, "output_directory_created": False,
                "T_shape": list(prepared["T"].shape), "fold": 1, "heldout_pairs": len(outer["test_labels"]),
                "heldout_positives": int(outer["test_labels"].sum()), "training_positives": int(prepared["train_indications"].sum()),
                "cached_controls": list(reference), "fold_assignment_fingerprint": array_fingerprint(assignment),
                "matlab_numerical_parity": "unverified"}
    sources = {f"eviglow/{name}.py": (repo_root / "eviglow" / f"{name}.py").read_text()
               for name in ("bnnr", "bnnr_smoke", "checkpoints", "metrics", "provenance")}
    native = collect_reproducibility_metadata(repo_root)
    with threadpool_limits(limits=1):
        identity = {"study": "fixed_BNNR_Fdataset_fold1_smoke_v1", "parent_run": pm["run_id"], "control_run": cm["run_id"],
                    "dataset_sha256": data.provenance["sha256"], "fold_assignment": array_fingerprint(assignment),
                    "settings": SETTINGS, "wall_budget_seconds": WALL_BUDGET_SECONDS, "upstream_source_pins": SOURCE_PINS,
                    "source_sha256": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in sources.items()},
                    "package_versions": native["package_versions"], "threadpools": threadpool_info()}
        store = StageStore(out_dir, identity, source_snapshot=sources)
        with store.exclusive():
            if not (store.root / "parity/fold1_inputs.mat").exists():
                export_parity_inputs(store.root, prepared["T"], prepared["observed"], repo_root / SOURCE_ROOT)
            result = run_smoke(store, prepared, outer, reference, n_diseases=data.n_diseases, n_drugs=data.n_drugs)
    from eviglow.bnnr_smoke_report import write_report
    write_report(store.root)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--outdir", type=Path)
    commands = parser.add_mutually_exclusive_group()
    commands.add_argument("--plan", action="store_true")
    commands.add_argument("--preflight", action="store_true")
    commands.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    out = args.outdir or args.repo_root / OUTPUT
    if args.plan:
        print(json.dumps({"output": str(out), "method": "BNNR_Python_source_translation", "new_baseline_fits": 1,
                          "outer_folds": [1], "new_encoder_fits": 0, "hyperparameter_search": False,
                          "max_ADMM_updates": 299, "solver_wall_budget_seconds": WALL_BUDGET_SECONDS,
                          "settings": SETTINGS, "full_Table_A_evaluation": False, "MATLAB_numerical_parity": "unverified"}, indent=2))
    elif args.preflight:
        print(json.dumps(run_study(args.repo_root, out, preflight_only=True), indent=2))
    elif args.report_only:
        from eviglow.bnnr_smoke_report import write_report
        write_report(out)
    else:
        run_study(args.repo_root, out)


if __name__ == "__main__":
    main()
