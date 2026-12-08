"""Stage 2A: fixed support, identical frozen/continued/task-trained comparisons."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from eviglow.availability_head import explain_availability_pair, fit_head, predict_head, scaled_features
from eviglow.checkpoints import StageStore, array_fingerprint, atomic_json, file_hash
from eviglow.encoder import train_joint_encoder
from eviglow.gensim_check import assert_word2vec_backend
from eviglow.graph import build_training_graph, compute_group_distance_targets, sparsify_similarity_union_topk
from eviglow.heads import compute_evidence_features
from eviglow.provenance import (build_table_a_splits, collect_reproducibility_metadata, extract_fold_pairs,
                               load_benchmark_dataset, stratified_holdout_split, stratified_kfold_pairs)
from eviglow.semantic_study import validation_metrics
from eviglow.task_evidence import features, reference_index, train

PARENT = "artifacts/corrected_fdataset_fold1_sdotfix"
OUTPUT = "artifacts/task_evidence_stage2a_development"
TAG = "adapted_landmark_glow_lambda5"
PART = "tune_cf_0"


def read(path):
    return json.loads(Path(path).read_text())


def load(store, key):
    marker = read(store.root/"stages"/key/"stage.json")
    return store.load(key, marker["inputs"]), marker["inputs"]


def support_queries(split, folds):
    tr, heldout = folds[0]
    pairs, labels = split["tune_train_pairs"], split["tune_train_labels"]
    support = pairs[tr][labels[tr] == 1]
    queries, y = pairs[heldout], labels[heldout]
    forbidden = set(map(tuple, queries)) | set(map(tuple, split["tune_val_pairs"]))
    if forbidden.intersection(map(tuple, support)):
        raise ValueError("Query/validation indication entered support")
    return support, queries, y


def prepare(root):
    parent_root = root/PARENT; manifest = read(parent_root/"run_manifest.json")
    old = read(parent_root/"results.json"); cfg = old["config"]
    if not old["complete"] or len(cfg["seed_schedules"]) != 2 or cfg["outer_fold_zero_based"] != 0:
        raise ValueError("Completed two-seed repaired development parent required")
    for name in ("encoder", "graph", "heads", "provenance", "checkpoints"):
        path = f"eviglow/{name}.py"
        if file_hash(root/path) != manifest["identity"]["training_source_sha256"][path]:
            raise ValueError(f"Support-only initialization source changed: {path}")
    if assert_word2vec_backend() != manifest["identity"]["word2vec_backend"]:
        raise ValueError("Repaired backend differs")
    data = load_benchmark_dataset("Fdataset", root/"data", verify_mondo=False)
    if data.provenance["sha256"] != manifest["identity"]["dataset"]["sha256"]:
        raise ValueError("Dataset differs from parent")
    assignment = build_table_a_splits(data.didr, n_folds=int(cfg["n_folds"]), seed=int(cfg["seed"]))
    outer = extract_fold_pairs(data.didr, assignment["fold_matrix"], 0)
    split = stratified_holdout_split(outer["train_pairs"], outer["train_labels"], val_fraction=float(cfg["tune_val_fraction"]), seed=int(cfg["seed"]))
    for key in ("tune_train", "tune_val"):
        if array_fingerprint(np.column_stack((split[key+"_pairs"], split[key+"_labels"])).astype(np.int64)) != manifest["identity"][key]:
            raise ValueError("Development partition differs")
    folds = stratified_kfold_pairs(split["tune_train_pairs"], split["tune_train_labels"], n_splits=3, seed=int(cfg["seed"]))
    if [{"train": array_fingerprint(tr), "heldout": array_fingerprint(va)} for tr, va in folds] != manifest["identity"]["cross_fitting"]:
        raise ValueError("Inner support/query partitions differ")
    support, queries, labels = support_queries(split, folds)
    if set(map(tuple, support)).intersection(map(tuple, outer["test_pairs"])):
        raise ValueError("Outer-test indication entered support")
    graph = build_training_graph(data.n_diseases, data.n_drugs, support,
                                 sparsify_similarity_union_topk(data.disease_sim, k=int(cfg["sparsify_k"])),
                                 sparsify_similarity_union_topk(data.drug_sim, k=int(cfg["sparsify_k"])),
                                 eps_min=float(cfg["eps_min_weight"]))
    parent = StageStore(parent_root, manifest["identity"]); prepared = []
    index = reference_index(data.n_diseases, data.n_drugs, support)
    sample = queries[np.linspace(0, len(queries)-1, min(1024, len(queries)), dtype=int)]
    for seed in cfg["seed_schedules"]:
        (initial, info), inputs = load(parent, f"fits/{seed['seed_name']}/{TAG}/{PART}")
        signature = array_fingerprint(support)
        if inputs["training_positives"] != signature or info["training_positives_signature"] != signature:
            raise ValueError("Cached Z/C contain different support indications")
        if set(initial) != {"Z", "C"} or initial["Z"].shape != (data.n_diseases+data.n_drugs, int(cfg["embedding_dim_d"])):
            raise ValueError("Expected matching selected canonical Z/C state")
        groups = [np.array(g, dtype=np.int64) for g in inputs["groups"]]
        if not all(len(g) == 1 for g in groups):
            raise ValueError("Only cached individual-landmark initialization is permitted")
        D, _ = compute_group_distance_targets(graph["dist_csr"], groups, unreach_penalty=float(cfg["unreach_penalty"]))
        if array_fingerprint(D) != inputs["distances"]:
            raise ValueError("Support graph/structural target mismatch")
        (ws, _), wi = load(parent, f"warm_starts/{seed['seed_name']}/weighted/{PART}")
        walk = graph["walk_csr"]
        expected = {"stage_seed": seed["stage_seeds"][PART], "reference": False,
                    "graph_indptr": array_fingerprint(walk.indptr), "graph_indices": array_fingerprint(walk.indices),
                    "graph_weights": array_fingerprint(walk.data)}
        if wi != expected or {k: array_fingerprint(v) for k, v in ws.items()} != inputs["warm_start"]:
            raise ValueError("Initialization/walk cache is not support-only")
        f = compute_evidence_features(initial["Z"], data.n_diseases, support, sample, aggregations=("top3",))["top3"]
        ed, er, _ = scaled_features(f, "available_rescaled")
        with torch.no_grad():
            actual = features(torch.tensor(initial["Z"]), index, torch.tensor(sample, dtype=torch.long)).numpy()
        error = float(np.max(abs(actual-np.column_stack((ed, er)))))
        if error > 1e-6:
            raise AssertionError("Differentiable features differ from frozen R1a")
        prepared.append({"seed": seed, "initial": initial, "ws": ws, "groups": groups, "D": D,
                         "feature_parity_error": error})
    return data, split, support, queries, labels, prepared, cfg, manifest


def continue_unsupervised(point, cfg):
    ws = {**point["ws"], "Z_init": point["initial"]["Z"], "C_init": point["initial"]["C"]}
    selected = {}
    _, info = train_joint_encoder([], len(ws["Z_init"]), point["groups"], point["D"],
        lambda_struct=5., precomputed_warm_start=ws, selected_state=selected, prefer_mps=False,
        joint_epochs=int(cfg["joint_epochs"]), steps_per_epoch=int(cfg["steps_per_epoch"]),
        batch_size=int(cfg["batch_size"]), negative=int(cfg["w2v_negative"]), lr=float(cfg["lr"]),
        weight_decay=float(cfg["weight_decay"]), grad_clip=float(cfg["grad_clip"]),
        monitor_checkpoints=tuple(cfg["monitor_checkpoints"]), monitor_sample_size=int(cfg["monitor_sample_size"]),
        seed=int(point["seed"]["stage_seeds"][PART]))
    return selected, info


def head_from_theta(theta, penalty):
    return {"b": float(theta[0]), "alpha": float(theta[1]), "beta": float(theta[2]),
            "availability_mode": "available_rescaled", "lambda_head": float(penalty),
            "head_type": "jointly_task_trained_R1a"}


def run_comparison(store, data, split, support, queries, labels, points, cfg):
    start = time.perf_counter(); records = []
    # Degree strata are defined by S, not the larger Tune_Train or full benchmark.
    metric_split = {**split, "tune_train_pairs": support, "tune_train_labels": np.ones(len(support), np.uint8)}
    for point in points:
        seed = point["seed"]; name = seed["seed_name"]
        signature = {"support": array_fingerprint(support), "queries": array_fingerprint(queries),
                     "query_labels": array_fingerprint(labels), "initial_Z": array_fingerprint(point["initial"]["Z"])}
        key = f"frozen_head/{name}"; cached = store.load(key, signature)
        if cached is None:
            f = compute_evidence_features(point["initial"]["Z"], data.n_diseases, support, queries, aggregations=("top3",))["top3"]
            frozen = fit_head(f, labels, "available_rescaled", lambda_head=float(cfg["evidence_head_lambda"]))
            store.save(key, signature, {}, {"head": frozen})
        else:
            frozen = cached[1]["head"]
        for arm in ("frozen", "continued_unsupervised", "task_trained"):
            eval_key = f"evaluations/{name}/{arm}"; inputs = {**signature, "arm": arm}
            saved = store.load(eval_key, inputs)
            if saved is not None:
                records.append(saved[1]); continue
            if arm == "frozen":
                selected, head, fit_info = point["initial"], frozen, {"new_encoder_fits": 0}
            else:
                fit_key = f"fits/{name}/{arm}"; fitted = store.load(fit_key, inputs)
                if fitted is None:
                    t = time.perf_counter()
                    if arm == "continued_unsupervised":
                        selected, fit_info = continue_unsupervised(point, cfg)
                    else:
                        selected, fit_info = train(point["initial"], frozen, support, queries, labels, point["ws"],
                                                   point["groups"], point["D"], n_diseases=data.n_diseases,
                                                   cfg=cfg, seed=int(seed["stage_seeds"][PART]))
                    fit_info["fit_wall_s"] = time.perf_counter()-t
                    store.save(fit_key, inputs, selected, fit_info)
                    print(f"[task2a] committed {name}/{arm}", flush=True)
                else:
                    selected, fit_info = fitted
                if arm == "task_trained":
                    head = head_from_theta(selected["theta"], cfg["evidence_head_lambda"])
                else:
                    head_key = f"continued_head/{name}"; head_cache = store.load(head_key, inputs)
                    if head_cache is None:
                        f = compute_evidence_features(selected["Z"], data.n_diseases, support, queries, aggregations=("top3",))["top3"]
                        head = fit_head(f, labels, "available_rescaled", lambda_head=float(cfg["evidence_head_lambda"]))
                        store.save(head_key, inputs, {}, {"head": head})
                    else:
                        head = head_cache[1]["head"]
            val = compute_evidence_features(selected["Z"], data.n_diseases, support, split["tune_val_pairs"], aggregations=("top3",))["top3"]
            logits, probs = predict_head(head, val)
            sample_ids = np.linspace(0, len(logits)-1, min(1024, len(logits)), dtype=int)
            with torch.no_grad():
                differentiable = features(torch.tensor(selected["Z"], dtype=torch.float32),
                    reference_index(data.n_diseases, data.n_drugs, support),
                    torch.tensor(split["tune_val_pairs"][sample_ids], dtype=torch.long)).numpy()
            parity_logits = head["b"]+differentiable.astype(np.float64) @ np.array([head["alpha"], head["beta"]])
            parity_error = float(np.max(abs(parity_logits-logits[sample_ids])))
            if parity_error > 2e-5:
                raise AssertionError("Float32 task features no longer reproduce R1a inference")
            examples = []
            for md, mr in ((False, False), (False, True), (True, False), (True, True)):
                indices = np.flatnonzero((val["empty_disease"] == md) & (val["empty_drug"] == mr))
                if not len(indices):
                    continue
                ix = int(indices[0]); d, r = split["tune_val_pairs"][ix]
                ex = explain_availability_pair(selected["Z"], data.n_diseases, support, int(d), int(r), "top3", head,
                    mode="available_rescaled", disease_ids=data.disease_ids, disease_names=data.disease_names,
                    drug_ids=data.drug_ids, drug_names=data.drug_names, disease_sim=data.disease_sim,
                    drug_sim=data.drug_sim, disease_mapping_status=["not_used_in_stage2a"]*data.n_diseases,
                    mondo_ids=[None]*data.n_diseases)
                if abs(ex["predicted_logit"]-logits[ix]) > 1e-9:
                    raise AssertionError("Task screen explanation/inference mismatch")
                examples.append(ex)
            atomic_json(store.root/"explanations"/f"{name}_{arm}.json", examples)
            record = {"seed": name, "arm": arm, "head": head, "fit_info": fit_info,
                      "float32_to_float64_logit_parity_error": parity_error,
                      **validation_metrics(data, metric_split, probs, val)}
            store.save(eval_key, inputs, {"validation_pairs": split["tune_val_pairs"], "validation_labels": split["tune_val_labels"],
                                         "logits": logits, "probs": probs}, record)
            records.append(record)
            atomic_json(store.root/"progress.json", {"complete": False, "records": records})
    result = {"complete": True, "run_id": store.run_id, "scope": "fixed_support_query_development_only",
              "planned_encoder_fits": 2*len(points), "planned_logistic_head_fits": 2*len(points),
              "word2vec_fits": 0, "outer_test_predictions": 0, "support_positives": len(support),
              "supervised_queries": len(queries), "supervised_query_positives": int(labels.sum()),
              "validation_pairs": len(split["tune_val_labels"]), "records": records,
              "last_invocation_wall_s": time.perf_counter()-start}
    atomic_json(store.root/"results.json", result)
    atomic_json(store.root/"progress.json", {"complete": True, "records": records})
    return result


def run_study(root, out, *, preflight_only=False):
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        data, split, support, queries, labels, points, cfg, pm = prepare(root)
        if preflight_only:
            return {"preflight_passed": True, "new_fits": 0, "output_directory_created": False,
                    "support_positives": len(support), "supervised_queries": len(queries), "supervised_query_positives": int(labels.sum()),
                    "validation_pairs": len(split["tune_val_labels"]), "model_seeds": len(points),
                    "maximum_float32_feature_parity_error": max(p["feature_parity_error"] for p in points)}
        sources = {f"eviglow/{n}.py": (root/"eviglow"/f"{n}.py").read_text() for n in (
            "task_evidence", "task_study", "semantic_encoder", "semantic_study", "availability_head", "availability_study",
            "encoder", "heads", "graph", "metrics", "provenance", "checkpoints", "gensim_check")}
        identity = {"study": "stage2a_fixed_support_three_arm_v1", "parent_run": pm["run_id"], "config": cfg,
                    "parent_manifest_sha256": file_hash(root/PARENT/"run_manifest.json"),
                    "support": array_fingerprint(support), "queries": array_fingerprint(queries), "labels": array_fingerprint(labels),
                    "validation": {k: array_fingerprint(split[k]) for k in ("tune_val_pairs", "tune_val_labels")},
                    "sources": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in sources.items()},
                    "package_versions": collect_reproducibility_metadata(root)["package_versions"],
                    "task_regularizer_norm_ratio": .1, "arms": ["frozen", "continued_unsupervised", "task_trained"]}
        store = StageStore(out, identity, source_snapshot=sources)
        with store.exclusive():
            result = run_comparison(store, data, split, support, queries, labels, points, cfg)
    from eviglow.task_report import write_report
    write_report(store.root)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1]); p.add_argument("--outdir", type=Path)
    g = p.add_mutually_exclusive_group(); g.add_argument("--plan", action="store_true"); g.add_argument("--preflight", action="store_true"); g.add_argument("--report-only", action="store_true")
    args = p.parse_args(); out = args.outdir or args.repo_root/OUTPUT
    if args.plan:
        print(json.dumps({"output": str(out), "model_seeds": 2, "new_encoder_fits": 4, "new_logistic_head_fits": 4,
                          "new_word2vec_fits": 0, "outer_test_predictions": 0, "inner_support_fold": 0,
                          "initialization": TAG+"/"+PART, "arms": ["frozen", "continued_unsupervised", "task_trained"],
                          "epochs_per_fit": 25, "steps_per_epoch": 32, "source_channels": "embedding_only_R1a",
                          "regularizer_initial_gradient_ratio": .1, "hyperparameter_search": False}, indent=2))
    elif args.preflight:
        print(json.dumps(run_study(args.repo_root, out, preflight_only=True), indent=2))
    elif args.report_only:
        from eviglow.task_report import write_report
        write_report(out)
    else:
        run_study(args.repo_root, out)


if __name__ == "__main__":
    main()
