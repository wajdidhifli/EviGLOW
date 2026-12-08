"""Resumable, training-only corrected comparison; never evaluate outer test pairs.

Run with --plan to inspect scope without fitting anything. --report-only regenerates
human-readable output from saved results, without fitting or requiring code hashes
to match the version that originally produced those results.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from eviglow.checkpoints import StageStore, array_fingerprint, atomic_json, fingerprint, file_hash
from eviglow.encoder import prepare_sgns_warm_start, train_joint_encoder, warm_start_word2vec
from eviglow.gensim_check import assert_word2vec_backend
from eviglow.graph import generate_weighted_random_walks, sparsify_similarity_union_topk
from eviglow.heads import load_inference_bundle
from eviglow.ontology import (
    build_ontology_ward_groups, build_shuffled_ontology_groups,
    build_similarity_cluster_groups, parse_mondo_obo, resolve_diseases_to_mondo,
)
from eviglow.provenance import (
    DEFAULT_MONDO_OBO, build_table_a_splits, collect_reproducibility_metadata,
    extract_fold_pairs, load_benchmark_dataset, stratified_holdout_split, stratified_kfold_pairs,
)
from eviglow.reference import ORIGINAL_GLOW_SOURCE_SHA256, REFERENCE_CONFIG, reference_graph_targets, train_sequential_reference
from eviglow.sensitivity import (
    SENSITIVITY_CONFIG, SEED_SCHEDULES, _build_partition_structures,
    _compute_embedding_divergence, _evaluate_and_save_bundle_for_stage_set,
    _verify_immutable_pilot_parity,
)

DEFAULT_OUTDIR = "artifacts/corrected_fdataset_fold1_sdotfix"
PARTITIONS = ("tune_cf_0", "tune_cf_1", "tune_cf_2", "tune_full")


def study_config() -> dict[str, Any]:
    return {
        **SENSITIVITY_CONFIG,
        "study": "corrected_checkpoint_comparison_v1",
        "lambda_struct_grid": [0.0, 5.0],
        "prefer_mps": False,
        "torch_threads": 1,
        "reference": dict(REFERENCE_CONFIG),
        "seed_schedules": SEED_SCHEDULES,
        "checkpoint_selection": "fixed_training_monitor_sgns_plus_lambda_kl",
    }


def configurations(cfg: dict[str, Any]) -> list[tuple[str, str, float | None]]:
    return [
        ("shared_walk_only_lambda0", "walk_only_ctrl", 0.0),
        *[(f"{enc}_lambda5", enc, 5.0) for enc in cfg["encoders"]],
        ("original_glow_sequential", "original_glow_sequential", None),
    ]


def _input_signature(pairs: np.ndarray, labels: np.ndarray) -> str:
    return array_fingerprint(np.column_stack((pairs, labels)).astype(np.int64))


def _training_sources(root: Path) -> dict[str, str]:
    # Report format lives in study_report.py and deliberately is NOT a training dependency.
    modules = ("encoder", "gensim_check", "graph", "heads", "ontology", "provenance", "reference", "checkpoints", "corrected_study", "metrics")
    sources = {f"eviglow/{name}.py": (root / "eviglow" / f"{name}.py").read_text() for name in modules}
    # sensitivity.py also contains a legacy report generator. Hash/snapshot only
    # the scientific helper functions used here, not that presentation code.
    for func in (_build_partition_structures, _compute_embedding_divergence,
                 _evaluate_and_save_bundle_for_stage_set, _verify_immutable_pilot_parity):
        sources[f"sensitivity_helpers/{func.__name__}.py"] = inspect.getsource(func)
    original = root.parent / "GLOW" / "GLOW.py"
    if original.exists():
        if file_hash(original) != ORIGINAL_GLOW_SOURCE_SHA256:
            raise ValueError("Original GLOW source differs from the reviewed reference pin")
        sources["reference_source/GLOW.py"] = original.read_text()
    return sources


def _warm_start(
    store: StageStore, partition: dict[str, Any], part_name: str,
    seed: dict[str, Any], cfg: dict[str, Any], *, reference: bool,
) -> dict[str, np.ndarray]:
    stage_seed = int(seed["stage_seeds"][part_name])
    graph = partition["reference_hops"] if reference else partition["graph"]["walk_csr"]
    inputs = {
        "stage_seed": stage_seed, "reference": reference,
        "graph_indptr": array_fingerprint(graph.indptr),
        "graph_indices": array_fingerprint(graph.indices),
        "graph_weights": array_fingerprint(graph.data),
    }
    key = f"warm_starts/{seed['seed_name']}/{'uniform' if reference else 'weighted'}/{part_name}"
    saved = store.load(key, inputs)
    if saved is not None:
        return saved[0]
    walks = generate_weighted_random_walks(
        graph, num_walks=int(cfg["num_walks"]), walk_length=int(cfg["walk_length"]), seed=stage_seed,
    )
    if reference:
        Z, C = warm_start_word2vec(
            walks, graph.shape[0], embedding_dim=int(cfg["embedding_dim_d"]),
            window=int(cfg["w2v_window"]), negative=int(cfg["w2v_negative"]),
            epochs=int(cfg["w2v_epochs"]), seed=stage_seed,
        )
        arrays = {"Z_init": Z, "C_init": C}
    else:
        arrays = prepare_sgns_warm_start(
            walks, graph.shape[0], embedding_dim=int(cfg["embedding_dim_d"]),
            window=int(cfg["w2v_window"]), negative=int(cfg["w2v_negative"]),
            w2v_epochs=int(cfg["w2v_epochs"]), seed=stage_seed,
        )
    store.save(key, inputs, arrays, {"stage_seed": stage_seed})
    return arrays


def _fit_stage(
    store: StageStore, partition: dict[str, Any], ws: dict[str, np.ndarray],
    part_name: str, seed: dict[str, Any], cfg: dict[str, Any],
    tag: str, encoder: str, lam: float | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    stage_seed = int(seed["stage_seeds"][part_name])
    reference = encoder == "original_glow_sequential"
    target = partition["reference_targets"] if reference else partition["targets_by_enc"]["onto_glow" if lam == 0 else encoder]
    inputs = {
        "training_positives": array_fingerprint(partition["pos_pairs"]),
        "warm_start": {k: array_fingerprint(v) for k, v in ws.items()},
        "groups": [np.asarray(g).tolist() for g in target["target_groups"]],
        "distances": array_fingerprint(target["D_graph"]),
        "stage_seed": stage_seed, "lambda_struct": lam, "encoder": encoder,
    }
    key = f"fits/{seed['seed_name']}/{tag}/{part_name}"
    saved = store.load(key, inputs)
    if saved is not None:
        return saved[0]["Z"], saved[1]
    t0 = time.perf_counter()
    selected: dict[str, np.ndarray] = {}
    if reference:
        r = cfg["reference"]
        Z, info = train_sequential_reference(
            ws["Z_init"], partition["reference_landmarks"], target["D_graph"],
            learning_rate=float(r["learning_rate"]), weight_decay=float(r["weight_decay"]),
            max_epochs=int(r["max_epochs"]), patience=int(r["patience"]),
        )
        selected["Z"] = Z
        info["graph_conventions"] = partition["reference_targets"]["diagnostics"]
    else:
        Z, info = train_joint_encoder(
            [], partition["graph"]["walk_csr"].shape[0], target["target_groups"], target["D_graph"],
            embedding_dim=int(cfg["embedding_dim_d"]), window=int(cfg["w2v_window"]),
            negative=int(cfg["w2v_negative"]), w2v_epochs=int(cfg["w2v_epochs"]),
            joint_epochs=int(cfg["joint_epochs"]), steps_per_epoch=int(cfg["steps_per_epoch"]),
            batch_size=int(cfg["batch_size"]), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]),
            lambda_struct=float(lam), grad_clip=float(cfg["grad_clip"]), seed=stage_seed,
            prefer_mps=False, precomputed_warm_start=ws,
            monitor_checkpoints=tuple(cfg["monitor_checkpoints"]),
            monitor_sample_size=int(cfg["monitor_sample_size"]), selected_state=selected,
        )
    info["stage_seed"] = stage_seed
    info["training_positives_signature"] = inputs["training_positives"]
    info["fit_wall_s"] = time.perf_counter() - t0
    store.save(key, inputs, selected, info)
    print(f"[corrected] saved {seed['seed_name']} / {tag} / {part_name}", flush=True)
    return Z, info


def _evaluate_point(
    store: StageStore, *, stage_Z: dict[str, np.ndarray], stage_infos: dict[str, Any],
    tag: str, encoder: str, lam: float | None, seed: dict[str, Any],
    dataset: Any, split: dict[str, np.ndarray], folds: list[Any], cfg: dict[str, Any],
) -> dict[str, Any]:
    inputs = {
        "embeddings": {k: array_fingerprint(v) for k, v in stage_Z.items()},
        "tune_train": _input_signature(split["tune_train_pairs"], split["tune_train_labels"]),
        "tune_val": _input_signature(split["tune_val_pairs"], split["tune_val_labels"]),
        "tag": tag, "seed_schedule": seed,
    }
    key = f"evaluations/{seed['seed_name']}/{tag}"
    saved = store.load(key, inputs)
    if saved is not None:
        record = saved[1]
        # An evaluation is reusable only while its associated bundle still verifies.
        bundle_dir = Path(record["bundle_parity"]["bundle_dir"])
        if file_hash(bundle_dir / "bundle_manifest.json") != record["bundle_manifest_sha256"]:
            raise ValueError(f"Inference manifest changed at {bundle_dir}")
        load_inference_bundle(bundle_dir)
        return record
    record = _evaluate_and_save_bundle_for_stage_set(
        tag=tag, encoder_label=encoder, lam=lam, seed_sched=seed,
        stage_Z=stage_Z, stage_infos=stage_infos, dataset=dataset,
        tune_split=split, tune_folds=folds, bundles_root=store.root / "bundles", cfg=cfg,
    )
    record["bundle_manifest_sha256"] = file_hash(Path(record["bundle_parity"]["bundle_dir"]) / "bundle_manifest.json")
    store.save(key, inputs, {}, record)
    return record


def run_corrected_study(repo_root: Path, out_dir: Path, *, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = study_config() if cfg is None else cfg
    if os.environ.get("PYTHONHASHSEED") in (None, "random"):
        raise ValueError("Start Python with PYTHONHASHSEED=2026 (do not set it inside Python)")
    backend = assert_word2vec_backend()
    torch.set_num_threads(int(cfg["torch_threads"]))
    dataset = load_benchmark_dataset("Fdataset", data_dir=repo_root / "data", verify_mondo=True)
    obo = parse_mondo_obo(DEFAULT_MONDO_OBO)
    records, _ = resolve_diseases_to_mondo("Fdataset", dataset.disease_ids, dataset.disease_names, obo)
    onto = build_ontology_ward_groups(records, obo, n_clusters=int(cfg["n_clusters_K"]))
    shuffled = build_shuffled_ontology_groups(onto, seed=int(cfg["seed"]))
    similar = build_similarity_cluster_groups(dataset.disease_sim, onto["mapped_disease_indices"], n_clusters=int(cfg["n_clusters_K"]))
    split_info = build_table_a_splits(dataset.didr, n_folds=int(cfg["n_folds"]), seed=int(cfg["seed"]))
    outer = extract_fold_pairs(dataset.didr, split_info["fold_matrix"], test_fold=int(cfg["outer_fold_zero_based"]))
    split = stratified_holdout_split(outer["train_pairs"], outer["train_labels"], val_fraction=float(cfg["tune_val_fraction"]), seed=int(cfg["seed"]))
    folds = stratified_kfold_pairs(split["tune_train_pairs"], split["tune_train_labels"], n_splits=int(cfg["inner_cv_folds"]), seed=int(cfg["seed"]))
    parity = _verify_immutable_pilot_parity(repo_root, split_info, split)
    sources = _training_sources(repo_root)
    repro = collect_reproducibility_metadata(repo_root)
    identity = {
        "schema": 1, "config": cfg,
        "dataset": dataset.provenance,
        "tune_train": _input_signature(split["tune_train_pairs"], split["tune_train_labels"]),
        "tune_val": _input_signature(split["tune_val_pairs"], split["tune_val_labels"]),
        "cross_fitting": [{"train": array_fingerprint(tr), "heldout": array_fingerprint(va)} for tr, va in folds],
        "training_source_sha256": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in sources.items()},
        "package_versions": repro["package_versions"], "python_version": repro["python_version"],
        "platform": repro["platform"], "PYTHONHASHSEED": os.environ["PYTHONHASHSEED"],
        "torch_threads": torch.get_num_threads(),
        "word2vec_backend": backend,
    }
    store = StageStore(out_dir, identity, source_snapshot=sources)
    with store.exclusive(), threadpool_limits(limits=1):
        return _run_comparison(store, dataset, split, folds, onto, shuffled, similar, cfg, parity)


def _run_comparison(store: StageStore, dataset: Any, split: dict[str, np.ndarray], folds: list[Any],
                    onto: dict[str, Any], shuffled: dict[str, Any], similar: dict[str, Any],
                    cfg: dict[str, Any], parity: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    parts = _build_partition_structures(
        dataset=dataset,
        dis_edges=sparsify_similarity_union_topk(dataset.disease_sim, k=int(cfg["sparsify_k"])),
        drg_edges=sparsify_similarity_union_topk(dataset.drug_sim, k=int(cfg["sparsify_k"])),
        tune_split=split, tune_folds=folds,
        fixed_group_map={"onto_glow": onto["disease_groups"], "shuffled_glow": shuffled["disease_groups"], "simcluster_glow": similar["disease_groups"]}, cfg=cfg,
    )
    # Explicit guards at the fitting boundary, in addition to manifest parity.
    forbidden = {tuple(p) for p in split["tune_val_pairs"].tolist()}
    for name, part in parts.items():
        if forbidden.intersection(map(tuple, part["pos_pairs"].tolist())):
            raise AssertionError(f"Validation indications reached training graph {name}")
        hops, landmarks, D, diag = reference_graph_targets(
            part["graph"]["walk_csr"], num_landmarks=int(cfg["n_clusters_K"]),
            walk_length=int(cfg["walk_length"]), seed=int(cfg["seed"]),
            candidate_landmarks=int(cfg["reference"]["candidate_landmarks"]),
        )
        part.update(reference_hops=hops, reference_landmarks=landmarks,
                    reference_targets={"target_groups": [np.array([v]) for v in landmarks], "D_graph": D, "diagnostics": diag})
    all_records: list[dict[str, Any]] = []
    mapped = np.zeros(dataset.n_diseases, dtype=bool)
    mapped[onto["mapped_disease_indices"]] = True
    for seed in cfg["seed_schedules"]:
        weighted_ws: dict[str, Any] = {}
        uniform_ws: dict[str, Any] = {}
        zero_Z: np.ndarray | None = None
        for tag, enc, lam in configurations(cfg):
            stage_Z, infos = {}, {}
            reference = enc == "original_glow_sequential"
            cache = uniform_ws if reference else weighted_ws
            for part_name in PARTITIONS:
                if part_name not in cache:
                    cache[part_name] = _warm_start(store, parts[part_name], part_name, seed, cfg, reference=reference)
                stage_Z[part_name], infos[part_name] = _fit_stage(store, parts[part_name], cache[part_name], part_name, seed, cfg, tag, enc, lam)
            record = _evaluate_point(store, stage_Z=stage_Z, stage_infos=infos, tag=tag, encoder=enc, lam=lam, seed=seed, dataset=dataset, split=split, folds=folds, cfg=cfg)
            if lam == 0:
                zero_Z = stage_Z["tune_full"]
            if not reference:
                target = parts["tune_full"]["targets_by_enc"]["onto_glow" if lam == 0 else enc]
                record["embedding_diagnostics"] = _compute_embedding_divergence(stage_Z["tune_full"], zero_Z, target["D_graph"], target["target_groups"], dataset.n_diseases, mapped)
            all_records.append(record)
            # Persist progress after every completed point; all fits are already committed.
            atomic_json(store.root / "results.json", {
                "run_id": store.run_id, "complete": len(all_records) == len(configurations(cfg)) * len(cfg["seed_schedules"]),
                "config": cfg, "split_parity": parity, "records": all_records,
                "validation_pairs": len(split["tune_val_pairs"]), "validation_positives": int(split["tune_val_labels"].sum()),
                "last_invocation_wall_s": time.perf_counter() - t0,
                "cache_hits": store.hits, "cache_misses": store.misses,
            })
            print(f"[corrected] {seed['seed_name']} {tag}: evidence AP={record['selected_evidence_metrics']['pooled_ap']:.4f}", flush=True)
    from eviglow.study_report import write_report
    write_report(store.root)
    return json.loads((store.root / "results.json").read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--outdir", type=Path, default=None)
    parser.add_argument("--plan", action="store_true", help="Print scope without training")
    parser.add_argument("--report-only", action="store_true", help="Regenerate a report without training")
    args = parser.parse_args()
    out = args.outdir or args.repo_root / DEFAULT_OUTDIR
    if args.report_only:
        from eviglow.study_report import write_report
        write_report(out)
    elif args.plan:
        cfg = study_config()
        print(json.dumps({"output": str(out), "configurations": configurations(cfg), "seeds": cfg["seed_schedules"], "completed_fits_required": 48, "reference": cfg["reference"], "outer_test_evaluations": 0}, indent=2))
    else:
        run_corrected_study(args.repo_root, out)


if __name__ == "__main__":
    main()
