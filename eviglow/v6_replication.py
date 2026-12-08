"""Locked 10-fold replication of EviGLOW v5 + closed-form nit=0 spectral formula on fresh split seed=2027.

Verifies seed=2027 has never been evaluated, rebuilds every split-dependent graph, warm start,
GLOW initialization, initial head, v5 episode ensemble, closed-form spectral matrix, and matched
OMC2 completion from scratch while holding the model initialization/optimization seed schedule fixed.
Preserves v5 and all seed=2026 historical artifacts unmodified.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score, brier_score_loss
import torch
from threadpoolctl import threadpool_limits

from eviglow.availability_head import fit_head
from eviglow.bnnr_full import full_ranking_metrics
from eviglow.checkpoints import StageStore, array_fingerprint, atomic_json, file_hash
from eviglow.cross_dataset import locked_config
from eviglow.encoder import prepare_sgns_warm_start, train_joint_encoder
from eviglow.graph import (
    build_training_graph,
    compute_group_distance_targets,
    generate_weighted_random_walks,
    select_farthest_landmarks_weighted,
    sparsify_similarity_union_topk,
)
from eviglow.heads import compute_evidence_features
from eviglow.omc2 import OMC2_SETTINGS, prepare_omc2_fold, run_omc2_fold
from eviglow.provenance import (
    BenchmarkDataset,
    build_table_a_splits,
    collect_reproducibility_metadata,
    extract_fold_pairs,
    load_benchmark_dataset,
)
from eviglow.table_a import fold_seed_schedule
from eviglow.task_pipeline import episode_partitions, mean_logits
from eviglow.v5_calibrated import (
    VARIANTS,
    _calibrate_sgns_gamma,
    predict_v5_pairs,
    train_v5_episode,
)
from eviglow.v5_report import anchored_nguyen_aupr, load_all_dataset_matrices
from eviglow.v6_spectral import (
    compute_spectral_evidence_matrix,
    extract_spectral_pair_features,
    reproduce_and_audit_closed_form_probe,
)

LOCKED_FORMULA = {
    "k_knn": 10,
    "c_spec": 0.04,
    "n_glow_iters": 0,
    "tail_scale": 50.0,
    "w_lin": 2.0,
    "w_tail": 2.5,
    "w_cold_tail": 4.0,
}


def apply_locked_spectral_formula(
    v5_logits: np.ndarray,
    rel_x: np.ndarray,
    tail_x: np.ndarray,
    cold_gate: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Evaluate exact frozen formula: v5_logit + 2*RelX + 2.5*tail + 4*cold_gate*tail."""
    l0 = np.asarray(v5_logits, dtype=np.float64)
    rx = np.asarray(rel_x, dtype=np.float64)
    tx = np.asarray(tail_x, dtype=np.float64)
    cg = np.asarray(cold_gate, dtype=bool).astype(np.float64)
    if not (l0.shape == rx.shape == tx.shape == cg.shape):
        raise ValueError("Input shapes mismatch in locked spectral formula")
    sc = (
        l0
        + LOCKED_FORMULA["w_lin"] * rx
        + LOCKED_FORMULA["w_tail"] * tx
        + LOCKED_FORMULA["w_cold_tail"] * cg * tx
    )
    n_clipped = int(np.sum((sc < -30.0) | (sc > 30.0)))
    probs = expit(np.clip(sc, -30.0, 30.0))
    return sc, probs, n_clipped


def verify_split_seed_unseen(
    repo_root: Path,
    didr: np.ndarray,
    split_seed: int,
    *,
    prior_seed: int = 2026,
) -> dict[str, Any]:
    """Verify no prior manifest used `split_seed` and check independence from `prior_seed`."""
    artifacts_dir = repo_root / "artifacts"
    prior_matches: list[str] = []
    if artifacts_dir.exists():
        for manifest_path in artifacts_dir.rglob("run_manifest.json"):
            # Ignore directories created for this exact split_seed study itself
            if f"seed{split_seed}" in manifest_path.parent.name:
                continue
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            id_obj = manifest.get("identity", {})
            cfg = id_obj.get("config", {})
            if id_obj.get("split_seed") == split_seed or cfg.get("seed") == split_seed:
                prior_matches.append(str(manifest_path))
            # Check nested study_core config
            core_cfg = id_obj.get("study_core", {}).get("config", {})
            if core_cfg.get("seed") == split_seed:
                prior_matches.append(str(manifest_path))

    if prior_matches:
        raise AssertionError(f"Split seed {split_seed} was previously evaluated in: {prior_matches}")

    splits_new = build_table_a_splits(didr, n_folds=10, seed=split_seed)
    splits_old = build_table_a_splits(didr, n_folds=10, seed=prior_seed)
    fm_new = splits_new["fold_matrix"]
    fm_old = splits_old["fold_matrix"]
    if np.array_equal(fm_new, fm_old):
        raise AssertionError(f"Split matrix for seed {split_seed} matches seed {prior_seed}")

    same_fold_frac = float(np.mean(fm_new == fm_old))
    return {
        "split_seed": int(split_seed),
        "prior_seed": int(prior_seed),
        "unseen_verified": True,
        "prior_manifests_checked": int(len(list(artifacts_dir.rglob("run_manifest.json"))) if artifacts_dir.exists() else 0),
        "fold_matrix_sha256": array_fingerprint(fm_new),
        "prior_fold_matrix_sha256": array_fingerprint(fm_old),
        "same_fold_overlap_fraction": same_fold_frac,
    }


def _build_episode_init_from_scratch(
    data: BenchmarkDataset,
    cfg: dict[str, Any],
    support: np.ndarray,
    queries: np.ndarray,
    labels: np.ndarray,
    *,
    dis_edges: tuple[np.ndarray, np.ndarray, np.ndarray],
    drg_edges: tuple[np.ndarray, np.ndarray, np.ndarray],
    ep_seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any], float]:
    """Rebuild graph, farthest landmarks, random walks, SGNS warm start, GLOW init, head, and gamma cleanly."""
    if len(support) == 0 or len(np.unique(labels)) != 2:
        raise ValueError("Episode lacks support positives or both query classes")

    graph = build_training_graph(
        data.n_diseases,
        data.n_drugs,
        support,
        dis_edges,
        drg_edges,
        eps_min=float(cfg["eps_min_weight"]),
    )
    landmarks = select_farthest_landmarks_weighted(
        graph["dist_csr"],
        num_landmarks=int(cfg["n_clusters_K"]),
        seed=int(cfg["seed"]),  # Fixed model landmark seed (2026)
    )
    groups = [np.array([int(lm)], dtype=np.int64) for lm in landmarks]
    D_graph, _ = compute_group_distance_targets(
        graph["dist_csr"],
        groups,
        unreach_penalty=float(cfg["unreach_penalty"]),
    )
    walks = generate_weighted_random_walks(
        graph["walk_csr"],
        num_walks=int(cfg["num_walks"]),
        walk_length=int(cfg["walk_length"]),
        seed=int(ep_seed),
    )
    ws = prepare_sgns_warm_start(
        walks,
        graph["walk_csr"].shape[0],
        embedding_dim=int(cfg["embedding_dim_d"]),
        window=int(cfg["w2v_window"]),
        negative=int(cfg["w2v_negative"]),
        w2v_epochs=int(cfg["w2v_epochs"]),
        seed=int(ep_seed),
    )
    init_glow: dict[str, np.ndarray] = {}
    train_joint_encoder(
        [],
        graph["walk_csr"].shape[0],
        groups,
        D_graph,
        embedding_dim=int(cfg["embedding_dim_d"]),
        window=int(cfg["w2v_window"]),
        negative=int(cfg["w2v_negative"]),
        w2v_epochs=int(cfg["w2v_epochs"]),
        joint_epochs=int(cfg["joint_epochs"]),
        steps_per_epoch=int(cfg["steps_per_epoch"]),
        batch_size=int(cfg["batch_size"]),
        lr=float(cfg["lr"]),
        weight_decay=float(cfg["weight_decay"]),
        lambda_struct=5.0,
        grad_clip=float(cfg["grad_clip"]),
        seed=int(ep_seed),
        prefer_mps=False,
        precomputed_warm_start=ws,
        monitor_checkpoints=tuple(cfg["monitor_checkpoints"]),
        monitor_sample_size=int(cfg["monitor_sample_size"]),
        selected_state=init_glow,
    )
    f_g = compute_evidence_features(
        init_glow["Z"],
        data.n_diseases,
        support,
        queries,
        aggregations=("top3",),
    )["top3"]
    h_g = fit_head(f_g, labels, "available_rescaled", lambda_head=1e-4)
    fg = _calibrate_sgns_gamma(init_glow["Z"], ws, h_g, support, queries, labels, data.n_diseases, int(ep_seed))
    return ws, init_glow, h_g, fg


def run_locked_replication_dataset(
    repo_root: Path,
    dataset_name: str,
    outdir: Path,
    *,
    split_seed: int = 2027,
    folds: tuple[int, ...] = tuple(range(10)),
) -> dict[str, Any]:
    """Run checkpointed 10-fold locked replication on one dataset (reusing any completed folds)."""
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        t0 = time.perf_counter()
        data = load_benchmark_dataset(dataset_name, repo_root / "data", verify_mondo=False)
        split_audit = verify_split_seed_unseen(repo_root, data.didr, split_seed=split_seed, prior_seed=2026)
        cfg = locked_config(dataset_name, repo_root)
        splits = build_table_a_splits(data.didr, n_folds=10, seed=split_seed)
        dis_edges = sparsify_similarity_union_topk(data.disease_sim, k=int(cfg["sparsify_k"]))
        drg_edges = sparsify_similarity_union_topk(data.drug_sim, k=int(cfg["sparsify_k"]))

        identity = {
            "study": f"v6_locked_replication_nit0_seed{split_seed}_{dataset_name.lower()}",
            "dataset": dataset_name,
            "split_seed": int(split_seed),
            "fold_assignment": array_fingerprint(splits["fold_matrix"]),
            "model_config": cfg,
            "omc2_settings": OMC2_SETTINGS,
            "spectral_formula": LOCKED_FORMULA,
            "source_hash": file_hash(Path(__file__)),
            "package_versions": collect_reproducibility_metadata(repo_root)["package_versions"],
        }
        store = StageStore(outdir, identity)

        v5_mat = np.full(data.didr.shape, np.nan, dtype=np.float64)
        v6_mat = np.full(data.didr.shape, np.nan, dtype=np.float64)
        spec_mat = np.full(data.didr.shape, np.nan, dtype=np.float64)
        omc2_mat = np.full(data.didr.shape, np.nan, dtype=np.float64)
        cold_mat = np.zeros(data.didr.shape, dtype=bool)
        coverage = np.zeros(data.didr.shape, dtype=np.int8)
        fold_records: list[dict[str, Any]] = []

        with store.exclusive():
            for fold in folds:
                outer = extract_fold_pairs(data.didr, splits["fold_matrix"], fold)
                outer_train_pos = outer["train_pairs"][outer["train_labels"] == 1]
                test_pairs = outer["test_pairs"]
                test_sig = array_fingerprint(test_pairs)
                sched = fold_seed_schedule(cfg, fold)
                parts = episode_partitions(
                    outer["train_pairs"], outer["train_labels"], test_pairs, seed=int(sched["head_seed"])
                )

                # 1. EviGLOW v5 (frozen recipe rebuilt strictly on split_seed train data)
                v5_key = f"folds/fold{fold + 1:02d}/v5"
                v5_sig = {"fold": fold, "test_pairs": test_sig, "split_seed": split_seed}
                v5_cached = store.load(v5_key, v5_sig)
                if v5_cached is None:
                    ep_logits = []
                    ep_infos = []
                    for e, (support, queries, labels) in enumerate(parts):
                        ep_seed = int(sched["stage_seeds"][f"outer_cf_{e}"])
                        init_key = f"folds/fold{fold + 1:02d}/ep{e}_init"
                        init_sig = {"fold": fold, "e": e, "support": array_fingerprint(support), "seed": ep_seed}
                        init_cached = store.load(init_key, init_sig)
                        if init_cached is None:
                            ws, init_glow, h_g, fg = _build_episode_init_from_scratch(
                                data, cfg, support, queries, labels,
                                dis_edges=dis_edges, drg_edges=drg_edges, ep_seed=ep_seed,
                            )
                            store.save(
                                init_key,
                                init_sig,
                                {
                                    "ws_Z_init": ws["Z_init"],
                                    "ws_C_init": ws["C_init"],
                                    "ws_centers": ws["centers"],
                                    "ws_contexts": ws["contexts"],
                                    "ws_noise": ws["noise"],
                                    "glow_Z": init_glow["Z"],
                                    "glow_C": init_glow["C"],
                                },
                                {"head": h_g, "fg": fg, "ep_seed": ep_seed},
                            )
                        else:
                            ia, ir = init_cached
                            ws = {
                                "Z_init": ia["ws_Z_init"],
                                "C_init": ia["ws_C_init"],
                                "centers": ia["ws_centers"],
                                "contexts": ia["ws_contexts"],
                                "noise": ia["ws_noise"],
                            }
                            init_glow = {"Z": ia["glow_Z"], "C": ia["glow_C"]}
                            h_g = ir["head"]
                            fg = float(ir["fg"])

                        model, ep_info = train_v5_episode(
                            initial_state=init_glow,
                            frozen_head=h_g,
                            support=support,
                            query_pairs=queries,
                            query_labels=labels,
                            ws=ws,
                            disease_sim=data.disease_sim,
                            drug_sim=data.drug_sim,
                            n_diseases=data.n_diseases,
                            n_drugs=data.n_drugs,
                            fixed_gamma=fg,
                            variant_cfg=VARIANTS["v5_multihop_glow_staticT"],
                            seed=ep_seed,
                        )
                        logits_e = predict_v5_pairs(
                            model, outer_train_pos, test_pairs,
                            disease_sim=data.disease_sim, drug_sim=data.drug_sim,
                            ep_info=ep_info, refresh_glow=False,
                        )
                        ep_logits.append(logits_e)
                        ep_infos.append(ep_info)

                    v5_logits, v5_probs = mean_logits(ep_logits)
                    store.save(
                        v5_key, v5_sig,
                        {"pairs": test_pairs, "logits": v5_logits, "probs": v5_probs},
                        {"episodes": ep_infos},
                    )
                else:
                    va, _ = v5_cached
                    np.testing.assert_array_equal(va["pairs"], test_pairs)
                    v5_logits, v5_probs = va["logits"], va["probs"]

                # 2. Closed-form nit=0 spectral formula
                sp_key = f"folds/fold{fold + 1:02d}/spectral"
                sp_sig = {"fold": fold, "test_pairs": test_sig, **LOCKED_FORMULA}
                sp_cached = store.load(sp_key, sp_sig)
                if sp_cached is None:
                    sp = compute_spectral_evidence_matrix(
                        data.n_diseases,
                        data.n_drugs,
                        outer_train_pos,
                        data.disease_sim,
                        data.drug_sim,
                        k_knn=int(LOCKED_FORMULA["k_knn"]),
                        c_spec=float(LOCKED_FORMULA["c_spec"]),
                        n_glow_iters=int(LOCKED_FORMULA["n_glow_iters"]),
                        tail_scale=float(LOCKED_FORMULA["tail_scale"]),
                    )
                    feats = extract_spectral_pair_features(sp, test_pairs)
                    v6_logits, v6_probs, n_clipped = apply_locked_spectral_formula(
                        v5_logits, feats["rel_x"], feats["tail_x"], feats["cold_gate"]
                    )
                    store.save(
                        sp_key, sp_sig,
                        {
                            "pairs": test_pairs,
                            "rel_x": feats["rel_x"],
                            "tail_x": feats["tail_x"],
                            "cold_gate": feats["cold_gate"].astype(np.uint8),
                            "v6_logits": v6_logits,
                            "v6_probs": v6_probs,
                        },
                        {"wx1": sp["wx1"], "wx2": sp["wx2"], "n_clipped": n_clipped, **sp["knn_audit"]},
                    )
                    sp_meta = {"wx1": sp["wx1"], "wx2": sp["wx2"], "n_clipped": n_clipped}
                    rel_x = feats["rel_x"]
                    cold_g = feats["cold_gate"]
                else:
                    sa, sp_meta = sp_cached
                    np.testing.assert_array_equal(sa["pairs"], test_pairs)
                    rel_x, cold_g = sa["rel_x"], sa["cold_gate"].astype(bool)
                    v6_logits, v6_probs = sa["v6_logits"], sa["v6_probs"]

                # 3. Matched OMC2 on exact same fold split
                omc_key = f"folds/fold{fold + 1:02d}/omc2"
                omc_sig = {"fold": fold, "test_pairs": test_sig, "settings": OMC2_SETTINGS}
                omc_cached = store.load(omc_key, omc_sig)
                if omc_cached is None:
                    prep = prepare_omc2_fold(
                        data.didr, splits["fold_matrix"], data.disease_sim, data.drug_sim,
                        fold=fold, knn_k=int(OMC2_SETTINGS["knn_k"]),
                    )
                    mat_omc, omc_info = run_omc2_fold(
                        prep,
                        alpha=float(OMC2_SETTINGS["alpha"]),
                        beta=float(OMC2_SETTINGS["beta"]),
                        tol1=float(OMC2_SETTINGS["tol1"]),
                        tol2=float(OMC2_SETTINGS["tol2"]),
                        maxiter=int(OMC2_SETTINGS["maxiter"]),
                        a=float(OMC2_SETTINGS["a"]),
                        b=float(OMC2_SETTINGS["b"]),
                        lapack_driver=str(OMC2_SETTINGS["lapack_driver"]),
                    )
                    dt, rt = test_pairs.T
                    omc_scores = mat_omc[dt, rt]
                    store.save(omc_key, omc_sig, {"pairs": test_pairs, "scores": omc_scores}, omc_info)
                else:
                    oa, omc_info = omc_cached
                    np.testing.assert_array_equal(oa["pairs"], test_pairs)
                    omc_scores = oa["scores"]

                dt, rt = test_pairs.T
                v5_mat[dt, rt] = v5_probs
                v6_mat[dt, rt] = v6_probs
                spec_mat[dt, rt] = rel_x
                omc2_mat[dt, rt] = omc_scores
                cold_mat[dt, rt] = cold_g
                coverage[dt, rt] += 1

                fold_records.append({
                    "fold": fold,
                    "n_test": int(len(test_pairs)),
                    "n_test_pos": int(outer["test_labels"].sum()),
                    "n_cold": int(cold_g.sum()),
                    "spectral_meta": sp_meta,
                    "omc2_iters": [
                        omc_info["branch1_fit"]["actual_updates"],
                        omc_info["branch2_fit"]["actual_updates"],
                    ],
                })
                print(
                    f"[v6_rep:{dataset_name}:seed{split_seed}] Fold {fold + 1}/10 done "
                    f"(cold={int(cold_g.sum())}/{len(cold_g)}, v6_clip={sp_meta.get('n_clipped', 0)})",
                    flush=True,
                )

            summary: dict[str, Any] = {
                "dataset": dataset_name,
                "split_seed": int(split_seed),
                "split_audit": split_audit,
                "folds": list(folds),
                "total_wall_s": time.perf_counter() - t0,
                "fold_records": fold_records,
            }

            if len(folds) == 10 and set(folds) == set(range(10)):
                if not np.all(coverage == 1):
                    raise AssertionError(f"{dataset_name}: OOF coverage != 1")
                mats = {
                    "v5": v5_mat,
                    "v6_spectral": v6_mat,
                    "spectral_only": spec_mat,
                    "omc2": omc2_mat,
                }
                for name, m in mats.items():
                    if not np.isfinite(m).all():
                        raise AssertionError(f"{dataset_name} {name}: non-finite OOF entries")

                metrics = {k: compute_all_endpoint_metrics(data.didr, m) for k, m in mats.items()}
                boot = conditional_disease_bootstrap(data.didr, mats, n_rep=2000, seed=2026)
                np.savez_compressed(
                    outdir / "full_oof_matrices.npz",
                    v5=v5_mat,
                    v6_spectral=v6_mat,
                    spectral_only=spec_mat,
                    omc2=omc2_mat,
                    cold_mask=cold_mat.astype(np.uint8),
                )
                summary["complete_10fold"] = True
                summary["metrics"] = metrics
                summary["bootstrap"] = boot

            atomic_json(outdir / "results.json", summary)
            return summary


def compute_all_endpoint_metrics(Y: np.ndarray, score_mat: np.ndarray) -> dict[str, Any]:
    """Compute primary & secondary endpoints plus unclipped/clipped Brier check."""
    fm = full_ranking_metrics(Y, score_mat)
    a0 = anchored_nguyen_aupr(Y, score_mat)
    clipped = np.clip(score_mat.ravel(), 0.0, 1.0)
    brier = float(brier_score_loss(Y.ravel(), clipped))
    return {
        **fm,
        "anchored_nguyen_aupr": a0,
        "brier": brier,
        "score_min": float(np.min(score_mat)),
        "score_max": float(np.max(score_mat)),
    }


def conditional_disease_bootstrap(
    Y: np.ndarray,
    mats: dict[str, np.ndarray],
    *,
    n_rep: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compute disease-row bootstrap CIs conditional on fixed split across AUPR, Macro AP, AUC, and Brier."""
    rng = np.random.default_rng(seed)
    n_dis = Y.shape[0]
    boot_idx = rng.integers(0, n_dis, size=(n_rep, n_dis))
    methods = list(mats.keys())

    per_dis_ap = {m: np.array([average_precision_score(Y[i], mats[m][i]) for i in range(n_dis)]) for m in methods}
    per_dis_brier = {
        m: np.mean((np.clip(mats[m], 0.0, 1.0) - Y.astype(np.float64)) ** 2, axis=1) for m in methods
    }

    sorted_pos, sorted_neg = {}, {}
    for m in methods:
        lm, sm = Y.T, mats[m].T
        sp = np.empty_like(lm)
        for col in range(n_dis):
            sp[:, col] = lm[np.argsort(-sm[:, col], kind="stable"), col]
        sorted_pos[m], sorted_neg[m] = sp.T, 1 - sp.T

    def _fast_ng(sp_mat: np.ndarray, sn_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        auprs, aucs = [], []
        for s in range(0, len(boot_idx), 200):
            b = boot_idx[s : s + 200]
            tp = np.cumsum(sp_mat[b].sum(axis=1), axis=1, dtype=np.float64)
            fp = np.cumsum(sn_mat[b].sum(axis=1), axis=1, dtype=np.float64)
            tot_p = np.maximum(tp[:, -1:], 1.0)
            tot_n = np.maximum(fp[:, -1:], 1.0)
            auprs.append(np.trapezoid(tp / np.maximum(tp + fp, 1.0), tp / tot_p, axis=1))
            aucs.append(np.trapezoid(tp / tot_p, fp / tot_n, axis=1))
        return np.concatenate(auprs), np.concatenate(aucs)

    ng_aupr_b, ng_auc_b = {}, {}
    for m in methods:
        ng_aupr_b[m], ng_auc_b[m] = _fast_ng(sorted_pos[m], sorted_neg[m])

    obs_metrics = {m: compute_all_endpoint_metrics(Y, mats[m]) for m in methods}
    comparisons = [
        ("v6_spectral vs OMC2", "v6_spectral", "omc2"),
        ("v6_spectral vs v5", "v6_spectral", "v5"),
        ("v5 vs OMC2", "v5", "omc2"),
    ]
    out: dict[str, Any] = {}
    for label, a, b in comparisons:
        d_aupr = ng_aupr_b[a] - ng_aupr_b[b]
        d_auc = ng_auc_b[a] - ng_auc_b[b]
        d_mac = per_dis_ap[a][boot_idx].mean(axis=1) - per_dis_ap[b][boot_idx].mean(axis=1)
        d_br = per_dis_brier[a][boot_idx].mean(axis=1) - per_dis_brier[b][boot_idx].mean(axis=1)
        out[label] = {
            "observed_nguyen_aupr_diff": float(obs_metrics[a]["nguyen_aupr"] - obs_metrics[b]["nguyen_aupr"]),
            "nguyen_aupr_ci95": [float(np.percentile(d_aupr, 2.5)), float(np.percentile(d_aupr, 97.5))],
            "nguyen_aupr_p_gt_0": float(np.mean(d_aupr > 0)),
            "observed_macro_ap_diff": float(obs_metrics[a]["macro_disease_ap"] - obs_metrics[b]["macro_disease_ap"]),
            "macro_ap_ci95": [float(np.percentile(d_mac, 2.5)), float(np.percentile(d_mac, 97.5))],
            "macro_ap_p_gt_0": float(np.mean(d_mac > 0)),
            "observed_nguyen_auc_diff": float(obs_metrics[a]["nguyen_auc"] - obs_metrics[b]["nguyen_auc"]),
            "nguyen_auc_ci95": [float(np.percentile(d_auc, 2.5)), float(np.percentile(d_auc, 97.5))],
            "observed_pooled_ap_diff": float(obs_metrics[a]["pooled_ap"] - obs_metrics[b]["pooled_ap"]),
            "observed_brier_diff": float(obs_metrics[a]["brier"] - obs_metrics[b]["brier"]),
            "brier_ci95": [float(np.percentile(d_br, 2.5)), float(np.percentile(d_br, 97.5))],
        }
    return out


def generate_replication_summary(
    repo_root: Path,
    summary_dir: Path,
    *,
    rep_dir_template: str = "artifacts/v6_rep_seed2027_{slug}",
) -> dict[str, Any]:
    """Compile exploratory seed=2026 and locked repeat seed=2027 side-by-side summary."""
    summary_dir.mkdir(parents=True, exist_ok=True)
    datasets = ("Fdataset", "Cdataset", "LRSSL")

    # Compute exploratory seed=2026 exact matrices for v6_spectral
    probe_2026 = reproduce_and_audit_closed_form_probe(repo_root, datasets, n_glow_iters=0)
    splits_cache: dict[str, dict[str, np.ndarray]] = {}
    summary: dict[str, Any] = {"exploratory_seed2026": {}, "locked_repeat_seed2027": {}}

    for ds in datasets:
        Y, old_mats, data = load_all_dataset_matrices(repo_root, ds)
        splits_2026 = build_table_a_splits(data.didr, n_folds=10, seed=2026)
        v5_probs_26 = old_mats["v5_multihop_glow"]
        v5_logits_26 = np.log(v5_probs_26 / (1.0 - v5_probs_26))
        rel_26 = np.zeros_like(Y, dtype=np.float64)
        tail_26 = np.zeros_like(Y, dtype=np.float64)
        cold_26 = np.zeros_like(Y, dtype=bool)
        for f in range(10):
            o = extract_fold_pairs(data.didr, splits_2026["fold_matrix"], f)
            tp = o["train_pairs"][o["train_labels"] == 1]
            sp = compute_spectral_evidence_matrix(
                data.n_diseases, data.n_drugs, tp, data.disease_sim, data.drug_sim, k_knn=10, c_spec=0.04, n_glow_iters=0
            )
            dt, rt = o["test_pairs"].T
            feats = extract_spectral_pair_features(sp, o["test_pairs"])
            rel_26[dt, rt] = feats["rel_x"]
            tail_26[dt, rt] = feats["tail_x"]
            cold_26[dt, rt] = feats["cold_gate"]
        _, v6_probs_26, _ = apply_locked_spectral_formula(v5_logits_26, rel_26, tail_26, cold_26)
        mats_26 = {
            "v5": v5_probs_26,
            "v6_spectral": v6_probs_26,
            "omc2": old_mats["omc2_python"],
        }
        summary["exploratory_seed2026"][ds] = {
            "metrics": {k: compute_all_endpoint_metrics(Y, m) for k, m in mats_26.items()},
            "bootstrap": conditional_disease_bootstrap(Y, mats_26, n_rep=2000, seed=2026),
            "probe_audit": probe_2026[ds]["reference_brier"],
        }

        rep_path = repo_root / rep_dir_template.format(slug=ds.lower()) / "full_oof_matrices.npz"
        rep_npz = np.load(rep_path)
        mats_27 = {
            "v5": rep_npz["v5"],
            "v6_spectral": rep_npz["v6_spectral"],
            "omc2": rep_npz["omc2"],
        }
        splits_cache[ds] = rep_npz["cold_mask"]
        summary["locked_repeat_seed2027"][ds] = {
            "metrics": {k: compute_all_endpoint_metrics(Y, m) for k, m in mats_27.items()},
            "bootstrap": conditional_disease_bootstrap(Y, mats_27, n_rep=2000, seed=2026),
        }

    md = [
        "# EviGLOW + Closed-Form Spectral Formula: Exploratory (seed=2026) vs. Locked Repeat (seed=2027)",
        "",
        "Formula locked prior to seeing seed=2027 results: `v5_logit + 2*RelX + 2.5*tail + 4*cold_gate*tail` (`k_knn=10, c_spec=0.04, nit=0`).",
        "",
        "## 1. Benchmark Comparison Across Both Splits (10-Fold Full Matrix)",
        "",
        "| Split Role (Seed) | Dataset | Method | Nguyen AUPR | Macro AP | Pooled AP | Nguyen AUC | P@1 | P@10 | Brier |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for role, split_key in (("Exploratory (2026)", "exploratory_seed2026"), ("Locked Repeat (2027)", "locked_repeat_seed2027")):
        for ds in datasets:
            for m_key, m_lbl in (("v5", "EviGLOW v5"), ("omc2", "OMC2 (matched)"), ("v6_spectral", "v5 + closed-form spectral")):
                fm = summary[split_key][ds]["metrics"][m_key]
                md.append(
                    f"| {role} | {ds} | {m_lbl} | {fm['nguyen_aupr']:.6f} | {fm['macro_disease_ap']:.6f} | "
                    f"{fm['pooled_ap']:.6f} | {fm['nguyen_auc']:.6f} | {fm['retrieval']['1']['precision']:.4f} | "
                    f"{fm['retrieval']['10']['precision']:.4f} | {fm['brier']:.6f} |"
                )

    md += [
        "",
        "## 2. Paired Differences & Conditional Disease-Row Bootstrap 95% CIs (2,000 Replicates)",
        "",
        "| Split Role (Seed) | Dataset | Comparison | Obs dAUPR [95% CI] | p(>0) | Obs dMacAP [95% CI] | p(>0) | Obs dAUC | Obs dBrier |",
        "| :--- | :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: |",
    ]
    for role, split_key in (("Exploratory (2026)", "exploratory_seed2026"), ("Locked Repeat (2027)", "locked_repeat_seed2027")):
        for ds in datasets:
            for lbl in ("v6_spectral vs OMC2", "v6_spectral vs v5", "v5 vs OMC2"):
                b = summary[split_key][ds]["bootstrap"][lbl]
                ci_a = b["nguyen_aupr_ci95"]
                ci_m = b["macro_ap_ci95"]
                md.append(
                    f"| {role} | {ds} | {lbl} | {b['observed_nguyen_aupr_diff']:+.6f} [{ci_a[0]:+.6f}, {ci_a[1]:+.6f}] | "
                    f"{b['nguyen_aupr_p_gt_0']:.3f} | {b['observed_macro_ap_diff']:+.6f} [{ci_m[0]:+.6f}, {ci_m[1]:+.6f}] | "
                    f"{b['macro_ap_p_gt_0']:.3f} | {b['observed_nguyen_auc_diff']:+.6f} | {b['observed_brier_diff']:+.6f} |"
                )

    atomic_json(summary_dir / "REPLICATION_SUMMARY.json", summary)
    (summary_dir / "REPLICATION_SUMMARY.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["Fdataset", "Cdataset", "LRSSL"])
    p.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--outdir", type=Path)
    p.add_argument("--split-seed", type=int, default=2027)
    p.add_argument("--folds", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args()

    if args.summarize_only:
        out_sum = args.outdir or (args.repo_root / f"artifacts/v6_rep_seed{args.split_seed}_summary")
        generate_replication_summary(args.repo_root, out_sum)
        return

    if args.dataset is None:
        p.error("--dataset is required unless --summarize-only is set")
    out = args.outdir or (args.repo_root / f"artifacts/v6_rep_seed{args.split_seed}_{args.dataset.lower()}")
    run_locked_replication_dataset(
        args.repo_root, args.dataset, out, split_seed=args.split_seed, folds=tuple(args.folds)
    )


if __name__ == "__main__":
    main()
