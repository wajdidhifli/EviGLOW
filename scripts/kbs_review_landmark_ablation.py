"""KBS Review Step 3: Split B (seed=2027) Fused Landmark Ablation (Walk/No-Bridge vs EviGLOW).

Fits ONLY the missing `v5_multihop_noglow` arm on Split B (seed=2027) across Fdataset, Cdataset, and LRSSL,
matching the manuscript's training setup except for the two intended ablation changes:
  1. Walk initialization (`lambda_struct = 0.0` in `train_joint_encoder`, reusing the exact cached Split B `ws`)
  2. No diffusion-landmark bridge (`VARIANTS["v5_multihop_noglow"]`: `use_global_bridge=False, use_glow_prior=False`)

Applies the exact same frozen Split B spectral correction (`rel_x, tail_x, cold_gate` from cached `fold{f}/spectral`)
to both base arms, checkpoints every fold under `artifacts/kbs_review_seed2027/landmark_ablation_{slug}/`,
and writes `artifacts/kbs_review_seed2027/landmark_ablation_summary.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import average_precision_score, brier_score_loss
from threadpoolctl import threadpool_limits

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eviglow.availability_head import fit_head
from eviglow.cross_dataset import locked_config
from eviglow.encoder import train_joint_encoder
from eviglow.heads import compute_evidence_features
from eviglow.metrics import compute_nguyen_full_matrix_metrics
from eviglow.provenance import build_table_a_splits, extract_fold_pairs, load_benchmark_dataset
from eviglow.table_a import fold_seed_schedule
from eviglow.task_pipeline import episode_partitions, mean_logits
from eviglow.v5_calibrated import VARIANTS, predict_v5_pairs, train_v5_episode
from eviglow.v6_replication import apply_locked_spectral_formula


def _load_stage_npz_json(stage_dir: Path, key: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    kdir = stage_dir / key
    meta = json.loads((kdir / "stage.json").read_text(encoding="utf-8"))
    npz_path = kdir / meta["arrays_file"]
    with np.load(npz_path) as arr:
        arrays = {k: arr[k] for k in arr.files}
    return arrays, meta.get("result", meta)


def macro_disease_ap(y_true: np.ndarray, scores: np.ndarray) -> float:
    aps = []
    for d in range(y_true.shape[0]):
        row = y_true[d]
        if row.sum() > 0:
            aps.append(float(average_precision_score(row, scores[d])))
    return float(np.mean(aps))


def paired_disease_bootstrap(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    *,
    n_rep: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    """2,000-draw paired disease-level bootstrap matching eviglow.v6_replication."""
    rng = np.random.default_rng(seed)
    n_dis = y_true.shape[0]
    obs_a = compute_nguyen_full_matrix_metrics(y_true, scores_a)["nguyen_aupr"]
    obs_b = compute_nguyen_full_matrix_metrics(y_true, scores_b)["nguyen_aupr"]
    obs_diff = float(obs_a - obs_b)

    diffs_aupr = np.empty(n_rep, dtype=np.float64)
    diffs_map = np.empty(n_rep, dtype=np.float64)

    # Precompute per-disease AP for fast Macro AP bootstrap
    pos_rows = y_true.sum(axis=1) > 0
    ap_a_row = np.full(n_dis, np.nan, dtype=np.float64)
    ap_b_row = np.full(n_dis, np.nan, dtype=np.float64)
    for d in np.flatnonzero(pos_rows):
        ap_a_row[d] = float(average_precision_score(y_true[d], scores_a[d]))
        ap_b_row[d] = float(average_precision_score(y_true[d], scores_b[d]))
    obs_map_diff = float(np.nanmean(ap_a_row) - np.nanmean(ap_b_row))

    for rep in range(n_rep):
        idx = rng.integers(0, n_dis, size=n_dis)
        ys = y_true[idx]
        if ys.sum() == 0:
            diffs_aupr[rep] = np.nan
            diffs_map[rep] = np.nan
            continue
        ma = compute_nguyen_full_matrix_metrics(ys, scores_a[idx])["nguyen_aupr"]
        mb = compute_nguyen_full_matrix_metrics(ys, scores_b[idx])["nguyen_aupr"]
        diffs_aupr[rep] = ma - mb
        diffs_map[rep] = float(np.nanmean(ap_a_row[idx]) - np.nanmean(ap_b_row[idx]))

    valid_aupr = diffs_aupr[np.isfinite(diffs_aupr)]
    valid_map = diffs_map[np.isfinite(diffs_map)]
    return {
        "n_rep": int(n_rep),
        "seed": int(seed),
        "aupr_diff": obs_diff,
        "aupr_ci95": [float(np.percentile(valid_aupr, 2.5)), float(np.percentile(valid_aupr, 97.5))],
        "aupr_p_le_0": float(np.mean(valid_aupr <= 0.0)),
        "macro_ap_diff": obs_map_diff,
        "macro_ap_ci95": [float(np.percentile(valid_map, 2.5)), float(np.percentile(valid_map, 97.5))],
        "macro_ap_p_le_0": float(np.mean(valid_map <= 0.0)),
    }


def eval_arm(y_true: np.ndarray, logits: np.ndarray, cold_mask: np.ndarray) -> dict[str, Any]:
    probs = expit(np.clip(logits, -30.0, 30.0))
    ng = compute_nguyen_full_matrix_metrics(y_true, probs)
    cold_y = y_true[cold_mask]
    warm_y = y_true[~cold_mask]
    return {
        "nguyen_aupr": float(ng["nguyen_aupr"]),
        "nguyen_auc": float(ng["nguyen_auc"]),
        "macro_disease_ap": macro_disease_ap(y_true, probs),
        "cold_pooled_ap": float(average_precision_score(cold_y, probs[cold_mask])),
        "warm_pooled_ap": float(average_precision_score(warm_y, probs[~cold_mask])),
        "brier": float(brier_score_loss(y_true.ravel(), probs.ravel())),
    }


def run_dataset(dataset_name: str, out_root: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    slug = dataset_name.lower()
    data = load_benchmark_dataset(dataset_name, REPO_ROOT / "data", verify_mondo=False)
    cfg = locked_config(dataset_name, REPO_ROOT)
    splits = build_table_a_splits(data.didr, n_folds=10, seed=2027)

    src_stages = REPO_ROOT / f"artifacts/v6_rep_seed2027_{slug}/stages/folds"
    oof_ref_path = REPO_ROOT / f"artifacts/v6_rep_seed2027_{slug}/full_oof_matrices.npz"
    ref_npz = np.load(oof_ref_path)

    ckpt_dir = out_root / f"landmark_ablation_{slug}" / "folds"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    vflags = VARIANTS["v5_multihop_noglow"]
    n_nodes = data.n_diseases + data.n_drugs
    dummy_groups = [np.array([0], dtype=np.int64)]
    dummy_D = np.zeros((n_nodes, 1), dtype=np.float32)

    base_walk_mat = np.full(data.didr.shape, np.nan, dtype=np.float64)
    base_glow_mat = np.full(data.didr.shape, np.nan, dtype=np.float64)
    fused_walk_mat = np.full(data.didr.shape, np.nan, dtype=np.float64)
    fused_glow_mat = np.full(data.didr.shape, np.nan, dtype=np.float64)
    cold_mat = np.zeros(data.didr.shape, dtype=bool)

    for fold in range(10):
        tf = time.perf_counter()
        outer = extract_fold_pairs(data.didr, splits["fold_matrix"], fold)
        outer_train_pos = outer["train_pairs"][outer["train_labels"] == 1]
        test_pairs = outer["test_pairs"]
        d_t, r_t = test_pairs[:, 0], test_pairs[:, 1]

        fold_stage = src_stages / f"fold{fold + 1:02d}"
        v5_arr, _ = _load_stage_npz_json(fold_stage, "v5")
        spec_arr, _ = _load_stage_npz_json(fold_stage, "spectral")
        assert np.array_equal(v5_arr["pairs"], test_pairs)
        assert np.array_equal(spec_arr["pairs"], test_pairs)

        ckpt_path = ckpt_dir / f"fold{fold + 1:02d}.npz"
        if ckpt_path.exists():
            with np.load(ckpt_path) as ck:
                walk_logits = ck["walk_logits"]
                assert np.array_equal(ck["pairs"], test_pairs)
            cached_tag = "cached"
        else:
            sched = fold_seed_schedule(cfg, fold)
            parts = episode_partitions(
                outer["train_pairs"], outer["train_labels"], test_pairs, seed=int(sched["head_seed"])
            )
            ep_logits = []
            for e, (support, queries, labels) in enumerate(parts):
                ia, ir = _load_stage_npz_json(fold_stage, f"ep{e}_init")
                ws = {
                    "Z_init": ia["ws_Z_init"],
                    "C_init": ia["ws_C_init"],
                    "centers": ia["ws_centers"],
                    "contexts": ia["ws_contexts"],
                    "noise": ia["ws_noise"],
                }
                fg = float(ir["fg"])
                ep_seed = int(ir["ep_seed"])

                init_walk: dict[str, np.ndarray] = {}
                train_joint_encoder(
                    [],
                    n_nodes,
                    dummy_groups,
                    dummy_D,
                    embedding_dim=int(cfg["embedding_dim_d"]),
                    window=int(cfg["w2v_window"]),
                    negative=int(cfg["w2v_negative"]),
                    w2v_epochs=int(cfg["w2v_epochs"]),
                    joint_epochs=int(cfg["joint_epochs"]),
                    steps_per_epoch=int(cfg["steps_per_epoch"]),
                    batch_size=int(cfg["batch_size"]),
                    lr=float(cfg["lr"]),
                    weight_decay=float(cfg["weight_decay"]),
                    lambda_struct=0.0,
                    grad_clip=float(cfg["grad_clip"]),
                    seed=ep_seed,
                    prefer_mps=False,
                    precomputed_warm_start=ws,
                    monitor_checkpoints=tuple(cfg["monitor_checkpoints"]),
                    monitor_sample_size=int(cfg["monitor_sample_size"]),
                    selected_state=init_walk,
                )
                f_w = compute_evidence_features(
                    init_walk["Z"], data.n_diseases, support, queries, aggregations=("top3",)
                )["top3"]
                h_w = fit_head(f_w, labels, "available_rescaled", lambda_head=1e-4)

                model, info = train_v5_episode(
                    initial_state=init_walk,
                    frozen_head=h_w,
                    support=support,
                    query_pairs=queries,
                    query_labels=labels,
                    ws=ws,
                    disease_sim=data.disease_sim,
                    drug_sim=data.drug_sim,
                    n_diseases=data.n_diseases,
                    n_drugs=data.n_drugs,
                    fixed_gamma=fg,
                    variant_cfg=vflags,
                    seed=ep_seed,
                )
                logits_e = predict_v5_pairs(
                    model,
                    outer_train_pos,
                    test_pairs,
                    disease_sim=data.disease_sim,
                    drug_sim=data.drug_sim,
                    ep_info=info,
                    refresh_glow=False,
                )
                ep_logits.append(logits_e)
            walk_logits, _ = mean_logits(ep_logits)
            np.savez_compressed(ckpt_path, pairs=test_pairs, walk_logits=walk_logits)
            cached_tag = f"{time.perf_counter() - tf:.1f}s"

        glow_logits = v5_arr["logits"]
        rel_x = spec_arr["rel_x"]
        tail_x = spec_arr["tail_x"]
        cold_gate = spec_arr["cold_gate"].astype(bool)

        fused_walk_l, _, _ = apply_locked_spectral_formula(walk_logits, rel_x, tail_x, cold_gate)
        fused_glow_l, _, _ = apply_locked_spectral_formula(glow_logits, rel_x, tail_x, cold_gate)

        base_walk_mat[d_t, r_t] = walk_logits
        base_glow_mat[d_t, r_t] = glow_logits
        fused_walk_mat[d_t, r_t] = fused_walk_l
        fused_glow_mat[d_t, r_t] = fused_glow_l
        cold_mat[d_t, r_t] = cold_gate
        print(f"[{dataset_name}] Fold {fold + 1:02d}/10 done ({cached_tag})", flush=True)

    assert not np.isnan(base_walk_mat).any()
    assert not np.isnan(fused_walk_mat).any()

    # Exact parity check against cached full_oof_matrices.npz
    fused_glow_probs = expit(np.clip(fused_glow_mat, -30.0, 30.0))
    oof_err = float(np.max(np.abs(fused_glow_probs - ref_npz["v6_spectral"])))
    assert oof_err < 1e-12, f"Fused EviGLOW OOF mismatch: {oof_err}"

    # Save full OOF matrices for this ablation
    oof_out = out_root / f"landmark_ablation_{slug}" / "oof_matrices.npz"
    np.savez_compressed(
        oof_out,
        base_walk_logits=base_walk_mat,
        base_glow_logits=base_glow_mat,
        fused_walk_logits=fused_walk_mat,
        fused_glow_logits=fused_glow_mat,
        base_walk_probs=expit(np.clip(base_walk_mat, -30.0, 30.0)),
        base_glow_probs=expit(np.clip(base_glow_mat, -30.0, 30.0)),
        fused_walk_probs=expit(np.clip(fused_walk_mat, -30.0, 30.0)),
        fused_glow_probs=fused_glow_probs,
        cold_mask=cold_mat,
    )

    y_true = data.didr.astype(np.int64)
    rows = {
        "base_walk_no_bridge": eval_arm(y_true, base_walk_mat, cold_mat),
        "base_eviglow": eval_arm(y_true, base_glow_mat, cold_mat),
        "fused_walk_no_bridge": eval_arm(y_true, fused_walk_mat, cold_mat),
        "fused_eviglow": eval_arm(y_true, fused_glow_mat, cold_mat),
    }
    boot_base = paired_disease_bootstrap(
        y_true,
        expit(np.clip(base_glow_mat, -30.0, 30.0)),
        expit(np.clip(base_walk_mat, -30.0, 30.0)),
        n_rep=2000,
        seed=2026,
    )
    boot_fused = paired_disease_bootstrap(
        y_true,
        fused_glow_probs,
        expit(np.clip(fused_walk_mat, -30.0, 30.0)),
        n_rep=2000,
        seed=2026,
    )

    elapsed = time.perf_counter() - t0
    print(f"\n=== {dataset_name} Split B (seed=2027) Fused Landmark Ablation ({elapsed:.1f}s) ===", flush=True)
    for k, m in rows.items():
        print(
            f"  {k:22s}: AUPR={m['nguyen_aupr']:.6f} | AUC={m['nguyen_auc']:.6f} | "
            f"MacroAP={m['macro_disease_ap']:.5f} | ColdAP={m['cold_pooled_ap']:.4f} | WarmAP={m['warm_pooled_ap']:.4f}",
            flush=True,
        )
    print(
        f"  Paired Fused (EviGLOW - Walk/No-Bridge): dAUPR={boot_fused['aupr_diff']:+.6f} "
        f"CI95={boot_fused['aupr_ci95']} (p<=0: {boot_fused['aupr_p_le_0']:.4f}) | "
        f"dMacroAP={boot_fused['macro_ap_diff']:+.5f} CI95={boot_fused['macro_ap_ci95']}",
        flush=True,
    )

    return {
        "dataset": dataset_name,
        "split_seed": 2027,
        "oof_check_max_abs_err": oof_err,
        "elapsed_sec": float(elapsed),
        "oof_path": str(oof_out),
        "arms": rows,
        "bootstrap_base_eviglow_minus_walk": boot_base,
        "bootstrap_fused_eviglow_minus_walk": boot_fused,
    }


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["Fdataset", "Cdataset", "LRSSL"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        out_root = REPO_ROOT / "artifacts" / "kbs_review_seed2027"
        out_root.mkdir(parents=True, exist_ok=True)
        summary: dict[str, Any] = {"split_seed": 2027, "datasets": {}}
        for ds in args.datasets:
            res = run_dataset(ds, out_root)
            (out_root / f"landmark_ablation_{ds.lower()}.json").write_text(
                json.dumps(res, indent=2), encoding="utf-8"
            )
            summary["datasets"][ds] = res
            if len(args.datasets) == 3:
                (out_root / "landmark_ablation_summary.json").write_text(
                    json.dumps(summary, indent=2), encoding="utf-8"
                )
        if len(args.datasets) == 3:
            print(f"Saved: {out_root / 'landmark_ablation_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
