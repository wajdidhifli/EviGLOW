"""KBS Review Step 4: Pinned fold-isolated DRDM and matched BNNR baselines on Split B (seed=2027).

Runs a 1-fold smoke test on Fdataset Fold 0 when called with `--smoke`.
Runs full 10-fold Split B (`seed=2027`) for DRDM and BNNR across Fdataset, Cdataset, and LRSSL,
combines with cached Split B OMC2, EviGLOW-Base, and EviGLOW OOF matrices, and saves:
  - artifacts/kbs_review_seed2027/drdm_{slug}/oof_matrix.npz
  - artifacts/kbs_review_seed2027/bnnr_{slug}/oof_matrix.npz
  - artifacts/kbs_review_seed2027/baselines_seed2027_summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score, brier_score_loss
from threadpoolctl import threadpool_limits

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eviglow.bnnr import SETTINGS as BNNR_SETTINGS, build_bnnr_input, complete as bnnr_complete
from eviglow.drdm_baseline import DRDM_DEFAULTS, run_drdm_fold
from eviglow.metrics import compute_nguyen_full_matrix_metrics
from eviglow.provenance import build_table_a_splits, extract_fold_pairs, load_benchmark_dataset
from eviglow.similarity import clean_similarity_matrix


def macro_disease_ap(y_true: np.ndarray, scores: np.ndarray) -> float:
    aps = []
    for d in range(y_true.shape[0]):
        row = y_true[d]
        if row.sum() > 0:
            aps.append(float(average_precision_score(row, scores[d])))
    return float(np.mean(aps))


def eval_matrix(y_true: np.ndarray, scores: np.ndarray, cold_mask: np.ndarray) -> dict[str, Any]:
    ng = compute_nguyen_full_matrix_metrics(y_true, scores)
    return {
        "nguyen_aupr": float(ng["nguyen_aupr"]),
        "nguyen_auc": float(ng["nguyen_auc"]),
        "macro_disease_ap": macro_disease_ap(y_true, scores),
        "cold_pooled_ap": float(average_precision_score(y_true[cold_mask], scores[cold_mask])),
        "warm_pooled_ap": float(average_precision_score(y_true[~cold_mask], scores[~cold_mask])),
        "brier_clipped01": float(brier_score_loss(y_true.ravel(), np.clip(scores.ravel(), 0.0, 1.0))),
    }


def paired_disease_bootstrap(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    *,
    n_rep: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_dis = y_true.shape[0]
    obs_a = compute_nguyen_full_matrix_metrics(y_true, scores_a)["nguyen_aupr"]
    obs_b = compute_nguyen_full_matrix_metrics(y_true, scores_b)["nguyen_aupr"]
    obs_diff = float(obs_a - obs_b)

    pos_rows = y_true.sum(axis=1) > 0
    ap_a_row = np.full(n_dis, np.nan, dtype=np.float64)
    ap_b_row = np.full(n_dis, np.nan, dtype=np.float64)
    for d in np.flatnonzero(pos_rows):
        ap_a_row[d] = float(average_precision_score(y_true[d], scores_a[d]))
        ap_b_row[d] = float(average_precision_score(y_true[d], scores_b[d]))
    obs_map_diff = float(np.nanmean(ap_a_row) - np.nanmean(ap_b_row))

    diffs_aupr = np.empty(n_rep, dtype=np.float64)
    diffs_map = np.empty(n_rep, dtype=np.float64)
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

    va = diffs_aupr[np.isfinite(diffs_aupr)]
    vm = diffs_map[np.isfinite(diffs_map)]
    return {
        "n_rep": int(n_rep),
        "seed": int(seed),
        "aupr_diff": obs_diff,
        "aupr_ci95": [float(np.percentile(va, 2.5)), float(np.percentile(va, 97.5))],
        "aupr_p_le_0": float(np.mean(va <= 0.0)),
        "macro_ap_diff": obs_map_diff,
        "macro_ap_ci95": [float(np.percentile(vm, 2.5)), float(np.percentile(vm, 97.5))],
        "macro_ap_p_le_0": float(np.mean(vm <= 0.0)),
    }


def run_smoke(device_str: str) -> None:
    data = load_benchmark_dataset("Fdataset", REPO_ROOT / "data", verify_mondo=False)
    splits = build_table_a_splits(data.didr, n_folds=10, seed=2027)
    outer = extract_fold_pairs(data.didr, splits["fold_matrix"], 0)
    train_pos = outer["train_pairs"][outer["train_labels"] == 1]
    test_pairs = outer["test_pairs"]
    test_labels = outer["test_labels"]

    t0 = time.perf_counter()
    scores, meta = run_drdm_fold(
        n_diseases=data.n_diseases,
        n_drugs=data.n_drugs,
        train_pos_pairs=train_pos,
        test_pairs=test_pairs,
        disease_sim=data.disease_sim,
        drug_sim=data.drug_sim,
        fold_seed=10,
        device_str=device_str,
    )
    elapsed = time.perf_counter() - t0
    ap = float(average_precision_score(test_labels, scores))
    print(
        f"[DRDM SMOKE Fdataset Fold 0] device={meta['device']} | elapsed={elapsed:.2f}s | "
        f"pos_weight={meta['pos_weight']:.2f} | fold_AP={ap:.5f} | "
        f"score_range=[{scores.min():.4f}, {scores.max():.4f}] | "
        f"loss_trace={[round(x, 4) for x in meta['loss_checkpoints']]}",
        flush=True,
    )


def run_drdm_dataset(dataset_name: str, out_root: Path, device_str: str) -> tuple[np.ndarray, list[dict[str, Any]]]:
    slug = dataset_name.lower()
    data = load_benchmark_dataset(dataset_name, REPO_ROOT / "data", verify_mondo=False)
    splits = build_table_a_splits(data.didr, n_folds=10, seed=2027)
    ckpt_dir = out_root / f"drdm_{slug}" / "folds"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    oof = np.full(data.didr.shape, np.nan, dtype=np.float64)
    metas: list[dict[str, Any]] = []
    for fold in range(10):
        outer = extract_fold_pairs(data.didr, splits["fold_matrix"], fold)
        train_pos = outer["train_pairs"][outer["train_labels"] == 1]
        test_pairs = outer["test_pairs"]
        d_t, r_t = test_pairs[:, 0], test_pairs[:, 1]
        ckpt = ckpt_dir / f"fold{fold + 1:02d}.npz"
        meta_p = ckpt_dir / f"fold{fold + 1:02d}.json"
        if ckpt.exists() and meta_p.exists():
            with np.load(ckpt) as ck:
                scores = ck["scores"]
                assert np.array_equal(ck["pairs"], test_pairs)
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            tag = "cached"
        else:
            t0 = time.perf_counter()
            scores, meta = run_drdm_fold(
                n_diseases=data.n_diseases,
                n_drugs=data.n_drugs,
                train_pos_pairs=train_pos,
                test_pairs=test_pairs,
                disease_sim=data.disease_sim,
                drug_sim=data.drug_sim,
                fold_seed=10,  # upstream trial 0 uses fixed seed=10; per-fold isolation via fresh init
                device_str=device_str,
            )
            meta["elapsed_sec"] = float(time.perf_counter() - t0)
            np.savez_compressed(ckpt, pairs=test_pairs, scores=scores)
            meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            tag = f"{meta['elapsed_sec']:.1f}s"
        oof[d_t, r_t] = scores
        metas.append(meta)
        ap = float(average_precision_score(outer["test_labels"], scores))
        print(f"[DRDM:{dataset_name}] Fold {fold + 1:02d}/10 ({tag}) | fold_AP={ap:.5f}", flush=True)

    assert not np.isnan(oof).any()
    np.savez_compressed(out_root / f"drdm_{slug}" / "oof_matrix.npz", scores=oof)
    return oof, metas


def run_bnnr_dataset(dataset_name: str, out_root: Path) -> np.ndarray:
    slug = dataset_name.lower()
    data = load_benchmark_dataset(dataset_name, REPO_ROOT / "data", verify_mondo=False)
    splits = build_table_a_splits(data.didr, n_folds=10, seed=2027)
    ckpt_dir = out_root / f"bnnr_{slug}" / "folds"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Ensure exact symmetry & [0,1] bounds as required by build_bnnr_input
    Sd = clean_similarity_matrix(data.disease_sim).astype(np.float64)
    np.fill_diagonal(Sd, 1.0)
    Sr = clean_similarity_matrix(data.drug_sim).astype(np.float64)
    np.fill_diagonal(Sr, 1.0)

    oof = np.full(data.didr.shape, np.nan, dtype=np.float64)
    for fold in range(10):
        outer = extract_fold_pairs(data.didr, splits["fold_matrix"], fold)
        train_pos = outer["train_pairs"][outer["train_labels"] == 1]
        test_pairs = outer["test_pairs"]
        d_t, r_t = test_pairs[:, 0], test_pairs[:, 1]
        ckpt = ckpt_dir / f"fold{fold + 1:02d}.npz"
        if ckpt.exists():
            with np.load(ckpt) as ck:
                scores = ck["scores"]
                assert np.array_equal(ck["pairs"], test_pairs)
            tag = "cached"
        else:
            t0 = time.perf_counter()
            Y_train = np.zeros(data.didr.shape, dtype=np.float64)
            Y_train[train_pos[:, 0], train_pos[:, 1]] = 1.0
            T, obs = build_bnnr_input(Y_train, Sd, Sr)
            W, diag = bnnr_complete(T, obs, **BNNR_SETTINGS)
            # In build_bnnr_input, T = [[drug, train.T], [train, disease]], so train block is W[nr:, :nr]
            nr = data.n_drugs
            pred_mat = W[nr:, :nr]
            scores = pred_mat[d_t, r_t].astype(np.float64)
            np.savez_compressed(ckpt, pairs=test_pairs, scores=scores)
            it_cnt = diag.get("iter", diag.get("reported_iter", diag.get("updates", "?")))
            tag = f"{time.perf_counter() - t0:.1f}s (iter={it_cnt})"
        oof[d_t, r_t] = scores
        ap = float(average_precision_score(outer["test_labels"], scores))
        print(f"[BNNR:{dataset_name}] Fold {fold + 1:02d}/10 ({tag}) | fold_AP={ap:.5f}", flush=True)

    assert not np.isnan(oof).any()
    np.savez_compressed(out_root / f"bnnr_{slug}" / "oof_matrix.npz", scores=oof)
    return oof


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--datasets", nargs="+", default=["Fdataset", "Cdataset", "LRSSL"])
    parser.add_argument("--write-summary", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    if args.smoke:
        run_smoke(args.device)
        return

    out_root = REPO_ROOT / "artifacts" / "kbs_review_seed2027"
    out_root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "split_seed": 2027,
        "drdm_defaults": DRDM_DEFAULTS,
        "drdm_commit": "0f974f01a6d4a4747e671635c4f0d66e054534b8",
        "bnnr_settings": BNNR_SETTINGS,
        "datasets": {},
    }

    for ds in args.datasets:
        slug = ds.lower()
        data = load_benchmark_dataset(ds, REPO_ROOT / "data", verify_mondo=False)
        y_true = data.didr.astype(np.int64)
        ref = np.load(REPO_ROOT / f"artifacts/v6_rep_seed2027_{slug}/full_oof_matrices.npz")
        cold_mask = ref["cold_mask"].astype(bool)

        drdm_oof, drdm_metas = run_drdm_dataset(ds, out_root, args.device)
        with threadpool_limits(limits=args.threads):
            bnnr_oof = run_bnnr_dataset(ds, out_root)

        omc2_oof = ref["omc2"]
        base_oof = ref["v5"]
        eviglow_oof = ref["v6_spectral"]

        methods = {
            "BNNR": eval_matrix(y_true, bnnr_oof, cold_mask),
            "OMC2": eval_matrix(y_true, omc2_oof, cold_mask),
            "DRDM": eval_matrix(y_true, drdm_oof, cold_mask),
            "EviGLOW_Base": eval_matrix(y_true, base_oof, cold_mask),
            "EviGLOW": eval_matrix(y_true, eviglow_oof, cold_mask),
        }
        boots = {
            "EviGLOW_minus_DRDM": paired_disease_bootstrap(y_true, eviglow_oof, drdm_oof, n_rep=2000, seed=2026),
            "EviGLOW_minus_OMC2": paired_disease_bootstrap(y_true, eviglow_oof, omc2_oof, n_rep=2000, seed=2026),
            "EviGLOW_minus_BNNR": paired_disease_bootstrap(y_true, eviglow_oof, bnnr_oof, n_rep=2000, seed=2026),
        }
        ds_payload = {
            "methods": methods,
            "bootstraps": boots,
            "drdm_fold_meta": drdm_metas,
        }
        (out_root / f"baselines_seed2027_{slug}.json").write_text(
            json.dumps(ds_payload, indent=2), encoding="utf-8"
        )
        summary["datasets"][ds] = ds_payload
        if args.write_summary or len(args.datasets) == 3:
            (out_root / "baselines_seed2027_summary.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
        print(f"\n=== {ds} Split B (seed=2027) Baselines ===", flush=True)
        for mname, m in methods.items():
            print(
                f"  {mname:14s}: AUPR={m['nguyen_aupr']:.6f} | AUC={m['nguyen_auc']:.6f} | "
                f"MacroAP={m['macro_disease_ap']:.5f} | ColdAP={m['cold_pooled_ap']:.4f} | WarmAP={m['warm_pooled_ap']:.4f}",
                flush=True,
            )
        for bname, b in boots.items():
            print(
                f"  {bname:20s}: dAUPR={b['aupr_diff']:+.6f} CI95={b['aupr_ci95']} (p<=0: {b['aupr_p_le_0']:.4f}) | "
                f"dMacroAP={b['macro_ap_diff']:+.5f} CI95={b['macro_ap_ci95']}",
                flush=True,
            )

    if args.write_summary or len(args.datasets) == 3:
        print(f"Saved: {out_root / 'baselines_seed2027_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
