"""Split B (seed=2027) DRDM loss-exclusion sensitivity check + No-cold-bonus paired intervals.

Runs DRDM with `exclude_heldout_from_loss=True` (identical Split B folds, seeds, graph construction,
training-derived `pos_weight`, and 200-epoch schedule; changing ONLY whether held-out positions enter
the BCE loss as zeros). Checkpoints every fold under `artifacts/kbs_review_seed2027/drdm_excl_loss_{slug}/`.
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
from scipy.special import expit
from sklearn.metrics import average_precision_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eviglow.drdm_baseline import DRDM_DEFAULTS, run_drdm_fold
from eviglow.metrics import compute_nguyen_full_matrix_metrics
from eviglow.provenance import build_table_a_splits, extract_fold_pairs, load_benchmark_dataset


def p_at_k(y: np.ndarray, s: np.ndarray, k: int) -> float:
    return float(np.mean([y[d, np.argsort(-s[d], kind="stable")[:k]].mean() for d in range(y.shape[0])]))


def macro_ap(y: np.ndarray, s: np.ndarray) -> float:
    return float(np.mean([average_precision_score(y[d], s[d]) for d in range(y.shape[0]) if y[d].sum() > 0]))


def eval_mat(y: np.ndarray, s: np.ndarray, cold_mask: np.ndarray) -> dict[str, float]:
    ng = compute_nguyen_full_matrix_metrics(y, s)
    return {
        "nguyen_aupr": float(ng["nguyen_aupr"]),
        "nguyen_auc": float(ng["nguyen_auc"]),
        "pooled_ap": float(average_precision_score(y.ravel(), s.ravel())),
        "macro_disease_ap": macro_ap(y, s),
        "p_at_1": p_at_k(y, s, 1),
        "p_at_10": p_at_k(y, s, 10),
        "cold_pooled_ap": float(average_precision_score(y[cold_mask], s[cold_mask])),
        "warm_pooled_ap": float(average_precision_score(y[~cold_mask], s[~cold_mask])),
    }


def paired_boot(y: np.ndarray, sa: np.ndarray, sb: np.ndarray, *, n_rep: int = 2000, seed: int = 2026) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    nd = y.shape[0]
    obs = float(
        compute_nguyen_full_matrix_metrics(y, sa)["nguyen_aupr"]
        - compute_nguyen_full_matrix_metrics(y, sb)["nguyen_aupr"]
    )
    pos_rows = y.sum(axis=1) > 0
    apa = np.full(nd, np.nan)
    apb = np.full(nd, np.nan)
    for d in np.flatnonzero(pos_rows):
        apa[d] = float(average_precision_score(y[d], sa[d]))
        apb[d] = float(average_precision_score(y[d], sb[d]))
    obs_map = float(np.nanmean(apa) - np.nanmean(apb))

    da = np.empty(n_rep)
    dm = np.empty(n_rep)
    for rep in range(n_rep):
        idx = rng.integers(0, nd, size=nd)
        ys = y[idx]
        if ys.sum() == 0:
            da[rep] = np.nan
            dm[rep] = np.nan
            continue
        da[rep] = (
            compute_nguyen_full_matrix_metrics(ys, sa[idx])["nguyen_aupr"]
            - compute_nguyen_full_matrix_metrics(ys, sb[idx])["nguyen_aupr"]
        )
        dm[rep] = float(np.nanmean(apa[idx]) - np.nanmean(apb[idx]))
    va = da[np.isfinite(da)]
    vm = dm[np.isfinite(dm)]
    return {
        "aupr_diff": obs,
        "aupr_ci95": [float(np.percentile(va, 2.5)), float(np.percentile(va, 97.5))],
        "macro_ap_diff": obs_map,
        "macro_ap_ci95": [float(np.percentile(vm, 2.5)), float(np.percentile(vm, 97.5))],
    }


def load_no_cold_bonus_probs(dataset_name: str, shape: tuple[int, int]) -> np.ndarray:
    slug = dataset_name.lower()
    st_root = REPO_ROOT / f"artifacts/v6_rep_seed2027_{slug}/stages/folds"
    nb = np.full(shape, np.nan, dtype=np.float64)
    for f in range(1, 11):
        v5_m = json.loads((st_root / f"fold{f:02d}/v5/stage.json").read_text())
        v5_a = np.load(st_root / f"fold{f:02d}/v5" / v5_m["arrays_file"])
        sp_m = json.loads((st_root / f"fold{f:02d}/spectral/stage.json").read_text())
        sp_a = np.load(st_root / f"fold{f:02d}/spectral" / sp_m["arrays_file"])
        d, r = v5_a["pairs"][:, 0], v5_a["pairs"][:, 1]
        nb[d, r] = v5_a["logits"] + 2.0 * sp_a["rel_x"] + 2.5 * sp_a["tail_x"]
    assert not np.isnan(nb).any()
    return expit(np.clip(nb, -30.0, 30.0))


def run_dataset(dataset_name: str, out_root: Path, device_str: str) -> dict[str, Any]:
    slug = dataset_name.lower()
    data = load_benchmark_dataset(dataset_name, REPO_ROOT / "data", verify_mondo=False)
    y = data.didr.astype(np.int64)
    splits = build_table_a_splits(y, n_folds=10, seed=2027)

    ckpt_dir = out_root / f"drdm_excl_loss_{slug}" / "folds"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    oof = np.full(y.shape, np.nan, dtype=np.float64)
    metas: list[dict[str, Any]] = []
    for fold in range(10):
        outer = extract_fold_pairs(y, splits["fold_matrix"], fold)
        train_pairs = outer["train_pairs"]
        train_pos = train_pairs[outer["train_labels"] == 1]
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
                fold_seed=10,
                device_str=device_str,
                exclude_heldout_from_loss=True,
                train_pairs=train_pairs,
            )
            meta["elapsed_sec"] = float(time.perf_counter() - t0)
            np.savez_compressed(ckpt, pairs=test_pairs, scores=scores)
            meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            tag = f"{meta['elapsed_sec']:.1f}s"

        oof[d_t, r_t] = scores
        metas.append(meta)
        ap = float(average_precision_score(outer["test_labels"], scores))
        print(f"[DRDM-ExclLoss:{dataset_name}] Fold {fold + 1:02d}/10 ({tag}) | fold_AP={ap:.5f}", flush=True)

    assert not np.isnan(oof).any()
    np.savez_compressed(out_root / f"drdm_excl_loss_{slug}" / "oof_matrix.npz", scores=oof)

    ref = np.load(REPO_ROOT / f"artifacts/v6_rep_seed2027_{slug}/full_oof_matrices.npz")
    cold_mask = ref["cold_mask"].astype(bool)
    drdm_up = np.load(out_root / f"drdm_{slug}/oof_matrix.npz")["scores"]
    bnnr_s = np.load(out_root / f"bnnr_{slug}/oof_matrix.npz")["scores"]
    omc2_s = ref["omc2"]
    eviglow_s = ref["v6_spectral"]
    no_bonus_s = load_no_cold_bonus_probs(dataset_name, y.shape)

    m_excl = eval_mat(y, oof, cold_mask)
    m_up = eval_mat(y, drdm_up, cold_mask)
    m_nb = eval_mat(y, no_bonus_s, cold_mask)

    boots = {
        "DRDM_excl_minus_DRDM_upstream": paired_boot(y, oof, drdm_up),
        "EviGLOW_minus_DRDM_excl": paired_boot(y, eviglow_s, oof),
        "NoBonus_minus_DRDM_excl": paired_boot(y, no_bonus_s, oof),
        "NoBonus_minus_DRDM_upstream": paired_boot(y, no_bonus_s, drdm_up),
        "NoBonus_minus_OMC2": paired_boot(y, no_bonus_s, omc2_s),
        "NoBonus_minus_BNNR": paired_boot(y, no_bonus_s, bnnr_s),
    }
    payload = {
        "dataset": dataset_name,
        "split_seed": 2027,
        "drdm_excl_loss": m_excl,
        "drdm_upstream": m_up,
        "no_cold_bonus": m_nb,
        "bootstraps": boots,
        "fold_meta": metas,
    }
    (out_root / f"drdm_excl_loss_{slug}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\n=== {dataset_name} Split B DRDM Loss-Exclusion & No-Bonus Comparisons ===", flush=True)
    print(
        f"  DRDM (upstream)  : AUPR={m_up['nguyen_aupr']:.6f} | AUC={m_up['nguyen_auc']:.6f} | "
        f"MacroAP={m_up['macro_disease_ap']:.5f} | ColdAP={m_up['cold_pooled_ap']:.4f} | WarmAP={m_up['warm_pooled_ap']:.4f}",
        flush=True,
    )
    print(
        f"  DRDM (excl loss) : AUPR={m_excl['nguyen_aupr']:.6f} | AUC={m_excl['nguyen_auc']:.6f} | "
        f"MacroAP={m_excl['macro_disease_ap']:.5f} | ColdAP={m_excl['cold_pooled_ap']:.4f} | WarmAP={m_excl['warm_pooled_ap']:.4f}",
        flush=True,
    )
    for k, b in boots.items():
        print(f"  {k:30s}: dAUPR={b['aupr_diff']:+.6f} CI95={b['aupr_ci95']} | dMacroAP={b['macro_ap_diff']:+.5f}", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["Fdataset", "Cdataset", "LRSSL"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    out_root = REPO_ROOT / "artifacts" / "kbs_review_seed2027"
    out_root.mkdir(parents=True, exist_ok=True)
    for ds in args.datasets:
        run_dataset(ds, out_root, args.device)


if __name__ == "__main__":
    main()
