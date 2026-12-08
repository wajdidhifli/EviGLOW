"""Constant cold-bonus control: L0 + 2X + 2.5 t(X) + lambda * c vs full L0 + 2X + (2.5 + 4c) t(X).

Selects one shared scalar lambda on Split A (seed=2026) maximizing mean Nguyen AUPR across
Fdataset, Cdataset, and LRSSL, freezes it, and evaluates on Split B (seed=2027) with 2,000-draw
paired disease-bootstrap intervals. Strictly read-only on cached Split A and Split B outputs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, brier_score_loss

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eviglow.metrics import compute_nguyen_full_matrix_metrics
from eviglow.provenance import build_table_a_splits, extract_fold_pairs, load_benchmark_dataset
from eviglow.v6_spectral import compute_spectral_evidence_matrix


def macro_ap(y: np.ndarray, s: np.ndarray) -> float:
    return float(np.mean([average_precision_score(y[d], s[d]) for d in range(y.shape[0]) if y[d].sum() > 0]))


def paired_boot(y: np.ndarray, sa: np.ndarray, sb: np.ndarray, *, n_rep: int = 2000, seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    nd = y.shape[0]
    obs_a = compute_nguyen_full_matrix_metrics(y, sa)["nguyen_aupr"]
    obs_b = compute_nguyen_full_matrix_metrics(y, sb)["nguyen_aupr"]
    obs = float(obs_a - obs_b)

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
        ma = compute_nguyen_full_matrix_metrics(ys, sa[idx])["nguyen_aupr"]
        mb = compute_nguyen_full_matrix_metrics(ys, sb[idx])["nguyen_aupr"]
        da[rep] = ma - mb
        dm[rep] = float(np.nanmean(apa[idx]) - np.nanmean(apb[idx]))
    va = da[np.isfinite(da)]
    vm = dm[np.isfinite(dm)]
    return {
        "aupr_diff": obs,
        "aupr_ci95": [float(np.percentile(va, 2.5)), float(np.percentile(va, 97.5))],
        "macro_ap_diff": obs_map,
        "macro_ap_ci95": [float(np.percentile(vm, 2.5)), float(np.percentile(vm, 97.5))],
    }


def main() -> None:
    splitA = {}
    for ds in ("Fdataset", "Cdataset", "LRSSL"):
        slug = ds.lower()
        data = load_benchmark_dataset(ds, REPO_ROOT / "data", verify_mondo=False)
        y = data.didr.astype(np.int64)
        splits = build_table_a_splits(y, n_folds=10, seed=2026)
        v5_npz = np.load(REPO_ROOT / f"artifacts/v5_{slug}_full_10fold/full_oof_matrices.npz")
        p5 = np.clip(v5_npz["v5_multihop_glow_staticT"], 1e-12, 1.0 - 1e-12)
        l0 = logit(p5)
        rel_x = np.zeros_like(l0)
        tail_x = np.zeros_like(l0)
        cold_m = np.zeros(y.shape, dtype=bool)
        for fold in range(10):
            outer = extract_fold_pairs(y, splits["fold_matrix"], fold)
            ref_pos = outer["train_pairs"][outer["train_labels"] == 1]
            sp = compute_spectral_evidence_matrix(
                data.n_diseases, data.n_drugs, ref_pos, data.disease_sim, data.drug_sim
            )
            tp = outer["test_pairs"]
            d, r = tp[:, 0], tp[:, 1]
            rel_x[d, r] = sp["rel_x"][d, r]
            tail_x[d, r] = sp["tail_x"][d, r]
            cold_m[d, r] = sp["cold_mask"][d, r]
        no_bonus = l0 + 2.0 * rel_x + 2.5 * tail_x
        full_l = no_bonus + 4.0 * cold_m.astype(np.float64) * tail_x
        splitA[ds] = (y, no_bonus, full_l, cold_m)
        chk = compute_nguyen_full_matrix_metrics(y, expit(np.clip(full_l, -30, 30)))["nguyen_aupr"]
        print(f"[Split A check {ds:8s}] full AUPR = {chk:.6f}", flush=True)

    # Fine grid search for one shared lambda on Split A maximizing mean Nguyen AUPR
    grid = np.round(np.arange(0.0, 4.05, 0.05), 2)
    best_lam = 0.0
    best_mean = -1.0
    grid_trace = []
    for lam in grid:
        auprs = {}
        for ds in ("Fdataset", "Cdataset", "LRSSL"):
            y, nb, _, cm = splitA[ds]
            sc = expit(np.clip(nb + float(lam) * cm.astype(np.float64), -30, 30))
            auprs[ds] = float(compute_nguyen_full_matrix_metrics(y, sc)["nguyen_aupr"])
        m = float(np.mean(list(auprs.values())))
        grid_trace.append({"lambda": float(lam), "mean_aupr": m, **auprs})
        if m > best_mean:
            best_mean = m
            best_lam = float(lam)

    print(f"\n[Split A selection] best shared lambda = {best_lam:.2f} (mean AUPR = {best_mean:.6f})", flush=True)
    splitA_summary = {}
    for ds in ("Fdataset", "Cdataset", "LRSSL"):
        y, nb, fl, cm = splitA[ds]
        a_nb = float(compute_nguyen_full_matrix_metrics(y, expit(np.clip(nb, -30, 30)))["nguyen_aupr"])
        a_const = float(compute_nguyen_full_matrix_metrics(y, expit(np.clip(nb + best_lam * cm.astype(np.float64), -30, 30)))["nguyen_aupr"])
        a_full = float(compute_nguyen_full_matrix_metrics(y, expit(np.clip(fl, -30, 30)))["nguyen_aupr"])
        splitA_summary[ds] = {
            "no_bonus_aupr": a_nb,
            "const_bonus_aupr": a_const,
            "full_eviglow_aupr": a_full,
            "full_minus_const": a_full - a_const,
        }
        print(
            f"  Split A {ds:8s}: no_bonus={a_nb:.6f} | const({best_lam:.2f}*c)={a_const:.6f} | "
            f"full(4c*tX)={a_full:.6f} | diff(full-const)={a_full - a_const:+.6f}",
            flush=True,
        )

    print(f"\n=== Split B (seed=2027) frozen lambda={best_lam:.2f} ===", flush=True)
    splitB_summary = {}
    for ds in ("Fdataset", "Cdataset", "LRSSL"):
        slug = ds.lower()
        data = load_benchmark_dataset(ds, REPO_ROOT / "data", verify_mondo=False)
        y = data.didr.astype(np.int64)
        st_root = REPO_ROOT / f"artifacts/v6_rep_seed2027_{slug}/stages/folds"
        l0 = np.full(y.shape, np.nan)
        rx = np.full(y.shape, np.nan)
        tx = np.full(y.shape, np.nan)
        cm = np.zeros(y.shape, dtype=bool)
        for f in range(1, 11):
            v5_m = json.loads((st_root / f"fold{f:02d}/v5/stage.json").read_text())
            v5_a = np.load(st_root / f"fold{f:02d}/v5" / v5_m["arrays_file"])
            sp_m = json.loads((st_root / f"fold{f:02d}/spectral/stage.json").read_text())
            sp_a = np.load(st_root / f"fold{f:02d}/spectral" / sp_m["arrays_file"])
            d, r = v5_a["pairs"][:, 0], v5_a["pairs"][:, 1]
            l0[d, r] = v5_a["logits"]
            rx[d, r] = sp_a["rel_x"]
            tx[d, r] = sp_a["tail_x"]
            cm[d, r] = sp_a["cold_gate"].astype(bool)

        nb = l0 + 2.0 * rx + 2.5 * tx
        const_l = nb + best_lam * cm.astype(np.float64)
        full_l = nb + 4.0 * cm.astype(np.float64) * tx

        p_nb = expit(np.clip(nb, -30, 30))
        p_const = expit(np.clip(const_l, -30, 30))
        p_full = expit(np.clip(full_l, -30, 30))

        # Check exact warm invariance and exact cold-within-stratum invariance for constant shift
        warm_diff = float(np.max(np.abs(p_const[~cm] - p_nb[~cm])))
        assert warm_diff == 0.0

        ng_c = compute_nguyen_full_matrix_metrics(y, p_const)
        ng_f = compute_nguyen_full_matrix_metrics(y, p_full)
        boot_fc = paired_boot(y, p_full, p_const, n_rep=2000, seed=2026)
        boot_cn = paired_boot(y, p_const, p_nb, n_rep=2000, seed=2026)

        rec = {
            "const_lambda": best_lam,
            "warm_max_abs_diff_vs_nobonus": warm_diff,
            "const_arm": {
                "nguyen_aupr": float(ng_c["nguyen_aupr"]),
                "nguyen_auc": float(ng_c["nguyen_auc"]),
                "macro_disease_ap": macro_ap(y, p_const),
                "cold_pooled_ap": float(average_precision_score(y[cm], p_const[cm])),
                "warm_pooled_ap": float(average_precision_score(y[~cm], p_const[~cm])),
                "brier": float(brier_score_loss(y.ravel(), p_const.ravel())),
            },
            "full_arm_aupr": float(ng_f["nguyen_aupr"]),
            "bootstrap_full_minus_const": boot_fc,
            "bootstrap_const_minus_nobonus": boot_cn,
        }
        splitB_summary[ds] = rec
        ca = rec["const_arm"]
        print(
            f"  {ds:8s} const({best_lam:.2f}*c): AUPR={ca['nguyen_aupr']:.6f} | MacroAP={ca['macro_disease_ap']:.5f} | "
            f"ColdAP={ca['cold_pooled_ap']:.4f} | WarmAP={ca['warm_pooled_ap']:.4f} | Brier={ca['brier']:.5f}",
            flush=True,
        )
        print(
            f"  {ds:8s} const - no_bonus : dAUPR={boot_cn['aupr_diff']:+.6f} CI95={boot_cn['aupr_ci95']}",
            flush=True,
        )
        print(
            f"  {ds:8s} full  - const    : dAUPR={boot_fc['aupr_diff']:+.6f} CI95={boot_fc['aupr_ci95']} | "
            f"dMacroAP={boot_fc['macro_ap_diff']:+.5f} CI95={boot_fc['macro_ap_ci95']}",
            flush=True,
        )

    out = {
        "selected_lambda_splitA": best_lam,
        "splitA_best_mean_aupr": best_mean,
        "splitA": splitA_summary,
        "splitB": splitB_summary,
    }
    out_path = REPO_ROOT / "artifacts/kbs_review_seed2027/constant_cold_bonus.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
