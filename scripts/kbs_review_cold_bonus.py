"""Task 1: Exact three-arm cold-bonus comparison on cached Split B (seed=2027) fold inputs."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".deps/gensim_sdotfix"))
sys.path.insert(0, str(ROOT))

from eviglow.provenance import load_benchmark_dataset
from eviglow.v6_replication import compute_all_endpoint_metrics


def paired_disease_bootstrap(
    Y: np.ndarray,
    mats: dict[str, np.ndarray],
    comparisons: list[tuple[str, str, str]],
    *,
    n_rep: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Exact paired disease-row bootstrap matching eviglow.v6_replication.conditional_disease_bootstrap."""
    rng = np.random.default_rng(seed)
    n_dis = Y.shape[0]
    boot_idx = rng.integers(0, n_dis, size=(n_rep, n_dis))
    methods = list(mats.keys())
    per_dis_ap = {m: np.array([average_precision_score(Y[i], mats[m][i]) for i in range(n_dis)]) for m in methods}
    sorted_pos, sorted_neg = {}, {}
    for m in methods:
        lm, sm = Y.T, mats[m].T
        sp = np.empty_like(lm)
        for col in range(n_dis):
            sp[:, col] = lm[np.argsort(-sm[:, col], kind="stable"), col]
        sorted_pos[m], sorted_neg[m] = sp.T, 1 - sp.T

    def _fast_ng(sp_mat: np.ndarray, sn_mat: np.ndarray) -> np.ndarray:
        auprs = []
        for s in range(0, len(boot_idx), 200):
            b = boot_idx[s : s + 200]
            tp = np.cumsum(sp_mat[b].sum(axis=1), axis=1, dtype=np.float64)
            fp = np.cumsum(sn_mat[b].sum(axis=1), axis=1, dtype=np.float64)
            tot_p = np.maximum(tp[:, -1:], 1.0)
            auprs.append(np.trapezoid(tp / np.maximum(tp + fp, 1.0), tp / tot_p, axis=1))
        return np.concatenate(auprs)

    ng_aupr_b = {m: _fast_ng(sorted_pos[m], sorted_neg[m]) for m in methods}
    obs_metrics = {m: compute_all_endpoint_metrics(Y, mats[m]) for m in methods}
    out: dict[str, Any] = {}
    for label, a, b in comparisons:
        d_aupr = ng_aupr_b[a] - ng_aupr_b[b]
        d_mac = per_dis_ap[a][boot_idx].mean(axis=1) - per_dis_ap[b][boot_idx].mean(axis=1)
        out[label] = {
            "observed_nguyen_aupr_diff": float(obs_metrics[a]["nguyen_aupr"] - obs_metrics[b]["nguyen_aupr"]),
            "nguyen_aupr_ci95": [float(np.percentile(d_aupr, 2.5)), float(np.percentile(d_aupr, 97.5))],
            "nguyen_aupr_p_gt_0": float(np.mean(d_aupr > 0)),
            "observed_macro_ap_diff": float(obs_metrics[a]["macro_disease_ap"] - obs_metrics[b]["macro_disease_ap"]),
            "macro_ap_ci95": [float(np.percentile(d_mac, 2.5)), float(np.percentile(d_mac, 97.5))],
            "macro_ap_p_gt_0": float(np.mean(d_mac > 0)),
        }
    return out


def _single_npz(stage_dir: Path) -> Path:
    matches = sorted(stage_dir.glob("arrays-*.npz"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected 1 arrays-*.npz in {stage_dir}, found {len(matches)}")
    return matches[0]


def main() -> None:
    outdir = ROOT / "artifacts/kbs_review_seed2027"
    outdir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"split_seed": 2027, "datasets": {}}

    for ds in ("Fdataset", "Cdataset", "LRSSL"):
        slug = ds.lower()
        data = load_benchmark_dataset(ds, ROOT / "data", verify_mondo=False)
        Y = data.didr.astype(np.int64)
        n_dis, n_drg = Y.shape

        rep_dir = ROOT / f"artifacts/v6_rep_seed2027_{slug}"
        ref_oof = np.load(rep_dir / "full_oof_matrices.npz")
        ms_path = ROOT / f"manuscript/results/{slug}_2027.json"
        ms_json = json.loads(ms_path.read_text()) if ms_path.exists() else None

        l0_mat = np.full((n_dis, n_drg), np.nan, dtype=np.float64)
        p0_mat = np.full((n_dis, n_drg), np.nan, dtype=np.float64)
        rx_mat = np.full((n_dis, n_drg), np.nan, dtype=np.float64)
        tx_mat = np.full((n_dis, n_drg), np.nan, dtype=np.float64)
        cg_mat = np.zeros((n_dis, n_drg), dtype=bool)
        v6_cached_mat = np.full((n_dis, n_drg), np.nan, dtype=np.float64)
        cov = np.zeros((n_dis, n_drg), dtype=np.int8)

        for fold in range(10):
            fdir = rep_dir / f"stages/folds/fold{fold + 1:02d}"
            v5_z = np.load(_single_npz(fdir / "v5"))
            sp_z = np.load(_single_npz(fdir / "spectral"))
            pairs = v5_z["pairs"]
            np.testing.assert_array_equal(pairs, sp_z["pairs"])
            r_idx, c_idx = pairs[:, 0], pairs[:, 1]
            l0_mat[r_idx, c_idx] = v5_z["logits"]
            p0_mat[r_idx, c_idx] = v5_z["probs"]
            rx_mat[r_idx, c_idx] = sp_z["rel_x"]
            tx_mat[r_idx, c_idx] = sp_z["tail_x"]
            cg_mat[r_idx, c_idx] = sp_z["cold_gate"].astype(bool)
            v6_cached_mat[r_idx, c_idx] = sp_z["v6_probs"]
            cov[r_idx, c_idx] += 1

        assert int(cov.min()) == 1 and int(cov.max()) == 1, f"{ds}: incomplete OOF coverage"
        np.testing.assert_allclose(p0_mat, ref_oof["v5"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(v6_cached_mat, ref_oof["v6_spectral"], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(cg_mat, ref_oof["cold_mask"].astype(bool))

        # Exact three arms from cached fold logits and spectral features
        l_nobonus = l0_mat + 2.0 * rx_mat + 2.5 * tx_mat
        l_full = l0_mat + 2.0 * rx_mat + (2.5 + 4.0 * cg_mat.astype(np.float64)) * tx_mat
        p_base = expit(l0_mat)
        p_nobonus = expit(l_nobonus)
        p_full = expit(l_full)

        # Verification assertions
        max_full_vs_oof = float(np.max(np.abs(p_full - ref_oof["v6_spectral"])))
        max_base_vs_oof = float(np.max(np.abs(p_base - ref_oof["v5"])))
        warm_mask = ~cg_mat
        max_warm_diff = float(np.max(np.abs(p_full[warm_mask] - p_nobonus[warm_mask])))
        assert max_full_vs_oof < 1e-12, f"{ds}: full formula mismatch {max_full_vs_oof}"
        assert max_base_vs_oof < 1e-12, f"{ds}: base formula mismatch {max_base_vs_oof}"
        assert max_warm_diff == 0.0, f"{ds}: warm entries differ by {max_warm_diff}"

        arms = {
            "base_L0": p_base,
            "no_cold_bonus": p_nobonus,
            "full_eviglow": p_full,
        }
        arm_metrics: dict[str, Any] = {}
        for name, mat in arms.items():
            m = compute_all_endpoint_metrics(Y, mat)
            strata = {}
            for sname, smask in (("cold", cg_mat), ("warm", warm_mask)):
                y_s = Y[smask]
                strata[sname] = {
                    "candidates": int(smask.sum()),
                    "positives": int(y_s.sum()),
                    "pooled_ap": float(average_precision_score(y_s, mat[smask])),
                }
            arm_metrics[name] = {
                "nguyen_aupr": float(m["nguyen_aupr"]),
                "nguyen_auc": float(m["nguyen_auc"]),
                "pooled_ap": float(m["pooled_ap"]),
                "macro_disease_ap": float(m["macro_disease_ap"]),
                "p_at_1": float(m["retrieval"]["1"]["precision"]),
                "p_at_10": float(m["retrieval"]["10"]["precision"]),
                "brier": float(m["brier"]),
                "strata": strata,
            }

        # Optional cross-check against manuscript json if present locally
        ms_matched = None
        if ms_json is not None:
            ms_v6 = ms_json["metrics"]["v6_spectral"]
            for k in ("nguyen_aupr", "nguyen_auc", "pooled_ap", "macro_disease_ap", "brier"):
                np.testing.assert_allclose(arm_metrics["full_eviglow"][k], ms_v6[k], atol=1e-12, rtol=0)
            ms_matched = True

        boot = paired_disease_bootstrap(
            Y,
            arms,
            [
                ("full vs no_cold_bonus", "full_eviglow", "no_cold_bonus"),
                ("no_cold_bonus vs base_L0", "no_cold_bonus", "base_L0"),
                ("full vs base_L0", "full_eviglow", "base_L0"),
            ],
            n_rep=2000,
            seed=2026,
        )

        summary["datasets"][ds] = {
            "checks": {
                "max_abs_full_vs_oof": max_full_vs_oof,
                "max_abs_base_vs_oof": max_base_vs_oof,
                "max_abs_warm_full_vs_nobonus": max_warm_diff,
                "matches_manuscript_json_1e12": ms_matched,
            },
            "arms": arm_metrics,
            "bootstrap": boot,
        }

        print(f"=== {ds} (Split B, seed=2027) ===")
        print(f"  Checks: full_vs_oof={max_full_vs_oof:.2e}, warm_diff={max_warm_diff:.2e}")
        for aname in ("base_L0", "no_cold_bonus", "full_eviglow"):
            am = arm_metrics[aname]
            sc = am["strata"]["cold"]
            sw = am["strata"]["warm"]
            print(
                f"  {aname:15s}: AUPR={am['nguyen_aupr']:.6f} | MacroAP={am['macro_disease_ap']:.5f} | "
                f"ColdAP={sc['pooled_ap']:.4f} ({sc['positives']}/{sc['candidates']}) | "
                f"WarmAP={sw['pooled_ap']:.4f} ({sw['positives']}/{sw['candidates']}) | Brier={am['brier']:.5f}"
            )
        b_fn = boot["full vs no_cold_bonus"]
        print(
            f"  Bootstrap (full - no_bonus): AUPR={b_fn['observed_nguyen_aupr_diff']:+.6f} "
            f"CI95={b_fn['nguyen_aupr_ci95']} | MacroAP={b_fn['observed_macro_ap_diff']:+.5f} CI95={b_fn['macro_ap_ci95']}"
        )

    out_path = outdir / "cold_bonus_seed2027.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
