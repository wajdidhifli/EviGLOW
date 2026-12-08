"""Unified 3-dataset 10-fold statistical summary, LRSSL oncology analysis, case studies, and perturbation faithfulness."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss
import torch
from threadpoolctl import threadpool_limits

from eviglow.bnnr_full import full_ranking_metrics
from eviglow.checkpoints import atomic_json
from eviglow.metrics import compute_nguyen_full_matrix_metrics
from eviglow.provenance import build_table_a_splits, extract_fold_pairs, load_benchmark_dataset
from eviglow.v3_model import clean_similarity_matrix
from eviglow.v5_calibrated import (
    VARIANTS,
    _load_dataset_episode_inputs,
    compute_raw_multihop_priors,
    explain_v5_pair,
    predict_v5_pairs,
    train_v5_episode,
)

ONCOLOGY_REGEX = re.compile(
    r"(carcinoma|cancer|leukemia|lymphoma|melanoma|sarcoma|myeloma|glioma|neoplasm|tumor|tumour|neuroblastoma|hepatoblastoma|retinoblastoma|osteosarcoma)",
    re.I,
)


def anchored_nguyen_aupr(labels: np.ndarray, scores: np.ndarray) -> float:
    label_mat = labels.astype(np.int64).T
    score_mat = scores.T
    n_cols = label_mat.shape[1]
    ls = np.empty_like(label_mat)
    for col in range(n_cols):
        ls[:, col] = label_mat[np.argsort(-score_mat[:, col], kind="stable"), col]
    tp = np.cumsum((ls > 0).sum(axis=1), dtype=np.float64)
    fp = np.cumsum((ls == 0).sum(axis=1), dtype=np.float64)
    rec = tp / float(label_mat.sum())
    prec = tp / np.maximum(tp + fp, 1.0)
    return float(np.trapezoid(np.concatenate([[prec[0]], prec]), np.concatenate([[0.0], rec])))


def load_all_dataset_matrices(repo_root: Path, dataset_name: str) -> tuple[np.ndarray, dict[str, np.ndarray], Any]:
    data = load_benchmark_dataset(dataset_name, repo_root / "data", verify_mondo=False)
    Y = data.didr.astype(np.int64)
    slug = dataset_name.lower()
    v5_npz = np.load(repo_root / f"artifacts/v5_{slug}_full_10fold/full_oof_matrices.npz")
    mats = {
        "v5_multihop_glow": v5_npz["v5_multihop_glow_staticT"],
        "v5_multihop_noglow": v5_npz["v5_multihop_noglow"],
    }
    if dataset_name == "Fdataset":
        mats["glow_task_expanded"] = v5_npz["glow_task_expanded"]
        mats["bnnr_python"] = v5_npz["bnnr_python"]
        mats["omc2_python"] = v5_npz["omc2_python"]
    else:
        ref_npz = np.load(repo_root / f"artifacts/reference_expansion_oof_seed2026/{slug}/full_oof_matrices.npz")
        mats["glow_task_expanded"] = ref_npz["glow_task_expanded"]
        mats["bnnr_python"] = ref_npz["bnnr_python"]
        mats["omc2_python"] = v5_npz["omc2_python"]
    return Y, mats, data


def disease_bootstrap(Y: np.ndarray, mats: dict[str, np.ndarray], *, n_rep: int = 2000, seed: int = 2026) -> dict[str, Any]:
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
        out = []
        for s in range(0, len(boot_idx), 200):
            b = boot_idx[s : s + 200]
            tp = np.cumsum(sp_mat[b].sum(axis=1), axis=1, dtype=np.float64)
            fp = np.cumsum(sn_mat[b].sum(axis=1), axis=1, dtype=np.float64)
            out.append(np.trapezoid(tp / np.maximum(tp + fp, 1.0), tp / tp[:, -1:], axis=1))
        return np.concatenate(out)

    ng_b = {m: _fast_ng(sorted_pos[m], sorted_neg[m]) for m in methods}
    comparisons = [
        ("v5_glow vs v2", "v5_multihop_glow", "glow_task_expanded"),
        ("v5_glow vs BNNR", "v5_multihop_glow", "bnnr_python"),
        ("v5_glow vs v5_noglow", "v5_multihop_glow", "v5_multihop_noglow"),
        ("v5_glow vs OMC2", "v5_multihop_glow", "omc2_python"),
    ]
    res: dict[str, Any] = {}
    for label, a, b in comparisons:
        d_ng = ng_b[a] - ng_b[b]
        d_mac = per_dis_ap[a][boot_idx].mean(axis=1) - per_dis_ap[b][boot_idx].mean(axis=1)
        res[label] = {
            "nguyen_aupr_diff_mean": float(d_ng.mean()),
            "nguyen_aupr_ci95": [float(np.percentile(d_ng, 2.5)), float(np.percentile(d_ng, 97.5))],
            "nguyen_aupr_p_gt_0": float(np.mean(d_ng > 0)),
            "macro_ap_diff_mean": float(d_mac.mean()),
            "macro_ap_ci95": [float(np.percentile(d_mac, 2.5)), float(np.percentile(d_mac, 97.5))],
            "macro_ap_p_gt_0": float(np.mean(d_mac > 0)),
        }
    return res


def run_fdataset_faithfulness_fold1(repo_root: Path) -> dict[str, Any]:
    """Train Fold 1 episode 0 of v5_multihop_glow and verify local-neighbor & GLOW-anchor perturbation faithfulness."""
    data = load_benchmark_dataset("Fdataset", repo_root / "data", verify_mondo=False)
    splits = build_table_a_splits(data.didr, n_folds=10, seed=2026)
    outer, ep_inputs = _load_dataset_episode_inputs(repo_root, "Fdataset", data, splits, 0)
    outer_train_pos = outer["train_pairs"][outer["train_labels"] == 1]

    e, support, queries, labels, ws, init_glow, init_walk, h_g, h_w, fg, ep_seed = ep_inputs[0]
    vflags = VARIANTS["v5_multihop_glow_staticT"]
    model, info = train_v5_episode(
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
        variant_cfg=vflags,
        seed=ep_seed,
    )
    # Refresh raw priors to outer_train_pos (static T_diff per v5_multihop_glow_staticT)
    test_logits = predict_v5_pairs(
        model,
        outer_train_pos,
        outer["test_pairs"],
        disease_sim=data.disease_sim,
        drug_sim=data.drug_sim,
        ep_info=info,
        refresh_glow=False,
    )
    pos_mask = outer["test_labels"] == 1
    pos_indices = np.flatnonzero(pos_mask)
    pos_order = pos_indices[np.argsort(-test_logits[pos_indices])][:50]

    S_dd_clean = clean_similarity_matrix(data.disease_sim)
    S_rr_clean = clean_similarity_matrix(data.drug_sim)
    base_kd, base_kr, base_m3, _ = compute_raw_multihop_priors(
        data.n_diseases, data.n_drugs, outer_train_pos, S_dd_clean, S_rr_clean, m3_scale=float(info["m3_scale"])
    )

    local_top_drops, local_rand_drops = [], []
    anchor_top_drops, anchor_rand_drops = [], []
    rng = np.random.default_rng(2026)
    gamma_orig = model.gamma_raw.detach().clone()

    for idx in pos_order:
        d, r = int(outer["test_pairs"][idx, 0]), int(outer["test_pairs"][idx, 1])
        exp = explain_v5_pair(model, outer_train_pos, d, r, landmarks=info["landmarks"], top_k_anchors=5, top_k_neighbors=3)
        base_l = exp["total_logit"]

        # 1. Local neighbor perturbation: remove top-1 disease or drug support edge vs random support edge
        remove_target = None
        dis_nbs = exp["top_disease_neighbors"]
        drg_nbs = exp["top_drug_neighbors"]
        if dis_nbs and (not drg_nbs or dis_nbs[0]["cos_sim"] >= drg_nbs[0]["cos_sim"]):
            remove_target = (dis_nbs[0]["disease_idx"], r)
        elif drg_nbs:
            remove_target = (d, drg_nbs[0]["drug_idx"])

        if remove_target is not None:
            mask_top = ~((outer_train_pos[:, 0] == remove_target[0]) & (outer_train_pos[:, 1] == remove_target[1]))
            l_top = float(
                predict_v5_pairs(
                    model,
                    outer_train_pos[mask_top],
                    np.array([[d, r]], dtype=np.int64),
                    disease_sim=data.disease_sim,
                    drug_sim=data.drug_sim,
                    ep_info=info,
                    refresh_glow=False,
                )[0]
            )
            # Random support edge connected to other entities (not top neighbor)
            other_idx = np.flatnonzero(mask_top)
            rand_drop = int(rng.choice(other_idx))
            mask_rnd = np.ones(len(outer_train_pos), dtype=bool)
            mask_rnd[rand_drop] = False
            l_rnd = float(
                predict_v5_pairs(
                    model,
                    outer_train_pos[mask_rnd],
                    np.array([[d, r]], dtype=np.int64),
                    disease_sim=data.disease_sim,
                    drug_sim=data.drug_sim,
                    ep_info=info,
                    refresh_glow=False,
                )[0]
            )
            local_top_drops.append(base_l - l_top)
            local_rand_drops.append(base_l - l_rnd)

        # Restore raw priors cleanly before GLOW anchor perturbation
        model.kd_raw.copy_(torch.tensor(base_kd, dtype=torch.float32))
        model.kr_raw.copy_(torch.tensor(base_kr, dtype=torch.float32))
        model.m3_raw.copy_(torch.tensor(base_m3, dtype=torch.float32))

        # 2. Global GLOW anchor perturbation: mask top-5 anchor slots vs random-5 slots
        top_slots = [a["anchor_slot"] for a in exp["top_glow_anchors"]]
        all_slots = [s for s in range(model.num_anchors) if s not in top_slots]
        rnd_slots = rng.choice(all_slots, size=len(top_slots), replace=False).tolist()

        with torch.no_grad():
            model.gamma_raw.copy_(gamma_orig)
            model.gamma_raw[top_slots] = -30.0
        exp_t = explain_v5_pair(model, outer_train_pos, d, r, landmarks=info["landmarks"])
        with torch.no_grad():
            model.gamma_raw.copy_(gamma_orig)
            model.gamma_raw[rnd_slots] = -30.0
        exp_r = explain_v5_pair(model, outer_train_pos, d, r, landmarks=info["landmarks"])
        with torch.no_grad():
            model.gamma_raw.copy_(gamma_orig)

        anchor_top_drops.append(base_l - exp_t["total_logit"])
        anchor_rand_drops.append(base_l - exp_r["total_logit"])

    return {
        "n_evaluated_top_positives": len(pos_order),
        "local_top1_edge_mean_logit_drop": float(np.mean(local_top_drops)),
        "local_random_edge_mean_logit_drop": float(np.mean(local_rand_drops)),
        "local_top_gt_random_rate": float(np.mean(np.array(local_top_drops) > np.array(local_rand_drops))),
        "glow_top5_anchor_mean_logit_drop": float(np.mean(anchor_top_drops)),
        "glow_random5_anchor_mean_logit_drop": float(np.mean(anchor_rand_drops)),
        "glow_top_gt_random_rate": float(np.mean(np.array(anchor_top_drops) > np.array(anchor_rand_drops))),
    }


def extract_lrssl_oncology_cases(repo_root: Path, mats_lrssl: dict[str, np.ndarray]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute LRSSL oncology slice metrics and extract additive explain_v5_pair case studies on Fold 1."""
    data = load_benchmark_dataset("LRSSL", repo_root / "data", verify_mondo=False)
    Y = data.didr.astype(np.int64)
    onc_idx = [i for i, name in enumerate(data.disease_names) if ONCOLOGY_REGEX.search(str(name))]
    Y_onc = Y[onc_idx]
    slice_metrics: dict[str, Any] = {
        "n_oncology_diseases": len(onc_idx),
        "n_oncology_positives": int(Y_onc.sum()),
        "methods": {},
    }
    for m, mat in mats_lrssl.items():
        mat_o = mat[onc_idx]
        fm = full_ranking_metrics(Y_onc, mat_o)
        slice_metrics["methods"][m] = {
            "nguyen_aupr": fm["nguyen_aupr"],
            "nguyen_auc": fm["nguyen_auc"],
            "pooled_ap": fm["pooled_ap"],
            "macro_disease_ap": fm["macro_disease_ap"],
            "p_at_1": fm["retrieval"]["1"]["precision"],
            "p_at_10": fm["retrieval"]["10"]["precision"],
            "macro_r_at_10": fm["retrieval"]["10"]["macro_recall"],
        }

    # Train Fold 1 episode 0 on LRSSL for exact mechanistic additive attribution on top oncology recoveries
    splits = build_table_a_splits(data.didr, n_folds=10, seed=2026)
    outer, ep_inputs = _load_dataset_episode_inputs(repo_root, "LRSSL", data, splits, 0)
    outer_train_pos = outer["train_pairs"][outer["train_labels"] == 1]
    _, support, queries, labels, ws, init_glow, _, h_g, _, fg, ep_seed = ep_inputs[0]
    model, info = train_v5_episode(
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
    predict_v5_pairs(
        model, outer_train_pos, outer["test_pairs"],
        disease_sim=data.disease_sim, drug_sim=data.drug_sim, ep_info=info, refresh_glow=False,
    )

    onc_set = set(onc_idx)
    d_t, r_t = outer["test_pairs"].T
    y_t = outer["test_labels"]
    v5_full = mats_lrssl["v5_multihop_glow"]
    omc_full = mats_lrssl["omc2_python"]

    # Pick up to 4 diverse oncology held-out positive indications ranked in top-5 of their disease column by full OOF v5
    candidates = []
    seen_dis = set()
    for i in range(len(d_t)):
        di, ri = int(d_t[i]), int(r_t[i])
        if y_t[i] == 1 and di in onc_set:
            col_scores = v5_full[di]
            rank_v5 = int(np.sum(col_scores > col_scores[ri]) + 1)
            rank_omc = int(np.sum(omc_full[di] > omc_full[di, ri]) + 1)
            if rank_v5 <= 5:
                candidates.append((rank_v5, -float(col_scores[ri]), di, ri, rank_omc))
    candidates.sort()

    cases = []
    for rank_v5, _, di, ri, rank_omc in candidates:
        if di in seen_dis:
            continue
        seen_dis.add(di)
        exp = explain_v5_pair(model, outer_train_pos, di, ri, landmarks=info["landmarks"], top_k_anchors=3, top_k_neighbors=3)
        cases.append({
            "disease_name": str(data.disease_names[di]),
            "disease_id": str(data.disease_ids[di]),
            "drug_name": str(data.drug_names[ri]),
            "drug_id": str(data.drug_ids[ri]),
            "oof_prob": float(v5_full[di, ri]),
            "disease_col_rank_v5": rank_v5,
            "disease_col_rank_omc2": rank_omc,
            "ep0_explanation": {
                "total_logit": exp["total_logit"],
                "components": exp["components"],
                "top_disease_neighbors": [
                    {**nb, "disease_name": str(data.disease_names[nb["disease_idx"]])} for nb in exp["top_disease_neighbors"]
                ],
                "top_drug_neighbors": [
                    {**nb, "drug_name": str(data.drug_names[nb["drug_idx"]])} for nb in exp["top_drug_neighbors"]
                ],
                "top_glow_anchors": [
                    {
                        **an,
                        "entity_name": str(
                            data.disease_names[an["entity_idx"]] if an["node_type"] == "disease" else data.drug_names[an["entity_idx"]]
                        ),
                    }
                    for an in exp["top_glow_anchors"]
                ],
            },
        })
        if len(cases) >= 4:
            break

    return slice_metrics, cases


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--outdir", type=Path)
    args = p.parse_args()
    out = args.outdir or (args.repo_root / "artifacts/v5_publication_summary")
    out.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        t0 = time.perf_counter()
        summary: dict[str, Any] = {"datasets": {}, "bootstrap": {}}

        md = [
            "# EviGLOW v5 Publication Validation Summary (10-Fold OOF Across All Benchmarks)",
            "",
            "All evaluations use identical 10-fold Table A splits (`seed=2026`), zero data leakage, and frozen v5 hyperparameters across `Fdataset`, `Cdataset`, and `LRSSL`.",
            "",
            "## 1. Cross-Dataset 10-Fold Benchmark Performance",
            "",
            "| Dataset | Method | Nguyen AUPR | 0-Anchored AUPR | Nguyen AUC | Pooled AP | Macro AP | P@1 | P@10 | Macro R@10 | Brier |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]

        lrssl_mats: dict[str, np.ndarray] = {}
        order_names = ["v5_multihop_glow", "v5_multihop_noglow", "omc2_python", "bnnr_python", "glow_task_expanded"]

        for ds in ("Fdataset", "Cdataset", "LRSSL"):
            Y, mats, _ = load_all_dataset_matrices(args.repo_root, ds)
            if ds == "LRSSL":
                lrssl_mats = mats
            ds_res = {}
            for m in order_names:
                fm = full_ranking_metrics(Y, mats[m])
                a0 = anchored_nguyen_aupr(Y, mats[m])
                brier = float(brier_score_loss(Y.ravel(), np.clip(mats[m].ravel(), 0.0, 1.0)))
                ds_res[m] = {**fm, "anchored_nguyen_aupr": a0, "brier": brier}
                label = {
                    "v5_multihop_glow": "EviGLOW v5 (GLOW)",
                    "v5_multihop_noglow": "EviGLOW v5 (No-GLOW Ctrl)",
                    "omc2_python": "OMC2",
                    "bnnr_python": "BNNR",
                    "glow_task_expanded": "EviGLOW v2 (Prior)",
                }[m]
                md.append(
                    f"| {ds} | {label} | {fm['nguyen_aupr']:.6f} | {a0:.6f} | {fm['nguyen_auc']:.6f} | "
                    f"{fm['pooled_ap']:.6f} | {fm['macro_disease_ap']:.6f} | {fm['retrieval']['1']['precision']:.4f} | "
                    f"{fm['retrieval']['10']['precision']:.4f} | {fm['retrieval']['10']['macro_recall']:.4f} | {brier:.6f} |"
                )
            summary["datasets"][ds] = ds_res
            summary["bootstrap"][ds] = disease_bootstrap(Y, mats, n_rep=2000, seed=2026)

        md += [
            "",
            "## 2. 2,000-Replicate Disease-Row Bootstrap Paired Differences (95% CI)",
            "",
            "| Dataset | Comparison | Nguyen AUPR Diff [95% CI] | p(>0) | Macro AP Diff [95% CI] | p(>0) |",
            "| :--- | :--- | :--- | ---: | :--- | ---: |",
        ]
        for ds in ("Fdataset", "Cdataset", "LRSSL"):
            for lbl, b in summary["bootstrap"][ds].items():
                ci_n = b["nguyen_aupr_ci95"]
                ci_m = b["macro_ap_ci95"]
                md.append(
                    f"| {ds} | {lbl} | {b['nguyen_aupr_diff_mean']:+.6f} [{ci_n[0]:+.6f}, {ci_n[1]:+.6f}] | "
                    f"{b['nguyen_aupr_p_gt_0']:.3f} | {b['macro_ap_diff_mean']:+.6f} [{ci_m[0]:+.6f}, {ci_m[1]:+.6f}] | "
                    f"{b['macro_ap_p_gt_0']:.3f} |"
                )

        faith = run_fdataset_faithfulness_fold1(args.repo_root)
        summary["fdataset_fold1_faithfulness"] = faith
        md += [
            "",
            "## 3. Perturbation Faithfulness (Fdataset Fold 1 Top-50 Held-Out Positives)",
            "",
            f"- **Local Top-1 Analog Removal vs. Random Edge Removal:** mean logit drop = `{faith['local_top1_edge_mean_logit_drop']:+.4f}` vs `{faith['local_random_edge_mean_logit_drop']:+.4f}` (top > random on `{faith['local_top_gt_random_rate']*100:.1f}%` of pairs)",
            f"- **Top-5 GLOW Anchor Removal vs. Random-5 Anchor Removal:** mean logit drop = `{faith['glow_top5_anchor_mean_logit_drop']:+.4f}` vs `{faith['glow_random5_anchor_mean_logit_drop']:+.4f}` (top > random on `{faith['glow_top_gt_random_rate']*100:.1f}%` of pairs)",
        ]

        onc_slice, onc_cases = extract_lrssl_oncology_cases(args.repo_root, lrssl_mats)
        summary["lrssl_oncology_slice"] = onc_slice
        summary["lrssl_oncology_case_studies"] = onc_cases
        md += [
            "",
            f"## 4. LRSSL Oncology Subset ({onc_slice['n_oncology_diseases']} Neoplasms / {onc_slice['n_oncology_positives']} Indications)",
            "",
            "| Method | Nguyen AUPR | Pooled AP | Macro AP | P@1 | P@10 | Macro R@10 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for m in order_names:
            om = onc_slice["methods"][m]
            md.append(
                f"| {m} | {om['nguyen_aupr']:.6f} | {om['pooled_ap']:.6f} | {om['macro_disease_ap']:.6f} | "
                f"{om['p_at_1']:.4f} | {om['p_at_10']:.4f} | {om['macro_r_at_10']:.4f} |"
            )

        md += ["", "### Oncology Additive Explanation Case Studies (LRSSL Fold 1 Held-Out Positives)", ""]
        for c in onc_cases:
            ex = c["ep0_explanation"]
            cmp = ex["components"]
            top_d = ", ".join(f"{x['disease_name']} ({x['cos_sim']:.3f})" for x in ex["top_disease_neighbors"]) or "none"
            top_r = ", ".join(f"{x['drug_name']} ({x['cos_sim']:.3f})" for x in ex["top_drug_neighbors"]) or "none"
            top_g = ", ".join(f"{x['entity_name']} [{x['node_type']}] ({x['contribution']:+.3f})" for x in ex["top_glow_anchors"])
            md.append(
                f"- **{c['disease_name']} (`{c['disease_id']}`) + {c['drug_name']} (`{c['drug_id']}`)** — "
                f"OOF prob `{c['oof_prob']:.4f}`, col rank `{c['disease_col_rank_v5']}` (OMC2 rank `{c['disease_col_rank_omc2']}`). "
                f"Logit decomposition: `bias={cmp['bias']:+.2f}`, `top3_dis={cmp['local_top3_disease']:+.2f}`, `top3_drg={cmp['local_top3_drug']:+.2f}`, "
                f"`dens={cmp['density_z_disease']+cmp['density_z_drug']+cmp['density_raw_disease']+cmp['density_raw_drug']:+.2f}`, "
                f"`motif3={cmp['motif3_z']+cmp['motif3_raw']:+.2f}`, `GLOW_bridge={cmp['global_glow_bridge']:+.2f}`, "
                f"`prop={cmp['propensity_disease']+cmp['propensity_drug']:+.2f}`. "
                f"Neighbors: diseases=[{top_d}]; drugs=[{top_r}]; GLOW anchors=[{top_g}]."
            )

        summary["wall_s"] = time.perf_counter() - t0
        atomic_json(out / "PUBLICATION_SUMMARY.json", summary)
        (out / "PUBLICATION_SUMMARY.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        print(f"Saved publication summary to {out} in {summary['wall_s']:.1f}s")


if __name__ == "__main__":
    main()
