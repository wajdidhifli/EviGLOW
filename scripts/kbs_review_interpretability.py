"""KBS Review Step 2: Named landmark anchor recovery, signed spectral example, and fused masking check.

Reads existing cached Split A (seed=2026) and Split B (seed=2027) episode inputs strictly read-only.
Writes all outputs to artifacts/kbs_review_seed2027/interpretability_and_masking.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from threadpoolctl import threadpool_limits

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eviglow.cross_dataset import locked_config
from eviglow.provenance import build_table_a_splits, extract_fold_pairs, load_benchmark_dataset
from eviglow.table_a import fold_seed_schedule
from eviglow.task_pipeline import episode_partitions, mean_logits
from eviglow.v3_model import clean_similarity_matrix
from eviglow.v5_calibrated import (
    VARIANTS,
    _load_dataset_episode_inputs,
    predict_v5_pairs,
    train_v5_episode,
)
from eviglow.v6_replication import apply_locked_spectral_formula
from eviglow.v6_spectral import _knn_impute_zero_slices, compute_spectral_evidence_matrix, transform_spectral_tail


def _load_stage_npz_json(stage_dir: Path, key: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    kdir = stage_dir / key
    meta = json.loads((kdir / "stage.json").read_text(encoding="utf-8"))
    npz_path = kdir / meta["arrays_file"]
    with np.load(npz_path) as arr:
        arrays = {k: arr[k] for k in arr.files}
    return arrays, meta.get("result", meta)


def _node_label(node_idx: int, disease_names: list[str], drug_names: list[str]) -> dict[str, Any]:
    n_dis = len(disease_names)
    if node_idx < n_dis:
        return {"node_idx": int(node_idx), "node_type": "disease", "entity_idx": int(node_idx), "name": disease_names[node_idx]}
    r_idx = node_idx - n_dis
    return {"node_idx": int(node_idx), "node_type": "drug", "entity_idx": int(r_idx), "name": drug_names[r_idx]}


def part_a_named_anchors_and_signed_spectral() -> dict[str, Any]:
    """Recover named landmark anchors on LRSSL Split A Fold 1 and exact signed spectral entity terms."""
    data = load_benchmark_dataset("LRSSL", REPO_ROOT / "data", verify_mondo=False)
    splits_a = build_table_a_splits(data.didr, n_folds=10, seed=2026)
    outer_a, ep_inputs = _load_dataset_episode_inputs(REPO_ROOT, "LRSSL", data, splits_a, fold=0)
    outer_train_pos = outer_a["train_pairs"][outer_a["train_labels"] == 1]

    vflags = VARIANTS["v5_multihop_glow_staticT"]
    models = []
    infos = []
    for (e, support, queries, labels, ws, init_glow, init_walk, h_g, h_w, fg, ep_seed) in ep_inputs:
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
        models.append(model)
        infos.append(info)

    # Optional parity check against manuscript/results/oncology_reconstruction.json if present locally
    recon_path = REPO_ROOT / "manuscript/results/oncology_reconstruction.json"
    recon = json.loads(recon_path.read_text(encoding="utf-8")) if recon_path.exists() else []
    target_cases = [
        {"disease_idx": 203, "drug_idx": 104, "label": "Ependymoma + carmustine"},
        {"disease_idx": 508, "drug_idx": 266, "label": "Prostatic Neoplasms + estrogens"},
    ]
    recon_by_pair = {(r["disease_idx"], r["drug_idx"]): r for r in recon}

    anchor_reports: dict[str, Any] = {}
    for tc in target_cases:
        d, r = tc["disease_idx"], tc["drug_idx"]
        pair_arr = np.array([[d, r]], dtype=np.int64)
        ep_logits = []
        ep_bridge_totals = []
        agg_by_node: dict[int, dict[str, Any]] = {}

        for e, (model, info) in enumerate(zip(models, infos)):
            logit_e = float(
                predict_v5_pairs(
                    model,
                    outer_train_pos,
                    pair_arr,
                    disease_sim=data.disease_sim,
                    drug_sim=data.drug_sim,
                    ep_info=info,
                    refresh_glow=False,
                )[0]
            )
            ep_logits.append(logit_e)
            with torch.no_grad():
                psi_d, psi_r, gamma = model.anchor_profiles()
                contrib = (psi_d[d] * psi_r[r] * gamma).cpu().numpy()
            ep_bridge_totals.append(float(contrib.sum()))
            for h, node_idx in enumerate(info["landmarks"]):
                val = float(contrib[h])
                if node_idx not in agg_by_node:
                    meta = _node_label(node_idx, data.disease_names, data.drug_names)
                    agg_by_node[node_idx] = {
                        **meta,
                        "per_episode": [0.0, 0.0, 0.0],
                        "episodes_present": [],
                    }
                agg_by_node[node_idx]["per_episode"][e] += val
                if e not in agg_by_node[node_idx]["episodes_present"]:
                    agg_by_node[node_idx]["episodes_present"].append(e)

        mean_logit = float(np.mean(ep_logits))
        mean_bridge = float(np.mean(ep_bridge_totals))
        ref = recon_by_pair.get((d, r))
        if ref is not None:
            logit_err = abs(mean_logit - float(ref["v5_ens_logit"]))
            bridge_err = abs(mean_bridge - float(ref["v5_mean_components"]["global_glow_bridge"]))
            assert logit_err < 1e-4, f"Logit mismatch for {tc['label']}: {logit_err}"
            assert bridge_err < 1e-4, f"Bridge mismatch for {tc['label']}: {bridge_err}"
        else:
            logit_err = None
            bridge_err = None

        ranked = []
        for entry in agg_by_node.values():
            mean_c = float(sum(entry["per_episode"]) / 3.0)
            ranked.append({
                **entry,
                "mean_contribution": mean_c,
                "share_of_bridge": float(mean_c / mean_bridge) if mean_bridge > 0 else 0.0,
            })
        ranked.sort(key=lambda x: x["mean_contribution"], reverse=True)
        top5_sum = float(sum(x["mean_contribution"] for x in ranked[:5]))
        top10_sum = float(sum(x["mean_contribution"] for x in ranked[:10]))

        anchor_reports[tc["label"]] = {
            "disease_idx": d,
            "drug_idx": r,
            "disease_name": data.disease_names[d],
            "drug_name": data.drug_names[r],
            "mean_v5_logit": mean_logit,
            "ref_v5_logit": float(ref["v5_ens_logit"]) if ref is not None else None,
            "logit_abs_err": float(logit_err) if logit_err is not None else None,
            "mean_bridge_total": mean_bridge,
            "ref_bridge_total": float(ref["v5_mean_components"]["global_glow_bridge"]) if ref is not None else None,
            "bridge_abs_err": float(bridge_err) if bridge_err is not None else None,
            "per_episode_bridge_totals": ep_bridge_totals,
            "n_unique_union_anchors": len(ranked),
            "top5_sum": top5_sum,
            "top5_share": float(top5_sum / mean_bridge) if mean_bridge > 0 else 0.0,
            "top10_sum": top10_sum,
            "top10_share": float(top10_sum / mean_bridge) if mean_bridge > 0 else 0.0,
            "top10_anchors": ranked[:10],
        }
        err_str = f"{bridge_err:.2e}" if bridge_err is not None else "n/a"
        print(
            f"[Anchors] {tc['label']}: bridge={mean_bridge:.6f} (err={err_str}), "
            f"top5_share={100*top5_sum/mean_bridge:.1f}% -> "
            + ", ".join(f"{x['name']}({x['node_type'][0]}):+{x['mean_contribution']:.4f}" for x in ranked[:5]),
            flush=True,
        )

    # Part A2: Signed spectral entity terms on LRSSL Split B (seed=2027) oncology cases
    splits_b = build_table_a_splits(data.didr, n_folds=10, seed=2027)
    # Find folds containing Leukemia, Lymphoid + fludarabine and Breast Neoplasms + epirubicin
    d_leuk = data.disease_names.index("Leukemia, Lymphoid")
    r_flud = data.drug_names.index("fludarabine")
    d_breast = data.disease_names.index("Breast Neoplasms")
    r_epi = data.drug_names.index("epirubicin")

    Sd = clean_similarity_matrix(data.disease_sim).astype(np.float64)
    np.fill_diagonal(Sd, 1.0)
    Sr = clean_similarity_matrix(data.drug_sim).astype(np.float64)
    np.fill_diagonal(Sr, 1.0)
    ev_r, vec_r = np.linalg.eigh(Sr)
    ev_r = np.clip(ev_r, 0.0, None)
    ev_d, vec_d = np.linalg.eigh(Sd)
    ev_d = np.clip(ev_d, 0.0, None)
    lam_r = max(0.04 * float(ev_r.max()), 0.2)
    lam_d = max(0.04 * float(ev_d.max()), 0.2)
    H_R = (vec_r * (ev_r / (ev_r + lam_r))[None, :]) @ vec_r.T
    H_D = (vec_d * (ev_d / (ev_d + lam_d))[None, :]) @ vec_d.T

    Sd0 = Sd.copy()
    np.fill_diagonal(Sd0, 0.0)
    Sr0 = Sr.copy()
    np.fill_diagonal(Sr0, 0.0)
    rel_d = float((Sd0 > 0.05).mean())
    rel_r = float((Sr0 > 0.05).mean())
    wx1 = rel_r / (rel_d + rel_r)
    wx2 = rel_d / (rel_d + rel_r)

    signed_examples: dict[str, Any] = {}
    for label, d, r in [
        ("Leukemia, Lymphoid + fludarabine", d_leuk, r_flud),
        ("Breast Neoplasms + epirubicin", d_breast, r_epi),
    ]:
        fold = int(splits_b["fold_matrix"][d, r])
        outer_b = extract_fold_pairs(data.didr, splits_b["fold_matrix"], fold)
        ref_pos = outer_b["train_pairs"][outer_b["train_labels"] == 1]
        Y = np.zeros_like(data.didr, dtype=np.float64)
        Y[ref_pos[:, 0], ref_pos[:, 1]] = 1.0
        y_d_imp, y_r_imp, cold_dis, cold_drg, _ = _knn_impute_zero_slices(Y, Sd0, Sr0, k_knn=10)
        Y1 = Y + y_d_imp
        Y2 = Y + y_r_imp

        # Exact entity-level signed terms:
        # w1 * Y1[d, r'] * H_R[r', r]  for all r' with Y1[d, r'] > 0
        # w2 * H_D[d, d'] * Y2[d', r]  for all d' with Y2[d', r] > 0
        drug_terms = []
        for rp in np.flatnonzero(Y1[d] > 0):
            val = float(wx1 * Y1[d, rp] * H_R[rp, r])
            drug_terms.append({
                "kind": "drug",
                "entity_idx": int(rp),
                "name": data.drug_names[int(rp)],
                "Y1_entry": float(Y1[d, rp]),
                "H_R_entry": float(H_R[rp, r]),
                "contribution": val,
            })
        dis_terms = []
        for dp in np.flatnonzero(Y2[:, r] > 0):
            val = float(wx2 * H_D[d, dp] * Y2[dp, r])
            dis_terms.append({
                "kind": "disease",
                "entity_idx": int(dp),
                "name": data.disease_names[int(dp)],
                "Y2_entry": float(Y2[dp, r]),
                "H_D_entry": float(H_D[d, dp]),
                "contribution": val,
            })

        all_terms = drug_terms + dis_terms
        raw_sum = float(sum(t["contribution"] for t in all_terms))
        spec = compute_spectral_evidence_matrix(
            data.n_diseases, data.n_drugs, ref_pos, data.disease_sim, data.drug_sim
        )
        raw_expected = float(wx1 * spec["X1"][d, r] + wx2 * spec["X2"][d, r])
        assert abs(raw_sum - raw_expected) < 1e-12

        pos_terms = sorted([t for t in all_terms if t["contribution"] > 0], key=lambda x: x["contribution"], reverse=True)
        neg_terms = sorted([t for t in all_terms if t["contribution"] < 0], key=lambda x: x["contribution"])

        signed_examples[label] = {
            "split_seed": 2027,
            "fold_1idx": fold + 1,
            "disease_idx": d,
            "drug_idx": r,
            "cold_disease": bool(cold_dis[d]),
            "cold_drug": bool(cold_drg[r]),
            "raw_X_tilde": raw_sum,
            "clipped_X": float(spec["rel_x"][d, r]),
            "n_positive_terms": len(pos_terms),
            "n_negative_terms": len(neg_terms),
            "sum_positive_terms": float(sum(t["contribution"] for t in pos_terms)),
            "sum_negative_terms": float(sum(t["contribution"] for t in neg_terms)),
            "top5_positive": pos_terms[:5],
            "top5_negative": neg_terms[:5],
        }
        print(
            f"[SignedSpec] {label} (Fold {fold+1}): X={raw_sum:.6f}, "
            f"n_pos={len(pos_terms)} (+{sum(t['contribution'] for t in pos_terms):.5f}), "
            f"n_neg={len(neg_terms)} ({sum(t['contribution'] for t in neg_terms):.5f}), "
            f"most_neg={neg_terms[0]['name'] if neg_terms else 'None'}({neg_terms[0]['contribution'] if neg_terms else 0.0:+.6f})",
            flush=True,
        )

    return {"named_anchors_lrssl_splitA_fold1": anchor_reports, "signed_spectral_lrssl_splitB": signed_examples}


def part_b_fused_masking_fdataset_splitB_fold1() -> dict[str, Any]:
    """Run top-50 fused masking check on Fdataset Split B Fold 1 with same-type query-incident controls."""
    data = load_benchmark_dataset("Fdataset", REPO_ROOT / "data", verify_mondo=False)
    cfg = locked_config("Fdataset", REPO_ROOT)
    splits = build_table_a_splits(data.didr, n_folds=10, seed=2027)
    fold = 0
    outer = extract_fold_pairs(data.didr, splits["fold_matrix"], fold)
    outer_train_pos = outer["train_pairs"][outer["train_labels"] == 1]
    test_pairs = outer["test_pairs"]
    test_labels = outer["test_labels"]

    sched = fold_seed_schedule(cfg, fold)
    parts = episode_partitions(outer["train_pairs"], outer["train_labels"], test_pairs, seed=int(sched["head_seed"]))

    stage_dir = REPO_ROOT / "artifacts/v6_rep_seed2027_fdataset/stages/folds/fold01"
    vflags = VARIANTS["v5_multihop_glow_staticT"]

    models = []
    infos = []
    ep_test_logits = []
    for e, (support, queries, labels) in enumerate(parts):
        ia, ir = _load_stage_npz_json(stage_dir, f"ep{e}_init")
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
        ep_seed = int(ir["ep_seed"])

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
        logits = predict_v5_pairs(
            model,
            outer_train_pos,
            test_pairs,
            disease_sim=data.disease_sim,
            drug_sim=data.drug_sim,
            ep_info=info,
            refresh_glow=False,
        )
        models.append(model)
        infos.append(info)
        ep_test_logits.append(logits)

    ens_base_logits, _ = mean_logits(ep_test_logits)
    v5_arr, _ = _load_stage_npz_json(stage_dir, "v5")
    spec_arr, _ = _load_stage_npz_json(stage_dir, "spectral")
    base_err = float(np.max(np.abs(ens_base_logits - v5_arr["logits"])))
    assert base_err < 1e-4, f"Base logit reproduction error too high: {base_err}"

    # Precompute similarity eigendecompositions once for fast exact spectral recomputation
    Sd = clean_similarity_matrix(data.disease_sim).astype(np.float64)
    np.fill_diagonal(Sd, 1.0)
    Sr = clean_similarity_matrix(data.drug_sim).astype(np.float64)
    np.fill_diagonal(Sr, 1.0)
    Sd0 = Sd.copy()
    np.fill_diagonal(Sd0, 0.0)
    Sr0 = Sr.copy()
    np.fill_diagonal(Sr0, 0.0)
    ev_r, vec_r = np.linalg.eigh(Sr)
    ev_r = np.clip(ev_r, 0.0, None)
    ev_d, vec_d = np.linalg.eigh(Sd)
    ev_d = np.clip(ev_d, 0.0, None)
    lam_r = max(0.04 * float(ev_r.max()), 0.2)
    lam_d = max(0.04 * float(ev_d.max()), 0.2)
    H_R = (vec_r * (ev_r / (ev_r + lam_r))[None, :]) @ vec_r.T
    H_D = (vec_d * (ev_d / (ev_d + lam_d))[None, :]) @ vec_d.T
    rel_d = float((Sd0 > 0.05).mean())
    rel_r = float((Sr0 > 0.05).mean())
    wx1 = rel_r / (rel_d + rel_r)
    wx2 = rel_d / (rel_d + rel_r)

    def _spectral_single_pair(ref_pos: np.ndarray, d: int, r: int) -> tuple[float, float, bool]:
        Y = np.zeros((data.n_diseases, data.n_drugs), dtype=np.float64)
        if len(ref_pos) > 0:
            Y[ref_pos[:, 0], ref_pos[:, 1]] = 1.0
        y_d_imp, y_r_imp, cold_dis, cold_drg, _ = _knn_impute_zero_slices(Y, Sd0, Sr0, k_knn=10)
        x1_dr = float((Y[d] + y_d_imp[d]) @ H_R[:, r])
        x2_dr = float(H_D[d] @ (Y[:, r] + y_r_imp[:, r]))
        rx = float(np.clip(wx1 * x1_dr + wx2 * x2_dr, 0.0, 1.0))
        tx = float(transform_spectral_tail(np.array([rx]), scale=50.0)[0])
        cg = bool(cold_dis[d] or cold_drg[r])
        return rx, tx, cg

    def _eval_fused_pair(ref_pos: np.ndarray, d: int, r: int) -> dict[str, float]:
        pair_arr = np.array([[d, r]], dtype=np.int64)
        ep_l = [
            float(
                predict_v5_pairs(
                    m,
                    ref_pos,
                    pair_arr,
                    disease_sim=data.disease_sim,
                    drug_sim=data.drug_sim,
                    ep_info=inf,
                    refresh_glow=False,
                )[0]
            )
            for m, inf in zip(models, infos)
        ]
        l0 = float(np.mean(ep_l))
        rx, tx, cg = _spectral_single_pair(ref_pos, d, r)
        l_spec = float(2.0 * rx + (2.5 + 4.0 * float(cg)) * tx)
        return {"L0": l0, "L_spec": l_spec, "L_fused": l0 + l_spec, "rel_x": rx, "tail_x": tx, "cold_gate": float(cg)}

    # Verify spectral helper against cached fold01/spectral on first 5 test pairs
    full_fused_logits, _, _ = apply_locked_spectral_formula(
        ens_base_logits, spec_arr["rel_x"], spec_arr["tail_x"], spec_arr["cold_gate"]
    )
    fused_err = float(np.max(np.abs(full_fused_logits - spec_arr["v6_logits"])))
    assert fused_err < 1e-4, f"Fused logit reproduction error: {fused_err}"

    # Select top-50 held-out positives under fused score L(d, r)
    pos_indices = np.flatnonzero(test_labels == 1)
    top50_pos_idx = pos_indices[np.argsort(-full_fused_logits[pos_indices], kind="stable")[:50]]

    # Precompute normalized cosine matrices per episode for local analogue identification
    ep_D_cos = []
    ep_R_cos = []
    ep_theta = []
    ep_anchor_tensors = []
    for m in models:
        with torch.no_grad():
            Zn = torch.nn.functional.normalize(m.Z, p=2, dim=1)
            Zd = Zn[: data.n_diseases]
            Zr = Zn[data.n_diseases :]
            ep_D_cos.append(torch.clamp(Zd @ Zd.T, min=0.0).cpu().numpy())
            ep_R_cos.append(torch.clamp(Zr @ Zr.T, min=0.0).cpu().numpy())
            ep_theta.append(m.theta.detach().cpu().numpy())
            psi_d, psi_r, gamma = m.anchor_profiles()
            ep_anchor_tensors.append((psi_d.cpu().numpy(), psi_r.cpu().numpy(), gamma.cpu().numpy()))

    # Index outer training edges by disease and by drug
    edges_by_drug: dict[int, list[int]] = {}
    edges_by_disease: dict[int, list[int]] = {}
    edge_to_row: dict[tuple[int, int], int] = {}
    for idx_row, (ed, er) in enumerate(outer_train_pos):
        ed_i, er_i = int(ed), int(er)
        edges_by_drug.setdefault(er_i, []).append(ed_i)
        edges_by_disease.setdefault(ed_i, []).append(er_i)
        edge_to_row[(ed_i, er_i)] = idx_row

    rng = np.random.default_rng(2027)
    edge_records = []
    anchor_records = []

    for rank_pos, tidx in enumerate(top50_pos_idx):
        d, r = int(test_pairs[tidx, 0]), int(test_pairs[tidx, 1])
        base_eval = _eval_fused_pair(outer_train_pos, d, r)
        assert abs(base_eval["L_fused"] - float(full_fused_logits[tidx])) < 1e-4

        # --- Test 1: Local analogue edge masking ---
        # Score every query-incident training edge by its 3-episode mean contribution to the top-3 local analogue term
        cand_edges: list[tuple[float, str, tuple[int, int]]] = []
        dis_nbrs = [dp for dp in edges_by_drug.get(r, []) if dp != d]
        drg_nbrs = [rp for rp in edges_by_disease.get(d, []) if rp != r]

        for dp in dis_nbrs:
            contrib_sum = 0.0
            for e in range(3):
                sims = np.array([ep_D_cos[e][d, x] for x in dis_nbrs], dtype=np.float64)
                top_k = min(3, len(sims))
                top_idx = np.argsort(-sims, kind="stable")[:top_k]
                top_nodes = {dis_nbrs[i] for i in top_idx}
                if dp in top_nodes:
                    # Available-rescaled weighting: if drg_nbrs empty, alpha is rescaled by 2
                    scale = 2.0 if len(drg_nbrs) == 0 else 1.0
                    contrib_sum += scale * float(ep_theta[e][1]) * float(ep_D_cos[e][d, dp]) / float(top_k)
            cand_edges.append((contrib_sum / 3.0, "disease_side", (dp, r)))

        for rp in drg_nbrs:
            contrib_sum = 0.0
            for e in range(3):
                sims = np.array([ep_R_cos[e][r, x] for x in drg_nbrs], dtype=np.float64)
                top_k = min(3, len(sims))
                top_idx = np.argsort(-sims, kind="stable")[:top_k]
                top_nodes = {drg_nbrs[i] for i in top_idx}
                if rp in top_nodes:
                    scale = 2.0 if len(dis_nbrs) == 0 else 1.0
                    contrib_sum += scale * float(ep_theta[e][2]) * float(ep_R_cos[e][r, rp]) / float(top_k)
            cand_edges.append((contrib_sum / 3.0, "drug_side", (d, rp)))

        if len(cand_edges) == 0:
            edge_records.append({
                "rank": rank_pos + 1,
                "disease_idx": d,
                "drug_idx": r,
                "has_top_edge": False,
                "has_valid_control": False,
            })
        else:
            cand_edges.sort(key=lambda x: x[0], reverse=True)
            top_score, top_type, top_edge = cand_edges[0]
            # Same-edge-type query-incident controls: other training edges of the same type
            same_type_others = [e_pair for (_, etype, e_pair) in cand_edges[1:] if etype == top_type]

            row_top = edge_to_row[top_edge]
            mask_top = np.ones(len(outer_train_pos), dtype=bool)
            mask_top[row_top] = False
            ev_top = _eval_fused_pair(outer_train_pos[mask_top], d, r)
            drop_top_fused = base_eval["L_fused"] - ev_top["L_fused"]
            drop_top_L0 = base_eval["L0"] - ev_top["L0"]
            drop_top_spec = base_eval["L_spec"] - ev_top["L_spec"]

            has_ctrl = len(same_type_others) > 0
            rec_e: dict[str, Any] = {
                "rank": rank_pos + 1,
                "disease_idx": d,
                "drug_idx": r,
                "has_top_edge": True,
                "top_edge_type": top_type,
                "top_edge": [int(top_edge[0]), int(top_edge[1])],
                "n_same_type_alternatives": len(same_type_others),
                "has_valid_control": has_ctrl,
                "drop_top_fused": float(drop_top_fused),
                "drop_top_L0": float(drop_top_L0),
                "drop_top_spec": float(drop_top_spec),
            }
            if has_ctrl:
                ctrl_edge = same_type_others[int(rng.integers(0, len(same_type_others)))]
                row_ctrl = edge_to_row[ctrl_edge]
                mask_ctrl = np.ones(len(outer_train_pos), dtype=bool)
                mask_ctrl[row_ctrl] = False
                ev_ctrl = _eval_fused_pair(outer_train_pos[mask_ctrl], d, r)
                rec_e["ctrl_edge"] = [int(ctrl_edge[0]), int(ctrl_edge[1])]
                rec_e["drop_ctrl_fused"] = float(base_eval["L_fused"] - ev_ctrl["L_fused"])
                rec_e["drop_ctrl_L0"] = float(base_eval["L0"] - ev_ctrl["L0"])
                rec_e["drop_ctrl_spec"] = float(base_eval["L_spec"] - ev_ctrl["L_spec"])
                rec_e["top_exceeds_ctrl_fused"] = bool(rec_e["drop_top_fused"] > rec_e["drop_ctrl_fused"])
            edge_records.append(rec_e)

        # --- Test 2: Diffusion landmark anchor masking (top-5 vs 5 active non-top anchors) ---
        node_contrib: dict[int, float] = {}
        for e in range(3):
            psi_d, psi_r, gamma = ep_anchor_tensors[e]
            c_e = psi_d[d] * psi_r[r] * gamma
            for h, node_idx in enumerate(infos[e]["landmarks"]):
                node_contrib[node_idx] = node_contrib.get(node_idx, 0.0) + float(c_e[h]) / 3.0

        sorted_nodes = sorted(node_contrib.items(), key=lambda x: x[1], reverse=True)
        top5_nodes = [u for u, _ in sorted_nodes[:5]]
        active_non_top = [u for u, v in sorted_nodes[5:] if v > 0.0]
        has_valid_anc_ctrl = len(active_non_top) >= 5
        drop_top5_anc = float(sum(node_contrib[u] for u in top5_nodes))
        rec_a: dict[str, Any] = {
            "rank": rank_pos + 1,
            "disease_idx": d,
            "drug_idx": r,
            "n_active_non_top_anchors": len(active_non_top),
            "has_valid_control": has_valid_anc_ctrl,
            "drop_top5_fused": drop_top5_anc,
        }
        if has_valid_anc_ctrl:
            chosen = rng.choice(active_non_top, size=5, replace=False)
            drop_ctrl5_anc = float(sum(node_contrib[int(u)] for u in chosen))
            rec_a["drop_ctrl5_fused"] = drop_ctrl5_anc
            rec_a["top5_exceeds_ctrl5"] = bool(drop_top5_anc > drop_ctrl5_anc)
        anchor_records.append(rec_a)

    valid_edges = [x for x in edge_records if x.get("has_valid_control")]
    valid_anchors = [x for x in anchor_records if x.get("has_valid_control")]
    summary = {
        "dataset": "Fdataset",
        "split_seed": 2027,
        "fold_1idx": 1,
        "n_top_positives": len(top50_pos_idx),
        "base_repro_max_abs_err": base_err,
        "fused_repro_max_abs_err": fused_err,
        "recomputed_quantities": {
            "base_L0": (
                "Recomputed across all 3 episodes via predict_v5_pairs(..., refresh_glow=False) on G_train \\ {e}: "
                "recomputes kd_raw, kr_raw, m3_raw, reference_index, top-3 cosine local analogues, and Z-space "
                "density/motif3 features (fd, fr, m3_z). Learned parameters (theta, u, v, delta, gamma), "
                "embeddings Z, and episode-trained T_e remain fixed."
            ),
            "spectral_L_spec": (
                "Recomputed on G_train \\ {e}: recomputes zero-degree 10-NN imputations (A_D, A_R), cold gate c_dr, "
                "X_1, X_2, clipped X_dr, and t(X_dr) using fixed similarity eigendecompositions of S_D, S_R."
            ),
            "anchor_masking": (
                "Zeros the additive contributions of the masked landmark nodes across all 3 episodes where they appear "
                "(spectral channel is independent of landmark slots, so delta_L_fused == delta_L0)."
            ),
        },
        "local_edge_masking_matched_control": {
            "n_with_top_edge": sum(1 for x in edge_records if x.get("has_top_edge")),
            "n_valid_matched_controls": len(valid_edges),
            "n_total_cases": len(edge_records),
            "mean_drop_top_fused_all_with_edge": float(np.mean([x["drop_top_fused"] for x in edge_records if x.get("has_top_edge")])),
            "mean_drop_top_fused_matched": float(np.mean([x["drop_top_fused"] for x in valid_edges])),
            "mean_drop_ctrl_fused_matched": float(np.mean([x["drop_ctrl_fused"] for x in valid_edges])),
            "mean_drop_top_L0_matched": float(np.mean([x["drop_top_L0"] for x in valid_edges])),
            "mean_drop_ctrl_L0_matched": float(np.mean([x["drop_ctrl_L0"] for x in valid_edges])),
            "mean_drop_top_spec_matched": float(np.mean([x["drop_top_spec"] for x in valid_edges])),
            "mean_drop_ctrl_spec_matched": float(np.mean([x["drop_ctrl_spec"] for x in valid_edges])),
            "top_exceeds_ctrl_count": sum(1 for x in valid_edges if x["top_exceeds_ctrl_fused"]),
            "top_exceeds_ctrl_rate": float(np.mean([x["top_exceeds_ctrl_fused"] for x in valid_edges])),
        },
        "anchor_masking_matched_control": {
            "n_valid_matched_controls": len(valid_anchors),
            "n_total_cases": len(anchor_records),
            "mean_drop_top5_fused_matched": float(np.mean([x["drop_top5_fused"] for x in valid_anchors])),
            "mean_drop_ctrl5_fused_matched": float(np.mean([x["drop_ctrl5_fused"] for x in valid_anchors])),
            "top5_exceeds_ctrl5_count": sum(1 for x in valid_anchors if x["top5_exceeds_ctrl5"]),
            "top5_exceeds_ctrl5_rate": float(np.mean([x["top5_exceeds_ctrl5"] for x in valid_anchors])),
        },
        "edge_records": edge_records,
        "anchor_records": anchor_records,
    }
    print(
        f"[Masking] Valid edge controls: {len(valid_edges)}/50 | "
        f"Top fused drop={summary['local_edge_masking_matched_control']['mean_drop_top_fused_matched']:.4f} "
        f"(L0={summary['local_edge_masking_matched_control']['mean_drop_top_L0_matched']:.4f}, "
        f"spec={summary['local_edge_masking_matched_control']['mean_drop_top_spec_matched']:.4f}) vs "
        f"Same-type query ctrl={summary['local_edge_masking_matched_control']['mean_drop_ctrl_fused_matched']:.4f} "
        f"(win={summary['local_edge_masking_matched_control']['top_exceeds_ctrl_count']}/{len(valid_edges)})",
        flush=True,
    )
    print(
        f"[Masking] Valid anchor controls: {len(valid_anchors)}/50 | "
        f"Top-5 drop={summary['anchor_masking_matched_control']['mean_drop_top5_fused_matched']:.4f} vs "
        f"Active non-top-5 ctrl={summary['anchor_masking_matched_control']['mean_drop_ctrl5_fused_matched']:.4f} "
        f"(win={summary['anchor_masking_matched_control']['top5_exceeds_ctrl5_count']}/{len(valid_anchors)})",
        flush=True,
    )
    return summary


def main() -> None:
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        out_dir = REPO_ROOT / "artifacts" / "kbs_review_seed2027"
        out_dir.mkdir(parents=True, exist_ok=True)
        part_a = part_a_named_anchors_and_signed_spectral()
        part_b = part_b_fused_masking_fdataset_splitB_fold1()
        out_path = out_dir / "interpretability_and_masking.json"
        out_path.write_text(
            json.dumps({"part_a": part_a, "part_b": part_b}, indent=2),
            encoding="utf-8",
        )
        print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
