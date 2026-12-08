"""Presentation only; may regenerate without encoder fitting."""

import json
from pathlib import Path

from eviglow.checkpoints import atomic_json, file_hash


def write_report(root):
    root = Path(root)
    result = json.loads((root / "results.json").read_text())
    lines = ["# Direct MONDO similarity development screen", "",
             "Existing exposed Fold-1 tuning validation only. Two optimization seeds, one data split. "
             "Eight new encoder fits, two new heads, zero Word2Vec fits and zero outer-test predictions. "
             "All controls use cached R1a heads and embeddings.", "",
             "The ranking diagnostic and retrieval metrics use held-out validation candidates only; "
             "they are not complete Table A scores and cannot be compared with published full-matrix AUPR.", "",
             "| Seed | Encoder | Partial ranking AUPR | Pooled AP | AUROC | Held-out macro AP | Training-degree-0 macro AP | Brier |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in result["records"]:
        m, ret = r["metrics"], r["heldout_candidates_only_retrieval"]
        cold = ret["training_degree_0"]["macro_ap"]
        cold = "n/a" if cold is None else f"{cold:.6f}"
        macro = ret["all"]["macro_ap"]
        macro = "n/a" if macro is None else f"{macro:.6f}"
        lines.append(f"| {r['seed']} | {r['tag']} | {m['partial_ranking_aupr']:.6f} | "
                     f"{m['validation_pooled_ap']:.6f} | {m['validation_pooled_auroc']:.6f} | {macro} | {cold} | {m['brier']:.6f} |")
    lines.extend(["", "## Fixed comparison, not automatic promotion", "",
                  "Primary development diagnostic: partial ranking AUPR. Check whether the candidate exceeds "
                  "both walk-only and existing ontology R1a on each seed, then inspect retrieval, sparse-disease "
                  "and calibration tradeoffs. A pooled-AP-only gain is insufficient. A positive screen remains "
                  "development evidence; this does not establish ontology causality without a control using "
                  "the same revised objective with permuted semantic targets.", "",
                  "No automatic full OOF, baseline benchmark, search or additional dataset follows this screen. "
                  "Stop for review even if a metric improves. Full heads, prediction arrays, exact additive "
                  "explanations, training monitoring and fixed loss-weight calibration are preserved.", "",
                  "## Candidate loss scaling and selected checkpoints", ""])
    for r in result["records"]:
        if r["tag"] != "direct_mondo_cosine":
            continue
        for name, info in r["encoder_info"]["fits"].items():
            lines.append(f"- {r['seed']}/{name}: fixed semantic weight "
                         f"{info['calibration']['effective_semantic_weight']:.6g}; selected epoch "
                         f"{info['best_epoch']} (initialization is -1).")
    (root / "report.md").write_text("\n".join(lines)+"\n")
    atomic_json(root / "report_provenance.json", {"results_sha256": file_hash(root / "results.json"),
                                                "report_source_sha256": file_hash(Path(__file__)),
                                                "training_artifacts_modified": False})
