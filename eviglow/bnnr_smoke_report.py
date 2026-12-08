"""Formatting for the single-fold BNNR timing/protocol smoke check."""

import json
from pathlib import Path

from eviglow.checkpoints import atomic_json, file_hash


def write_report(root):
    root = Path(root)
    result = json.loads((root / "results.json").read_text())
    fit = result["fit"]
    lines = ["# One-fold matched BNNR smoke check", "",
             "Source-faithful Python translation of the pinned BNNR solver; MATLAB numerical parity is unverified.", "",
             f"Status: {fit['status']}. Actual ADMM updates: {fit['actual_updates']}; "
             f"native-style reported iter: {fit['matlab_reported_iter']}. Solver wall time: {fit['wall_s']:.2f}s.", "",
             f"Held-out pairs: {result['test_pairs']}; positives: {result['test_positives']}. "
             "Only original outer fold 1 was fitted. All controls use that fold's cached R1a predictions.", "",
             "Scores are uncalibrated completion outputs; no probability-calibration claims are made. "
             "This is a partial-fold diagnostic, not complete Table A or a published-result reproduction.", ""]
    if not fit["recipe_completed"]:
        lines.extend(["The time budget was reached before the fixed recipe finished. "
                      "Partial W and timing traces are retained, but ranking metrics are withheld. "
                      "Rerunning the command reuses this smoke attempt; it does not spend another budget.", ""])
    else:
        if not fit["converged"]:
            lines.extend(["The upstream iteration cap was reached. The prescribed execution is complete, "
                          "but its stopping conditions were not confirmed. Do not increase the cap automatically.", ""])
        lines.extend(["| Method | Partial ranking AUPR | Pooled AP | AUROC | Held-out macro AP | Held-out macro R@10 |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for tag, m in result["ranking_diagnostics"].items():
            lines.append(f"| {tag} | {m['partial_ranking_aupr']:.6f} | {m['pooled_ap']:.6f} | "
                         f"{m['pooled_auroc']:.6f} | {m['macro_ap_heldout_candidates']:.6f} | "
                         f"{m['macro_recall_at_10_heldout_candidates']:.6f} |")
        lines.append("")
    lines.extend(["This run establishes a bounded timing/protocol check only. It cannot rank methods "
                  "reliably across folds or establish that EviGLOW is competitive. The same fixed entity "
                  "partition is used, but dense raw-similarity positive-only completion differs from "
                  "EviGLOW's sparsified graph and evidence-head training.", "",
                  "Stop for supervisor review. No additional folds, OMC, parameter search, or encoder changes "
                  "are authorized by this smoke result. Reference input tensors and a thin MATLAB wrapper "
                  "are available in parity/ for a future trusted-runtime check.", ""])
    (root / "report.md").write_text("\n".join(lines))
    atomic_json(root / "report_provenance.json", {"results_sha256": file_hash(root / "results.json"),
                                                "report_source_sha256": file_hash(Path(__file__)),
                                                "training_artifacts_modified": False})
