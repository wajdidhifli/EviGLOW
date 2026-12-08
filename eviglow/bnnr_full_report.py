"""Full-matrix matched BNNR report; formatting never refits."""

import json
from pathlib import Path

from eviglow.checkpoints import atomic_json, file_hash


def write_report(root):
    root = Path(root); result = json.loads((root / "results.json").read_text())
    lines = ["# Matched full-OOF BNNR comparison", "",
             "One fixed Fdataset partition shared with the cached EviGLOW R1a controls. "
             "Fold 1 reuses the verified smoke fit; only nine additional BNNR fits were required. "
             "No encoder retraining, parameter search or additional dataset.", "",
             "This is a source-faithful Python baseline translation with MATLAB numerical parity "
             "unverified. Fdataset has already informed model development; this is not independent "
             "confirmation, repeated CV or a significance test.", ""]
    if not result["complete"]:
        lines.extend([f"Incomplete: fold {result['blocked_fold_one_based']} exhausted its solver wall budget. "
                      "No full-matrix metrics are reported. Completed fits and the limited attempt are "
                      "preserved; rerunning does not retry the limited attempt. Stop for review.", ""])
    else:
        lines.extend([f"Complete coverage: {result['entries']} entries; {result['positives']} positives. "
                      f"Recorded solver time including the reused smoke fit: {result['total_recorded_solver_wall_s']:.1f}s. "
                      f"New fits this invocation: {result['new_fits_this_invocation']}.", "",
                      f"Capped folds: {result['capped_folds']}. Capped execution is not confirmed convergence.", "",
                      "| Method | Nguyen AUPR | Nguyen AUC | Pooled AP | Macro disease AP | P@1 | P@10 | Macro R@10 |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for tag, m in result["full_metrics"].items():
            lines.append(f"| {tag} | {m['nguyen_aupr']:.6f} | {m['nguyen_auc']:.6f} | {m['pooled_ap']:.6f} | "
                         f"{m['macro_disease_ap']:.6f} | {m['retrieval']['1']['precision']:.6f} | "
                         f"{m['retrieval']['10']['precision']:.6f} | {m['retrieval']['10']['macro_recall']:.6f} |")
        lines.append("")
    lines.extend(["Primary metric is full-matrix Nguyen disease-wise drug ranking AUPR with stable "
                  "tie ordering and unanchored integration. Pooled AP and macro disease AP are distinct "
                  "metrics. Unknown labels, objective, dense similarities and calibration assumptions "
                  "differ between completion and EviGLOW; completion scores are not calibrated probabilities.", "",
                  "Report the matched differences and all retrieval tradeoffs. No automatic OMC run, "
                  "model redesign, repeated partition, dataset expansion or superiority claim follows "
                  "this result. Stop for supervisor review.", ""])
    (root / "report.md").write_text("\n".join(lines))
    atomic_json(root / "report_provenance.json", {"results_sha256": file_hash(root / "results.json"),
                                                "report_source_sha256": file_hash(Path(__file__)),
                                                "training_artifacts_modified": False})
