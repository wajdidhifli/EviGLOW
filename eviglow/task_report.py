"""Formatting for the fixed-support three-arm development screen."""
import json
from pathlib import Path

from eviglow.checkpoints import atomic_json, file_hash


def write_report(root):
    root = Path(root); result = json.loads((root/"results.json").read_text())
    lines = ["# Stage 2A: task-trained evidence, fixed support", "",
             f"Support positives: {result['support_positives']}; supervised queries: {result['supervised_queries']} "
             f"({result['supervised_query_positives']} positives). All arms use identical support at training and validation.", "",
             "Two existing model seeds, one exposed support/query partition. Four encoder optimization fits "
             "and four small head fits; no Word2Vec or outer-test predictions. Continued-unsupervised controls "
             "the extra training budget. No raw channels, adaptive ontology or PU changes.", "",
             "| Seed | Arm | Partial ranking AUPR | Pooled AP | Macro AP | Support-degree-0 macro AP | Brier |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in result["records"]:
        m, ret = r["metrics"], r["heldout_candidates_only_retrieval"]
        cold = ret["training_degree_0"]["macro_ap"]
        cold = "n/a" if cold is None else f"{cold:.6f}"
        lines.append(f"| {r['seed']} | {r['arm']} | {m['partial_ranking_aupr']:.6f} | "
                     f"{m['validation_pooled_ap']:.6f} | {ret['all']['macro_ap']:.6f} | {cold} | {m['brier']:.6f} |")
    lines.extend(["", "Compare task-trained against BOTH the matched frozen and continued-unsupervised arms per seed. "
                  "Primary development diagnostic is partial disease-ranking AUPR. Report retrieval/calibration "
                  "tradeoffs and do not select by pooled AP or training loss alone.", "",
                  "Reference density differs from older Tune_Full experiments. These held-out-only metrics "
                  "are not full Table A and cannot be compared to BNNR's full-matrix AUPR. Query labels intentionally "
                  "train the model; no label-unseen post-hoc cross-fitting claim is made.", "",
                  "## Checkpoints and task regularization", ""])
    for r in result["records"]:
        info = r["fit_info"]
        if r["arm"] == "frozen":
            continue
        text = f"- {r['seed']}/{r['arm']}: selected epoch {info['best_epoch']}; fit time {info['fit_wall_s']:.2f}s"
        if r["arm"] == "task_trained":
            text += f"; fixed gamma {info['calibration']['gamma']:.6g}; relative Z shift {info['relative_Z_shift']:.6g}"
        lines.append(text+".")
    lines.extend(["", "Stop for supervisor review. No automatic extra epochs, support rotations, full OOF, "
                  "raw fusion, ontology/PU changes or dataset expansion follows this screen.", ""])
    (root/"report.md").write_text("\n".join(lines))
    atomic_json(root/"report_provenance.json", {"results_sha256": file_hash(root/"results.json"),
                 "report_source_sha256": file_hash(Path(__file__)), "training_artifacts_modified": False})
