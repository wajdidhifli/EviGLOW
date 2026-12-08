"""Render completed Table A artifacts without changing training or predictions."""

import json
from pathlib import Path

from eviglow.checkpoints import atomic_json, atomic_write, file_hash


def write_table_a_report(out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    results_path = out_dir / "results.json"
    data = json.loads(results_path.read_text())
    if not data["complete"]:
        raise ValueError("Cannot report Table A from incomplete OOF predictions")
    lines = [
        "# Fdataset Table A — one complete ten-fold OOF run", "",
        f"Every one of {data['entries']:,} drug–disease entries was scored exactly once "
        "while held out from its training fold. Primary metrics use the assembled OOF "
        "matrix, per-disease drug ranking, and Nguyen's unanchored trapezoidal integration.", "",
        "Fdataset was used for development. This is one fixed-partition run; it is not "
        "a confirmatory study, repeated-CV result, significance test, or Table B result. "
        "Published baseline numbers remain reported references because their partitions "
        "have not been matched. The sequential GLOW reference's adaptations are documented "
        "in `docs/SEQUENTIAL_REFERENCE.md`.", "",
        "| Encoder | Head | Nguyen AUPR | Nguyen AUC | Pooled AP (secondary) | Pooled AUROC (secondary) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for record in data["results"]:
        for head in ("evidence", "glow"):
            metric = record["metrics"][head]
            diagnostic = metric["secondary_diagnostics"]
            lines.append(f"| {record['encoder']} | {head} | {metric['nguyen_aupr']:.6f} | "
                         f"{metric['nguyen_auc']:.6f} | {diagnostic['pooled_ap']:.6f} | {diagnostic['pooled_auroc']:.6f} |")
    gate = data["Table_A_head_gap"]
    lines += ["", "## Operational head-gap criterion", "",
              f"Ontology encoder: evidence-head AUPR minus GLOW-head AUPR = "
              f"{gate['evidence_minus_glow_nguyen_aupr']:.6f}. Within the predeclared "
              f"0.02 absolute deficit: **{gate['within_0_02']}**. This is not a significance test.", "",
              "Exact matrices and coverage-checked probabilities are in `stages/full_oof/`. "
              "Per-fold checkpoints, selection records, and inference bundles are retained. "
              "`explanations/` contains named supporting entities, training indications, "
              "similarities and exact additive logit contributions for selected ontology predictions.", "",
              "Tie sensitivity (positive-first, negative-first and random permutations) is saved "
              "with secondary diagnostics. These scenarios are not claimed to be mathematical "
              "upper and lower AUPR bounds. No automatic architecture or publication decision is made.", ""]
    path = out_dir / "report.md"
    atomic_write(path, "\n".join(lines).encode())
    atomic_json(out_dir / "report_provenance.json", {
        "training_run_id": data["run_id"], "results_sha256": file_hash(results_path),
        "report_source_sha256": file_hash(Path(__file__)), "training_artifacts_modified": False,
    })
    return path
