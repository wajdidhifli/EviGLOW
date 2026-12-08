"""Format the saved R1a development validation without fitting anything."""

import json
from pathlib import Path
from eviglow.checkpoints import atomic_json, atomic_write, file_hash


def write_report(root: Path):
    root = Path(root)
    data = json.loads((root / "results.json").read_text())
    lines = ["# R1a availability-head development check", "",
             f"Complete: {data['complete']}. Validation pairs: {data['validation_pairs']:,}; positives: {data['validation_positives']}.", "",
             "Frozen repaired embeddings; zero encoder fits and zero outer-test predictions. "
             "This is a development check motivated by previously inspected results, not independent confirmation. "
             "Partial ranking diagnostics are not full Table A AUPR.", "",
             "| Seed | Encoder | Variant | Validation pooled AP | Partial ranking AUPR | AUROC | Brier |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for record in data["records"]:
        for mode, values in record["modes"].items():
            m = values["metrics"]
            lines.append(f"| {record['seed']} | {record['encoder']} | {mode} | {m['validation_pooled_ap']:.6f} | "
                         f"{m['partial_ranking_aupr']:.6f} | {m['validation_pooled_auroc']:.6f} | {m['brier']:.6f} |")
    lines += ["", "Both-active input scale and regularization are unchanged. The revised head doubles "
              "a single available channel; it never infers availability from a zero similarity. Both-empty "
              "queries retain the fitted intercept. Nonnegative coefficients are refitted using strictly "
              "cross-fitted tuning-training features. Full per-stratum diagnostics and an unfitted equal-active "
              "ranking control are in results.json. No winning method is selected automatically.", ""]
    path = root / "report.md"
    atomic_write(path, "\n".join(lines).encode())
    atomic_json(root / "report_provenance.json", {"training_run_id": data["run_id"],
                "results_sha256": file_hash(root / "results.json"), "report_source_sha256": file_hash(Path(__file__)),
                "training_artifacts_modified": False})
    return path
