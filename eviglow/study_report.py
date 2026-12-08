"""Render saved corrected-study results; never train or mutate model artifacts."""

from __future__ import annotations

import json
from pathlib import Path
import platform

from eviglow.checkpoints import atomic_write, file_hash


def write_report(out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    results_path = out_dir / "results.json"
    payload = json.loads(results_path.read_text())
    records = payload["records"]
    lines = [
        "# Corrected Fdataset training-only comparison", "",
        f"Completed: **{payload['complete']}**. Validation: {payload['validation_pairs']:,} pairs, "
        f"{payload['validation_positives']:,} positives. Outer-test evaluations: **zero**.",
        "", "The original pilot and sensitivity sweep are historical development artifacts. "
        "This study corrects checkpoint selection and includes a separate sequential GLOW reference. "
        "These are validation results, not full ten-fold Table A results or significance tests.", "",
        "| Seed | Encoder | Joint structural weight | Aggregation | Evidence AP | GLOW-style head AP |",
        "| --- | --- | ---: | --- | ---: | ---: |",
    ]
    for r in records:
        lam = "not applicable" if r["lambda_struct"] is None else str(r["lambda_struct"])
        lines.append(f"| {r['seed_name']} | {r['encoder']} | {lam} | {r['selected_evidence_agg']} | "
                     f"{r['selected_evidence_metrics']['pooled_ap']:.6f} | {r['glow_head']['metrics']['pooled_ap']:.6f} |")
    lines += ["", "| Encoder | Evidence AP mean (min–max) | GLOW-style AP mean (min–max) |", "| --- | --- | --- |"]
    for encoder in dict.fromkeys(r["encoder"] for r in records):
        subset = [r for r in records if r["encoder"] == encoder]
        e = [r["selected_evidence_metrics"]["pooled_ap"] for r in subset]
        g = [r["glow_head"]["metrics"]["pooled_ap"] for r in subset]
        lines.append(f"| {encoder} | {sum(e)/len(e):.6f} ({min(e):.6f}–{max(e):.6f}) | "
                     f"{sum(g)/len(g):.6f} ({min(g):.6f}–{max(g):.6f}) |")
    lines += ["", "## Checkpoint and recovery audit", "",
              "Each completed fit stores selected parameters and training diagnostics under `stages/fits/`. "
              "Warm starts and evaluation records are separately committed. Interrupted individual fits restart; "
              "completed compatible fits are reused. Identity/checksum failures stop execution.", "",
              "| Seed / configuration | Partition | Selected epoch | Selection objective |", "| --- | --- | ---: | --- |"]
    for marker in sorted((out_dir / "stages" / "fits").glob("*/*/*/stage.json")):
        saved = json.loads(marker.read_text())["result"]
        rel = marker.parent.relative_to(out_dir / "stages" / "fits")
        lines.append(f"| {' / '.join(rel.parts[:2])} | {rel.parts[2]} | {saved['best_epoch']} | {saved['checkpoint_selection']} |")
    lines += ["", "The sequential reference is Word2Vec followed by KL-only refinement, not the joint "
              "weighted landmark control. See `docs/SEQUENTIAL_REFERENCE.md` for source correspondence, "
              "training budgets, and explicit adaptations.", "",
              "No conclusions about superiority or the 0.02 Table A criterion are generated automatically.", ""]
    report_path = out_dir / "report.md"
    atomic_write(report_path, "\n".join(lines).encode())
    provenance = {
        "report_source_sha256": file_hash(Path(__file__)),
        "results_sha256": file_hash(results_path), "training_run_id": payload["run_id"],
        "python_version": platform.python_version(),
        "training_artifacts_modified": False,
    }
    from eviglow.checkpoints import atomic_json
    atomic_json(out_dir / "report_provenance.json", provenance)
    return report_path
