"""Report generation for isolated cross-dataset EviGLOW smoke and full OOF runs."""

from __future__ import annotations

from pathlib import Path

from eviglow.checkpoints import atomic_json, file_hash
from eviglow.task_study import read


def write_smoke_report(out: Path) -> None:
    """Render concise markdown report and provenance checksum for a fold-1 smoke run."""
    result = read(out / "results.json")
    dataset = result["dataset"]
    lines = [
        f"# Cross-dataset smoke: {dataset} (outer fold 1)",
        "",
        (
            f"Fixed BCE-only EviGLOW recipe on {dataset} outer fold 1 (`s1_seed2026`, 3 episodes), "
            "matched walk-only initialization, and fixed-settings BNNR (Python port; MATLAB parity unverified)."
        ),
        "",
        "| Method | Partial ranking AUPR | Pooled AP | Macro AP | Brier |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for method, entry in result["diagnostics"].items():
        m = entry["metrics"]
        macro_ap = entry["heldout_candidates_only_retrieval"]["all"]["macro_ap"]
        lines.append(
            f"| {method} | {m['partial_ranking_aupr']:.6f} | {m['validation_pooled_ap']:.6f} "
            f"| {macro_ap:.6f} | {m['brier']:.6f} |"
        )
    lines += [
        "",
        "Smoke diagnostic only: one outer fold (partial candidates) is not full Table A or numerically comparable to full-OOF AUPR.",
        "",
    ]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    atomic_json(
        out / "report_provenance.json",
        {
            "results_sha256": file_hash(out / "results.json"),
            "report_source_sha256": file_hash(Path(__file__)),
            "training_artifacts_modified": False,
        },
    )


def write_full_report(out: Path) -> None:
    """Render full ten-fold OOF comparison report and provenance checksum."""
    result = read(out / "results.json")
    dataset = result["dataset"]
    lines = [
        f"# Cross-dataset full ten-fold OOF: {dataset}",
        "",
        (
            f"Fixed Fdataset recipe transferred unchanged to {dataset} (`s1_seed2026`, identical 10-fold splits). "
            "BNNR is the source-faithful Python port (MATLAB numerical parity unverified)."
        ),
        "",
        "| Method | Full Nguyen AUPR | Pooled AP | Macro AP | P@1 | P@10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, m in result["metrics"].items():
        lines.append(
            f"| {method} | {m['nguyen_aupr']:.6f} | {m['pooled_ap']:.6f} | "
            f"{m['macro_disease_ap']:.6f} | {m['retrieval']['1']['precision']:.6f} | "
            f"{m['retrieval']['10']['precision']:.6f} |"
        )
    lines += ["", "Primary Nguyen AUPR differences:", ""]
    for name, value in result["primary_differences"].items():
        lines.append(f"- {name}: {value:+.6f}")
    lines += [""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    atomic_json(
        out / "report_provenance.json",
        {
            "results_sha256": file_hash(out / "results.json"),
            "report_source_sha256": file_hash(Path(__file__)),
            "training_artifacts_modified": False,
        },
    )
