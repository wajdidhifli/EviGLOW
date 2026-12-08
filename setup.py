"""Minimal setuptools hook to exclude legacy development modules from built wheels."""

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py

LEGACY_MODULES = {
    "eviglow.availability_oof",
    "eviglow.availability_oof_report",
    "eviglow.multisource",
    "eviglow.multisource_report",
    "eviglow.multisource_study",
    "eviglow.omc2_oof",
    "eviglow.oof_uncertainty",
    "eviglow.reference_expansion",
    "eviglow.task_ablation",
    "eviglow.task_confirmation",
    "eviglow.task_confirmation_report",
    "eviglow.task_head_refit",
    "eviglow.task_initialization",
    "eviglow.task_pipeline_full",
    "eviglow.task_ranking",
    "eviglow.task_ranking_encoder",
    "eviglow.v3_oof",
    "eviglow.v3_study",
    "eviglow.v4_calibrated",
    "eviglow.v6_dev",
}


class CleanBuildPy(_build_py):
    def find_package_modules(self, package, package_dir):
        modules = super().find_package_modules(package, package_dir)
        return [
            (pkg, mod, path)
            for (pkg, mod, path) in modules
            if f"{pkg}.{mod}" not in LEGACY_MODULES
        ]


setup(cmdclass={"build_py": CleanBuildPy})
