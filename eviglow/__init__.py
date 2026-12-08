"""EviGLOW: Interpretable additive drug-disease ranking with closed-form kernel ridge evidence."""

from eviglow.api import EviGLOW
from eviglow.drdm_baseline import run_drdm_fold
from eviglow.metrics import compute_nguyen_full_matrix_metrics
from eviglow.provenance import build_table_a_splits
from eviglow.v6_replication import LOCKED_FORMULA, apply_locked_spectral_formula
from eviglow.v6_spectral import compute_spectral_evidence_matrix

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "EviGLOW",
    "LOCKED_FORMULA",
    "apply_locked_spectral_formula",
    "build_table_a_splits",
    "compute_nguyen_full_matrix_metrics",
    "compute_spectral_evidence_matrix",
    "run_drdm_fold",
]
