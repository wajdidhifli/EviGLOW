"""Spec revision R1a: fixed availability scaling, retaining named additive evidence."""

from __future__ import annotations

from typing import Any
import numpy as np
from scipy.special import expit

from eviglow.heads import explain_pair, fit_additive_evidence_head, predict_additive_evidence_head

MODES = ("sum", "available_rescaled")


def scaled_features(features: dict[str, np.ndarray], mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if mode not in MODES:
        raise ValueError(f"Unknown availability mode: {mode}")
    ed = np.asarray(features["e_disease"], dtype=np.float64)
    er = np.asarray(features["e_drug"], dtype=np.float64)
    missing_d = np.asarray(features["empty_disease"], dtype=bool)
    missing_r = np.asarray(features["empty_drug"], dtype=bool)
    if ed.ndim != 1 or any(a.shape != ed.shape for a in (er, missing_d, missing_r)):
        raise ValueError("Evidence scores and availability masks must be matching vectors")
    if not np.isfinite(ed).all() or not np.isfinite(er).all() or (ed < 0).any() or (er < 0).any():
        raise ValueError("Evidence scores must be finite and nonnegative")
    if np.any(ed[missing_d] != 0) or np.any(er[missing_r] != 0):
        raise ValueError("Empty evidence channels must have zero score")
    # Availability means a nonempty reference neighborhood, not positive cosine.
    active = (~missing_d).astype(np.int8) + (~missing_r).astype(np.int8)
    factor = np.ones_like(ed) if mode == "sum" else np.divide(2., active, out=np.zeros_like(ed), where=active > 0)
    # Both-active inputs retain exactly the baseline scale (and regularization units).
    return ed * factor, er * factor, factor


def fit_head(features: dict[str, np.ndarray], labels: np.ndarray, mode: str, *, lambda_head=1e-4) -> dict[str, Any]:
    ed, er, _ = scaled_features(features, mode)
    head = fit_additive_evidence_head(ed, er, labels, lambda_head=lambda_head)
    if not head["converged"]:
        raise RuntimeError("Availability-head optimizer did not converge")
    return {**head, "availability_mode": mode, "head_type": "availability_evidence_v1"}


def predict_head(head: dict[str, Any], features: dict[str, np.ndarray]):
    ed, er, _ = scaled_features(features, head["availability_mode"])
    return predict_additive_evidence_head(head, ed, er)


def explain_availability_pair(*args, mode: str, **kwargs) -> dict[str, Any]:
    """Apply the same fixed scaling to every named entity's logit contribution."""
    if mode not in MODES:
        raise ValueError(f"Unknown availability mode: {mode}")
    head = kwargs.get("head_params", args[6] if len(args) > 6 else {})
    if head.get("availability_mode", mode) != mode:
        raise ValueError("Explanation mode differs from fitted-head mode")
    result = explain_pair(*args, **kwargs)
    active = int(bool(result["supporting_diseases"])) + int(bool(result["supporting_drugs"]))
    factor = 1. if mode == "sum" else (2. / active if active else 0.)
    result["availability_mode"] = mode
    result["availability_factor"] = factor
    result["scaled_E_disease"] = result["E_disease"] * factor
    result["scaled_E_drug"] = result["E_drug"] * factor
    for key in ("supporting_diseases", "supporting_drugs"):
        for entity in result[key]:
            entity["logit_contribution"] *= factor
    result["disease_channel_logit"] *= factor
    result["drug_channel_logit"] *= factor
    logit = result["baseline_intercept_b"] + result["disease_channel_logit"] + result["drug_channel_logit"]
    result["predicted_logit"] = logit
    result["predicted_probability"] = float(expit(logit))
    total = result["baseline_intercept_b"] + sum(v["logit_contribution"] for key in ("supporting_diseases", "supporting_drugs") for v in result[key])
    if abs(total - logit) > 1e-9:
        raise AssertionError("Availability explanation does not reconstruct the logit")
    return result
