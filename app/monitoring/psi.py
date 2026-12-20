from typing import Dict

import numpy as np


EPSILON = 1e-8


def _drift_level(value: float) -> str:
    if value < 0.1:
        return "stable"
    if value < 0.25:
        return "moderate_drift"
    return "significant_drift"


def calculate_psi(
    reference_scores: np.ndarray, current_scores: np.ndarray, bins: int = 10
) -> Dict[str, object]:
    reference_scores = np.asarray(reference_scores, dtype=float)
    current_scores = np.asarray(current_scores, dtype=float)

    quantiles = np.linspace(0, 1, bins + 1)
    bin_edges = np.unique(np.quantile(reference_scores, quantiles))
    if len(bin_edges) < 2:
        psi = 0.0
        return {"value": psi, "level": _drift_level(psi), "bins": 1}

    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    ref_hist, _ = np.histogram(reference_scores, bins=bin_edges)
    cur_hist, _ = np.histogram(current_scores, bins=bin_edges)

    ref_ratio = np.maximum(ref_hist / np.maximum(ref_hist.sum(), 1), EPSILON)
    cur_ratio = np.maximum(cur_hist / np.maximum(cur_hist.sum(), 1), EPSILON)
    psi = float(np.sum((cur_ratio - ref_ratio) * np.log(cur_ratio / ref_ratio)))

    return {"value": psi, "level": _drift_level(psi), "bins": len(bin_edges) - 1}
