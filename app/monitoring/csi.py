from collections.abc import Iterable

import numpy as np
import pandas as pd

EPSILON = 1e-8


def _drift_level(value: float) -> str:
    if value < 0.1:
        return "stable"
    if value < 0.25:
        return "moderate_drift"
    return "significant_drift"


def _numeric_csi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    reference_values = reference.to_numpy(dtype=float)
    current_values = current.to_numpy(dtype=float)

    quantiles = np.linspace(0, 1, bins + 1)
    bin_edges = np.unique(np.quantile(reference_values, quantiles))
    if len(bin_edges) < 2:
        return 0.0

    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    ref_hist, _ = np.histogram(reference_values, bins=bin_edges)
    cur_hist, _ = np.histogram(current_values, bins=bin_edges)
    ref_ratio = np.maximum(ref_hist / np.maximum(ref_hist.sum(), 1), EPSILON)
    cur_ratio = np.maximum(cur_hist / np.maximum(cur_hist.sum(), 1), EPSILON)
    return float(np.sum((cur_ratio - ref_ratio) * np.log(cur_ratio / ref_ratio)))


def _categorical_csi(reference: pd.Series, current: pd.Series) -> float:
    reference_ratio = reference.astype(str).value_counts(normalize=True)
    current_ratio = current.astype(str).value_counts(normalize=True)
    categories = set(reference_ratio.index) | set(current_ratio.index)

    csi = 0.0
    for category in categories:
        ref_value = max(float(reference_ratio.get(category, 0.0)), EPSILON)
        cur_value = max(float(current_ratio.get(category, 0.0)), EPSILON)
        csi += (cur_value - ref_value) * np.log(cur_value / ref_value)
    return float(csi)


def calculate_csi(
    reference_df: pd.DataFrame, current_df: pd.DataFrame, feature_columns: Iterable[str]
) -> dict[str, object]:
    per_feature: dict[str, dict[str, object]] = {}
    csi_values = []

    for feature in feature_columns:
        reference_series = reference_df[feature]
        current_series = current_df[feature]
        if pd.api.types.is_numeric_dtype(reference_series):
            csi = _numeric_csi(reference_series, current_series)
        else:
            csi = _categorical_csi(reference_series, current_series)

        per_feature[feature] = {"value": csi, "level": _drift_level(csi)}
        csi_values.append(csi)

    avg_csi = float(np.mean(csi_values)) if csi_values else 0.0
    max_feature = (
        max(per_feature.items(), key=lambda item: item[1]["value"])[0]
        if per_feature
        else None
    )
    return {
        "average_value": avg_csi,
        "max_feature": max_feature,
        "max_value": per_feature[max_feature]["value"] if max_feature else 0.0,
        "level": _drift_level(avg_csi),
        "features": per_feature,
    }
