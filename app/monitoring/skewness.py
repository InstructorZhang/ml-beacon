from collections.abc import Iterable

import pandas as pd

from app.schemas.metric_stats import SkewnessOutput


def _as_float_or_none(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def calculate_skewness(
    current_df: pd.DataFrame,
    feature_columns: Iterable[str],
) -> dict[str, object]:
    metrics = []
    for feature in feature_columns:
        series = current_df[feature]
        value = (
            _as_float_or_none(series.skew())
            if pd.api.types.is_numeric_dtype(series) and series.notna().any()
            else None
        )
        metrics.append(
            SkewnessOutput(
                feature_name=feature,
                inference_type="input",
                skewness=value,
            ).to_dict()
        )
    return {"features": metrics}
