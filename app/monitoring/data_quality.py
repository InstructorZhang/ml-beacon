from collections.abc import Iterable

import pandas as pd

from app.schemas.metric_stats import DQMetricOutput


def _as_float_or_none(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def calculate_data_quality(
    current_df: pd.DataFrame,
    feature_columns: Iterable[str],
) -> dict[str, object]:
    metrics = []
    for feature in feature_columns:
        series = current_df[feature]
        missing_rate = float(series.isna().mean())
        distinct_count = float(series.nunique(dropna=True))
        if pd.api.types.is_numeric_dtype(series):
            min_value = _as_float_or_none(series.min()) if not series.empty else None
            max_value = _as_float_or_none(series.max()) if not series.empty else None
            mean_value = _as_float_or_none(series.mean()) if not series.empty else None
            std_value = _as_float_or_none(series.std()) if not series.empty else None
        else:
            min_value = None
            max_value = None
            mean_value = None
            std_value = None

        metrics.append(
            DQMetricOutput(
                feature_name=feature,
                inference_type="batch",
                missing_rate=missing_rate,
                min=min_value,
                max=max_value,
                mean=mean_value,
                std=std_value,
                distinct_count=distinct_count,
            ).to_dict()
        )

    return {"features": metrics}
