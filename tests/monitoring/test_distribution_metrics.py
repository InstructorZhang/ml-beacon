import pandas as pd

from app.monitoring.kurtosis import calculate_kurtosis
from app.monitoring.skewness import calculate_skewness


def _by_feature(metrics: dict[str, object]) -> dict[str, dict[str, object]]:
    entries = metrics["features"]
    return {entry["feature_name"]: entry for entry in entries}


def test_calculate_kurtosis_for_numeric_features() -> None:
    current_df = pd.DataFrame({"amount": [1.0, 2.0, 3.0, 4.0, 5.0]})

    metrics = calculate_kurtosis(current_df, ["amount"])
    by_feature = _by_feature(metrics)

    assert by_feature["amount"]["inference_type"] == "input"
    assert by_feature["amount"]["kurtosis"] is not None


def test_calculate_skewness_for_numeric_features() -> None:
    current_df = pd.DataFrame({"amount": [1.0, 1.0, 2.0, 3.0, 10.0]})

    metrics = calculate_skewness(current_df, ["amount"])
    by_feature = _by_feature(metrics)

    assert by_feature["amount"]["inference_type"] == "input"
    assert by_feature["amount"]["skewness"] is not None


def test_distribution_metrics_return_none_for_all_missing_numeric() -> None:
    current_df = pd.DataFrame({"amount": [None, None, None]})

    kurtosis = calculate_kurtosis(current_df, ["amount"])
    skewness = calculate_skewness(current_df, ["amount"])
    kurtosis_by_feature = _by_feature(kurtosis)
    skewness_by_feature = _by_feature(skewness)

    assert kurtosis_by_feature["amount"]["kurtosis"] is None
    assert skewness_by_feature["amount"]["skewness"] is None
