import math

import pandas as pd

from app.monitoring.data_quality import calculate_data_quality


def _by_feature(metrics: dict[str, object]) -> dict[str, dict[str, object]]:
    entries = metrics["features"]
    return {entry["feature_name"]: entry for entry in entries}


def test_calculate_data_quality_numeric_and_categorical() -> None:
    current_df = pd.DataFrame(
        {
            "amount": [10.0, 20.0, None, 20.0],
            "type": ["PAYMENT", "PAYMENT", "TRANSFER", None],
        }
    )

    metrics = calculate_data_quality(current_df, ["amount", "type"])
    by_feature = _by_feature(metrics)

    amount = by_feature["amount"]
    assert amount["missing_rate"] == 0.25
    assert amount["distinct_count"] == 2.0
    assert amount["min"] == 10.0
    assert amount["max"] == 20.0
    assert amount["mean"] == 50.0 / 3.0
    assert math.isclose(amount["std"], 5.773502691896258)

    txn_type = by_feature["type"]
    assert txn_type["missing_rate"] == 0.25
    assert txn_type["distinct_count"] == 2.0
    assert txn_type["min"] is None
    assert txn_type["max"] is None
    assert txn_type["mean"] is None
    assert txn_type["std"] is None
