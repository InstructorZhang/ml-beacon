import pandas as pd

from app.monitoring.csi import calculate_csi


def test_calculate_csi_returns_stable_for_identical_data() -> None:
    reference_df = pd.DataFrame(
        {
            "amount": [10.0, 20.0, 30.0, 40.0],
            "type": ["PAYMENT", "TRANSFER", "PAYMENT", "CASH_OUT"],
        }
    )
    current_df = reference_df.copy()

    metrics = calculate_csi(reference_df, current_df, ["amount", "type"])

    assert metrics["level"] == "stable"
    assert metrics["average_value"] == 0.0
    assert metrics["max_value"] == 0.0
    assert set(metrics["features"].keys()) == {"amount", "type"}


def test_calculate_csi_detects_shifted_distribution() -> None:
    reference_df = pd.DataFrame(
        {
            "amount": [10.0, 20.0, 30.0, 40.0, 50.0],
            "type": ["PAYMENT", "PAYMENT", "TRANSFER", "TRANSFER", "CASH_OUT"],
        }
    )
    current_df = pd.DataFrame(
        {
            "amount": [100.0, 120.0, 130.0, 140.0, 150.0],
            "type": ["TRANSFER", "TRANSFER", "TRANSFER", "TRANSFER", "TRANSFER"],
        }
    )

    metrics = calculate_csi(reference_df, current_df, ["amount", "type"])

    assert metrics["average_value"] > 0
    assert metrics["max_feature"] in {"amount", "type"}
    assert metrics["features"][metrics["max_feature"]]["value"] == metrics["max_value"]
