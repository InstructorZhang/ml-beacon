import numpy as np

from app.monitoring.ks_score import calculate_ks_score


def test_calculate_ks_score_for_separable_scores() -> None:
    y_true = np.array([0, 0, 1, 1], dtype=int)
    y_score = np.array([0.1, 0.2, 0.8, 0.9], dtype=float)

    metrics = calculate_ks_score(y_true, y_score)

    assert metrics["feature_name"] == "isFraud"
    assert metrics["inference_type"] == "output"
    assert metrics["ks_score"] == 1.0


def test_calculate_ks_score_returns_none_without_both_classes() -> None:
    y_true = np.array([1, 1, 1], dtype=int)
    y_score = np.array([0.6, 0.7, 0.9], dtype=float)

    metrics = calculate_ks_score(y_true, y_score)

    assert metrics["ks_score"] is None
