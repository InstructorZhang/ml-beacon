import numpy as np

from app.monitoring.f1_score import calculate_f1_score


def test_calculate_f1_score_with_threshold() -> None:
    y_true = np.array([0, 1, 1, 0], dtype=int)
    y_score = np.array([0.1, 0.9, 0.8, 0.2], dtype=float)

    metrics = calculate_f1_score(y_true, y_score, threshold=0.5)

    assert metrics["feature_name"] == "isFraud"
    assert metrics["inference_type"] == "output"
    assert metrics["f1_score"] == 1.0


def test_calculate_f1_score_empty_input_returns_none() -> None:
    metrics = calculate_f1_score(
        np.array([], dtype=int), np.array([], dtype=float), threshold=0.5
    )

    assert metrics["f1_score"] is None
