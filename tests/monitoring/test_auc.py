import numpy as np

from app.monitoring.auc import calculate_auc


def test_calculate_auc_returns_metrics_for_binary_labels() -> None:
    y_true = np.array([0, 0, 1, 1], dtype=int)
    y_score = np.array([0.1, 0.4, 0.7, 0.9], dtype=float)

    metrics = calculate_auc(y_true, y_score)

    assert metrics["feature_name"] == "isFraud"
    assert metrics["inference_type"] == "output"
    assert metrics["roc_auc"] == 1.0
    assert metrics["pr_auc"] == 1.0


def test_calculate_auc_returns_none_for_single_class() -> None:
    y_true = np.array([0, 0, 0], dtype=int)
    y_score = np.array([0.1, 0.2, 0.3], dtype=float)

    metrics = calculate_auc(y_true, y_score)

    assert metrics["roc_auc"] is None
    assert metrics["pr_auc"] is None
