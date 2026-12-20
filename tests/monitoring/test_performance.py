import numpy as np

from app.monitoring.performance import calculate_performance


def test_calculate_performance_binary_classes_includes_auc_metrics() -> None:
    y_true = np.array([0, 0, 1, 1], dtype=int)
    y_score = np.array([0.1, 0.3, 0.8, 0.9], dtype=float)

    metrics = calculate_performance(y_true, y_score, threshold=0.5)

    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["fraud_rate"] == 0.5
    assert metrics["roc_auc"] == 1.0
    assert metrics["pr_auc"] == 1.0


def test_calculate_performance_single_class_omits_auc_metrics() -> None:
    y_true = np.array([0, 0, 0], dtype=int)
    y_score = np.array([0.1, 0.2, 0.3], dtype=float)

    metrics = calculate_performance(y_true, y_score, threshold=0.5)

    assert metrics["roc_auc"] is None
    assert metrics["pr_auc"] is None
