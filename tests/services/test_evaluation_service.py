import pandas as pd

from app.services.evaluation_service import EvaluationService


def test_build_model_info_with_binary_labels() -> None:
    baseline_df = pd.DataFrame({"isFraud": [0, 0, 1, 1]})
    baseline_scores = [0.1, 0.2, 0.8, 0.9]
    service = EvaluationService(
        model_name="DummyModel",
        feature_columns=["amount", "type"],
        score_threshold=0.6,
    )

    info = service.build_model_info(baseline_df, baseline_scores)

    assert info["model_name"] == "DummyModel"
    assert info["feature_columns"] == ["amount", "type"]
    assert info["training_rows"] == 4
    assert info["fraud_rate"] == 0.5
    assert info["threshold"] == 0.6
    assert info["evaluation_metrics"]["roc_auc"] == 1.0
    assert info["evaluation_metrics"]["pr_auc"] == 1.0


def test_build_model_info_with_single_class_labels() -> None:
    baseline_df = pd.DataFrame({"isFraud": [0, 0, 0]})
    baseline_scores = [0.1, 0.2, 0.3]
    service = EvaluationService(
        model_name="DummyModel",
        feature_columns=["amount"],
        score_threshold=0.5,
    )

    info = service.build_model_info(baseline_df, baseline_scores)

    assert info["evaluation_metrics"] == {"roc_auc": None, "pr_auc": None}
