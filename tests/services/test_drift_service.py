import json
from pathlib import Path

import pandas as pd

from app.services.drift_service import DriftService, MonitoringHistoryStore


def _reference_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "step": 1,
                "type": "PAYMENT",
                "amount": 10.0,
                "nameOrig": "C1",
                "oldbalanceOrg": 100.0,
                "newbalanceOrig": 90.0,
                "nameDest": "M1",
                "oldbalanceDest": 50.0,
                "newbalanceDest": 60.0,
                "isFraud": 0,
            },
            {
                "step": 2,
                "type": "TRANSFER",
                "amount": 200.0,
                "nameOrig": "C2",
                "oldbalanceOrg": 500.0,
                "newbalanceOrig": 300.0,
                "nameDest": "M2",
                "oldbalanceDest": 80.0,
                "newbalanceDest": 200.0,
                "isFraud": 1,
            },
            {
                "step": 3,
                "type": "CASH_OUT",
                "amount": 150.0,
                "nameOrig": "C3",
                "oldbalanceOrg": 250.0,
                "newbalanceOrig": 100.0,
                "nameDest": "M3",
                "oldbalanceDest": 75.0,
                "newbalanceDest": 225.0,
                "isFraud": 1,
            },
        ]
    )


def _batch_records() -> list[dict[str, object]]:
    reference = _reference_df()
    return reference.drop(columns=["isFraud"]).to_dict(orient="records")


def test_reference_summary_includes_expected_fields() -> None:
    service = DriftService(
        reference_df=_reference_df(), reference_scores=[0.1, 0.8, 0.9], psi_bins=5
    )

    summary = service.reference_summary()

    assert summary["rows"] == 3
    assert summary["feature_columns"]
    assert "numeric_summary" in summary
    assert "categorical_top_values" in summary


def test_run_without_labels_returns_drift_and_quality_metrics() -> None:
    service = DriftService(
        reference_df=_reference_df(), reference_scores=[0.1, 0.8, 0.9], psi_bins=5
    )

    metrics = service.run(
        batch_records=_batch_records(),
        batch_scores=[0.2, 0.7, 0.95],
        actual_labels=None,
        score_threshold=0.5,
    )

    assert metrics["sample_size"] == 3
    assert metrics["psi"]["level"] in {"stable", "moderate_drift", "significant_drift"}
    assert metrics["csi"]["level"] in {"stable", "moderate_drift", "significant_drift"}
    assert metrics["data_quality"]["features"]
    assert metrics["kurtosis"]["features"]
    assert metrics["skewness"]["features"]
    assert metrics["auc"] is None
    assert metrics["f1_score"] is None
    assert metrics["ks_score"] is None
    assert metrics["performance"] is None


def test_run_with_labels_returns_performance_metrics() -> None:
    service = DriftService(
        reference_df=_reference_df(), reference_scores=[0.1, 0.8, 0.9], psi_bins=5
    )

    metrics = service.run(
        batch_records=_batch_records(),
        batch_scores=[0.1, 0.8, 0.9],
        actual_labels=[0, 1, 1],
        score_threshold=0.5,
    )

    assert metrics["auc"]["roc_auc"] == 1.0
    assert metrics["f1_score"]["f1_score"] == 1.0
    assert metrics["ks_score"]["ks_score"] == 1.0
    assert metrics["performance"]["precision"] == 1.0
    assert metrics["performance"]["recall"] == 1.0


def test_build_run_result_contains_all_monitoring_sections() -> None:
    service = DriftService(
        reference_df=_reference_df(), reference_scores=[0.1, 0.8, 0.9], psi_bins=5
    )
    metrics = service.run(
        batch_records=_batch_records(),
        batch_scores=[0.1, 0.8, 0.9],
        actual_labels=[0, 1, 1],
        score_threshold=0.5,
    )

    run_result = service.build_run_result(batch_id="batch-1", metrics_payload=metrics)

    assert run_result["batch_id"] == "batch-1"
    assert run_result["created_at"]
    assert run_result["sample_size"] == 3
    assert "psi" in run_result
    assert "csi" in run_result
    assert "auc" in run_result
    assert "f1_score" in run_result
    assert "data_quality" in run_result
    assert "ks_score" in run_result
    assert "kurtosis" in run_result
    assert "skewness" in run_result
    assert "performance" in run_result


def test_monitoring_history_store_save_get_and_list(tmp_path: Path) -> None:
    history_path = tmp_path / "history.json"
    store = MonitoringHistoryStore(history_path=history_path)
    first = {"batch_id": "batch-1", "created_at": "2026-01-01T00:00:00+00:00"}
    second = {"batch_id": "batch-2", "created_at": "2026-01-02T00:00:00+00:00"}

    store.save(first)
    store.save(second)

    assert store.get("batch-1") == first
    assert [item["batch_id"] for item in store.list()] == ["batch-2", "batch-1"]
    persisted = json.loads(history_path.read_text(encoding="utf-8"))
    assert [item["batch_id"] for item in persisted] == ["batch-2", "batch-1"]


def test_monitoring_history_store_handles_invalid_json(tmp_path: Path) -> None:
    history_path = tmp_path / "history.json"
    history_path.write_text("{", encoding="utf-8")

    store = MonitoringHistoryStore(history_path=history_path)

    assert store.list() == []
