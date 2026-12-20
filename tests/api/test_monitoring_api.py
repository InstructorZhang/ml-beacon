from fastapi.testclient import TestClient


def _transaction_payload(step: int, label: int | None = None) -> dict[str, object]:
    transaction = {
        "step": step,
        "type": "PAYMENT",
        "amount": 10.0 * step,
        "nameOrig": f"C{step}",
        "oldbalanceOrg": 100.0,
        "newbalanceOrig": 90.0,
        "nameDest": f"M{step}",
        "oldbalanceDest": 50.0,
        "newbalanceDest": 60.0,
    }
    if label is not None:
        transaction["actual_is_fraud"] = label
    return transaction


def test_monitor_reference_returns_baseline_summary(api_client: TestClient) -> None:
    response = api_client.get("/monitor/reference")

    assert response.status_code == 200
    body = response.json()
    assert body["rows"] == 3
    assert "feature_columns" in body
    assert "numeric_summary" in body
    assert "categorical_top_values" in body


def test_monitor_run_with_labels_returns_full_monitoring_metrics(
    api_client: TestClient,
) -> None:
    payload = {
        "batch_id": "batch-labeled",
        "transactions": [
            _transaction_payload(1, label=0),
            _transaction_payload(2, label=1),
            _transaction_payload(3, label=1),
        ],
    }

    response = api_client.post("/monitor/run", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["batch_id"] == "batch-labeled"
    assert body["sample_size"] == 3
    assert body["psi"]["level"] in {"stable", "moderate_drift", "significant_drift"}
    assert body["csi"]["level"] in {"stable", "moderate_drift", "significant_drift"}
    assert body["auc"]["roc_auc"] is not None
    assert body["f1_score"]["f1_score"] is not None
    assert body["ks_score"]["ks_score"] is not None
    assert body["performance"]["precision"] is not None
    assert body["data_quality"]["features"]
    assert body["kurtosis"]["features"]
    assert body["skewness"]["features"]


def test_monitor_run_without_labels_sets_performance_metrics_to_none(
    api_client: TestClient,
) -> None:
    payload = {
        "batch_id": "batch-unlabeled",
        "transactions": [_transaction_payload(1), _transaction_payload(2)],
    }

    response = api_client.post("/monitor/run", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["auc"] is None
    assert body["f1_score"] is None
    assert body["ks_score"] is None
    assert body["performance"] is None
    assert body["data_quality"]["features"]


def test_monitor_run_rejects_partially_labeled_batch(api_client: TestClient) -> None:
    payload = {
        "transactions": [
            _transaction_payload(1, label=0),
            _transaction_payload(2),
        ]
    }

    response = api_client.post("/monitor/run", json=payload)

    assert response.status_code == 422
    assert response.json()["detail"] == "Provide actual_is_fraud for all transactions or none."


def test_monitor_run_rejects_missing_input_feature(api_client: TestClient) -> None:
    transaction = _transaction_payload(1, label=0)
    transaction.pop("amount")
    payload = {"transactions": [transaction]}

    response = api_client.post("/monitor/run", json=payload)

    assert response.status_code == 422


def test_monitor_run_rejects_unknown_feature(api_client: TestClient) -> None:
    transaction = _transaction_payload(1, label=0)
    transaction["arbitrary_new_feature"] = 123
    payload = {"transactions": [transaction]}

    response = api_client.post("/monitor/run", json=payload)

    assert response.status_code == 422


def test_monitor_run_rejects_empty_batch_data(api_client: TestClient) -> None:
    response = api_client.post("/monitor/run", json={"transactions": []})

    assert response.status_code == 422


def test_monitor_result_and_history_persist_run_output(api_client: TestClient) -> None:
    payload = {
        "batch_id": "batch-history",
        "transactions": [_transaction_payload(1), _transaction_payload(2)],
    }
    run_response = api_client.post("/monitor/run", json=payload)
    assert run_response.status_code == 200

    result_response = api_client.get("/monitor/results/batch-history")
    assert result_response.status_code == 200
    assert result_response.json()["batch_id"] == "batch-history"

    history_response = api_client.get("/monitor/history")
    assert history_response.status_code == 200
    runs = history_response.json()["runs"]
    assert any(item["batch_id"] == "batch-history" for item in runs)


def test_monitor_result_returns_404_for_unknown_batch(api_client: TestClient) -> None:
    response = api_client.get("/monitor/results/does-not-exist")

    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()
