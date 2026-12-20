from fastapi.testclient import TestClient


def _transaction_payload() -> dict[str, object]:
    return {
        "step": 1,
        "type": "PAYMENT",
        "amount": 10.0,
        "nameOrig": "C1",
        "oldbalanceOrg": 100.0,
        "newbalanceOrig": 90.0,
        "nameDest": "M1",
        "oldbalanceDest": 50.0,
        "newbalanceDest": 60.0,
    }


def test_model_info_returns_training_metadata(api_client: TestClient) -> None:
    response = api_client.get("/model/info")

    assert response.status_code == 200
    body = response.json()
    assert body["model_name"] == "FakeModel"
    assert body["training_rows"] == 3
    assert body["evaluation_metrics"]["roc_auc"] == 1.0
    assert body["evaluation_metrics"]["pr_auc"] == 1.0


def test_predict_returns_scored_transaction(api_client: TestClient) -> None:
    response = api_client.post("/predict", json={"transaction": _transaction_payload()})

    assert response.status_code == 200
    body = response.json()
    assert body == {"prediction": {"score": 0.1, "is_fraud": False}}


def test_predict_batch_returns_counts_and_predictions(api_client: TestClient) -> None:
    transaction = _transaction_payload()
    response = api_client.post(
        "/predict/batch",
        json={"transactions": [transaction, {**transaction, "step": 2}]},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["total_transactions"] == 2
    assert body["fraud_predictions"] == 1
    assert body["predictions"] == [
        {"score": 0.1, "is_fraud": False},
        {"score": 0.9, "is_fraud": True},
    ]


def test_predict_rejects_missing_input_feature(api_client: TestClient) -> None:
    transaction = _transaction_payload()
    transaction.pop("amount")

    response = api_client.post("/predict", json={"transaction": transaction})

    assert response.status_code == 422


def test_predict_rejects_unknown_feature(api_client: TestClient) -> None:
    transaction = _transaction_payload()
    transaction["arbitrary_new_feature"] = 123

    response = api_client.post("/predict", json={"transaction": transaction})

    assert response.status_code == 422
