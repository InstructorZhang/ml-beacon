from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.health import router as health_router
from app.api.monitoring import router as monitoring_router
from app.api.prediction import router as prediction_router
from app.services.drift_service import DriftService


class FakeInferenceService:
    def __init__(self, score_threshold: float = 0.5) -> None:
        self.score_threshold = score_threshold

    def predict_scores(self, records: list[dict[str, object]]) -> list[float]:
        scores: list[float] = []
        for index, _ in enumerate(records):
            scores.append(0.9 if index % 2 else 0.1)
        return scores

    def classify_scores(self, scores: list[float]) -> list[dict[str, object]]:
        return [
            {"score": float(score), "is_fraud": bool(score >= self.score_threshold)}
            for score in scores
        ]


class InMemoryHistoryStore:
    def __init__(self) -> None:
        self._data: dict[str, dict[str, object]] = {}

    def save(self, payload: dict[str, object]) -> dict[str, object]:
        self._data[payload["batch_id"]] = payload
        return payload

    def get(self, batch_id: str) -> dict[str, object] | None:
        return self._data.get(batch_id)

    def list(self) -> list[dict[str, object]]:
        return sorted(
            self._data.values(),
            key=lambda item: item["created_at"],
            reverse=True,
        )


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


@pytest.fixture
def api_client() -> TestClient:
    app = FastAPI()
    app.include_router(health_router)
    app.include_router(prediction_router)
    app.include_router(monitoring_router)

    reference_df = _reference_df()
    inference_service = FakeInferenceService(score_threshold=0.5)
    drift_service = DriftService(
        reference_df=reference_df,
        reference_scores=[0.1, 0.8, 0.9],
        psi_bins=5,
    )
    history_store = InMemoryHistoryStore()

    app.state.services = {
        "settings": SimpleNamespace(
            service_name="fraud-scoring-model-monitor",
            service_version="0.1.0",
        ),
        "inference_service": inference_service,
        "drift_service": drift_service,
        "history_store": history_store,
        "model_info": {
            "model_name": "FakeModel",
            "feature_columns": [
                "step",
                "type",
                "amount",
                "nameOrig",
                "oldbalanceOrg",
                "newbalanceOrig",
                "nameDest",
                "oldbalanceDest",
                "newbalanceDest",
            ],
            "training_rows": 3,
            "fraud_rate": 2.0 / 3.0,
            "threshold": 0.5,
            "evaluation_metrics": {"roc_auc": 1.0, "pr_auc": 1.0},
        },
    }

    return TestClient(app)
