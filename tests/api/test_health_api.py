from fastapi.testclient import TestClient


def test_health_returns_service_status(api_client: TestClient) -> None:
    response = api_client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body == {
        "status": "ok",
        "service": "fraud-scoring-model-monitor",
        "version": "0.1.0",
        "model_ready": True,
    }
