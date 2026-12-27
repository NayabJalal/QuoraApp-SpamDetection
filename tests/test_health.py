from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)

def test_health_check(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status" : "healthy",
        "service" : "QuoraApp AI Content Moderation"
    }

def test_liveness_check(client):
    response = client.get("/live")

    assert response.status_code == 200

    assert response.json() == {
        "status": "alive"
    }


def test_readiness_check(client):
    response = client.get("/ready")

    assert response.status_code == 200

    assert response.json() == {
        "status": "ready",
        "model_loaded": True
    }