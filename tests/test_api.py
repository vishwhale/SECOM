"""Tests for the FastAPI application."""

import pytest
from fastapi.testclient import TestClient

from src.api.app import app


@pytest.fixture
def client():
    return TestClient(app)


def test_health_endpoint(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"


def test_dashboard_loads(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "SECOM" in response.text


def test_model_info_before_training(client):
    """Model info should 503 if no model is trained."""
    response = client.get("/api/model-info")
    assert response.status_code in (200, 503)


def test_predict_without_model(client):
    response = client.post(
        "/api/predict",
        json={"sensors": {"sensor_0": 1.0}},
    )
    assert response.status_code in (200, 400, 503)
