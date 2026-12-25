"""Automated tests for root and health endpoints."""

from fastapi import status
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app

client = TestClient(app)


def test_root_endpoint_returns_200() -> None:
    """Verify that GET / returns HTTP 200 and expected API metadata."""
    response = client.get("/")

    assert response.status_code == status.HTTP_200_OK
    payload = response.json()
    settings = get_settings()

    assert payload["name"] == "E-Waste Vision API"
    assert payload["project"] == settings.PROJECT_NAME
    assert payload["version"] == settings.API_VERSION
    assert payload["status"] == "running"
    assert payload["docs_url"] == "/docs"
    assert payload["health_url"] == "/api/health"


def test_health_endpoint_returns_200() -> None:
    """Verify that GET /api/health returns HTTP 200."""
    response = client.get("/api/health")

    assert response.status_code == status.HTTP_200_OK


def test_health_endpoint_payload_and_version() -> None:
    """Verify that GET /api/health returns the expected fields and API version."""
    response = client.get("/api/health")
    payload = response.json()
    settings = get_settings()

    assert payload == {
        "status": "healthy",
        "project": "E-Waste Vision",
        "backend": "running",
        "version": settings.API_VERSION,
    }
    assert payload["version"] == "1.0.0"
