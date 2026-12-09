"""Tests for root metadata, /api/v1/health, CORS, and configuration."""

from datetime import datetime

from fastapi import status
from fastapi.testclient import TestClient

from backend.core.config import Settings
from backend.core.exceptions import NexusAIError
from backend.main import create_app


def test_root_endpoint_returns_navigation_links(client: TestClient) -> None:
    response = client.get("/")

    assert response.status_code == status.HTTP_200_OK
    payload = response.json()
    assert payload["service"] == "NexusAI"
    assert payload["health"] == "/api/v1/health"
    assert payload["docs"] == "/docs"


def test_health_endpoint_returns_expected_contract(client: TestClient) -> None:
    response = client.get("/api/v1/health")

    assert response.status_code == status.HTTP_200_OK
    payload = response.json()

    assert payload["status"] == "healthy"
    assert payload["app_name"] == "NexusAI"
    assert payload["version"] == "0.1.0"
    assert payload["environment"] == "test"
    assert payload["api_version"] == "v1"
    assert payload["python_version"].startswith("3.12")

    # Verify timestamp is valid ISO-8601 UTC datetime
    parsed_ts = datetime.fromisoformat(payload["timestamp_utc"])
    assert parsed_ts.tzinfo is not None

    modules = payload["modules"]
    assert len(modules) == 10
    module_ids = [m["id"] for m in modules]
    assert "data-intelligence" in module_ids
    assert "mlops" in module_ids

    data_intel = next(m for m in modules if m["id"] == "data-intelligence")
    assert data_intel["phase"] == 1
    assert data_intel["status"] == "active"

    ml_mod = next(m for m in modules if m["id"] == "machine-learning")
    assert ml_mod["phase"] == 2
    assert ml_mod["status"] == "active"


def test_health_endpoint_allows_configured_cors_origin(client: TestClient) -> None:
    origin = "http://127.0.0.1:5500"
    response = client.get("/api/v1/health", headers={"Origin": origin})

    assert response.status_code == status.HTTP_200_OK
    assert response.headers.get("access-control-allow-origin") == origin


def test_settings_parses_comma_separated_origins() -> None:
    settings = Settings(allowed_origins="http://a.local:5500, http://b.local:3000 ")
    assert settings.cors_origins == ["http://a.local:5500", "http://b.local:3000"]


def test_domain_error_returns_structured_json() -> None:
    app = create_app(Settings(environment="test", log_level="WARNING"))

    @app.get("/_test-error")
    def trigger_error() -> None:
        raise NexusAIError(
            message="Sample domain failure",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="SAMPLE_ERROR",
            details={"field": "demo"},
        )

    with TestClient(app) as local_client:
        response = local_client.get("/_test-error")

    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert response.json() == {
        "error": {
            "code": "SAMPLE_ERROR",
            "message": "Sample domain failure",
            "details": {"field": "demo"},
        }
    }

