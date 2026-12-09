"""Shared pytest fixtures for NexusAI backend tests."""

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.core.config import Settings
from backend.main import create_app


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Return deterministic settings isolated for automated testing."""
    return Settings(
        app_name="NexusAI",
        app_version="0.1.0",
        environment="test",
        debug=True,
        allowed_origins="http://127.0.0.1:5500,http://localhost:5500",
        log_level="WARNING",
        data_dir=str(tmp_path / "data"),
    )


@pytest.fixture
def client(test_settings: Settings) -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient wired to test settings."""
    app = create_app(settings=test_settings)
    with TestClient(app) as test_client:
        yield test_client

