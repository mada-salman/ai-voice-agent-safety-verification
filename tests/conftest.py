"""Shared Pytest fixtures for Phase 1 & Phase 2 tests."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.config import Environment, LLMProvider, LogFormat, Settings, get_settings
from src.db.base import Base


@pytest.fixture(autouse=True)
def clear_settings_cache() -> Iterator[None]:
    """Ensure cached settings do not leak across tests."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Return isolated Settings with a per-test SQLite database."""
    db_file = tmp_path / "test_voice_safety.db"
    return Settings(
        _env_file=None,
        environment=Environment.TEST,
        log_level="INFO",
        log_format=LogFormat.JSON,
        llm_provider=LLMProvider.MOCK,
        audio_enabled=False,
        database_url=f"sqlite:///{db_file.as_posix()}",
    )


@pytest.fixture
def client(test_settings: Settings) -> Iterator[TestClient]:
    """FastAPI TestClient running application lifespan with initialized schema."""
    app = create_app(test_settings)
    Base.metadata.create_all(bind=app.state.db_engine)
    with TestClient(app) as test_client:
        yield test_client
