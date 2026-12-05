"""FastAPI dependency providers."""

from __future__ import annotations

from typing import Iterator

from fastapi import Request
from sqlalchemy.orm import Session, sessionmaker

from src.config import Settings, get_settings


def get_app_settings(request: Request) -> Settings:
    """Retrieve validated application settings from app state or cache."""
    state_settings = getattr(request.app.state, "settings", None)
    if isinstance(state_settings, Settings):
        return state_settings
    return get_settings()


def get_db_session(request: Request) -> Iterator[Session]:
    """Yield a per-request SQLAlchemy Session and ensure cleanup."""
    session_factory: sessionmaker[Session] = request.app.state.db_session_factory
    session = session_factory()
    try:
        yield session
    finally:
        session.close()
