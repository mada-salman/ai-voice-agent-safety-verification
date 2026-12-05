"""Health and readiness evaluation service."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Engine

from src.config import LLMProvider, Settings
from src.db.session import check_db_connection
from src.models.responses import DependencyHealth, HealthResponse, ReadinessResponse


def build_health_status(settings: Settings) -> HealthResponse:
    """Build liveness payload from validated application settings."""
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment.value,
        evaluation_mode=settings.evaluation_mode,
        llm_provider=settings.llm_provider,
        audio_enabled=settings.audio_enabled,
        timestamp=datetime.now(timezone.utc),
    )


def build_readiness_status(
    settings: Settings,
    *,
    db_engine: Engine | None = None,
) -> ReadinessResponse:
    """Evaluate readiness of configured subsystems."""
    checks: list[DependencyHealth] = [
        DependencyHealth(
            name="configuration",
            status="healthy",
            details=f"environment={settings.environment.value}, mode={settings.evaluation_mode.value}",
        ),
        DependencyHealth(
            name="llm_provider",
            status="healthy",
            details=(
                "mock_evaluator_selected"
                if settings.llm_provider == LLMProvider.MOCK
                else f"openai_compatible_configured model={settings.llm_model}"
            ),
        ),
        DependencyHealth(
            name="audio_transcription",
            status="healthy" if settings.audio_enabled else "disabled",
            details=(
                f"lazy_adapter_enabled model_size={settings.whisper_model_size}"
                if settings.audio_enabled
                else "transcript_only_mode"
            ),
        ),
    ]

    if db_engine is not None:
        db_ok, db_details = check_db_connection(db_engine)
        checks.append(
            DependencyHealth(
                name="database",
                status="healthy" if db_ok else "unhealthy",
                details=db_details,
            )
        )

    ready = all(check.status in {"healthy", "disabled"} for check in checks)
    return ReadinessResponse(
        status="ok" if ready else "degraded",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment.value,
        evaluation_mode=settings.evaluation_mode,
        llm_provider=settings.llm_provider,
        audio_enabled=settings.audio_enabled,
        timestamp=datetime.now(timezone.utc),
        ready=ready,
        checks=checks,
    )
