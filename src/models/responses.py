"""Common API response and error schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.config import EvaluationMode, LLMProvider


class ErrorDetail(BaseModel):
    """Structured detail for field-level or contextual errors."""

    model_config = ConfigDict(extra="forbid")

    field: str | None = None
    message: str
    type: str | None = None


class ErrorResponse(BaseModel):
    """Consistent error envelope returned by centralized exception handlers."""

    model_config = ConfigDict(extra="forbid")

    error_code: str
    message: str
    request_id: str | None = None
    timestamp: datetime
    details: list[ErrorDetail] | dict[str, Any] | None = None


class DependencyHealth(BaseModel):
    """Individual subsystem readiness check result."""

    model_config = ConfigDict(extra="forbid")

    name: str
    status: Literal["healthy", "degraded", "disabled", "unhealthy"]
    details: str | None = None


class HealthResponse(BaseModel):
    """Liveness endpoint response."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    app_name: str
    version: str
    environment: str
    evaluation_mode: EvaluationMode
    llm_provider: LLMProvider
    audio_enabled: bool
    timestamp: datetime


class ReadinessResponse(HealthResponse):
    """Readiness endpoint response including subsystem checks."""

    ready: bool
    checks: list[DependencyHealth] = Field(default_factory=list)
