"""Health and readiness HTTP endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response, status

from src.api.dependencies import get_app_settings
from src.config import Settings
from src.models.responses import HealthResponse, ReadinessResponse
from src.services.health import build_health_status, build_readiness_status

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service liveness check",
)
async def health_check(settings: Settings = Depends(get_app_settings)) -> HealthResponse:
    """Return service liveness metadata."""
    return build_health_status(settings)


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    summary="Service readiness check",
)
async def readiness_check(
    request: Request,
    response: Response,
    settings: Settings = Depends(get_app_settings),
) -> ReadinessResponse:
    """Return subsystem readiness details with 503 if unready."""
    db_engine = getattr(request.app.state, "db_engine", None)
    readiness = build_readiness_status(settings, db_engine=db_engine)
    if not readiness.ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return readiness
