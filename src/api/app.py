"""FastAPI application factory, lifespan management, and middleware."""

from __future__ import annotations

import re
from contextlib import asynccontextmanager
from typing import AsyncIterator
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes.calls import router as calls_router
from src.api.routes.dashboard import router as dashboard_router
from src.api.routes.health import router as health_router
from src.config import Settings, get_settings
from src.core.exceptions import register_exception_handlers
from src.core.logging import configure_logging, get_logger, request_id_ctx
from src.db.session import create_db_engine, create_session_factory
from src.llm.circuit_breaker import CircuitBreaker

_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


def _extract_or_generate_request_id(raw_header: str | None) -> str:
    if raw_header:
        candidate = raw_header.strip()
        if _SAFE_REQUEST_ID_RE.fullmatch(candidate):
            return candidate
    return str(uuid4())


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    configure_logging(
        level=resolved_settings.log_level,
        log_format=resolved_settings.log_format,
    )
    logger = get_logger(__name__)

    engine = create_db_engine(resolved_settings)
    session_factory = create_session_factory(engine)
    llm_circuit_breaker = CircuitBreaker(
        failure_threshold=resolved_settings.llm_cb_failure_threshold,
        recovery_timeout_seconds=resolved_settings.llm_cb_recovery_timeout_seconds,
        half_open_max_calls=resolved_settings.llm_cb_half_open_max_calls,
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.settings = resolved_settings
        application.state.db_engine = engine
        application.state.db_session_factory = session_factory
        application.state.llm_circuit_breaker = llm_circuit_breaker
        logger.info(
            "Application starting",
            extra={
                "app_name": resolved_settings.app_name,
                "version": resolved_settings.app_version,
                "environment": resolved_settings.environment.value,
                "evaluation_mode": resolved_settings.evaluation_mode.value,
                "llm_provider": resolved_settings.llm_provider.value,
                "audio_enabled": resolved_settings.audio_enabled,
                "db_dialect": engine.dialect.name,
            },
        )
        try:
            yield
        finally:
            engine.dispose()
            logger.info("Application shutting down")

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        debug=resolved_settings.debug,
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    app.state.db_engine = engine
    app.state.db_session_factory = session_factory
    app.state.llm_circuit_breaker = llm_circuit_breaker

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next: object) -> Response:
        req_id = _extract_or_generate_request_id(request.headers.get("X-Request-ID"))
        request.state.request_id = req_id
        token = request_id_ctx.set(req_id)
        try:
            response = await call_next(request)  # type: ignore[operator]
            response.headers["X-Request-ID"] = req_id
            return response
        finally:
            request_id_ctx.reset(token)

    register_exception_handlers(app)

    if resolved_settings.cors_allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=resolved_settings.cors_allowed_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=[
                "Content-Type",
                "Idempotency-Key",
                "X-Request-ID",
                "X-Restricted-Access-Token",
            ],
        )

    # Expose root health probes and versioned API endpoints.
    app.include_router(health_router)
    app.include_router(health_router, prefix=resolved_settings.api_prefix)
    app.include_router(calls_router, prefix=resolved_settings.api_prefix)
    app.include_router(dashboard_router, prefix=resolved_settings.api_prefix)

    return app
