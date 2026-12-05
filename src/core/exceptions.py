"""Centralized domain exceptions and FastAPI HTTP exception handlers."""

from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.core.logging import get_logger, request_id_ctx
from src.models.responses import ErrorDetail, ErrorResponse

logger = get_logger(__name__)


class PlatformError(Exception):
    """Base application exception producing structured API error responses."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "PLATFORM_ERROR",
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        details: dict[str, Any] | list[ErrorDetail] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.status_code = status_code
        self.details = details


class ConfigurationError(PlatformError):
    """Raised when runtime configuration or policy setup is invalid."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            error_code="CONFIGURATION_ERROR",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            details=details,
        )


class ValidationDomainError(PlatformError):
    """Raised when domain-level conversation or policy invariants are violated."""

    def __init__(
        self,
        message: str,
        details: dict[str, Any] | list[ErrorDetail] | None = None,
    ) -> None:
        super().__init__(
            message,
            error_code="DOMAIN_VALIDATION_ERROR",
            status_code=422,
            details=details,
        )


class ResourceNotFoundError(PlatformError):
    """Raised when a requested call, policy, or violation record does not exist."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            error_code="RESOURCE_NOT_FOUND",
            status_code=status.HTTP_404_NOT_FOUND,
            details=details,
        )


class DuplicateResourceError(PlatformError):
    """Raised on conflicting duplicate submissions."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            error_code="DUPLICATE_RESOURCE",
            status_code=status.HTTP_409_CONFLICT,
            details=details,
        )


class ExternalServiceError(PlatformError):
    """Raised when an external dependency (e.g., LLM API) fails or times out."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            error_code="EXTERNAL_SERVICE_UNAVAILABLE",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            details=details,
        )


class RestrictedAccessError(PlatformError):
    """Raised when access to restricted original transcript evidence is denied."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            error_code="RESTRICTED_ACCESS_DENIED",
            status_code=status.HTTP_403_FORBIDDEN,
            details=details,
        )


class DatabasePersistenceError(PlatformError):
    """Raised when a database transaction fails unexpectedly."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            error_code="DATABASE_PERSISTENCE_ERROR",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            details=details,
        )


class AudioTranscriptionError(PlatformError):
    """Raised when optional audio validation or transcription fails safely."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "AUDIO_TRANSCRIPTION_FAILED",
        status_code: int = status.HTTP_503_SERVICE_UNAVAILABLE,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            error_code=error_code,
            status_code=status_code,
            details=details,
        )


_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


def _resolve_request_id(request: Request | None) -> str | None:
    if ctx_id := request_id_ctx.get():
        return ctx_id
    if request is not None:
        state_id = getattr(request.state, "request_id", None)
        if isinstance(state_id, str):
            return state_id
        header_id = request.headers.get("X-Request-ID")
        if header_id and _SAFE_REQUEST_ID_RE.fullmatch(header_id.strip()):
            return header_id.strip()
    return None


def _build_error_response(
    *,
    request: Request | None = None,
    error_code: str,
    message: str,
    status_code: int,
    details: list[ErrorDetail] | dict[str, Any] | None = None,
) -> JSONResponse:
    req_id = _resolve_request_id(request)
    body = ErrorResponse(
        error_code=error_code,
        message=message,
        request_id=req_id,
        timestamp=datetime.now(timezone.utc),
        details=details,
    )
    headers = {"X-Request-ID": req_id} if req_id else None
    return JSONResponse(
        status_code=status_code,
        content=body.model_dump(mode="json"),
        headers=headers,
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Attach centralized exception handlers to the FastAPI application."""

    @app.exception_handler(PlatformError)
    async def handle_platform_error(request: Request, exc: PlatformError) -> JSONResponse:
        logger.warning(
            "Platform error encountered",
            extra={"error_code": exc.error_code, "status_code": exc.status_code},
        )
        return _build_error_response(
            request=request,
            error_code=exc.error_code,
            message=exc.message,
            status_code=exc.status_code,
            details=exc.details,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        details = [
            ErrorDetail(
                field=".".join(str(part) for part in err.get("loc", ())),
                message=str(err.get("msg", "Invalid input")),
                type=err.get("type"),
            )
            for err in exc.errors()
        ]
        logger.info("Request validation failed", extra={"error_count": len(details)})
        return _build_error_response(
            request=request,
            error_code="REQUEST_VALIDATION_ERROR",
            message="Input payload failed schema validation.",
            status_code=422,
            details=details,
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        return _build_error_response(
            request=request,
            error_code=f"HTTP_{exc.status_code}",
            message=str(exc.detail),
            status_code=exc.status_code,
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled internal error", exc_info=exc)
        return _build_error_response(
            request=request,
            error_code="INTERNAL_SERVER_ERROR",
            message="An unexpected internal error occurred.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )
