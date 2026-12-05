"""Tests for structured logging and centralized exception handlers."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from fastapi import APIRouter
from fastapi.testclient import TestClient
from pydantic import BaseModel

from src.api.app import create_app
from src.config import Environment, LLMProvider, LogFormat, Settings
from src.core.exceptions import ValidationDomainError
from src.core.logging import JsonLogFormatter, request_id_ctx


def test_json_log_formatter_includes_request_id_and_redacts_secrets() -> None:
    """Structured JSON logs include correlation ID and redact secret fields."""
    formatter = JsonLogFormatter()
    record = logging.LogRecord(
        name="src.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="Testing structured log",
        args=(),
        exc_info=None,
    )
    record.llm_api_key = "sk-should-not-appear"
    record.nested = [{"authorization": "Bearer topsecret", "safe": 1}]
    record.call_id = "call-42"

    token = request_id_ctx.set("req-1234")
    try:
        parsed = json.loads(formatter.format(record))
    finally:
        request_id_ctx.reset(token)

    assert parsed["level"] == "INFO"
    assert parsed["request_id"] == "req-1234"
    assert parsed["context"]["llm_api_key"] == "***REDACTED***"
    assert parsed["context"]["nested"][0]["authorization"] == "***REDACTED***"
    assert parsed["context"]["nested"][0]["safe"] == 1
    assert parsed["context"]["call_id"] == "call-42"


class _SamplePayload(BaseModel):
    count: int
    token: str


def test_centralized_exception_handlers_return_structured_error_responses(
    tmp_path: Path,
) -> None:
    """Domain, validation, and unexpected errors produce ErrorResponse payloads."""
    settings = Settings(
        _env_file=None,
        environment=Environment.TEST,
        log_format=LogFormat.JSON,
        llm_provider=LLMProvider.MOCK,
        database_url=f"sqlite:///{(tmp_path / 'exc_test.db').as_posix()}",
    )
    app = create_app(settings)

    test_router = APIRouter()

    @test_router.get("/_test/domain-error")
    async def trigger_domain_error() -> None:
        raise ValidationDomainError("Invalid turn sequence", details={"turn_index": 2})

    @test_router.get("/_test/unexpected-error")
    async def trigger_unexpected_error() -> None:
        raise RuntimeError("boom sensitive internal trace")

    @test_router.post("/_test/validated")
    async def trigger_validation(payload: _SamplePayload) -> dict[str, str]:
        return {"token": payload.token}

    app.include_router(test_router)

    with TestClient(app, raise_server_exceptions=False) as client:
        domain_resp = client.get("/_test/domain-error", headers={"X-Request-ID": "req-dom"})
        assert domain_resp.status_code == 422
        dom_body = domain_resp.json()
        assert dom_body["error_code"] == "DOMAIN_VALIDATION_ERROR"
        assert dom_body["request_id"] == "req-dom"
        assert dom_body["details"] == {"turn_index": 2}

        err_resp = client.get("/_test/unexpected-error", headers={"X-Request-ID": "req-500"})
        assert err_resp.status_code == 500
        err_body = err_resp.json()
        assert err_body["error_code"] == "INTERNAL_SERVER_ERROR"
        assert "boom sensitive internal trace" not in err_body["message"]
        assert err_body["request_id"] == "req-500"

        # RequestValidationError returns structured details without echoing raw invalid payload values
        val_resp = client.post(
            "/_test/validated",
            json={"count": "not-an-int", "token": "sk-raw-secret"},
            headers={"X-Request-ID": "req-val"},
        )
        assert val_resp.status_code == 422
        assert val_resp.headers["X-Request-ID"] == "req-val"
        val_body = val_resp.json()
        assert val_body["error_code"] == "REQUEST_VALIDATION_ERROR"
        assert "sk-raw-secret" not in json.dumps(val_body)

        # Malicious CRLF / log-injection X-Request-ID is replaced with a safe generated UUID
        inj_resp = client.get("/health", headers={"X-Request-ID": "bad\r\nFAKE LOG ENTRY"})
        assert inj_resp.status_code == 200
        assert "\n" not in inj_resp.headers["X-Request-ID"]
        assert "FAKE LOG ENTRY" not in inj_resp.headers["X-Request-ID"]


def test_external_llm_credentials_never_leak_in_health_or_logs(
    caplog: object,
    tmp_path: Path,
) -> None:
    """Configured API key never appears in /health, /ready, or startup logs."""
    secret = "sk-live-super-secret-token-999"
    settings = Settings(
        _env_file=None,
        environment=Environment.TEST,
        log_format=LogFormat.JSON,
        llm_provider=LLMProvider.OPENAI_COMPATIBLE,
        llm_base_url="https://api.example.com/v1",
        llm_api_key=secret,
        database_url=f"sqlite:///{(tmp_path / 'cred_test.db').as_posix()}",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        health_resp = client.get("/health")
        ready_resp = client.get("/api/v1/ready")
        assert secret not in health_resp.text
        assert secret not in ready_resp.text
    assert secret not in getattr(caplog, "text", "")
