"""Tests for environment configuration loading and validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.config import Environment, EvaluationMode, LLMProvider, Settings


def test_default_settings_start_without_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """Application starts in mock mode with no external API keys required."""
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)

    settings = Settings(_env_file=None)

    assert settings.llm_provider == LLMProvider.MOCK
    assert settings.evaluation_mode == EvaluationMode.ASYNC
    assert settings.audio_enabled is False
    assert settings.llm_timeout_seconds == 15.0
    assert settings.llm_max_retries == 2


def test_openai_compatible_requires_base_url_and_api_key() -> None:
    """External LLM mode fails validation when base URL or API key is missing."""
    with pytest.raises(ValidationError, match="llm_base_url is required"):
        Settings(
            _env_file=None,
            llm_provider=LLMProvider.OPENAI_COMPATIBLE,
            llm_base_url="",
            llm_api_key="test-key",
        )

    with pytest.raises(ValidationError, match="llm_api_key is required"):
        Settings(
            _env_file=None,
            llm_provider=LLMProvider.OPENAI_COMPATIBLE,
            llm_base_url="https://api.example.com/v1",
            llm_api_key="",
        )


def test_openai_compatible_rejects_invalid_url() -> None:
    """External LLM base URL must be a valid http/https URL."""
    with pytest.raises(ValidationError, match="valid http:// or https:// URL"):
        Settings(
            _env_file=None,
            llm_provider=LLMProvider.OPENAI_COMPATIBLE,
            llm_base_url="ftp://invalid-endpoint",
            llm_api_key="test-key",
        )


def test_openai_compatible_valid_configuration_and_secret_masking() -> None:
    """Valid external LLM config normalizes trailing slash and masks SecretStr."""
    settings = Settings(
        _env_file=None,
        environment=Environment.PRODUCTION,
        llm_provider=LLMProvider.OPENAI_COMPATIBLE,
        llm_base_url="https://api.example.com/v1/",
        llm_api_key="sk-secret-value-123",
    )

    assert settings.llm_base_url == "https://api.example.com/v1"
    assert "sk-secret-value-123" not in repr(settings)
    assert "sk-secret-value-123" not in str(settings)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"log_level": "VERBOSE"},
        {"api_prefix": "api/v1"},
        {"api_port": 0},
        {"api_port": 70000},
        {"llm_timeout_seconds": 0},
        {"llm_max_retries": -1},
        {"llm_retry_backoff_seconds": -0.5},
        {"evaluation_mode": "streaming"},
        {"llm_provider": "unknown_provider"},
        {"database_url": "mysql://user:pass@localhost/db"},
        {"allow_raw_transcript_access": True, "restricted_access_token": ""},
    ],
)
def test_invalid_configuration_values_rejected(kwargs: dict[str, object]) -> None:
    """Invalid configuration values raise ValidationError."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **kwargs)
