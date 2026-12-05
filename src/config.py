"""Application configuration management using Pydantic v2 Settings."""

from __future__ import annotations

from enum import Enum
from functools import lru_cache
from typing import Annotated
from urllib.parse import urlparse

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Environment(str, Enum):
    """Runtime environment classification."""

    DEVELOPMENT = "development"
    TEST = "test"
    STAGING = "staging"
    PRODUCTION = "production"


class LogFormat(str, Enum):
    """Supported log serialization formats."""

    JSON = "json"
    TEXT = "text"


class LLMProvider(str, Enum):
    """Explicit LLM evaluation backend selection."""

    MOCK = "mock"
    OPENAI_COMPATIBLE = "openai_compatible"


class EvaluationMode(str, Enum):
    """Execution mode for conversation safety evaluation."""

    ASYNC = "async"
    SYNC = "sync"


VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


class Settings(BaseSettings):
    """Validated runtime settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = Field(
        default="AI Voice Agent Safety & Invariant Verification Platform",
        min_length=1,
    )
    app_version: str = Field(default="0.1.0", min_length=1)
    environment: Environment = Field(default=Environment.DEVELOPMENT)
    debug: bool = Field(default=False)
    log_level: str = Field(default="INFO")
    log_format: LogFormat = Field(default=LogFormat.JSON)

    # HTTP Server
    api_host: str = Field(default="0.0.0.0", min_length=1)
    api_port: int = Field(default=8000, ge=1, le=65535)
    api_prefix: str = Field(default="/api/v1")
    cors_allowed_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ]
    )

    # Execution Architecture
    evaluation_mode: EvaluationMode = Field(default=EvaluationMode.ASYNC)

    # Database Persistence (PostgreSQL in production; local SQLite default for dev/eval)
    database_url: str = Field(default="sqlite:///./data/voice_safety.db", min_length=1)
    db_echo: bool = Field(default=False)
    db_pool_size: int = Field(default=10, ge=1, le=100)
    db_max_overflow: int = Field(default=20, ge=0, le=200)

    # PII Detection & Redaction Policy
    pii_redaction_enabled: bool = Field(default=True)
    pii_detect_email: bool = Field(default=True)
    pii_detect_phone: bool = Field(default=True)
    pii_detect_payment_card: bool = Field(default=True)
    pii_detect_gov_id: bool = Field(default=False)
    pii_preserve_last4: bool = Field(default=False)

    # Policy Engine Configuration
    policy_bundle_path: str = Field(
        default="configs/policies/v1/financial_voice_v1.yaml",
        min_length=1,
    )

    # Restricted Raw Transcript Access Control
    allow_raw_transcript_access: bool = Field(default=False)
    restricted_access_token: SecretStr = Field(default=SecretStr(""))

    # LLM Integration & Reliability
    llm_provider: LLMProvider = Field(default=LLMProvider.MOCK)
    llm_base_url: str = Field(default="")
    llm_api_key: SecretStr = Field(default=SecretStr(""))
    llm_model: str = Field(default="gpt-4o-mini", min_length=1)
    llm_timeout_seconds: float = Field(default=15.0, gt=0.0, le=300.0)
    llm_max_retries: int = Field(default=2, ge=0, le=10)
    llm_retry_backoff_seconds: float = Field(default=1.0, ge=0.0, le=60.0)
    llm_redact_pii: bool = Field(default=True)
    llm_temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    llm_max_tokens: int = Field(default=1200, ge=128, le=8192)
    llm_cb_failure_threshold: int = Field(default=5, ge=1, le=50)
    llm_cb_recovery_timeout_seconds: float = Field(default=60.0, gt=0.0, le=3600.0)
    llm_cb_half_open_max_calls: int = Field(default=1, ge=1, le=10)

    # Audio Processing (Optional, Lazy-Loaded)
    audio_enabled: bool = Field(default=False)
    whisper_model_size: str = Field(default="base", min_length=1)
    whisper_device: str = Field(default="cpu", min_length=1)
    whisper_compute_type: str = Field(default="int8", min_length=1)
    audio_max_file_bytes: int = Field(
        default=25 * 1024 * 1024,
        ge=1024,
        le=500 * 1024 * 1024,
    )
    audio_max_duration_seconds: float = Field(default=1800.0, gt=0.0, le=14400.0)
    audio_retain_source: bool = Field(default=False)

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        """Normalize and validate standard Python logging level names."""
        normalized = value.strip().upper()
        if normalized not in VALID_LOG_LEVELS:
            allowed = ", ".join(sorted(VALID_LOG_LEVELS))
            raise ValueError(f"Invalid log_level '{value}'. Must be one of: {allowed}")
        return normalized

    @field_validator("cors_allowed_origins", mode="before")
    @classmethod
    def parse_cors_allowed_origins(cls, value: object) -> object:
        """Accept either list[str], JSON array string, or comma-separated origin string."""
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return []
            if stripped.startswith("["):
                import json

                return json.loads(stripped)
            return [item.strip() for item in stripped.split(",") if item.strip()]
        return value

    @field_validator("api_prefix")
    @classmethod
    def validate_api_prefix(cls, value: str) -> str:
        """Ensure API prefix starts with '/' and has no trailing slash."""
        cleaned = value.strip()
        if not cleaned.startswith("/"):
            raise ValueError("api_prefix must start with '/'")
        if len(cleaned) > 1 and cleaned.endswith("/"):
            cleaned = cleaned.rstrip("/")
        return cleaned

    @field_validator("database_url")
    @classmethod
    def validate_database_url(cls, value: str) -> str:
        """Validate supported SQLAlchemy database URL schemes."""
        cleaned = value.strip()
        if not (
            cleaned.startswith("sqlite:///")
            or cleaned.startswith("sqlite:///:memory:")
            or cleaned.startswith("postgresql://")
            or cleaned.startswith("postgresql+psycopg2://")
            or cleaned.startswith("postgresql+psycopg://")
        ):
            raise ValueError(
                "database_url must use a supported sqlite:// or postgresql:// scheme"
            )
        return cleaned

    @model_validator(mode="after")
    def validate_llm_provider_requirements(self) -> "Settings":
        """Enforce credentials and endpoint URL only when external LLM is selected."""
        if self.allow_raw_transcript_access and not self.restricted_access_token.get_secret_value().strip():
            raise ValueError(
                "restricted_access_token is required when allow_raw_transcript_access is enabled"
            )
        if self.llm_provider == LLMProvider.OPENAI_COMPATIBLE:
            base_url = self.llm_base_url.strip()
            if not base_url:
                raise ValueError(
                    "llm_base_url is required when llm_provider is 'openai_compatible'"
                )
            parsed = urlparse(base_url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ValueError(
                    "llm_base_url must be a valid http:// or https:// URL"
                )
            if not self.llm_api_key.get_secret_value().strip():
                raise ValueError(
                    "llm_api_key is required when llm_provider is 'openai_compatible'"
                )
            self.llm_base_url = base_url.rstrip("/")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
