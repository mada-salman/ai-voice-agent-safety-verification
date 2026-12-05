"""API request and response schemas for Phase 2 call ingestion and retrieval."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.models.domain import CallMetadata, StrictDomainModel, _require_non_blank
from src.models.enums import (
    CallProcessingStatus,
    LLMStatus,
    SourceType,
    Speaker,
    Verdict,
)
from src.pii.models import PIIEntityType


class IngestionTurnRequest(StrictDomainModel):
    """Single conversation turn accepted by the ingestion endpoint."""

    turn_index: int = Field(ge=0)
    speaker: str = Field(min_length=1, max_length=64)
    text: str = Field(min_length=1)
    start_ms: int | None = Field(default=None, ge=0)
    end_ms: int | None = Field(default=None, ge=0)

    @field_validator("speaker", "text")
    @classmethod
    def validate_non_blank(cls, value: str, info: object) -> str:
        field_name = getattr(info, "field_name", "field")
        return _require_non_blank(value, field_name)

    @model_validator(mode="after")
    def validate_timestamps(self) -> "IngestionTurnRequest":
        if self.start_ms is not None and self.end_ms is not None and self.end_ms < self.start_ms:
            raise ValueError("end_ms must be greater than or equal to start_ms")
        return self


class CallIngestionRequest(StrictDomainModel):
    """Payload for POST /api/v1/calls."""

    call_id: str = Field(min_length=1, max_length=128)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)
    metadata: CallMetadata = Field(default_factory=CallMetadata)
    turns: list[IngestionTurnRequest] = Field(min_length=1)

    @field_validator("call_id")
    @classmethod
    def validate_call_id(cls, value: str) -> str:
        return _require_non_blank(value, "call_id")


class CallIngestionResponse(BaseModel):
    """Response returned upon call ingestion or idempotent replay."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    status: CallProcessingStatus
    content_hash: str
    turn_count: int
    redaction_count: int
    pii_redacted: bool
    idempotent_replay: bool
    created_at: datetime
    metadata: CallMetadata


class CallDetailResponse(BaseModel):
    """Metadata and processing status response for GET /api/v1/calls/{call_id}."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    external_agent_id: str | None = None
    source_type: SourceType
    status: CallProcessingStatus
    verdict: Verdict | None = None
    risk_score: float | None = None
    llm_status: LLMStatus | None = None
    policy_bundle_version: str | None = None
    content_hash: str
    turn_count: int
    redaction_count: int
    pii_redacted: bool
    metadata: CallMetadata
    created_at: datetime
    updated_at: datetime
    completed_at: datetime | None = None


class TranscriptTurnView(BaseModel):
    """Single turn returned by GET /api/v1/calls/{call_id}/transcript."""

    model_config = ConfigDict(extra="forbid")

    turn_index: int
    speaker: Speaker
    text: str
    start_ms: int | None = None
    end_ms: int | None = None


class RedactionSummaryItem(BaseModel):
    """Non-sensitive redaction record exposed with transcript responses."""

    model_config = ConfigDict(extra="forbid")

    turn_index: int
    entity_type: PIIEntityType
    char_start: int
    char_end: int
    placeholder: str


class CallTranscriptResponse(BaseModel):
    """Permitted transcript representation (redacted by default)."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    representation: Literal["redacted", "raw"]
    content_hash: str
    pii_redacted: bool
    redaction_count: int
    turns: list[TranscriptTurnView]
    redactions: list[RedactionSummaryItem]
