"""Typed models for modular PII detection and redaction."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class PIIEntityType(str, Enum):
    """Supported pattern-based PII entity categories."""

    EMAIL = "EMAIL"
    PHONE = "PHONE"
    PAYMENT_CARD = "PAYMENT_CARD"
    GOV_ID = "GOV_ID"


class PIIDetectionConfig(BaseModel):
    """Configurable controls for PII detection and redaction."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    detect_email: bool = True
    detect_phone: bool = True
    detect_payment_card: bool = True
    detect_gov_id: bool = False
    preserve_last4: bool = False


class PIIDetectionSpan(BaseModel):
    """Detected sensitive span metadata without storing raw sensitive text."""

    model_config = ConfigDict(extra="forbid")

    entity_type: PIIEntityType
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)
    pattern_name: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_bounds(self) -> "PIIDetectionSpan":
        if self.char_end <= self.char_start:
            raise ValueError("char_end must be greater than char_start")
        return self


class RedactionRecord(BaseModel):
    """Auditable non-sensitive record of a single applied redaction."""

    model_config = ConfigDict(extra="forbid")

    turn_index: int = Field(ge=0)
    entity_type: PIIEntityType
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)
    placeholder: str = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def validate_bounds(self) -> "RedactionRecord":
        if self.char_end <= self.char_start:
            raise ValueError("char_end must be greater than char_start")
        return self


class TextRedactionOutcome(BaseModel):
    """Result of applying PII redaction to a single text string."""

    model_config = ConfigDict(extra="forbid")

    redacted_text: str
    records: list[RedactionRecord] = Field(default_factory=list)
