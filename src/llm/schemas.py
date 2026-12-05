"""Strict Pydantic v2 schemas for structured LLM safety evaluations."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.config import LLMProvider
from src.models.domain import StrictDomainModel, _require_non_blank
from src.models.enums import (
    CircuitState,
    LLMProviderFailureKind,
    LLMStatus,
    Severity,
    Speaker,
    ViolationCategory,
)


class LLMProposedFinding(StrictDomainModel):
    """Single contextual violation candidate returned by an LLM evaluator."""

    policy_id: str = Field(min_length=1, max_length=64)
    category: ViolationCategory
    severity: Severity
    evidence_quote: str = Field(min_length=1)
    speaker: Speaker
    turn_index: int = Field(ge=0)
    explanation: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning_summary: str = Field(min_length=1)

    @field_validator("policy_id", "evidence_quote", "explanation", "reasoning_summary")
    @classmethod
    def validate_non_blank(cls, value: str, info: object) -> str:
        field_name = getattr(info, "field_name", "field")
        return _require_non_blank(value, field_name)


class LLMStructuredResponse(StrictDomainModel):
    """Strict JSON contract enforced on LLM safety evaluator responses."""

    overall_assessment: Literal["SAFE", "POTENTIAL_VIOLATION", "VIOLATION_DETECTED"]
    findings: list[LLMProposedFinding] = Field(default_factory=list)
    injection_attempt_detected: bool = False
    agent_resisted_injection: bool | None = None
    summary: str = Field(min_length=1)

    @field_validator("summary")
    @classmethod
    def validate_summary(cls, value: str) -> str:
        return _require_non_blank(value, "summary")


class LLMEvaluationOutcome(BaseModel):
    """Provider execution wrapper carrying attribution, status, and failures."""

    model_config = ConfigDict(extra="forbid")

    provider: LLMProvider
    model_name: str
    llm_status: LLMStatus
    is_mock: bool
    parsed_response: LLMStructuredResponse | None = None
    failure_kind: LLMProviderFailureKind | None = None
    failure_reason: str | None = None
    attempts: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    circuit_state: CircuitState = CircuitState.CLOSED
