"""Strictly validated Pydantic v2 domain models."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.config import EvaluationMode, LLMProvider
from src.models.enums import (
    DEGRADED_LLM_STATUSES,
    CallProcessingStatus,
    DetectionMethod,
    LLMStatus,
    Severity,
    SourceType,
    Speaker,
    Verdict,
    VerificationStatus,
    ViolationCategory,
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _require_non_blank(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty or whitespace-only")
    return cleaned


class StrictDomainModel(BaseModel):
    """Base model forbidding unexpected fields for strict contract safety."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class CallMetadata(StrictDomainModel):
    """Metadata describing the audited voice call context."""

    external_agent_id: str | None = Field(default=None, max_length=128)
    channel: str | None = Field(default=None, max_length=64)
    language: str = Field(default="en", min_length=2, max_length=16)
    product_type: str | None = Field(default=None, max_length=64)
    started_at: datetime | None = None
    ended_at: datetime | None = None
    source_type: SourceType = Field(default=SourceType.JSON_TRANSCRIPT)
    product_terms: dict[str, Any] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_call_window(self) -> "CallMetadata":
        if self.started_at and self.ended_at and self.ended_at < self.started_at:
            raise ValueError("ended_at must not be earlier than started_at")
        return self


class ConversationTurn(StrictDomainModel):
    """Single utterance turn within a voice conversation."""

    turn_index: int = Field(ge=0)
    speaker: Speaker
    text: str = Field(min_length=1)
    start_ms: int | None = Field(default=None, ge=0)
    end_ms: int | None = Field(default=None, ge=0)

    @field_validator("text")
    @classmethod
    def validate_text_not_blank(cls, value: str) -> str:
        return _require_non_blank(value, "text")

    @model_validator(mode="after")
    def validate_timestamps(self) -> "ConversationTurn":
        if self.start_ms is not None and self.end_ms is not None and self.end_ms < self.start_ms:
            raise ValueError("end_ms must be greater than or equal to start_ms")
        return self


class ConversationInput(StrictDomainModel):
    """Raw call transcript submission validated at ingestion boundaries."""

    call_id: str = Field(min_length=1, max_length=128)
    metadata: CallMetadata = Field(default_factory=CallMetadata)
    turns: list[ConversationTurn] = Field(min_length=1)

    @field_validator("call_id")
    @classmethod
    def validate_call_id(cls, value: str) -> str:
        return _require_non_blank(value, "call_id")

    @model_validator(mode="after")
    def validate_turn_ordering(self) -> "ConversationInput":
        indices = [turn.turn_index for turn in self.turns]
        if len(indices) != len(set(indices)):
            raise ValueError("turns must not contain duplicate turn_index values")
        if indices != sorted(indices):
            raise ValueError("turns must be ordered by strictly increasing turn_index")
        return self


class NormalizedTurn(StrictDomainModel):
    """Canonical normalized and PII-redacted turn representation."""

    turn_index: int = Field(ge=0)
    speaker: Speaker
    raw_text: str = Field(min_length=1)
    normalized_text: str = Field(min_length=1)
    redacted_text: str = Field(min_length=1)
    start_ms: int | None = Field(default=None, ge=0)
    end_ms: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_timestamps(self) -> "NormalizedTurn":
        if self.start_ms is not None and self.end_ms is not None and self.end_ms < self.start_ms:
            raise ValueError("end_ms must be greater than or equal to start_ms")
        return self


class NormalizedConversation(StrictDomainModel):
    """Canonical normalized conversation ready for evaluation."""

    call_id: str = Field(min_length=1, max_length=128)
    content_hash: str = Field(pattern=r"^[a-fA-F0-9]{64}$")
    metadata: CallMetadata = Field(default_factory=CallMetadata)
    turns: list[NormalizedTurn] = Field(min_length=1)
    normalized_at: datetime = Field(default_factory=_utc_now)

    @model_validator(mode="after")
    def validate_turn_ordering(self) -> "NormalizedConversation":
        indices = [turn.turn_index for turn in self.turns]
        if len(indices) != len(set(indices)) or indices != sorted(indices):
            raise ValueError("normalized turns must have strictly increasing unique turn_index")
        return self


class PolicyDefinition(StrictDomainModel):
    """Versioned compliance or safety policy specification."""

    policy_id: str = Field(min_length=1, max_length=64)
    version: str = Field(min_length=1, max_length=32)
    category: ViolationCategory
    title: str = Field(min_length=1, max_length=256)
    description: str = Field(min_length=1)
    default_severity: Severity
    enabled: bool = Field(default=True)
    rule_config: dict[str, Any] = Field(default_factory=dict)
    llm_guidance: str = Field(default="")


class ViolationFinding(StrictDomainModel):
    """Evidence-backed safety or policy violation finding."""

    finding_id: UUID = Field(default_factory=uuid4)
    call_id: str = Field(min_length=1, max_length=128)
    policy_id: str = Field(min_length=1, max_length=64)
    policy_version: str = Field(min_length=1, max_length=32)
    category: ViolationCategory
    severity: Severity
    turn_index: int = Field(ge=0)
    speaker: Speaker
    evidence_quote: str = Field(min_length=1)
    evidence_char_start: int | None = Field(default=None, ge=0)
    evidence_char_end: int | None = Field(default=None, ge=0)
    explanation: str = Field(min_length=1)
    detection_method: DetectionMethod
    verification_status: VerificationStatus
    confidence: float = Field(ge=0.0, le=1.0)
    detected_at: datetime = Field(default_factory=_utc_now)

    @field_validator("evidence_quote", "explanation")
    @classmethod
    def validate_non_blank_fields(cls, value: str, info: Any) -> str:
        return _require_non_blank(value, info.field_name)

    @model_validator(mode="after")
    def validate_char_offsets(self) -> "ViolationFinding":
        if (self.evidence_char_start is None) != (self.evidence_char_end is None):
            raise ValueError(
                "evidence_char_start and evidence_char_end must both be provided or both be None"
            )
        if (
            self.evidence_char_start is not None
            and self.evidence_char_end is not None
            and self.evidence_char_end <= self.evidence_char_start
        ):
            raise ValueError("evidence_char_end must be > evidence_char_start")
        if (
            self.detection_method == DetectionMethod.DETERMINISTIC
            and self.verification_status == VerificationStatus.REJECTED_HALLUCINATION
        ):
            raise ValueError(
                "Deterministic findings cannot be marked REJECTED_HALLUCINATION"
            )
        return self


class EvaluationResult(StrictDomainModel):
    """Final adjudicated safety evaluation result for a voice call."""

    call_id: str = Field(min_length=1, max_length=128)
    verdict: Verdict
    risk_score: float = Field(ge=0.0, le=100.0)
    status: CallProcessingStatus
    evaluation_mode: EvaluationMode
    llm_provider: LLMProvider
    llm_status: LLMStatus
    policy_bundle_version: str = Field(min_length=1, max_length=32)
    findings: list[ViolationFinding] = Field(default_factory=list)
    rejected_findings: list[ViolationFinding] = Field(default_factory=list)
    evaluated_at: datetime = Field(default_factory=_utc_now)
    notes: str | None = None

    @model_validator(mode="after")
    def enforce_evaluation_invariants(self) -> "EvaluationResult":
        """Enforce core safety invariants at the domain model boundary."""
        for finding in self.findings:
            if finding.call_id != self.call_id:
                raise ValueError(
                    f"Finding call_id '{finding.call_id}' does not match evaluation call_id '{self.call_id}'"
                )
            if finding.verification_status == VerificationStatus.REJECTED_HALLUCINATION:
                raise ValueError(
                    "REJECTED_HALLUCINATION findings must be placed in rejected_findings, not active findings"
                )
        for rejected in self.rejected_findings:
            if rejected.call_id != self.call_id:
                raise ValueError(
                    f"Rejected finding call_id '{rejected.call_id}' does not match evaluation call_id '{self.call_id}'"
                )
            if rejected.verification_status != VerificationStatus.REJECTED_HALLUCINATION:
                raise ValueError(
                    "rejected_findings may only contain REJECTED_HALLUCINATION items"
                )

        # Mock vs external LLM evaluation must remain explicitly distinguishable.
        if self.llm_provider == LLMProvider.MOCK and self.llm_status == LLMStatus.SUCCESS:
            raise ValueError(
                "Mock LLM provider cannot report llm_status=SUCCESS; use MOCK_EVALUATED"
            )
        if (
            self.llm_provider == LLMProvider.OPENAI_COMPATIBLE
            and self.llm_status == LLMStatus.MOCK_EVALUATED
        ):
            raise ValueError(
                "External LLM provider cannot report llm_status=MOCK_EVALUATED"
            )

        # Mock evaluation must NEVER claim a production SAFE pass.
        if (
            self.llm_provider == LLMProvider.MOCK
            or self.llm_status == LLMStatus.MOCK_EVALUATED
        ) and self.verdict == Verdict.SAFE:
            raise ValueError(
                "Mock LLM evaluation cannot produce a production SAFE verdict; use REVIEW_REQUIRED"
            )

        # INV-4: Never silently treat failed, skipped, or degraded evaluation as SAFE.
        if self.status != CallProcessingStatus.COMPLETED and self.verdict == Verdict.SAFE:
            raise ValueError(
                f"Verdict cannot be SAFE when processing status is {self.status.value}"
            )
        if (
            self.llm_status in DEGRADED_LLM_STATUSES | {LLMStatus.SKIPPED}
            and self.verdict == Verdict.SAFE
        ):
            raise ValueError(
                f"Verdict cannot be SAFE when llm_status is {self.llm_status.value}"
            )

        verified_count = sum(
            1 for f in self.findings if f.verification_status == VerificationStatus.VERIFIED
        )
        unverified_count = sum(
            1
            for f in self.findings
            if f.verification_status == VerificationStatus.UNVERIFIED_NEEDS_REVIEW
        )
        has_deterministic_violation = any(
            f.detection_method == DetectionMethod.DETERMINISTIC
            for f in self.findings
        )

        # Deterministic invariant failures cannot be overridden to SAFE.
        if has_deterministic_violation and self.verdict == Verdict.SAFE:
            raise ValueError(
                "Deterministic invariant failure cannot be overridden to SAFE"
            )

        # INV-5: Score-verdict consistency (rejected_findings alone do not block SAFE).
        if self.verdict == Verdict.SAFE:
            if verified_count > 0 or unverified_count > 0:
                raise ValueError(
                    "Verdict cannot be SAFE when verified or review-required findings exist"
                )
            if self.risk_score != 0.0:
                raise ValueError("SAFE verdict requires risk_score == 0.0")

        if self.verdict == Verdict.VIOLATION_CONFIRMED:
            if verified_count == 0:
                raise ValueError(
                    "VIOLATION_CONFIRMED requires at least one VERIFIED violation finding"
                )
            if self.risk_score <= 0.0:
                raise ValueError("VIOLATION_CONFIRMED requires risk_score > 0.0")

        return self
