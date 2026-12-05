"""API schemas for deterministic and hybrid evaluation, findings, and audit logs."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from src.config import LLMProvider
from src.models.domain import EvaluationResult, ViolationFinding
from src.models.enums import (
    CallProcessingStatus,
    CircuitState,
    DeterministicEvaluationStatus,
    LLMProviderFailureKind,
    LLMStatus,
    Verdict,
)
from src.scoring.risk_scorer import RiskScoreBreakdown


class DeterministicEvaluationResponse(BaseModel):
    """Response returned when deterministic evaluation completes for a call."""

    model_config = ConfigDict(extra="forbid")

    evaluation: EvaluationResult
    deterministic_status: DeterministicEvaluationStatus
    policy_bundle_id: str
    policy_bundle_checksum: str
    evaluated_rules_count: int = Field(ge=0)
    matched_rules_count: int = Field(ge=0)
    suppressed_context_matches: int = Field(ge=0)
    confirmed_count: int = Field(ge=0)
    review_required_count: int = Field(ge=0)
    risk_breakdown: RiskScoreBreakdown


class AdjudicatedFindingDetail(BaseModel):
    """Finding paired with audit reasoning and optional rejection classification."""

    model_config = ConfigDict(extra="forbid")

    finding: ViolationFinding
    reasoning_summary: str | None = None
    rejection_reason: str | None = None


class HybridEvaluationResponse(BaseModel):
    """Response returned by full hybrid deterministic + LLM safety evaluation."""

    model_config = ConfigDict(extra="forbid")

    evaluation_run_id: UUID
    evaluation: EvaluationResult
    deterministic_status: DeterministicEvaluationStatus
    llm_provider: LLMProvider
    llm_model: str
    is_mock_llm: bool
    llm_status: LLMStatus
    llm_failure_kind: LLMProviderFailureKind | None = None
    llm_failure_reason: str | None = None
    circuit_state: CircuitState
    policy_bundle_id: str
    policy_bundle_checksum: str
    confirmed_count: int = Field(ge=0)
    review_required_count: int = Field(ge=0)
    rejected_hallucination_count: int = Field(ge=0)
    hybrid_merged_count: int = Field(ge=0)
    risk_breakdown: RiskScoreBreakdown
    finding_details: list[AdjudicatedFindingDetail] = Field(default_factory=list)
    rejected_details: list[AdjudicatedFindingDetail] = Field(default_factory=list)


class CallFindingsResponse(BaseModel):
    """Persisted evaluation summary and active evidence-backed findings for a call."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    status: CallProcessingStatus
    verdict: Verdict | None = None
    deterministic_status: DeterministicEvaluationStatus | None = None
    risk_score: float | None = None
    llm_provider: LLMProvider | None = None
    llm_model: str | None = None
    is_mock_llm: bool | None = None
    llm_status: LLMStatus | None = None
    llm_failure_kind: LLMProviderFailureKind | None = None
    llm_failure_reason: str | None = None
    policy_bundle_version: str | None = None
    evaluated_at: datetime | None = None
    notes: str | None = None
    findings: list[ViolationFinding] = Field(default_factory=list)
    rejected_findings: list[ViolationFinding] = Field(default_factory=list)


class AuditLogItem(BaseModel):
    """Single immutable audit trail entry for a call evaluation."""

    model_config = ConfigDict(extra="forbid")

    id: int
    call_id: str
    evaluation_run_id: UUID
    stage: str
    event_type: str
    actor: str
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class CallAuditLogsResponse(BaseModel):
    """Chronological append-only audit trail for a call."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    entries: list[AuditLogItem] = Field(default_factory=list)
