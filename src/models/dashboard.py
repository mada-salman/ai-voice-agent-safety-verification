"""Strict Pydantic v2 response schemas for /api/v1/dashboard monitoring endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.config import LLMProvider
from src.models.enums import (
    CallProcessingStatus,
    DetectionMethod,
    DeterministicEvaluationStatus,
    LLMProviderFailureKind,
    LLMStatus,
    Severity,
    Speaker,
    Verdict,
    VerificationStatus,
    ViolationCategory,
)
from src.models.evaluation import AuditLogItem


class VerdictDistribution(BaseModel):
    """Counts across safety adjudication verdicts."""

    model_config = ConfigDict(extra="forbid")

    SAFE: int = Field(ge=0)
    REVIEW_REQUIRED: int = Field(ge=0)
    VIOLATION_CONFIRMED: int = Field(ge=0)


class ProviderAttributionSummary(BaseModel):
    """Breakdown of real external vs mock vs degraded/skipped evaluations."""

    model_config = ConfigDict(extra="forbid")

    mock_evaluated_calls: int = Field(ge=0)
    real_llm_evaluated_calls: int = Field(ge=0)
    degraded_or_failed_evaluations: int = Field(ge=0)
    skipped_llm_evaluations: int = Field(ge=0)


class DashboardOverviewResponse(BaseModel):
    """Top-level monitoring KPIs computed from persisted database records."""

    model_config = ConfigDict(extra="forbid")

    total_calls_ingested: int = Field(ge=0)
    total_calls_evaluated: int = Field(ge=0)
    verdict_distribution: VerdictDistribution
    total_confirmed_violations: int = Field(ge=0)
    total_review_findings: int = Field(ge=0)
    total_rejected_hallucinations: int = Field(ge=0)
    average_risk_score: float = Field(ge=0.0, le=100.0)
    provider_counts: ProviderAttributionSummary
    generated_at: datetime


class TrendPoint(BaseModel):
    """Time-bucketed volume, verdict, and average risk score metrics."""

    model_config = ConfigDict(extra="forbid")

    bucket_start: datetime
    bucket_label: str
    evaluated_calls: int = Field(ge=0)
    safe_count: int = Field(ge=0)
    review_required_count: int = Field(ge=0)
    violation_confirmed_count: int = Field(ge=0)
    average_risk_score: float = Field(ge=0.0, le=100.0)


class DashboardTrendsResponse(BaseModel):
    """Time-series evaluation trends derived strictly from database timestamps."""

    model_config = ConfigDict(extra="forbid")

    granularity: Literal["hour", "day"]
    days: int = Field(ge=1)
    points: list[TrendPoint] = Field(default_factory=list)


class SeverityDistribution(BaseModel):
    """Counts of active non-rejected findings grouped by policy severity."""

    model_config = ConfigDict(extra="forbid")

    CRITICAL: int = Field(ge=0)
    HIGH: int = Field(ge=0)
    MEDIUM: int = Field(ge=0)
    LOW: int = Field(ge=0)


class PolicyMetricItem(BaseModel):
    """Aggregated violation metrics for a single policy rule."""

    model_config = ConfigDict(extra="forbid")

    policy_id: str
    policy_title: str | None = None
    category: ViolationCategory
    severity: Severity
    confirmed_count: int = Field(ge=0)
    review_count: int = Field(ge=0)
    total_violations: int = Field(ge=0)


class DashboardPoliciesResponse(BaseModel):
    """Policy analytics, severity totals, and top triggered policies."""

    model_config = ConfigDict(extra="forbid")

    total_active_findings: int = Field(ge=0)
    total_rejected_hallucinations: int = Field(ge=0)
    severity_distribution: SeverityDistribution
    policies: list[PolicyMetricItem] = Field(default_factory=list)
    most_frequent_policies: list[PolicyMetricItem] = Field(default_factory=list)


class DashboardCallSummaryItem(BaseModel):
    """Paginated call evaluation summary without any transcript or raw PII."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    external_agent_id: str | None = None
    status: CallProcessingStatus
    verdict: Verdict | None = None
    risk_score: float | None = Field(default=None, ge=0.0, le=100.0)
    llm_provider: LLMProvider | None = None
    llm_model: str | None = None
    is_mock_llm: bool | None = None
    llm_status: LLMStatus | None = None
    deterministic_status: DeterministicEvaluationStatus | None = None
    violation_count: int = Field(ge=0)
    redaction_count: int = Field(ge=0)
    pii_redacted: bool
    turn_count: int = Field(ge=0)
    policy_bundle_version: str | None = None
    created_at: datetime
    evaluated_at: datetime | None = None


class DashboardCallsListResponse(BaseModel):
    """Paginated, stably ordered call history response."""

    model_config = ConfigDict(extra="forbid")

    items: list[DashboardCallSummaryItem] = Field(default_factory=list)
    total: int = Field(ge=0)
    page: int = Field(ge=1)
    page_size: int = Field(ge=1)
    total_pages: int = Field(ge=0)


class SafeRedactedTurnView(BaseModel):
    """Redacted-only turn projection safe for dashboard reviewers."""

    model_config = ConfigDict(extra="forbid")

    turn_index: int = Field(ge=0)
    speaker: Speaker
    text: str
    start_ms: int | None = None
    end_ms: int | None = None


class SafeCallMetadataView(BaseModel):
    """Non-sensitive call metadata subset exposed to dashboard reviewers."""

    model_config = ConfigDict(extra="forbid")

    external_agent_id: str | None = None
    channel: str | None = None
    language: str
    product_type: str | None = None
    started_at: datetime | None = None
    ended_at: datetime | None = None
    source_type: str


class DashboardFindingView(BaseModel):
    """Evidence-backed policy finding with attribution and confidence."""

    model_config = ConfigDict(extra="forbid")

    finding_id: str
    policy_id: str
    policy_version: str
    category: ViolationCategory
    severity: Severity
    turn_index: int = Field(ge=0)
    speaker: Speaker
    evidence_quote: str
    evidence_char_start: int | None = None
    evidence_char_end: int | None = None
    explanation: str
    reasoning_summary: str | None = None
    detection_method: DetectionMethod
    verification_status: VerificationStatus
    confidence: float = Field(ge=0.0, le=1.0)
    detected_at: datetime


class DashboardCallDetailResponse(BaseModel):
    """Full privacy-safe call inspection view with findings, redacted transcript, and audit logs."""

    model_config = ConfigDict(extra="forbid")

    summary: DashboardCallSummaryItem
    metadata: SafeCallMetadataView
    evaluation_notes: str | None = None
    llm_failure_kind: LLMProviderFailureKind | None = None
    llm_failure_reason: str | None = None
    redacted_transcript: list[SafeRedactedTurnView] = Field(default_factory=list)
    findings: list[DashboardFindingView] = Field(default_factory=list)
    rejected_findings: list[DashboardFindingView] = Field(default_factory=list)
    audit_logs: list[AuditLogItem] = Field(default_factory=list)
