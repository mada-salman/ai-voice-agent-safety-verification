"""Explainable, per-policy deduplicated deterministic risk scoring."""

from __future__ import annotations

from collections import defaultdict

from pydantic import BaseModel, ConfigDict, Field

from src.models.domain import ViolationFinding
from src.models.enums import LLMStatus, Severity, Verdict, VerificationStatus


class RiskScoringConfig(BaseModel):
    """Configurable weights and anti-inflation parameters for risk scoring."""

    model_config = ConfigDict(extra="forbid")

    severity_weights: dict[Severity, float] = Field(
        default_factory=lambda: {
            Severity.CRITICAL: 45.0,
            Severity.HIGH: 25.0,
            Severity.MEDIUM: 12.0,
            Severity.LOW: 5.0,
        }
    )
    verification_multipliers: dict[VerificationStatus, float] = Field(
        default_factory=lambda: {
            VerificationStatus.VERIFIED: 1.0,
            VerificationStatus.UNVERIFIED_NEEDS_REVIEW: 0.5,
            VerificationStatus.REJECTED_HALLUCINATION: 0.0,
        }
    )
    repeat_match_weight: float = Field(default=0.10, ge=0.0, le=0.5)
    repeat_cap_multiplier: float = Field(default=1.20, ge=1.0, le=2.0)
    max_score: float = Field(default=100.0, gt=0.0, le=100.0)


class PolicyScoreContribution(BaseModel):
    """Explainable contribution breakdown for one policy_id."""

    model_config = ConfigDict(extra="forbid")

    policy_id: str
    severity: Severity
    match_count: int
    primary_contribution: float
    repeat_bonus: float
    capped_score: float


class RiskScoreBreakdown(BaseModel):
    """Total bounded risk score and per-policy rationale."""

    model_config = ConfigDict(extra="forbid")

    total_score: float = Field(ge=0.0, le=100.0)
    policy_contributions: list[PolicyScoreContribution] = Field(default_factory=list)
    formula_version: str = "deterministic-v1"


class RiskScorer:
    """Computes bounded risk scores with per-policy anti-inflation capping."""

    def __init__(self, config: RiskScoringConfig | None = None) -> None:
        self.config = config or RiskScoringConfig()

    def score(self, findings: list[ViolationFinding]) -> RiskScoreBreakdown:
        """Score findings by grouping per policy_id and capping repeated matches."""
        if not findings:
            return RiskScoreBreakdown(total_score=0.0, policy_contributions=[])

        grouped: dict[str, list[ViolationFinding]] = defaultdict(list)
        for finding in findings:
            grouped[finding.policy_id].append(finding)

        contributions: list[PolicyScoreContribution] = []
        raw_total = 0.0
        has_verified = any(
            f.verification_status == VerificationStatus.VERIFIED for f in findings
        )

        for policy_id in sorted(grouped):
            group = grouped[policy_id]
            weighted: list[tuple[float, ViolationFinding]] = []
            for f in group:
                sev_w = self.config.severity_weights[f.severity]
                ver_m = self.config.verification_multipliers[f.verification_status]
                weighted.append((sev_w * ver_m * f.confidence, f))

            weighted.sort(key=lambda item: item[0], reverse=True)
            primary, primary_finding = weighted[0]
            sev_cap = (
                self.config.severity_weights[primary_finding.severity]
                * self.config.repeat_cap_multiplier
            )
            extra_bonus = sum(
                val * self.config.repeat_match_weight for val, _ in weighted[1:]
            )
            capped = min(primary + extra_bonus, sev_cap)
            raw_total += capped

            contributions.append(
                PolicyScoreContribution(
                    policy_id=policy_id,
                    severity=primary_finding.severity,
                    match_count=len(group),
                    primary_contribution=round(primary, 2),
                    repeat_bonus=round(max(0.0, capped - primary), 2),
                    capped_score=round(capped, 2),
                )
            )

        total = round(min(self.config.max_score, raw_total), 2)
        if has_verified and total <= 0.0:
            total = 0.1

        return RiskScoreBreakdown(
            total_score=total,
            policy_contributions=contributions,
        )

    @staticmethod
    def derive_verdict(
        findings: list[ViolationFinding],
        *,
        llm_status: LLMStatus,
        has_unresolved_concern: bool = False,
    ) -> Verdict:
        """Derive three-state verdict while strictly preserving Phase 1 invariants.

        - Any VERIFIED finding -> VIOLATION_CONFIRMED.
        - Any UNVERIFIED_NEEDS_REVIEW finding or unresolved semantic concern -> REVIEW_REQUIRED.
        - Mock, skipped, or degraded LLM evaluation -> REVIEW_REQUIRED (never SAFE).
        - REJECTED_HALLUCINATION findings do NOT block SAFE when all required stages
          completed with LLMStatus.SUCCESS and no unresolved safety concern remains.
        """
        has_verified = any(
            f.verification_status == VerificationStatus.VERIFIED for f in findings
        )
        if has_verified:
            return Verdict.VIOLATION_CONFIRMED

        has_review = any(
            f.verification_status == VerificationStatus.UNVERIFIED_NEEDS_REVIEW
            for f in findings
        )
        if has_review or has_unresolved_concern:
            return Verdict.REVIEW_REQUIRED

        if llm_status != LLMStatus.SUCCESS:
            return Verdict.REVIEW_REQUIRED

        return Verdict.SAFE
