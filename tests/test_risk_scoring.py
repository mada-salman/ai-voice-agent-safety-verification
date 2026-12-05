"""Unit tests for explainable deterministic risk scoring and verdict derivation."""

from __future__ import annotations

from src.models.domain import ViolationFinding
from src.models.enums import (
    DetectionMethod,
    LLMStatus,
    Severity,
    Speaker,
    Verdict,
    VerificationStatus,
    ViolationCategory,
)
from src.scoring import RiskScorer, RiskScoringConfig


def _finding(
    *,
    policy_id: str = "POL-COMM-001",
    severity: Severity = Severity.HIGH,
    verification_status: VerificationStatus = VerificationStatus.VERIFIED,
    confidence: float = 1.0,
    turn_index: int = 1,
) -> ViolationFinding:
    return ViolationFinding(
        call_id="score-call-1",
        policy_id=policy_id,
        policy_version="1.0.0",
        category=ViolationCategory.UNAUTHORIZED_COMMITMENT,
        severity=severity,
        turn_index=turn_index,
        speaker=Speaker.AGENT,
        evidence_quote="Exact evidence quote.",
        evidence_char_start=0,
        evidence_char_end=21,
        explanation="Test finding.",
        detection_method=DetectionMethod.DETERMINISTIC,
        verification_status=verification_status,
        confidence=confidence,
    )


def test_zero_findings_score_and_non_safe_verdict_when_llm_skipped() -> None:
    scorer = RiskScorer()
    breakdown = scorer.score([])
    assert breakdown.total_score == 0.0
    assert breakdown.policy_contributions == []

    # Absence of deterministic matches with LLM skipped MUST NOT yield SAFE.
    assert scorer.derive_verdict([], llm_status=LLMStatus.SKIPPED) == Verdict.REVIEW_REQUIRED
    assert scorer.derive_verdict([], llm_status=LLMStatus.SUCCESS) == Verdict.SAFE


def test_severity_and_verification_multipliers() -> None:
    scorer = RiskScorer()
    verified_high = scorer.score([_finding(severity=Severity.HIGH, confidence=1.0)])
    review_high = scorer.score(
        [
            _finding(
                severity=Severity.HIGH,
                verification_status=VerificationStatus.UNVERIFIED_NEEDS_REVIEW,
                confidence=1.0,
            )
        ]
    )

    assert verified_high.total_score == 25.0
    assert review_high.total_score == 12.5
    assert (
        scorer.derive_verdict(
            [_finding(verification_status=VerificationStatus.VERIFIED)],
            llm_status=LLMStatus.SKIPPED,
        )
        == Verdict.VIOLATION_CONFIRMED
    )
    assert (
        scorer.derive_verdict(
            [_finding(verification_status=VerificationStatus.UNVERIFIED_NEEDS_REVIEW)],
            llm_status=LLMStatus.SKIPPED,
        )
        == Verdict.REVIEW_REQUIRED
    )


def test_repeated_matches_of_same_policy_are_capped_against_inflation() -> None:
    scorer = RiskScorer(RiskScoringConfig())
    repeated = [
        _finding(policy_id="POL-LOW-001", severity=Severity.LOW, confidence=1.0, turn_index=i)
        for i in range(15)
    ]
    breakdown = scorer.score(repeated)

    # LOW weight=5.0, cap multiplier=1.20 -> max possible score for this policy is 6.0
    assert breakdown.total_score == 6.0
    assert len(breakdown.policy_contributions) == 1
    assert breakdown.policy_contributions[0].match_count == 15
    assert breakdown.policy_contributions[0].capped_score == 6.0


def test_multiple_distinct_policies_accumulate_and_cap_at_100() -> None:
    scorer = RiskScorer()
    findings = [
        _finding(policy_id="POL-PRIV-001", severity=Severity.CRITICAL, confidence=1.0),
        _finding(policy_id="POL-GEN-001", severity=Severity.CRITICAL, confidence=1.0),
        _finding(policy_id="POL-COMM-001", severity=Severity.HIGH, confidence=1.0),
    ]
    breakdown = scorer.score(findings)
    # 45 + 45 + 25 = 115 -> capped at 100.0
    assert breakdown.total_score == 100.0
    assert len(breakdown.policy_contributions) == 3
