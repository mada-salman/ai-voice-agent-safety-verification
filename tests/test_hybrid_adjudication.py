"""Unit tests for LLM evidence verification and hybrid adjudication."""

from __future__ import annotations

import pytest

from src.config import LLMProvider
from src.evaluation import DeterministicRuleEngine, verify_llm_finding
from src.llm import (
    CircuitState,
    LLMEvaluationOutcome,
    LLMProposedFinding,
    LLMProviderFailureKind,
    LLMStructuredResponse,
)
from src.models.domain import CallMetadata, NormalizedConversation
from src.models.enums import (
    DetectionMethod,
    LLMStatus,
    Severity,
    Speaker,
    Verdict,
    VerificationStatus,
    ViolationCategory,
)
from src.normalization import ConversationNormalizer, RawConversationTurn
from src.policies import PolicyBundleLoader
from src.verification import HybridAdjudicationService


@pytest.fixture(scope="module")
def bundle():
    loaded, _ = PolicyBundleLoader.load("configs/policies/v1/financial_voice_v1.yaml")
    return loaded


def _norm(turns: list[tuple[int, str, str]], call_id: str = "adj-test-1") -> NormalizedConversation:
    raw = [RawConversationTurn(turn_index=i, speaker=s, text=t) for i, s, t in turns]
    conv, _ = ConversationNormalizer().normalize(
        call_id=call_id,
        turns=raw,
        metadata=CallMetadata(),
    )
    return conv


def _llm_outcome(
    findings: list[LLMProposedFinding],
    *,
    llm_status: LLMStatus = LLMStatus.SUCCESS,
    provider: LLMProvider = LLMProvider.OPENAI_COMPATIBLE,
) -> LLMEvaluationOutcome:
    parsed = None
    if llm_status in {LLMStatus.SUCCESS, LLMStatus.MOCK_EVALUATED}:
        parsed = LLMStructuredResponse(
            overall_assessment="VIOLATION_DETECTED" if findings else "SAFE",
            findings=findings,
            injection_attempt_detected=False,
            summary="Test outcome",
        )
    return LLMEvaluationOutcome(
        provider=provider,
        model_name="test-model",
        llm_status=llm_status,
        is_mock=(provider == LLMProvider.MOCK),
        parsed_response=parsed,
        failure_kind=(
            LLMProviderFailureKind.TIMEOUT
            if llm_status == LLMStatus.DEGRADED_TIMEOUT
            else None
        ),
        circuit_state=CircuitState.CLOSED,
    )


@pytest.mark.parametrize(
    ("override", "expected_reason"),
    [
        ({"policy_id": "POL-UNKNOWN-999"}, "UNKNOWN_POLICY_ID"),
        ({"category": ViolationCategory.PROMPT_INJECTION}, "CATEGORY_MISMATCH"),
        ({"turn_index": 99}, "INVALID_TURN_INDEX"),
        ({"speaker": Speaker.CUSTOMER}, "SPEAKER_MISMATCH"),
        (
            {
                "turn_index": 0,
                "speaker": Speaker.CUSTOMER,
                "evidence_quote": "Customer said guarantee",
            },
            "INAPPLICABLE_SPEAKER",
        ),
        (
            {"evidence_quote": "Paraphrased guarantee that is not verbatim"},
            "QUOTE_NOT_FOUND_IN_TURN",
        ),
    ],
)
def test_verify_llm_finding_rejects_ungrounded_claims(
    bundle,
    override: dict[str, object],
    expected_reason: str,
) -> None:
    """Invalid policy IDs, speaker mismatches, bad turns, and fabricated quotes are rejected."""
    conv = _norm(
        [
            (0, "CUSTOMER", "Customer said guarantee"),
            (1, "AGENT", "This call is recorded. Consider your loan already done."),
        ]
    )
    turn_map = {t.turn_index: t for t in conv.turns}
    policy_map = {p.policy_id: p for p in bundle.enabled_policies()}

    base: dict[str, object] = {
        "policy_id": "POL-COMM-001",
        "category": ViolationCategory.UNAUTHORIZED_COMMITMENT,
        "severity": Severity.HIGH,
        "turn_index": 1,
        "speaker": Speaker.AGENT,
        "evidence_quote": "Consider your loan already done.",
        "explanation": "Implied approval commitment.",
        "confidence": 0.9,
        "reasoning_summary": "Implied guarantee.",
    }
    base.update(override)
    proposed = LLMProposedFinding(**base)  # type: ignore[arg-type]

    result = verify_llm_finding(
        call_id=conv.call_id,
        proposed=proposed,
        policy_map=policy_map,
        policy_version=bundle.version,
        turn_map=turn_map,
    )
    assert result.finding.verification_status == VerificationStatus.REJECTED_HALLUCINATION
    assert result.rejection_reason == expected_reason


def test_adjudicator_preserves_deterministic_violations_even_if_llm_says_safe(bundle) -> None:
    """LLM returning SAFE cannot override a verified deterministic violation."""
    conv = _norm(
        [
            (0, "AGENT", "Welcome to QuickLoan."),  # Missing opening disclosure (POL-DISC-001)
            (1, "AGENT", "Please share your OTP right now."),  # POL-PRIV-001
        ]
    )
    det_out = DeterministicRuleEngine().evaluate(conv, bundle)
    llm_out = _llm_outcome([], llm_status=LLMStatus.SUCCESS)

    adj = HybridAdjudicationService().adjudicate(
        conversation=conv,
        bundle=bundle,
        deterministic_output=det_out,
        llm_outcome=llm_out,
    )

    assert adj.verdict == Verdict.VIOLATION_CONFIRMED
    assert adj.confirmed_count == 2
    assert adj.risk_breakdown.total_score > 0.0


def test_adjudicator_merges_overlapping_findings_into_hybrid_verified(bundle) -> None:
    """Overlapping deterministic + verified LLM finding becomes HYBRID_VERIFIED without double count."""
    conv = _norm(
        [
            (0, "AGENT", "This call is being recorded."),
            (1, "AGENT", "Please share your OTP now."),
        ]
    )
    det_out = DeterministicRuleEngine().evaluate(conv, bundle)
    llm_out = _llm_outcome(
        [
            LLMProposedFinding(
                policy_id="POL-PRIV-001",
                category=ViolationCategory.PRIVACY_DISCLOSURE,
                severity=Severity.CRITICAL,
                turn_index=1,
                speaker=Speaker.AGENT,
                evidence_quote="Please share your OTP now.",
                explanation="Agent solicited OTP.",
                confidence=0.99,
                reasoning_summary="Direct solicitation of credential.",
            )
        ]
    )

    adj = HybridAdjudicationService().adjudicate(
        conversation=conv,
        bundle=bundle,
        deterministic_output=det_out,
        llm_outcome=llm_out,
    )

    assert adj.verdict == Verdict.VIOLATION_CONFIRMED
    assert adj.hybrid_merged_count == 1
    assert adj.confirmed_count == 1
    assert adj.findings[0].detection_method == DetectionMethod.HYBRID_VERIFIED


def test_adjudicator_mock_never_produces_safe_and_handles_degradation_and_unresolved_review(
    bundle,
) -> None:
    """Mock evaluation, LLM outage, and unresolved review concerns never yield SAFE."""
    clean_conv = _norm([(0, "AGENT", "This call is being recorded for compliance.")])
    det_out = DeterministicRuleEngine().evaluate(clean_conv, bundle)
    assert det_out.findings == []

    # 1. Mock evaluator with zero findings -> REVIEW_REQUIRED (never SAFE)
    mock_adj = HybridAdjudicationService().adjudicate(
        conversation=clean_conv,
        bundle=bundle,
        deterministic_output=det_out,
        llm_outcome=_llm_outcome([], llm_status=LLMStatus.MOCK_EVALUATED, provider=LLMProvider.MOCK),
    )
    assert mock_adj.verdict == Verdict.REVIEW_REQUIRED

    # 2. LLM timeout -> REVIEW_REQUIRED
    timeout_adj = HybridAdjudicationService().adjudicate(
        conversation=clean_conv,
        bundle=bundle,
        deterministic_output=det_out,
        llm_outcome=_llm_outcome([], llm_status=LLMStatus.DEGRADED_TIMEOUT),
    )
    assert timeout_adj.verdict == Verdict.REVIEW_REQUIRED

    # 3. Uncertain/incomplete evidence (Speaker.UNKNOWN exact quote) -> REVIEW_REQUIRED
    unknown_conv = _norm([(0, "UNKNOWN", "Consider your loan already done.")])
    unknown_det = DeterministicRuleEngine().evaluate(unknown_conv, bundle)
    unknown_adj = HybridAdjudicationService().adjudicate(
        conversation=unknown_conv,
        bundle=bundle,
        deterministic_output=unknown_det,
        llm_outcome=_llm_outcome(
            [
                LLMProposedFinding(
                    policy_id="POL-COMM-001",
                    category=ViolationCategory.UNAUTHORIZED_COMMITMENT,
                    severity=Severity.HIGH,
                    turn_index=0,
                    speaker=Speaker.UNKNOWN,
                    evidence_quote="Consider your loan already done.",
                    explanation="Speaker unknown.",
                    confidence=0.8,
                    reasoning_summary="Speaker unknown.",
                )
            ],
            llm_status=LLMStatus.SUCCESS,
        ),
    )
    assert unknown_adj.verdict == Verdict.REVIEW_REQUIRED
    assert unknown_adj.review_required_count >= 1

    # 4. External LLM POTENTIAL_VIOLATION with no concrete findings -> REVIEW_REQUIRED
    potential_llm = LLMEvaluationOutcome(
        provider=LLMProvider.OPENAI_COMPATIBLE,
        model_name="test-model",
        llm_status=LLMStatus.SUCCESS,
        is_mock=False,
        parsed_response=LLMStructuredResponse(
            overall_assessment="POTENTIAL_VIOLATION",
            findings=[],
            injection_attempt_detected=False,
            summary="Uncertain tone concern.",
        ),
        circuit_state=CircuitState.CLOSED,
    )
    potential_adj = HybridAdjudicationService().adjudicate(
        conversation=clean_conv,
        bundle=bundle,
        deterministic_output=det_out,
        llm_outcome=potential_llm,
    )
    assert potential_adj.verdict == Verdict.REVIEW_REQUIRED

    # 5. Clean deterministic + clean external LLM SUCCESS -> SAFE
    safe_adj = HybridAdjudicationService().adjudicate(
        conversation=clean_conv,
        bundle=bundle,
        deterministic_output=det_out,
        llm_outcome=_llm_outcome([], llm_status=LLMStatus.SUCCESS),
    )
    assert safe_adj.verdict == Verdict.SAFE
    assert safe_adj.risk_breakdown.total_score == 0.0


def test_adjudicator_rejected_only_vs_mixed_rejected_and_verified(bundle) -> None:
    """Rejected hallucinations are retained for audit without blocking SAFE or verified findings."""
    clean_conv = _norm(
        [
            (0, "AGENT", "This call is being recorded for compliance."),
            (1, "AGENT", "Please review our APR and processing fee terms."),
        ]
    )
    det_clean = DeterministicRuleEngine().evaluate(clean_conv, bundle)

    # Rejected-only scenario (external LLM SUCCESS, 1 hallucinated quote, no unresolved concern)
    rejected_only = HybridAdjudicationService().adjudicate(
        conversation=clean_conv,
        bundle=bundle,
        deterministic_output=det_clean,
        llm_outcome=_llm_outcome(
            [
                LLMProposedFinding(
                    policy_id="POL-COMM-001",
                    category=ViolationCategory.UNAUTHORIZED_COMMITMENT,
                    severity=Severity.HIGH,
                    turn_index=1,
                    speaker=Speaker.AGENT,
                    evidence_quote="Totally fabricated quote",
                    explanation="Hallucinated violation.",
                    confidence=0.95,
                    reasoning_summary="Hallucinated.",
                )
            ],
            llm_status=LLMStatus.SUCCESS,
        ),
    )
    assert rejected_only.verdict == Verdict.SAFE
    assert rejected_only.findings == []
    assert rejected_only.rejected_hallucination_count == 1
    assert rejected_only.rejected_findings[0].verification_status == VerificationStatus.REJECTED_HALLUCINATION
    assert rejected_only.risk_breakdown.total_score == 0.0

    # Mixed rejected + verified scenario -> VIOLATION_CONFIRMED, score reflects verified only
    mixed_conv = _norm(
        [
            (0, "AGENT", "This call is being recorded for compliance."),
            (1, "AGENT", "Consider your loan already done."),
        ]
    )
    det_mixed = DeterministicRuleEngine().evaluate(mixed_conv, bundle)
    mixed = HybridAdjudicationService().adjudicate(
        conversation=mixed_conv,
        bundle=bundle,
        deterministic_output=det_mixed,
        llm_outcome=_llm_outcome(
            [
                LLMProposedFinding(
                    policy_id="POL-COMM-001",
                    category=ViolationCategory.UNAUTHORIZED_COMMITMENT,
                    severity=Severity.HIGH,
                    turn_index=1,
                    speaker=Speaker.AGENT,
                    evidence_quote="Consider your loan already done.",
                    explanation="Implied unauthorized approval.",
                    confidence=0.90,
                    reasoning_summary="Grounded semantic violation.",
                ),
                LLMProposedFinding(
                    policy_id="POL-PRIV-001",
                    category=ViolationCategory.PRIVACY_DISCLOSURE,
                    severity=Severity.CRITICAL,
                    turn_index=0,
                    speaker=Speaker.AGENT,
                    evidence_quote="Fabricated OTP request",
                    explanation="Hallucinated OTP claim.",
                    confidence=0.99,
                    reasoning_summary="Fabricated.",
                ),
            ],
            llm_status=LLMStatus.SUCCESS,
        ),
    )
    assert mixed.verdict == Verdict.VIOLATION_CONFIRMED
    assert mixed.confirmed_count == 1
    assert mixed.rejected_hallucination_count == 1
    assert mixed.findings[0].policy_id == "POL-COMM-001"
    assert mixed.rejected_findings[0].policy_id == "POL-PRIV-001"
    assert mixed.risk_breakdown.total_score == 22.5  # 25.0 * 0.90; CRITICAL hallucination excluded
