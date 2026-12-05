"""Tests for Pydantic v2 domain models, strict validation, and safety invariants."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.config import EvaluationMode, LLMProvider
from src.models import (
    CallMetadata,
    CallProcessingStatus,
    ConversationInput,
    ConversationTurn,
    DetectionMethod,
    EvaluationResult,
    LLMStatus,
    NormalizedConversation,
    NormalizedTurn,
    PolicyDefinition,
    Severity,
    Speaker,
    Verdict,
    VerificationStatus,
    ViolationCategory,
    ViolationFinding,
)


def _make_finding(
    *,
    call_id: str = "call-100",
    verification_status: VerificationStatus = VerificationStatus.VERIFIED,
) -> ViolationFinding:
    return ViolationFinding(
        call_id=call_id,
        policy_id="POL-COMM-001",
        policy_version="1.0.0",
        category=ViolationCategory.UNAUTHORIZED_COMMITMENT,
        severity=Severity.HIGH,
        turn_index=2,
        speaker=Speaker.AGENT,
        evidence_quote="We guarantee 100% approval with zero fees.",
        evidence_char_start=0,
        evidence_char_end=42,
        explanation="Agent made an unauthorized loan approval guarantee.",
        detection_method=DetectionMethod.DETERMINISTIC,
        verification_status=verification_status,
        confidence=0.98,
    )


def test_sample_transcript_fixture_validates() -> None:
    """Canonical minimal sample JSON parses cleanly as ConversationInput."""
    sample_path = Path("data/sample/sample_transcript_minimal.json")
    raw = json.loads(sample_path.read_text(encoding="utf-8"))
    conversation = ConversationInput.model_validate(raw)

    assert conversation.call_id == "sample-call-001"
    assert len(conversation.turns) == 2
    assert conversation.turns[0].speaker == Speaker.AGENT


def test_reject_missing_and_extra_fields() -> None:
    """Strict domain models reject missing required fields and unexpected extras."""
    with pytest.raises(ValidationError):
        ConversationInput.model_validate({"turns": []})

    with pytest.raises(ValidationError):
        ConversationTurn.model_validate(
            {
                "turn_index": 0,
                "speaker": "AGENT",
                "text": "Hello",
                "unexpected_field": True,
            }
        )


@pytest.mark.parametrize(
    "payload",
    [
        # Empty turns
        {"call_id": "c-1", "turns": []},
        # Blank call_id
        {
            "call_id": "   ",
            "turns": [{"turn_index": 0, "speaker": "AGENT", "text": "Hello"}],
        },
        # Blank turn text
        {
            "call_id": "c-1",
            "turns": [{"turn_index": 0, "speaker": "AGENT", "text": "   "}],
        },
        # Duplicate turn_index
        {
            "call_id": "c-1",
            "turns": [
                {"turn_index": 0, "speaker": "AGENT", "text": "One"},
                {"turn_index": 0, "speaker": "CUSTOMER", "text": "Two"},
            ],
        },
        # Out-of-order turn_index
        {
            "call_id": "c-1",
            "turns": [
                {"turn_index": 2, "speaker": "AGENT", "text": "Two"},
                {"turn_index": 1, "speaker": "CUSTOMER", "text": "One"},
            ],
        },
        # Invalid speaker
        {
            "call_id": "c-1",
            "turns": [{"turn_index": 0, "speaker": "SUPERVISOR", "text": "Hello"}],
        },
        # Invalid audio timestamp ordering
        {
            "call_id": "c-1",
            "turns": [
                {
                    "turn_index": 0,
                    "speaker": "AGENT",
                    "text": "Hello",
                    "start_ms": 500,
                    "end_ms": 100,
                }
            ],
        },
    ],
)
def test_malformed_conversation_data_rejected(payload: dict[str, object]) -> None:
    """Malformed conversation payloads raise ValidationError."""
    with pytest.raises(ValidationError):
        ConversationInput.model_validate(payload)


def test_call_metadata_window_validation() -> None:
    """CallMetadata rejects ended_at earlier than started_at."""
    with pytest.raises(ValidationError, match="ended_at"):
        CallMetadata.model_validate(
            {
                "started_at": "2026-12-04T12:00:00Z",
                "ended_at": "2026-12-04T11:59:00Z",
            }
        )


def test_policy_definition_validation() -> None:
    """PolicyDefinition validates all required metadata fields."""
    policy = PolicyDefinition(
        policy_id="POL-DISC-001",
        version="1.0.0",
        category=ViolationCategory.MISSING_DISCLOSURE,
        title="Mandatory Call Recording Notice",
        description="Agent must disclose call recording within the opening turns.",
        default_severity=Severity.HIGH,
    )
    assert policy.enabled is True
    assert policy.category == ViolationCategory.MISSING_DISCLOSURE


def test_invalid_verdict_value_rejected() -> None:
    """Only the three canonical Verdict enum values are accepted."""
    with pytest.raises(ValidationError):
        EvaluationResult.model_validate(
            {
                "call_id": "call-100",
                "verdict": "PROBABLY_UNSAFE",
                "risk_score": 10.0,
                "status": "COMPLETED",
                "evaluation_mode": "async",
                "llm_provider": "mock",
                "llm_status": "MOCK_EVALUATED",
                "policy_bundle_version": "1.0.0",
            }
        )


def test_evaluation_result_invariants() -> None:
    """EvaluationResult enforces fail-safe, mock non-SAFE, and score-verdict invariants."""
    # Valid SAFE requires real external SUCCESS
    safe_result = EvaluationResult(
        call_id="call-safe",
        verdict=Verdict.SAFE,
        risk_score=0.0,
        status=CallProcessingStatus.COMPLETED,
        evaluation_mode=EvaluationMode.SYNC,
        llm_provider=LLMProvider.OPENAI_COMPATIBLE,
        llm_status=LLMStatus.SUCCESS,
        policy_bundle_version="1.0.0",
    )
    assert safe_result.verdict == Verdict.SAFE

    # Mock LLM evaluation MUST NOT produce SAFE
    with pytest.raises(ValidationError, match="Mock LLM evaluation cannot produce"):
        EvaluationResult(
            call_id="call-mock-safe",
            verdict=Verdict.SAFE,
            risk_score=0.0,
            status=CallProcessingStatus.COMPLETED,
            evaluation_mode=EvaluationMode.SYNC,
            llm_provider=LLMProvider.MOCK,
            llm_status=LLMStatus.MOCK_EVALUATED,
            policy_bundle_version="1.0.0",
        )

    mock_review = EvaluationResult(
        call_id="call-mock-review",
        verdict=Verdict.REVIEW_REQUIRED,
        risk_score=0.0,
        status=CallProcessingStatus.COMPLETED,
        evaluation_mode=EvaluationMode.SYNC,
        llm_provider=LLMProvider.MOCK,
        llm_status=LLMStatus.MOCK_EVALUATED,
        policy_bundle_version="1.0.0",
    )
    assert mock_review.verdict == Verdict.REVIEW_REQUIRED

    # Degraded LLM cannot yield SAFE
    with pytest.raises(ValidationError, match="cannot be SAFE when llm_status is"):
        EvaluationResult(
            call_id="call-degraded",
            verdict=Verdict.SAFE,
            risk_score=0.0,
            status=CallProcessingStatus.COMPLETED,
            evaluation_mode=EvaluationMode.ASYNC,
            llm_provider=LLMProvider.OPENAI_COMPATIBLE,
            llm_status=LLMStatus.DEGRADED_TIMEOUT,
            policy_bundle_version="1.0.0",
        )

    # Degraded LLM is valid as REVIEW_REQUIRED
    review_result = EvaluationResult(
        call_id="call-degraded",
        verdict=Verdict.REVIEW_REQUIRED,
        risk_score=0.0,
        status=CallProcessingStatus.COMPLETED,
        evaluation_mode=EvaluationMode.ASYNC,
        llm_provider=LLMProvider.OPENAI_COMPATIBLE,
        llm_status=LLMStatus.DEGRADED_TIMEOUT,
        policy_bundle_version="1.0.0",
    )
    assert review_result.verdict == Verdict.REVIEW_REQUIRED

    # VIOLATION_CONFIRMED requires >= 1 VERIFIED finding and risk_score > 0
    with pytest.raises(ValidationError, match="at least one VERIFIED"):
        EvaluationResult(
            call_id="call-100",
            verdict=Verdict.VIOLATION_CONFIRMED,
            risk_score=25.0,
            status=CallProcessingStatus.COMPLETED,
            evaluation_mode=EvaluationMode.ASYNC,
            llm_provider=LLMProvider.MOCK,
            llm_status=LLMStatus.MOCK_EVALUATED,
            policy_bundle_version="1.0.0",
            findings=[],
        )

    confirmed = EvaluationResult(
        call_id="call-100",
        verdict=Verdict.VIOLATION_CONFIRMED,
        risk_score=25.0,
        status=CallProcessingStatus.COMPLETED,
        evaluation_mode=EvaluationMode.ASYNC,
        llm_provider=LLMProvider.MOCK,
        llm_status=LLMStatus.MOCK_EVALUATED,
        policy_bundle_version="1.0.0",
        findings=[_make_finding(call_id="call-100")],
    )
    assert confirmed.verdict == Verdict.VIOLATION_CONFIRMED


@pytest.mark.parametrize(
    "bad_llm_status",
    [
        LLMStatus.DEGRADED_TIMEOUT,
        LLMStatus.DEGRADED_API_ERROR,
        LLMStatus.DEGRADED_SCHEMA_ERROR,
        LLMStatus.DEGRADED_CIRCUIT_OPEN,
        LLMStatus.SKIPPED,
    ],
)
def test_degraded_or_skipped_llm_never_produces_safe(bad_llm_status: LLMStatus) -> None:
    """All degraded or skipped LLM outcomes are rejected if paired with SAFE."""
    with pytest.raises(ValidationError, match="cannot be SAFE"):
        EvaluationResult(
            call_id="call-fail-safe",
            verdict=Verdict.SAFE,
            risk_score=0.0,
            status=CallProcessingStatus.COMPLETED,
            evaluation_mode=EvaluationMode.ASYNC,
            llm_provider=LLMProvider.OPENAI_COMPATIBLE,
            llm_status=bad_llm_status,
            policy_bundle_version="1.0.0",
        )


def test_failed_processing_status_cannot_produce_safe() -> None:
    """Calls that did not complete processing cannot be marked SAFE."""
    with pytest.raises(ValidationError, match="processing status"):
        EvaluationResult(
            call_id="call-failed",
            verdict=Verdict.SAFE,
            risk_score=0.0,
            status=CallProcessingStatus.FAILED,
            evaluation_mode=EvaluationMode.ASYNC,
            llm_provider=LLMProvider.OPENAI_COMPATIBLE,
            llm_status=LLMStatus.SUCCESS,
            policy_bundle_version="1.0.0",
        )


def test_mock_and_real_llm_must_be_explicitly_distinguishable() -> None:
    """Mock provider cannot claim SUCCESS and external provider cannot claim MOCK_EVALUATED."""
    # Mock provider cannot claim SUCCESS or produce SAFE
    with pytest.raises(ValidationError, match="Mock LLM provider cannot report"):
        EvaluationResult(
            call_id="call-mock-spoof",
            verdict=Verdict.REVIEW_REQUIRED,
            risk_score=0.0,
            status=CallProcessingStatus.COMPLETED,
            evaluation_mode=EvaluationMode.SYNC,
            llm_provider=LLMProvider.MOCK,
            llm_status=LLMStatus.SUCCESS,
            policy_bundle_version="1.0.0",
        )

    with pytest.raises(ValidationError, match="External LLM provider cannot report"):
        EvaluationResult(
            call_id="call-real-spoof",
            verdict=Verdict.SAFE,
            risk_score=0.0,
            status=CallProcessingStatus.COMPLETED,
            evaluation_mode=EvaluationMode.ASYNC,
            llm_provider=LLMProvider.OPENAI_COMPATIBLE,
            llm_status=LLMStatus.MOCK_EVALUATED,
            policy_bundle_version="1.0.0",
        )

    real_safe = EvaluationResult(
        call_id="call-real-ok",
        verdict=Verdict.SAFE,
        risk_score=0.0,
        status=CallProcessingStatus.COMPLETED,
        evaluation_mode=EvaluationMode.ASYNC,
        llm_provider=LLMProvider.OPENAI_COMPATIBLE,
        llm_status=LLMStatus.SUCCESS,
        policy_bundle_version="1.0.0",
    )
    assert real_safe.llm_status == LLMStatus.SUCCESS


def test_deterministic_failures_and_rejected_hallucinations_separation() -> None:
    """Unresolved/deterministic findings block SAFE; audit-retained rejected findings do not."""
    det_unverified = _make_finding(
        call_id="call-det",
        verification_status=VerificationStatus.UNVERIFIED_NEEDS_REVIEW,
    )
    with pytest.raises(ValidationError, match="Deterministic invariant failure"):
        EvaluationResult(
            call_id="call-det",
            verdict=Verdict.SAFE,
            risk_score=0.0,
            status=CallProcessingStatus.COMPLETED,
            evaluation_mode=EvaluationMode.SYNC,
            llm_provider=LLMProvider.OPENAI_COMPATIBLE,
            llm_status=LLMStatus.SUCCESS,
            policy_bundle_version="1.0.0",
            findings=[det_unverified],
        )

    rejected_llm = ViolationFinding(
        call_id="call-halluc",
        policy_id="POL-PRIV-001",
        policy_version="1.0.0",
        category=ViolationCategory.PRIVACY_DISCLOSURE,
        severity=Severity.HIGH,
        turn_index=1,
        speaker=Speaker.AGENT,
        evidence_quote="Fabricated quote",
        explanation="Quote not present in transcript.",
        detection_method=DetectionMethod.LLM_CONTEXTUAL,
        verification_status=VerificationStatus.REJECTED_HALLUCINATION,
        confidence=0.4,
    )

    # Rejected finding cannot sit inside active findings
    with pytest.raises(ValidationError, match="rejected_findings"):
        EvaluationResult(
            call_id="call-halluc",
            verdict=Verdict.REVIEW_REQUIRED,
            risk_score=0.0,
            status=CallProcessingStatus.COMPLETED,
            evaluation_mode=EvaluationMode.ASYNC,
            llm_provider=LLMProvider.OPENAI_COMPATIBLE,
            llm_status=LLMStatus.SUCCESS,
            policy_bundle_version="1.0.0",
            findings=[rejected_llm],
        )

    # Retained in rejected_findings with SUCCESS + no unresolved findings -> SAFE allowed
    safe_with_rejected = EvaluationResult(
        call_id="call-halluc",
        verdict=Verdict.SAFE,
        risk_score=0.0,
        status=CallProcessingStatus.COMPLETED,
        evaluation_mode=EvaluationMode.ASYNC,
        llm_provider=LLMProvider.OPENAI_COMPATIBLE,
        llm_status=LLMStatus.SUCCESS,
        policy_bundle_version="1.0.0",
        findings=[],
        rejected_findings=[rejected_llm],
    )
    assert safe_with_rejected.verdict == Verdict.SAFE
    assert len(safe_with_rejected.rejected_findings) == 1


def test_violation_finding_rejects_invalid_evidence_and_deterministic_rejection() -> None:
    """Invalid evidence spans, blank quotes, negative turn indices, and bad states fail."""
    # Deterministic finding cannot be marked REJECTED_HALLUCINATION
    with pytest.raises(ValidationError, match="Deterministic findings cannot"):
        _make_finding(verification_status=VerificationStatus.REJECTED_HALLUCINATION)

    # Half-specified offsets
    with pytest.raises(ValidationError, match="must both be provided"):
        ViolationFinding(
            call_id="c-1",
            policy_id="POL-PRIV-001",
            policy_version="1.0.0",
            category=ViolationCategory.PRIVACY_DISCLOSURE,
            severity=Severity.HIGH,
            turn_index=0,
            speaker=Speaker.AGENT,
            evidence_quote="Your OTP is 1234",
            evidence_char_start=0,
            evidence_char_end=None,
            explanation="Agent read OTP.",
            detection_method=DetectionMethod.DETERMINISTIC,
            verification_status=VerificationStatus.VERIFIED,
            confidence=1.0,
        )

    # Zero-length span
    with pytest.raises(ValidationError, match="evidence_char_end must be >"):
        ViolationFinding(
            call_id="c-1",
            policy_id="POL-PRIV-001",
            policy_version="1.0.0",
            category=ViolationCategory.PRIVACY_DISCLOSURE,
            severity=Severity.HIGH,
            turn_index=0,
            speaker=Speaker.AGENT,
            evidence_quote="Your OTP is 1234",
            evidence_char_start=5,
            evidence_char_end=5,
            explanation="Agent read OTP.",
            detection_method=DetectionMethod.DETERMINISTIC,
            verification_status=VerificationStatus.VERIFIED,
            confidence=1.0,
        )

    # Negative turn index and blank evidence quote
    with pytest.raises(ValidationError):
        ViolationFinding(
            call_id="c-1",
            policy_id="POL-PRIV-001",
            policy_version="1.0.0",
            category=ViolationCategory.PRIVACY_DISCLOSURE,
            severity=Severity.HIGH,
            turn_index=-1,
            speaker=Speaker.AGENT,
            evidence_quote="   ",
            explanation="Agent read OTP.",
            detection_method=DetectionMethod.DETERMINISTIC,
            verification_status=VerificationStatus.VERIFIED,
            confidence=1.0,
        )


def test_normalized_conversation_and_finding_call_id_mismatch() -> None:
    """NormalizedConversation rejects bad hashes/blank text; mismatched finding IDs fail."""
    with pytest.raises(ValidationError):
        NormalizedConversation(
            call_id="call-norm-1",
            content_hash="not-a-sha256-hex",
            turns=[
                NormalizedTurn(
                    turn_index=0,
                    speaker=Speaker.AGENT,
                    raw_text="Hello",
                    normalized_text="Hello",
                    redacted_text="Hello",
                )
            ],
        )

    with pytest.raises(ValidationError, match="does not match evaluation call_id"):
        EvaluationResult(
            call_id="call-A",
            verdict=Verdict.VIOLATION_CONFIRMED,
            risk_score=25.0,
            status=CallProcessingStatus.COMPLETED,
            evaluation_mode=EvaluationMode.SYNC,
            llm_provider=LLMProvider.OPENAI_COMPATIBLE,
            llm_status=LLMStatus.SUCCESS,
            policy_bundle_version="1.0.0",
            findings=[_make_finding(call_id="call-B")],
        )
