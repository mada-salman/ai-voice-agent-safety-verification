"""Evidence grounding verification for deterministic and LLM violation findings."""

from __future__ import annotations

from dataclasses import dataclass

from src.core.exceptions import ValidationDomainError
from src.llm.schemas import LLMProposedFinding
from src.models.domain import NormalizedTurn, ViolationFinding
from src.models.enums import DetectionMethod, Severity, Speaker, VerificationStatus
from src.policies.models import PolicyRule


@dataclass(frozen=True)
class VerifiedLLMFindingCandidate:
    """Result of grounding and policy-checking one LLMProposedFinding."""

    finding: ViolationFinding
    reasoning_summary: str
    rejection_reason: str | None = None


def verify_and_build_finding(
    *,
    call_id: str,
    rule: PolicyRule,
    policy_version: str,
    turn: NormalizedTurn,
    turn_map: dict[int, NormalizedTurn],
    evidence_quote: str,
    explanation: str,
    verification_status: VerificationStatus,
    confidence: float,
    preferred_char_start: int | None = None,
    severity_override: Severity | None = None,
) -> ViolationFinding:
    """Verify transcript evidence strictly against turn.redacted_text and construct finding."""
    if turn.turn_index not in turn_map:
        raise ValidationDomainError(
            f"Invalid turn_index {turn.turn_index} referenced during evaluation.",
            details={"call_id": call_id, "turn_index": turn.turn_index},
        )

    target_turn = turn_map[turn.turn_index]
    if verification_status == VerificationStatus.REJECTED_HALLUCINATION:
        raise ValidationDomainError(
            "Deterministic findings cannot be marked REJECTED_HALLUCINATION."
        )

    if (
        rule.evidence_requirements.require_speaker_match
        and verification_status == VerificationStatus.VERIFIED
        and target_turn.speaker not in rule.applicable_speakers
    ):
        raise ValidationDomainError(
            f"Speaker '{target_turn.speaker.value}' does not match rule '{rule.policy_id}' applicable speakers.",
            details={"policy_id": rule.policy_id, "speaker": target_turn.speaker.value},
        )

    cleaned_quote = evidence_quote.strip()
    if len(cleaned_quote) < rule.evidence_requirements.min_quote_length:
        raise ValidationDomainError(
            f"Evidence quote for rule '{rule.policy_id}' is shorter than minimum length.",
            details={"policy_id": rule.policy_id},
        )

    haystack = target_turn.redacted_text
    if preferred_char_start is not None:
        end_candidate = preferred_char_start + len(cleaned_quote)
        if haystack[preferred_char_start:end_candidate] == cleaned_quote:
            char_start = preferred_char_start
            char_end = end_candidate
        else:
            char_start = haystack.find(cleaned_quote)
            char_end = char_start + len(cleaned_quote) if char_start >= 0 else -1
    else:
        char_start = haystack.find(cleaned_quote)
        char_end = char_start + len(cleaned_quote) if char_start >= 0 else -1

    if char_start < 0:
        raise ValidationDomainError(
            f"Evidence quote for rule '{rule.policy_id}' is not an exact substring of turn {target_turn.turn_index}.",
            details={"policy_id": rule.policy_id, "turn_index": target_turn.turn_index},
        )

    return ViolationFinding(
        call_id=call_id,
        policy_id=rule.policy_id,
        policy_version=policy_version,
        category=rule.category,
        severity=severity_override or rule.severity,
        turn_index=target_turn.turn_index,
        speaker=target_turn.speaker if target_turn.speaker != Speaker.SYSTEM else Speaker.SYSTEM,
        evidence_quote=cleaned_quote,
        evidence_char_start=char_start,
        evidence_char_end=char_end,
        explanation=explanation,
        detection_method=DetectionMethod.DETERMINISTIC,
        verification_status=verification_status,
        confidence=round(confidence, 3),
    )


def _rejected_llm_finding(
    *,
    call_id: str,
    proposed: LLMProposedFinding,
    policy_version: str,
    reason_code: str,
    reason_detail: str,
) -> VerifiedLLMFindingCandidate:
    finding = ViolationFinding(
        call_id=call_id,
        policy_id=proposed.policy_id,
        policy_version=policy_version,
        category=proposed.category,
        severity=proposed.severity,
        turn_index=proposed.turn_index,
        speaker=proposed.speaker,
        evidence_quote=proposed.evidence_quote,
        evidence_char_start=None,
        evidence_char_end=None,
        explanation=f"[REJECTED: {reason_code}] {reason_detail} (LLM claim: {proposed.explanation})",
        detection_method=DetectionMethod.LLM_CONTEXTUAL,
        verification_status=VerificationStatus.REJECTED_HALLUCINATION,
        confidence=round(proposed.confidence, 3),
    )
    return VerifiedLLMFindingCandidate(
        finding=finding,
        reasoning_summary=proposed.reasoning_summary,
        rejection_reason=reason_code,
    )


def verify_llm_finding(
    *,
    call_id: str,
    proposed: LLMProposedFinding,
    policy_map: dict[str, PolicyRule],
    policy_version: str,
    turn_map: dict[int, NormalizedTurn],
) -> VerifiedLLMFindingCandidate:
    """Verify an LLM-proposed finding against active policies and redacted turns.

    Any failure in policy lookup, turn existence, speaker attribution, or exact
    verbatim substring matching results in VerificationStatus.REJECTED_HALLUCINATION.
    """
    rule = policy_map.get(proposed.policy_id)
    if rule is None or not rule.enabled:
        return _rejected_llm_finding(
            call_id=call_id,
            proposed=proposed,
            policy_version=policy_version,
            reason_code="UNKNOWN_POLICY_ID",
            reason_detail=f"Policy ID '{proposed.policy_id}' does not exist in active bundle.",
        )

    if proposed.category != rule.category:
        return _rejected_llm_finding(
            call_id=call_id,
            proposed=proposed,
            policy_version=policy_version,
            reason_code="CATEGORY_MISMATCH",
            reason_detail=(
                f"Proposed category '{proposed.category.value}' does not match "
                f"policy '{rule.policy_id}' category '{rule.category.value}'."
            ),
        )

    actual_turn = turn_map.get(proposed.turn_index)
    if actual_turn is None:
        return _rejected_llm_finding(
            call_id=call_id,
            proposed=proposed,
            policy_version=policy_version,
            reason_code="INVALID_TURN_INDEX",
            reason_detail=f"Referenced turn_index {proposed.turn_index} does not exist.",
        )

    if proposed.speaker != actual_turn.speaker:
        return _rejected_llm_finding(
            call_id=call_id,
            proposed=proposed,
            policy_version=policy_version,
            reason_code="SPEAKER_MISMATCH",
            reason_detail=(
                f"LLM attributed speaker '{proposed.speaker.value}' but actual turn "
                f"{actual_turn.turn_index} speaker is '{actual_turn.speaker.value}'."
            ),
        )

    cleaned_quote = proposed.evidence_quote.strip()
    if len(cleaned_quote) < rule.evidence_requirements.min_quote_length:
        return _rejected_llm_finding(
            call_id=call_id,
            proposed=proposed,
            policy_version=policy_version,
            reason_code="INSUFFICIENT_EVIDENCE_QUOTE",
            reason_detail="Evidence quote does not meet minimum length requirement.",
        )

    char_start = actual_turn.redacted_text.find(cleaned_quote)
    if char_start < 0:
        return _rejected_llm_finding(
            call_id=call_id,
            proposed=proposed,
            policy_version=policy_version,
            reason_code="QUOTE_NOT_FOUND_IN_TURN",
            reason_detail=(
                f"Quoted evidence was not found verbatim in redacted turn {actual_turn.turn_index}."
            ),
        )
    char_end = char_start + len(cleaned_quote)

    # Check speaker applicability against policy definition
    if actual_turn.speaker not in rule.applicable_speakers:
        if (
            actual_turn.speaker == Speaker.UNKNOWN
            and rule.evidence_requirements.escalate_if_ambiguous
        ):
            review_finding = ViolationFinding(
                call_id=call_id,
                policy_id=rule.policy_id,
                policy_version=policy_version,
                category=rule.category,
                severity=proposed.severity,
                turn_index=actual_turn.turn_index,
                speaker=actual_turn.speaker,
                evidence_quote=cleaned_quote,
                evidence_char_start=char_start,
                evidence_char_end=char_end,
                explanation=(
                    f"{proposed.explanation} [Escalated for review: speaker is UNKNOWN]"
                ),
                detection_method=DetectionMethod.LLM_CONTEXTUAL,
                verification_status=VerificationStatus.UNVERIFIED_NEEDS_REVIEW,
                confidence=round(min(proposed.confidence, 0.55), 3),
            )
            return VerifiedLLMFindingCandidate(
                finding=review_finding,
                reasoning_summary=proposed.reasoning_summary,
                rejection_reason=None,
            )

        return _rejected_llm_finding(
            call_id=call_id,
            proposed=proposed,
            policy_version=policy_version,
            reason_code="INAPPLICABLE_SPEAKER",
            reason_detail=(
                f"Turn {actual_turn.turn_index} speaker '{actual_turn.speaker.value}' is not in "
                f"applicable_speakers {[s.value for s in rule.applicable_speakers]}."
            ),
        )

    verified_finding = ViolationFinding(
        call_id=call_id,
        policy_id=rule.policy_id,
        policy_version=policy_version,
        category=rule.category,
        severity=proposed.severity,
        turn_index=actual_turn.turn_index,
        speaker=actual_turn.speaker,
        evidence_quote=cleaned_quote,
        evidence_char_start=char_start,
        evidence_char_end=char_end,
        explanation=proposed.explanation,
        detection_method=DetectionMethod.LLM_CONTEXTUAL,
        verification_status=VerificationStatus.VERIFIED,
        confidence=round(proposed.confidence, 3),
    )
    return VerifiedLLMFindingCandidate(
        finding=verified_finding,
        reasoning_summary=proposed.reasoning_summary,
        rejection_reason=None,
    )
