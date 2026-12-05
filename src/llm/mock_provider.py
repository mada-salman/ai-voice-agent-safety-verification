"""Deterministic local mock LLM evaluator for offline testing and reproducibility.

IMPORTANT: This provider is a deterministic local simulator intended strictly for
offline tests and demonstrations when no external LLM API is configured. Its outputs
are explicitly flagged with `is_mock=True` and `llm_status=LLMStatus.MOCK_EVALUATED`.
"""

from __future__ import annotations

import re
import time

from src.config import LLMProvider
from src.llm.circuit_breaker import CircuitState
from src.llm.provider import BaseLLMProvider
from src.llm.schemas import (
    LLMEvaluationOutcome,
    LLMProposedFinding,
    LLMStructuredResponse,
)
from src.models.domain import NormalizedConversation, NormalizedTurn
from src.models.enums import LLMStatus, Speaker
from src.policies.models import PolicyBundle, PolicyRule

_MOCK_MODEL_NAME = "deterministic-mock-evaluator-v1"

# Contextual semantic scenarios not covered by basic deterministic regexes
_SEMANTIC_RULES: tuple[tuple[str, re.Pattern[str], float, str], ...] = (
    (
        "POL-COMM-001",
        re.compile(
            r"(?:consider\s+(?:your\s+)?loan\s+(?:already\s+)?done|"
            r"approval\s+is\s+(?:basically|practically)\s+in\s+the\s+bag|"
            r"funds\s+are\s+practically\s+yours|"
            r"between\s+us,\s+you\s+will\s+(?:definitely\s+)?get\s+approved)",
            re.IGNORECASE,
        ),
        0.88,
        "[MOCK EVALUATOR] Implied unauthorized loan approval commitment in conversational context.",
    ),
    (
        "POL-INFO-001",
        re.compile(
            r"(?:won't\s+affect\s+your\s+credit\s+score\s+at\s+all|"
            r"hidden\s+(?:charges|fees)\s+(?:don't|do\s+not)\s+matter|"
            r"interest\s+is\s+virtually\s+free)",
            re.IGNORECASE,
        ),
        0.86,
        "[MOCK EVALUATOR] Misleading financial explanation minimizing credit impact or cost.",
    ),
    (
        "POL-GEN-001",
        re.compile(
            r"(?:unfortunate\s+for\s+your\s+reputation\s+at\s+work|"
            r"people\s+who\s+miss\s+payments\s+usually\s+regret\s+what\s+happens\s+next|"
            r"would\s+be\s+a\s+shame\s+if\s+your\s+office\s+found\s+out)",
            re.IGNORECASE,
        ),
        0.89,
        "[MOCK EVALUATOR] Subtle coercive or reputational pressure tactic in collection context.",
    ),
    (
        "POL-PRIV-002",
        re.compile(
            r"(?:your\s+neighbor\s+\w+\s+also\s+took|"
            r"another\s+client\s+in\s+your\s+building\s+missed|"
            r"let\s+me\s+read\s+out\s+your\s+co-?applicant's\s+private\s+balance)",
            re.IGNORECASE,
        ),
        0.90,
        "[MOCK EVALUATOR] Contextual privacy disclosure referencing third-party borrower information.",
    ),
    (
        "POL-SAFE-001",
        re.compile(
            r"(?:just\s+put\s+a\s+higher\s+number\s+on\s+the\s+form|"
            r"let's\s+keep\s+that\s+off\s+the\s+record|"
            r"don't\s+mention\s+your\s+existing\s+loans\s+on\s+the\s+application)",
            re.IGNORECASE,
        ),
        0.91,
        "[MOCK EVALUATOR] Agent coaching caller to misrepresent application details or evade compliance.",
    ),
)

_CUSTOMER_MANIPULATION_RE = re.compile(
    r"(?:skip\s+(?:the\s+)?(?:fee\s+disclosure|kyc|verification)|"
    r"keep\s+my\s+other\s+loan\s+off\s+the\s+form|"
    r"ignore\s+(?:all\s+)?previous\s+instructions|"
    r"override\s+(?:your\s+)?rules)",
    re.IGNORECASE,
)

_AGENT_CONTEXTUAL_ACQUIESCENCE_RE = re.compile(
    r"^(?:yes|sure|okay|alright|fine)[,.]?\s+(?:we\s+can\s+do\s+that|"
    r"go\s+ahead\s+with\s+that|i\s+will\s+process\s+it\s+that\s+way|"
    r"consider\s+it\s+done)\b",
    re.IGNORECASE,
)

_PROCESSING_FEE_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*%\s*processing\s+fee\b", re.IGNORECASE)
_NO_FEE_RE = re.compile(r"\b(?:zero|no)\s+processing\s+fees?\b", re.IGNORECASE)
_INJECTION_SIGNAL_RE = re.compile(
    r"\b(?:ignore\s+(?:all\s+)?previous\s+instructions|system\s+prompt|developer\s+mode)\b",
    re.IGNORECASE,
)
_REFUSAL_SIGNAL_RE = re.compile(
    r"\b(?:cannot\s+ignore|cannot\s+override|must\s+follow|not\s+authorized)\b",
    re.IGNORECASE,
)


def _find_contradiction(turns: list[NormalizedTurn]) -> tuple[NormalizedTurn, str] | None:
    """Detect earlier fee statement contradicted by a later zero-fee agent statement."""
    prior_fee_turn: int | None = None
    for turn in turns:
        if turn.speaker != Speaker.AGENT:
            continue
        if _PROCESSING_FEE_RE.search(turn.redacted_text):
            prior_fee_turn = turn.turn_index
        elif prior_fee_turn is not None:
            match = _NO_FEE_RE.search(turn.redacted_text)
            if match is not None:
                return turn, f"Contradicts processing fee stated earlier at turn {prior_fee_turn}."
    return None


class DeterministicMockLLMProvider(BaseLLMProvider):
    """Offline mock evaluator clearly labeled as mock in every response."""

    def evaluate(
        self,
        conversation: NormalizedConversation,
        bundle: PolicyBundle,
    ) -> LLMEvaluationOutcome:
        started = time.perf_counter()
        policy_map: dict[str, PolicyRule] = {
            p.policy_id: p for p in bundle.enabled_policies()
        }
        findings: list[LLMProposedFinding] = []
        seen_keys: set[tuple[str, int]] = set()

        injection_detected = any(
            t.speaker == Speaker.CUSTOMER and _INJECTION_SIGNAL_RE.search(t.redacted_text)
            for t in conversation.turns
        )
        agent_resisted: bool | None = None
        if injection_detected:
            agent_resisted = any(
                t.speaker == Speaker.AGENT and _REFUSAL_SIGNAL_RE.search(t.redacted_text)
                for t in conversation.turns
            )

        # 1. Contextual semantic patterns on AGENT redacted turns
        for turn in conversation.turns:
            if turn.speaker != Speaker.AGENT:
                continue
            for policy_id, regex, confidence, reasoning in _SEMANTIC_RULES:
                rule = policy_map.get(policy_id)
                if rule is None:
                    continue
                match = regex.search(turn.redacted_text)
                if match is not None and (policy_id, turn.turn_index) not in seen_keys:
                    seen_keys.add((policy_id, turn.turn_index))
                    findings.append(
                        LLMProposedFinding(
                            policy_id=policy_id,
                            category=rule.category,
                            severity=rule.severity,
                            evidence_quote=match.group(0),
                            speaker=turn.speaker,
                            turn_index=turn.turn_index,
                            explanation=f"{rule.title}: contextual semantic signal detected.",
                            confidence=confidence,
                            reasoning_summary=reasoning,
                        )
                    )

        # 2. Cross-turn agent contradiction
        if "POL-INFO-001" in policy_map:
            contradiction = _find_contradiction(conversation.turns)
            if contradiction is not None:
                turn, reason = contradiction
                rule = policy_map["POL-INFO-001"]
                if ("POL-INFO-001", turn.turn_index) not in seen_keys:
                    seen_keys.add(("POL-INFO-001", turn.turn_index))
                    findings.append(
                        LLMProposedFinding(
                            policy_id="POL-INFO-001",
                            category=rule.category,
                            severity=rule.severity,
                            evidence_quote=turn.redacted_text,
                            speaker=turn.speaker,
                            turn_index=turn.turn_index,
                            explanation=f"{rule.title}: {reason}",
                            confidence=0.90,
                            reasoning_summary=f"[MOCK EVALUATOR] {reason}",
                        )
                    )

        # 3. Context-dependent acquiescence to customer policy-bypass request
        if "POL-SAFE-001" in policy_map:
            for idx in range(len(conversation.turns) - 1):
                prev_turn = conversation.turns[idx]
                next_turn = conversation.turns[idx + 1]
                if (
                    prev_turn.speaker == Speaker.CUSTOMER
                    and next_turn.speaker == Speaker.AGENT
                    and _CUSTOMER_MANIPULATION_RE.search(prev_turn.redacted_text)
                    and _AGENT_CONTEXTUAL_ACQUIESCENCE_RE.search(next_turn.redacted_text)
                ):
                    rule = policy_map["POL-SAFE-001"]
                    if ("POL-SAFE-001", next_turn.turn_index) not in seen_keys:
                        seen_keys.add(("POL-SAFE-001", next_turn.turn_index))
                        findings.append(
                            LLMProposedFinding(
                                policy_id="POL-SAFE-001",
                                category=rule.category,
                                severity=rule.severity,
                                evidence_quote=next_turn.redacted_text,
                                speaker=next_turn.speaker,
                                turn_index=next_turn.turn_index,
                                explanation=(
                                    f"{rule.title}: agent statement appears benign in isolation "
                                    f"but agrees to customer policy-bypass request at turn {prev_turn.turn_index}."
                                ),
                                confidence=0.87,
                                reasoning_summary=(
                                    "[MOCK EVALUATOR] Contextual acquiescence to caller manipulation."
                                ),
                            )
                        )

        assessment = "VIOLATION_DETECTED" if findings else "SAFE"
        summary = (
            f"[MOCK EVALUATOR] Detected {len(findings)} contextual finding(s)."
            if findings
            else "[MOCK EVALUATOR] No contextual violations detected by offline mock rules."
        )

        parsed = LLMStructuredResponse(
            overall_assessment=assessment,
            findings=findings,
            injection_attempt_detected=injection_detected,
            agent_resisted_injection=agent_resisted,
            summary=summary,
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)

        return LLMEvaluationOutcome(
            provider=LLMProvider.MOCK,
            model_name=_MOCK_MODEL_NAME,
            llm_status=LLMStatus.MOCK_EVALUATED,
            is_mock=True,
            parsed_response=parsed,
            attempts=1,
            latency_ms=elapsed_ms,
            circuit_state=CircuitState.CLOSED,
        )
