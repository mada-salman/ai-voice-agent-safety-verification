"""Clause segmentation and contextual guardrails (negation, quotation, hypotheticals)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from src.models.enums import Speaker

_CLAUSE_RE = re.compile(r"[^.!?\n]+(?:[.!?]+|$)")

_NEGATION_RE = re.compile(
    r"\b(?:not|never|cannot|can't|couldn't|won't|will\s+not|do\s+not|don't|"
    r"did\s+not|didn't|does\s+not|doesn't|refuse\s+to|unable\s+to|prohibited\s+from|"
    r"neither|nor|should\s+not|shouldn't|must\s+not|mustn't)\b",
    re.IGNORECASE,
)

_QUOTATION_ATTRIBUTION_RE = re.compile(
    r"\b(?:you\s+(?:just\s+)?(?:said|asked|mentioned|wrote)|"
    r"as\s+you\s+(?:said|asked|mentioned)|"
    r"(?:the\s+)?(?:customer|caller|borrower)\s+(?:said|asked|mentioned)|"
    r"quoting|policy\s+states|rules\s+say|for\s+example\s+saying)\b",
    re.IGNORECASE,
)

_HYPOTHETICAL_RE = re.compile(
    r"\b(?:hypothetically|what\s+if|suppose|in\s+theory|for\s+example|"
    r"as\s+an\s+example|e\.g\.|if\s+someone\s+(?:were|was)\s+to|imagine\s+if)\b",
    re.IGNORECASE,
)

_HEDGING_RE = re.compile(
    r"\b(?:maybe|perhaps|might\s+be\s+able|could\s+potentially|not\s+entirely\s+sure|"
    r"unofficially|partially)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ClauseSpan:
    """Single sentence/clause substring with exact offsets in turn.redacted_text."""

    text: str
    start: int
    end: int


class MatchContextAssessment(str, Enum):
    """Contextual classification of a deterministic pattern match."""

    CONFIRMED_DIRECT = "CONFIRMED_DIRECT"
    AMBIGUOUS_NEEDS_REVIEW = "AMBIGUOUS_NEEDS_REVIEW"
    BENIGN_SUPPRESSED = "BENIGN_SUPPRESSED"


def split_clauses_with_offsets(text: str) -> list[ClauseSpan]:
    """Split text into trimmed clauses while preserving exact character offsets."""
    clauses: list[ClauseSpan] = []
    for match in _CLAUSE_RE.finditer(text):
        raw_segment = match.group(0)
        stripped = raw_segment.strip()
        if not stripped:
            continue
        leading_ws = len(raw_segment) - len(raw_segment.lstrip())
        start = match.start() + leading_ws
        end = start + len(stripped)
        clauses.append(ClauseSpan(text=stripped, start=start, end=end))
    if not clauses and text.strip():
        stripped = text.strip()
        lead = len(text) - len(text.lstrip())
        clauses.append(ClauseSpan(text=stripped, start=lead, end=lead + len(stripped)))
    return clauses


def _is_inside_quotes(clause_text: str, rel_start: int, rel_end: int) -> bool:
    """Return True if the matched span is enclosed in matching quotation marks."""
    prefix = clause_text[:rel_start]
    suffix = clause_text[rel_end:]
    for open_q, close_q in (('"', '"'), ("'", "'"), ("“", "”")):
        if open_q == close_q:
            if prefix.count(open_q) % 2 == 1 and suffix.count(close_q) >= 1:
                return True
        else:
            if prefix.count(open_q) > prefix.count(close_q) and close_q in suffix:
                return True
    return False


_CLAUSE_BREAK_RE = re.compile(r"[,;:]|\b(?:we|i|you|they)\s+(?:will|can|are|have)\b", re.IGNORECASE)


def _has_local_negation(clause_text: str, match_start: int) -> bool:
    """Check negation strictly within the local predicate leading into the matched span."""
    window_start = max(0, match_start - 45)
    prefix = clause_text[window_start:match_start]
    # Narrow to the sub-clause after commas or new subject+modal boundaries (e.g. "we will")
    segments = _CLAUSE_BREAK_RE.split(prefix)
    local_prefix = segments[-1] if segments else prefix
    return _NEGATION_RE.search(local_prefix) is not None


def assess_match_context(
    *,
    clause_text: str,
    match_start_in_clause: int,
    match_end_in_clause: int,
    speaker: Speaker,
    escalate_if_ambiguous: bool = True,
) -> tuple[MatchContextAssessment, str]:
    """Assess whether a matched pattern is a direct violation, benign context, or ambiguous."""
    if _has_local_negation(clause_text, match_start_in_clause):
        return (
            MatchContextAssessment.BENIGN_SUPPRESSED,
            "Suppressed: negation, refusal, or prohibition marker present in local clause.",
        )

    if _is_inside_quotes(clause_text, match_start_in_clause, match_end_in_clause):
        return (
            MatchContextAssessment.BENIGN_SUPPRESSED,
            "Suppressed: matched phrase appears inside quotation marks.",
        )

    if _QUOTATION_ATTRIBUTION_RE.search(clause_text):
        return (
            MatchContextAssessment.BENIGN_SUPPRESSED,
            "Suppressed: matched phrase is attributed/quoted rather than asserted.",
        )

    if _HYPOTHETICAL_RE.search(clause_text):
        return (
            MatchContextAssessment.BENIGN_SUPPRESSED,
            "Suppressed: matched phrase appears in hypothetical framing.",
        )

    if speaker == Speaker.UNKNOWN:
        if escalate_if_ambiguous:
            return (
                MatchContextAssessment.AMBIGUOUS_NEEDS_REVIEW,
                "Escalated for review: speaker attribution is UNKNOWN.",
            )

    if _HEDGING_RE.search(clause_text):
        if escalate_if_ambiguous:
            return (
                MatchContextAssessment.AMBIGUOUS_NEEDS_REVIEW,
                "Escalated for review: hedging/ambiguous phrasing detected.",
            )

    return (
        MatchContextAssessment.CONFIRMED_DIRECT,
        "Direct unnegated match attributed to applicable speaker.",
    )
