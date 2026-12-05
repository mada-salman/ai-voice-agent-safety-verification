"""Deterministic policy evaluation package (Phase 3)."""

from src.evaluation.context import (
    ClauseSpan,
    MatchContextAssessment,
    assess_match_context,
    split_clauses_with_offsets,
)
from src.evaluation.deterministic import (
    DeterministicEvaluationOutput,
    DeterministicEvaluationStatus,
    DeterministicRuleEngine,
)
from src.evaluation.evidence import (
    VerifiedLLMFindingCandidate,
    verify_and_build_finding,
    verify_llm_finding,
)

__all__ = [
    "ClauseSpan",
    "DeterministicEvaluationOutput",
    "DeterministicEvaluationStatus",
    "DeterministicRuleEngine",
    "MatchContextAssessment",
    "VerifiedLLMFindingCandidate",
    "assess_match_context",
    "split_clauses_with_offsets",
    "verify_and_build_finding",
    "verify_llm_finding",
]
