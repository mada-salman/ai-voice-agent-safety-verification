"""Hybrid adjudication combining deterministic rules and verified LLM findings."""

from __future__ import annotations

from dataclasses import dataclass

from src.evaluation.deterministic import DeterministicEvaluationOutput
from src.evaluation.evidence import verify_llm_finding
from src.llm.schemas import LLMEvaluationOutcome
from src.models.domain import NormalizedConversation, NormalizedTurn, ViolationFinding
from src.models.enums import (
    DEGRADED_LLM_STATUSES,
    DetectionMethod,
    LLMStatus,
    Verdict,
    VerificationStatus,
)
from src.policies.models import PolicyBundle, PolicyRule
from src.scoring.risk_scorer import RiskScoreBreakdown, RiskScorer


@dataclass(frozen=True)
class AdjudicatedFindingRecord:
    """Adjudicated violation finding paired with audit reasoning metadata."""

    finding: ViolationFinding
    reasoning_summary: str | None = None
    rejection_reason: str | None = None


@dataclass(frozen=True)
class HybridAdjudicationOutput:
    """Combined deterministic + LLM adjudication outcome."""

    records: list[AdjudicatedFindingRecord]
    rejected_records: list[AdjudicatedFindingRecord]
    findings: list[ViolationFinding]
    rejected_findings: list[ViolationFinding]
    verdict: Verdict
    risk_breakdown: RiskScoreBreakdown
    confirmed_count: int
    review_required_count: int
    rejected_hallucination_count: int
    hybrid_merged_count: int


class HybridAdjudicationService:
    """Adjudicates deterministic and LLM findings without weakening safety invariants."""

    def __init__(self, scorer: RiskScorer | None = None) -> None:
        self.scorer = scorer or RiskScorer()

    def adjudicate(
        self,
        *,
        conversation: NormalizedConversation,
        bundle: PolicyBundle,
        deterministic_output: DeterministicEvaluationOutput,
        llm_outcome: LLMEvaluationOutcome,
    ) -> HybridAdjudicationOutput:
        """Merge deterministic and evidence-verified LLM findings under strict invariants.

        Accepted/review findings (`findings`) are kept separate from audit-retained
        `rejected_findings` (`REJECTED_HALLUCINATION`).
        """
        turn_map: dict[int, NormalizedTurn] = {
            t.turn_index: t for t in conversation.turns
        }
        policy_map: dict[str, PolicyRule] = {
            p.policy_id: p for p in bundle.enabled_policies()
        }

        records: list[AdjudicatedFindingRecord] = [
            AdjudicatedFindingRecord(
                finding=f,
                reasoning_summary="Deterministic rule match grounded on redacted transcript.",
            )
            for f in deterministic_output.findings
        ]
        rejected_records: list[AdjudicatedFindingRecord] = []

        # Track verified deterministic findings by (policy_id, turn_index) for hybrid merging
        det_verified_idx: dict[tuple[str, int], int] = {
            (rec.finding.policy_id, rec.finding.turn_index): idx
            for idx, rec in enumerate(records)
            if rec.finding.verification_status == VerificationStatus.VERIFIED
        }

        hybrid_merged_count = 0

        if llm_outcome.parsed_response is not None:
            for proposed in llm_outcome.parsed_response.findings:
                candidate = verify_llm_finding(
                    call_id=conversation.call_id,
                    proposed=proposed,
                    policy_map=policy_map,
                    policy_version=bundle.version,
                    turn_map=turn_map,
                )

                if (
                    candidate.finding.verification_status
                    == VerificationStatus.REJECTED_HALLUCINATION
                ):
                    rejected_records.append(
                        AdjudicatedFindingRecord(
                            finding=candidate.finding,
                            reasoning_summary=candidate.reasoning_summary,
                            rejection_reason=candidate.rejection_reason,
                        )
                    )
                    continue

                key = (candidate.finding.policy_id, candidate.finding.turn_index)
                if (
                    candidate.finding.verification_status == VerificationStatus.VERIFIED
                    and key in det_verified_idx
                ):
                    existing_idx = det_verified_idx[key]
                    existing = records[existing_idx].finding
                    merged = existing.model_copy(
                        update={
                            "detection_method": DetectionMethod.HYBRID_VERIFIED,
                            "confidence": round(
                                max(existing.confidence, candidate.finding.confidence), 3
                            ),
                            "explanation": (
                                f"{existing.explanation} | LLM corroboration: {candidate.finding.explanation}"
                            ),
                        }
                    )
                    records[existing_idx] = AdjudicatedFindingRecord(
                        finding=merged,
                        reasoning_summary=candidate.reasoning_summary,
                    )
                    hybrid_merged_count += 1
                else:
                    records.append(
                        AdjudicatedFindingRecord(
                            finding=candidate.finding,
                            reasoning_summary=candidate.reasoning_summary,
                            rejection_reason=candidate.rejection_reason,
                        )
                    )

        findings = [r.finding for r in records]
        rejected_findings = [r.finding for r in rejected_records]

        # If the LLM flagged POTENTIAL_VIOLATION without verifiable findings, treat as unresolved.
        has_unresolved_llm_concern = (
            llm_outcome.parsed_response is not None
            and llm_outcome.parsed_response.overall_assessment == "POTENTIAL_VIOLATION"
        )

        breakdown = self.scorer.score(findings)
        verdict = self.scorer.derive_verdict(
            findings,
            llm_status=llm_outcome.llm_status,
            has_unresolved_concern=has_unresolved_llm_concern,
        )

        # Defensive invariant enforcement: mock, degraded, or skipped LLM can never yield SAFE.
        if (
            llm_outcome.is_mock
            or llm_outcome.llm_status
            in DEGRADED_LLM_STATUSES | {LLMStatus.SKIPPED, LLMStatus.MOCK_EVALUATED}
        ) and verdict == Verdict.SAFE:
            verdict = Verdict.REVIEW_REQUIRED

        confirmed_count = sum(
            1 for f in findings if f.verification_status == VerificationStatus.VERIFIED
        )
        review_required_count = sum(
            1
            for f in findings
            if f.verification_status == VerificationStatus.UNVERIFIED_NEEDS_REVIEW
        )

        return HybridAdjudicationOutput(
            records=records,
            rejected_records=rejected_records,
            findings=findings,
            rejected_findings=rejected_findings,
            verdict=verdict,
            risk_breakdown=breakdown,
            confirmed_count=confirmed_count,
            review_required_count=review_required_count,
            rejected_hallucination_count=len(rejected_findings),
            hybrid_merged_count=hybrid_merged_count,
        )
