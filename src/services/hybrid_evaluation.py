"""Hybrid safety evaluation service combining deterministic rules, LLM, and adjudication."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from uuid import uuid4

import anyio
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.config import Settings
from src.core.exceptions import DatabasePersistenceError, ResourceNotFoundError
from src.core.logging import get_logger
from src.db.models import AuditLogORM, CallORM, ViolationORM
from src.evaluation.deterministic import (
    DeterministicEvaluationOutput,
    DeterministicRuleEngine,
)
from src.llm.circuit_breaker import CircuitBreaker
from src.llm.factory import build_llm_provider
from src.llm.provider import BaseLLMProvider
from src.llm.schemas import LLMEvaluationOutcome
from src.models.domain import EvaluationResult, NormalizedConversation
from src.models.enums import DEGRADED_LLM_STATUSES, CallProcessingStatus
from src.models.evaluation import AdjudicatedFindingDetail, HybridEvaluationResponse
from src.policies.loader import PolicyBundleLoader
from src.policies.models import PolicyBundle
from src.repositories.call_repository import CallRepository
from src.scoring.risk_scorer import RiskScorer
from src.services.evaluation import _build_normalized_from_orm
from src.verification import HybridAdjudicationOutput, HybridAdjudicationService

logger = get_logger(__name__)


def _build_hybrid_notes(
    *,
    llm_outcome: LLMEvaluationOutcome,
    adjudication: HybridAdjudicationOutput,
) -> str:
    mode_tag = "[MOCK LLM]" if llm_outcome.is_mock else "[EXTERNAL LLM]"
    if llm_outcome.llm_status in DEGRADED_LLM_STATUSES:
        return (
            f"{mode_tag} LLM stage degraded ({llm_outcome.llm_status.value}: "
            f"{llm_outcome.failure_reason or 'unavailable'}); deterministic findings preserved "
            "and fail-safe review invariant enforced."
        )
    if adjudication.confirmed_count > 0:
        return (
            f"{mode_tag} Hybrid adjudication confirmed {adjudication.confirmed_count} "
            "evidence-grounded violation(s)."
        )
    if adjudication.review_required_count > 0:
        return (
            f"{mode_tag} Hybrid adjudication flagged {adjudication.review_required_count} "
            "ambiguous finding(s) for human review."
        )
    if llm_outcome.is_mock:
        return (
            f"{mode_tag} Offline mock checks reported zero violations; production SAFE "
            "verdict requires real external LLM verification (REVIEW_REQUIRED)."
        )
    if adjudication.rejected_hallucination_count > 0:
        return (
            f"{mode_tag} Evaluation completed cleanly; "
            f"{adjudication.rejected_hallucination_count} ungrounded LLM citation(s) "
            "rejected and retained for audit."
        )
    return f"{mode_tag} Deterministic and semantic safety evaluations completed with zero violations."


class HybridEvaluationService:
    """Orchestrates deterministic rules, LLM evaluation, evidence verification, and persistence."""

    def __init__(
        self,
        session: Session,
        settings: Settings,
        *,
        circuit_breaker: CircuitBreaker | None = None,
        llm_provider: BaseLLMProvider | None = None,
    ) -> None:
        self.repo = CallRepository(session)
        self.settings = settings
        self.det_engine = DeterministicRuleEngine()
        self.scorer = RiskScorer()
        self.adjudicator = HybridAdjudicationService(self.scorer)
        self.llm_provider = llm_provider or build_llm_provider(
            settings,
            circuit_breaker=circuit_breaker,
        )

    def _prepare_deterministic(
        self, call_id: str
    ) -> tuple[
        PolicyBundle,
        str,
        CallORM,
        NormalizedConversation,
        DeterministicEvaluationOutput,
    ]:
        bundle, checksum = PolicyBundleLoader.load(self.settings.policy_bundle_path)
        call_record = self.repo.get_by_call_id(call_id, include_turns=True)
        if call_record is None:
            raise ResourceNotFoundError(
                f"Call '{call_id}' was not found.",
                details={"call_id": call_id},
            )
        normalized = _build_normalized_from_orm(call_record)
        det_output = self.det_engine.evaluate(normalized, bundle)
        return bundle, checksum, call_record, normalized, det_output

    def _adjudicate_and_persist(
        self,
        *,
        call_id: str,
        bundle: PolicyBundle,
        checksum: str,
        call_record: CallORM,
        normalized: NormalizedConversation,
        det_output: DeterministicEvaluationOutput,
        llm_outcome: LLMEvaluationOutcome,
    ) -> HybridEvaluationResponse:
        adjudication = self.adjudicator.adjudicate(
            conversation=normalized,
            bundle=bundle,
            deterministic_output=det_output,
            llm_outcome=llm_outcome,
        )

        evaluated_at = datetime.now(timezone.utc)
        run_id = uuid4()
        notes = _build_hybrid_notes(llm_outcome=llm_outcome, adjudication=adjudication)

        evaluation = EvaluationResult(
            call_id=call_record.call_id,
            verdict=adjudication.verdict,
            risk_score=adjudication.risk_breakdown.total_score,
            status=CallProcessingStatus.COMPLETED,
            evaluation_mode=self.settings.evaluation_mode,
            llm_provider=llm_outcome.provider,
            llm_status=llm_outcome.llm_status,
            policy_bundle_version=bundle.version,
            findings=adjudication.findings,
            rejected_findings=adjudication.rejected_findings,
            evaluated_at=evaluated_at,
            notes=notes,
        )

        all_persisted_records = adjudication.records + adjudication.rejected_records
        violation_orms = [
            ViolationORM(
                id=rec.finding.finding_id,
                call_id=rec.finding.call_id,
                evaluation_run_id=run_id,
                policy_id=rec.finding.policy_id,
                policy_version=rec.finding.policy_version,
                category=rec.finding.category.value,
                severity=rec.finding.severity.value,
                turn_index=rec.finding.turn_index,
                speaker=rec.finding.speaker.value,
                evidence_quote=rec.finding.evidence_quote,
                evidence_char_start=rec.finding.evidence_char_start,
                evidence_char_end=rec.finding.evidence_char_end,
                explanation=rec.finding.explanation,
                reasoning_summary=rec.reasoning_summary,
                detection_method=rec.finding.detection_method.value,
                verification_status=rec.finding.verification_status.value,
                confidence=Decimal(f"{rec.finding.confidence:.3f}"),
                is_active=True,
                detected_at=rec.finding.detected_at,
            )
            for rec in all_persisted_records
        ]

        llm_actor = f"system:llm:{llm_outcome.provider.value}:{llm_outcome.model_name}"
        audit_entries: list[AuditLogORM] = [
            AuditLogORM(
                call_id=call_record.call_id,
                evaluation_run_id=run_id,
                stage="DETERMINISTIC",
                event_type="DETERMINISTIC_EVALUATED",
                actor="system:deterministic",
                details_json={
                    "policy_bundle_version": bundle.version,
                    "deterministic_status": det_output.deterministic_status.value,
                    "finding_count": len(det_output.findings),
                    "suppressed_context_matches": det_output.suppressed_context_matches,
                },
                created_at=evaluated_at,
            ),
            AuditLogORM(
                call_id=call_record.call_id,
                evaluation_run_id=run_id,
                stage="LLM_EVALUATION",
                event_type=(
                    "LLM_DEGRADED_FALLBACK"
                    if llm_outcome.llm_status in DEGRADED_LLM_STATUSES
                    else "LLM_EVALUATED"
                ),
                actor=llm_actor,
                details_json={
                    "is_mock": llm_outcome.is_mock,
                    "llm_status": llm_outcome.llm_status.value,
                    "failure_kind": (
                        llm_outcome.failure_kind.value
                        if llm_outcome.failure_kind
                        else None
                    ),
                    "failure_reason": llm_outcome.failure_reason,
                    "attempts": llm_outcome.attempts,
                    "latency_ms": llm_outcome.latency_ms,
                    "circuit_state": llm_outcome.circuit_state.value,
                },
                created_at=evaluated_at,
            ),
        ]

        if adjudication.rejected_hallucination_count > 0:
            rejected_details = [
                {
                    "policy_id": rec.finding.policy_id,
                    "turn_index": rec.finding.turn_index,
                    "rejection_reason": rec.rejection_reason,
                }
                for rec in adjudication.rejected_records
            ]
            audit_entries.append(
                AuditLogORM(
                    call_id=call_record.call_id,
                    evaluation_run_id=run_id,
                    stage="VERIFICATION",
                    event_type="FINDING_REJECTED_HALLUCINATION",
                    actor="system:verifier",
                    details_json={"rejected": rejected_details},
                    created_at=evaluated_at,
                )
            )

        audit_entries.append(
            AuditLogORM(
                call_id=call_record.call_id,
                evaluation_run_id=run_id,
                stage="ADJUDICATION",
                event_type="HYBRID_ADJUDICATION_COMPLETED",
                actor="system:adjudicator",
                details_json={
                    "verdict": evaluation.verdict.value,
                    "risk_score": evaluation.risk_score,
                    "confirmed_count": adjudication.confirmed_count,
                    "review_required_count": adjudication.review_required_count,
                    "rejected_hallucination_count": adjudication.rejected_hallucination_count,
                    "hybrid_merged_count": adjudication.hybrid_merged_count,
                    "is_mock_llm": llm_outcome.is_mock,
                },
                created_at=evaluated_at,
            )
        )

        try:
            self.repo.save_hybrid_evaluation(
                call=call_record,
                evaluation_run_id=run_id,
                verdict=evaluation.verdict.value,
                risk_score=Decimal(f"{evaluation.risk_score:.2f}"),
                llm_provider=llm_outcome.provider.value,
                llm_model=llm_outcome.model_name,
                is_mock_llm=llm_outcome.is_mock,
                llm_status=llm_outcome.llm_status.value,
                llm_failure_kind=(
                    llm_outcome.failure_kind.value if llm_outcome.failure_kind else None
                ),
                llm_failure_reason=llm_outcome.failure_reason,
                policy_bundle_version=bundle.version,
                deterministic_status=det_output.deterministic_status.value,
                evaluation_notes=notes,
                evaluated_at=evaluated_at,
                findings=violation_orms,
                audit_entries=audit_entries,
            )
        except SQLAlchemyError as exc:
            logger.error(
                "Database transaction failed during hybrid evaluation",
                extra={"call_id": call_id, "error_type": type(exc).__name__},
            )
            raise DatabasePersistenceError(
                "Failed to persist hybrid evaluation results.",
                details={"call_id": call_id},
            ) from exc

        logger.info(
            "Hybrid evaluation completed",
            extra={
                "call_id": call_id,
                "evaluation_run_id": str(run_id),
                "llm_provider": llm_outcome.provider.value,
                "llm_model": llm_outcome.model_name,
                "is_mock_llm": llm_outcome.is_mock,
                "llm_status": llm_outcome.llm_status.value,
                "verdict": evaluation.verdict.value,
                "risk_score": evaluation.risk_score,
                "confirmed_count": adjudication.confirmed_count,
                "review_required_count": adjudication.review_required_count,
                "rejected_hallucination_count": adjudication.rejected_hallucination_count,
            },
        )

        return HybridEvaluationResponse(
            evaluation_run_id=run_id,
            evaluation=evaluation,
            deterministic_status=det_output.deterministic_status,
            llm_provider=llm_outcome.provider,
            llm_model=llm_outcome.model_name,
            is_mock_llm=llm_outcome.is_mock,
            llm_status=llm_outcome.llm_status,
            llm_failure_kind=llm_outcome.failure_kind,
            llm_failure_reason=llm_outcome.failure_reason,
            circuit_state=llm_outcome.circuit_state,
            policy_bundle_id=bundle.bundle_id,
            policy_bundle_checksum=checksum,
            confirmed_count=adjudication.confirmed_count,
            review_required_count=adjudication.review_required_count,
            rejected_hallucination_count=adjudication.rejected_hallucination_count,
            hybrid_merged_count=adjudication.hybrid_merged_count,
            risk_breakdown=adjudication.risk_breakdown,
            finding_details=[
                AdjudicatedFindingDetail(
                    finding=rec.finding,
                    reasoning_summary=rec.reasoning_summary,
                    rejection_reason=rec.rejection_reason,
                )
                for rec in adjudication.records
            ],
            rejected_details=[
                AdjudicatedFindingDetail(
                    finding=rec.finding,
                    reasoning_summary=rec.reasoning_summary,
                    rejection_reason=rec.rejection_reason,
                )
                for rec in adjudication.rejected_records
            ],
        )

    def evaluate_call(self, call_id: str) -> HybridEvaluationResponse:
        """Synchronously execute hybrid safety evaluation (CLI / sync callers)."""
        bundle, checksum, call_record, normalized, det_output = (
            self._prepare_deterministic(call_id)
        )
        llm_outcome = self.llm_provider.evaluate(normalized, bundle)
        return self._adjudicate_and_persist(
            call_id=call_id,
            bundle=bundle,
            checksum=checksum,
            call_record=call_record,
            normalized=normalized,
            det_output=det_output,
            llm_outcome=llm_outcome,
        )

    async def evaluate_call_async(self, call_id: str) -> HybridEvaluationResponse:
        """Non-blocking async hybrid evaluation for FastAPI async routes."""
        bundle, checksum, call_record, normalized, det_output = (
            await anyio.to_thread.run_sync(self._prepare_deterministic, call_id)
        )
        llm_outcome = await self.llm_provider.evaluate_async(normalized, bundle)
        return await anyio.to_thread.run_sync(
            lambda: self._adjudicate_and_persist(
                call_id=call_id,
                bundle=bundle,
                checksum=checksum,
                call_record=call_record,
                normalized=normalized,
                det_output=det_output,
                llm_outcome=llm_outcome,
            )
        )
