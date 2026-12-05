"""Service orchestrating Phase 3 deterministic policy evaluation and persistence."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.config import LLMProvider, Settings
from src.core.exceptions import (
    DatabasePersistenceError,
    ResourceNotFoundError,
    ValidationDomainError,
)
from src.core.logging import get_logger
from src.db.models import CallORM, ViolationORM
from src.evaluation.deterministic import (
    DeterministicEvaluationStatus,
    DeterministicRuleEngine,
)
from src.llm.schemas import LLMProviderFailureKind
from src.models.domain import (
    CallMetadata,
    EvaluationResult,
    NormalizedConversation,
    NormalizedTurn,
    ViolationFinding,
)
from src.models.enums import (
    CallProcessingStatus,
    DetectionMethod,
    LLMStatus,
    Severity,
    Speaker,
    Verdict,
    VerificationStatus,
    ViolationCategory,
)
from src.models.evaluation import (
    AuditLogItem,
    CallAuditLogsResponse,
    CallFindingsResponse,
    DeterministicEvaluationResponse,
)
from src.policies.loader import PolicyBundleLoader
from src.repositories.call_repository import CallRepository
from src.scoring.risk_scorer import RiskScorer

logger = get_logger(__name__)


def _build_normalized_from_orm(call_record: CallORM) -> NormalizedConversation:
    """Reconstruct canonical NormalizedConversation from persisted turns."""
    if not call_record.turns:
        raise ValidationDomainError(
            f"Call '{call_record.call_id}' has no persisted conversation turns."
        )
    turns = [
        NormalizedTurn(
            turn_index=t.turn_index,
            speaker=Speaker(t.speaker),
            raw_text=t.raw_text,
            normalized_text=t.normalized_text,
            redacted_text=t.redacted_text,
            start_ms=t.start_ms,
            end_ms=t.end_ms,
        )
        for t in call_record.turns
    ]
    return NormalizedConversation(
        call_id=call_record.call_id,
        content_hash=call_record.content_hash,
        metadata=CallMetadata.model_validate(call_record.metadata_json),
        turns=turns,
    )


def _build_evaluation_notes(det_status: DeterministicEvaluationStatus) -> str:
    if det_status == DeterministicEvaluationStatus.VIOLATIONS_CONFIRMED:
        return (
            "Confirmed deterministic policy violation(s) detected on redacted transcript; "
            "semantic LLM evaluation skipped in Phase 3."
        )
    if det_status == DeterministicEvaluationStatus.POTENTIAL_VIOLATIONS_REVIEW_REQUIRED:
        return (
            "Ambiguous/potential deterministic rule match requires human review; "
            "semantic LLM evaluation skipped in Phase 3."
        )
    return (
        "No deterministic policy violations detected; semantic LLM evaluation was skipped, "
        "so full conversational compliance is not proven (REVIEW_REQUIRED)."
    )


def _orm_to_violation_finding(row: ViolationORM) -> ViolationFinding:
    return ViolationFinding(
        finding_id=row.id,
        call_id=row.call_id,
        policy_id=row.policy_id,
        policy_version=row.policy_version,
        category=ViolationCategory(row.category),
        severity=Severity(row.severity),
        turn_index=row.turn_index,
        speaker=Speaker(row.speaker),
        evidence_quote=row.evidence_quote,
        evidence_char_start=row.evidence_char_start,
        evidence_char_end=row.evidence_char_end,
        explanation=row.explanation,
        detection_method=DetectionMethod(row.detection_method),
        verification_status=VerificationStatus(row.verification_status),
        confidence=float(row.confidence),
        detected_at=row.detected_at,
    )


class DeterministicEvaluationService:
    """Runs deterministic policy evaluation on ingested calls and persists findings."""

    def __init__(self, session: Session, settings: Settings) -> None:
        self.repo = CallRepository(session)
        self.settings = settings
        self.engine = DeterministicRuleEngine()
        self.scorer = RiskScorer()

    def evaluate_call(self, call_id: str) -> DeterministicEvaluationResponse:
        """Load bundle, evaluate redacted transcript deterministically, and persist."""
        bundle, checksum = PolicyBundleLoader.load(self.settings.policy_bundle_path)
        call_record = self.repo.get_by_call_id(call_id, include_turns=True)
        if call_record is None:
            raise ResourceNotFoundError(
                f"Call '{call_id}' was not found.",
                details={"call_id": call_id},
            )

        normalized = _build_normalized_from_orm(call_record)
        det_output = self.engine.evaluate(normalized, bundle)
        breakdown = self.scorer.score(det_output.findings)
        llm_status = LLMStatus.SKIPPED
        verdict = self.scorer.derive_verdict(det_output.findings, llm_status=llm_status)
        evaluated_at = datetime.now(timezone.utc)
        notes = _build_evaluation_notes(det_output.deterministic_status)

        evaluation = EvaluationResult(
            call_id=call_record.call_id,
            verdict=verdict,
            risk_score=breakdown.total_score,
            status=CallProcessingStatus.COMPLETED,
            evaluation_mode=self.settings.evaluation_mode,
            llm_provider=self.settings.llm_provider,
            llm_status=llm_status,
            policy_bundle_version=bundle.version,
            findings=det_output.findings,
            evaluated_at=evaluated_at,
            notes=notes,
        )

        violation_orms = [
            ViolationORM(
                id=f.finding_id,
                call_id=f.call_id,
                policy_id=f.policy_id,
                policy_version=f.policy_version,
                category=f.category.value,
                severity=f.severity.value,
                turn_index=f.turn_index,
                speaker=f.speaker.value,
                evidence_quote=f.evidence_quote,
                evidence_char_start=f.evidence_char_start,
                evidence_char_end=f.evidence_char_end,
                explanation=f.explanation,
                detection_method=f.detection_method.value,
                verification_status=f.verification_status.value,
                confidence=Decimal(f"{f.confidence:.3f}"),
                detected_at=f.detected_at,
            )
            for f in evaluation.findings
        ]

        try:
            self.repo.save_deterministic_evaluation(
                call=call_record,
                verdict=evaluation.verdict.value,
                risk_score=Decimal(f"{evaluation.risk_score:.2f}"),
                llm_status=evaluation.llm_status.value,
                policy_bundle_version=bundle.version,
                deterministic_status=det_output.deterministic_status.value,
                evaluation_notes=notes,
                evaluated_at=evaluated_at,
                findings=violation_orms,
            )
        except SQLAlchemyError as exc:
            logger.error(
                "Database transaction failed during deterministic evaluation",
                extra={"call_id": call_id, "error_type": type(exc).__name__},
            )
            raise DatabasePersistenceError(
                "Failed to persist deterministic evaluation results.",
                details={"call_id": call_id},
            ) from exc

        confirmed_count = sum(
            1
            for f in evaluation.findings
            if f.verification_status == VerificationStatus.VERIFIED
        )
        review_count = sum(
            1
            for f in evaluation.findings
            if f.verification_status == VerificationStatus.UNVERIFIED_NEEDS_REVIEW
        )

        logger.info(
            "Deterministic evaluation completed",
            extra={
                "call_id": call_id,
                "policy_bundle_version": bundle.version,
                "deterministic_status": det_output.deterministic_status.value,
                "verdict": evaluation.verdict.value,
                "risk_score": evaluation.risk_score,
                "confirmed_count": confirmed_count,
                "review_required_count": review_count,
            },
        )

        return DeterministicEvaluationResponse(
            evaluation=evaluation,
            deterministic_status=det_output.deterministic_status,
            policy_bundle_id=bundle.bundle_id,
            policy_bundle_checksum=checksum,
            evaluated_rules_count=det_output.evaluated_rules_count,
            matched_rules_count=det_output.matched_rules_count,
            suppressed_context_matches=det_output.suppressed_context_matches,
            confirmed_count=confirmed_count,
            review_required_count=review_count,
            risk_breakdown=breakdown,
        )

    def get_call_findings(self, call_id: str) -> CallFindingsResponse:
        """Retrieve persisted evaluation summary and active findings for a call."""
        call_record = self.repo.get_by_call_id(call_id, include_findings=True)
        if call_record is None:
            raise ResourceNotFoundError(
                f"Call '{call_id}' was not found.",
                details={"call_id": call_id},
            )

        active_rows = [row for row in call_record.findings if row.is_active]
        converted = [_orm_to_violation_finding(row) for row in active_rows]
        accepted_findings = [
            f
            for f in converted
            if f.verification_status != VerificationStatus.REJECTED_HALLUCINATION
        ]
        rejected_findings = [
            f
            for f in converted
            if f.verification_status == VerificationStatus.REJECTED_HALLUCINATION
        ]

        return CallFindingsResponse(
            call_id=call_record.call_id,
            status=CallProcessingStatus(call_record.status),
            verdict=Verdict(call_record.verdict) if call_record.verdict else None,
            deterministic_status=(
                DeterministicEvaluationStatus(call_record.deterministic_status)
                if call_record.deterministic_status
                else None
            ),
            risk_score=(
                float(call_record.risk_score)
                if call_record.risk_score is not None
                else None
            ),
            llm_provider=(
                LLMProvider(call_record.llm_provider)
                if call_record.llm_provider
                else None
            ),
            llm_model=call_record.llm_model,
            is_mock_llm=call_record.is_mock_llm,
            llm_status=(
                LLMStatus(call_record.llm_status) if call_record.llm_status else None
            ),
            llm_failure_kind=(
                LLMProviderFailureKind(call_record.llm_failure_kind)
                if call_record.llm_failure_kind
                else None
            ),
            llm_failure_reason=call_record.llm_failure_reason,
            policy_bundle_version=call_record.policy_bundle_version,
            evaluated_at=call_record.completed_at,
            notes=call_record.evaluation_notes,
            findings=accepted_findings,
            rejected_findings=rejected_findings,
        )

    def get_audit_logs(self, call_id: str) -> CallAuditLogsResponse:
        """Retrieve chronological append-only audit logs for a call."""
        call_record = self.repo.get_by_call_id(call_id, include_audit_logs=True)
        if call_record is None:
            raise ResourceNotFoundError(
                f"Call '{call_id}' was not found.",
                details={"call_id": call_id},
            )

        entries = [
            AuditLogItem(
                id=row.id,
                call_id=row.call_id,
                evaluation_run_id=row.evaluation_run_id,
                stage=row.stage,
                event_type=row.event_type,
                actor=row.actor,
                details=row.details_json,
                created_at=row.created_at,
            )
            for row in call_record.audit_logs
        ]
        return CallAuditLogsResponse(call_id=call_record.call_id, entries=entries)
