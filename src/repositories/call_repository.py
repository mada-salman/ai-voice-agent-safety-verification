"""Repository layer for transaction-safe call persistence, findings, and audit logs."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from uuid import uuid4

from sqlalchemy import select, update
from sqlalchemy.orm import Session, selectinload

from src.db.models import (
    AuditLogORM,
    CallORM,
    ConversationTurnORM,
    PIIRedactionORM,
    ViolationORM,
)
from src.models.enums import CallProcessingStatus


class CallRepository:
    """Data access methods for ingested calls, turns, redactions, findings, and audit logs."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get_by_call_id(
        self,
        call_id: str,
        *,
        include_turns: bool = False,
        include_redactions: bool = False,
        include_findings: bool = False,
        include_audit_logs: bool = False,
    ) -> CallORM | None:
        """Fetch a call record by primary call_id with optional eager relationships."""
        stmt = select(CallORM).where(CallORM.call_id == call_id)
        if include_turns:
            stmt = stmt.options(selectinload(CallORM.turns))
        if include_redactions:
            stmt = stmt.options(selectinload(CallORM.redactions))
        if include_findings:
            stmt = stmt.options(selectinload(CallORM.findings))
        if include_audit_logs:
            stmt = stmt.options(selectinload(CallORM.audit_logs))
        return self.session.execute(stmt).scalar_one_or_none()

    def get_by_idempotency_key(self, idempotency_key: str) -> CallORM | None:
        """Fetch a call record by unique idempotency key."""
        stmt = select(CallORM).where(CallORM.idempotency_key == idempotency_key)
        return self.session.execute(stmt).scalar_one_or_none()

    def list_by_content_hash(self, content_hash: str) -> list[CallORM]:
        """Fetch all call records matching a canonical content hash."""
        stmt = select(CallORM).where(CallORM.content_hash == content_hash)
        return list(self.session.execute(stmt).scalars().all())

    def create_call_bundle(
        self,
        *,
        call: CallORM,
        turns: list[ConversationTurnORM],
        redactions: list[PIIRedactionORM],
    ) -> CallORM:
        """Persist call, turns, and redactions atomically inside one transaction."""
        try:
            self.session.add(call)
            self.session.flush()

            if turns:
                self.session.add_all(turns)
            if redactions:
                self.session.add_all(redactions)

            self.session.commit()
            self.session.refresh(call)
            return call
        except Exception:
            self.session.rollback()
            raise

    def save_deterministic_evaluation(
        self,
        *,
        call: CallORM,
        verdict: str,
        risk_score: Decimal,
        llm_status: str,
        policy_bundle_version: str,
        deterministic_status: str,
        evaluation_notes: str | None,
        evaluated_at: datetime,
        findings: list[ViolationORM],
    ) -> CallORM:
        """Persist deterministic evaluation status and preserve prior findings/audit history."""
        run_id = uuid4()
        try:
            self.session.execute(
                update(ViolationORM)
                .where(
                    ViolationORM.call_id == call.call_id,
                    ViolationORM.is_active.is_(True),
                )
                .values(is_active=False)
            )
            for row in findings:
                row.evaluation_run_id = run_id
                row.is_active = True
            if findings:
                self.session.add_all(findings)

            call.status = CallProcessingStatus.COMPLETED.value
            call.verdict = verdict
            call.risk_score = risk_score
            call.llm_status = llm_status
            call.policy_bundle_version = policy_bundle_version
            call.deterministic_status = deterministic_status
            call.evaluation_notes = evaluation_notes
            call.completed_at = evaluated_at
            call.updated_at = evaluated_at

            self.session.add(
                AuditLogORM(
                    call_id=call.call_id,
                    evaluation_run_id=run_id,
                    stage="DETERMINISTIC",
                    event_type="DETERMINISTIC_EVALUATION_COMPLETED",
                    actor="system:deterministic",
                    details_json={
                        "policy_bundle_version": policy_bundle_version,
                        "deterministic_status": deterministic_status,
                        "verdict": verdict,
                        "risk_score": float(risk_score),
                        "finding_count": len(findings),
                    },
                    created_at=evaluated_at,
                )
            )

            self.session.flush()
            self.session.commit()
            self.session.refresh(call)
            return call
        except Exception:
            self.session.rollback()
            raise

    def save_hybrid_evaluation(
        self,
        *,
        call: CallORM,
        evaluation_run_id: object,
        verdict: str,
        risk_score: Decimal,
        llm_provider: str,
        llm_model: str,
        is_mock_llm: bool,
        llm_status: str,
        llm_failure_kind: str | None,
        llm_failure_reason: str | None,
        policy_bundle_version: str,
        deterministic_status: str,
        evaluation_notes: str | None,
        evaluated_at: datetime,
        findings: list[ViolationORM],
        audit_entries: list[AuditLogORM],
    ) -> CallORM:
        """Persist hybrid evaluation, preserving prior findings and appending audit logs."""
        try:
            self.session.execute(
                update(ViolationORM)
                .where(
                    ViolationORM.call_id == call.call_id,
                    ViolationORM.is_active.is_(True),
                )
                .values(is_active=False)
            )
            if findings:
                self.session.add_all(findings)
            if audit_entries:
                self.session.add_all(audit_entries)

            call.status = CallProcessingStatus.COMPLETED.value
            call.verdict = verdict
            call.risk_score = risk_score
            call.llm_provider = llm_provider
            call.llm_model = llm_model
            call.is_mock_llm = is_mock_llm
            call.llm_status = llm_status
            call.llm_failure_kind = llm_failure_kind
            call.llm_failure_reason = llm_failure_reason
            call.policy_bundle_version = policy_bundle_version
            call.deterministic_status = deterministic_status
            call.evaluation_notes = evaluation_notes
            call.completed_at = evaluated_at
            call.updated_at = evaluated_at

            self.session.flush()
            self.session.commit()
            self.session.refresh(call)
            return call
        except Exception:
            self.session.rollback()
            raise
