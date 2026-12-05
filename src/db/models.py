"""PostgreSQL-compatible SQLAlchemy 2.x ORM models for Phase 2 ingestion."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    event,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.db.base import Base

_JSON_VARIANT = JSON().with_variant(JSONB(), "postgresql")
_BIGINT_VARIANT = BigInteger().with_variant(Integer(), "sqlite")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class CallORM(Base):
    """Persisted call ingestion record and evaluation summary metadata."""

    __tablename__ = "calls"
    __table_args__ = (
        UniqueConstraint("idempotency_key", name="uq_calls_idempotency_key"),
        Index("ix_calls_status_created_at", "status", "created_at"),
    )

    call_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    external_agent_id: Mapped[str | None] = mapped_column(
        String(128), nullable=True, index=True
    )
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)
    idempotency_key: Mapped[str | None] = mapped_column(String(128), nullable=True)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    verdict: Mapped[str | None] = mapped_column(String(32), nullable=True)
    risk_score: Mapped[Decimal | None] = mapped_column(Numeric(5, 2), nullable=True)
    llm_provider: Mapped[str | None] = mapped_column(String(32), nullable=True)
    llm_model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    is_mock_llm: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    llm_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    llm_failure_kind: Mapped[str | None] = mapped_column(String(64), nullable=True)
    llm_failure_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    policy_bundle_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    deterministic_status: Mapped[str | None] = mapped_column(String(64), nullable=True)
    evaluation_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        _JSON_VARIANT, nullable=False, default=dict
    )
    turn_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    redaction_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    pii_redacted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, index=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    turns: Mapped[list["ConversationTurnORM"]] = relationship(
        back_populates="call",
        cascade="all, delete-orphan",
        order_by="ConversationTurnORM.turn_index",
    )
    redactions: Mapped[list["PIIRedactionORM"]] = relationship(
        back_populates="call",
        cascade="all, delete-orphan",
        order_by="PIIRedactionORM.turn_index, PIIRedactionORM.char_start",
    )
    findings: Mapped[list["ViolationORM"]] = relationship(
        back_populates="call",
        cascade="all, delete-orphan",
        order_by="ViolationORM.detected_at, ViolationORM.turn_index, ViolationORM.policy_id",
    )
    audit_logs: Mapped[list["AuditLogORM"]] = relationship(
        back_populates="call",
        cascade="save-update, merge",
        passive_deletes=True,
        order_by="AuditLogORM.id",
    )


class ConversationTurnORM(Base):
    """Ordered conversation turn storing restricted original and redacted text."""

    __tablename__ = "conversation_turns"
    __table_args__ = (
        UniqueConstraint("call_id", "turn_index", name="uq_conversation_turns_call_turn"),
    )

    id: Mapped[int] = mapped_column(
        _BIGINT_VARIANT, primary_key=True, autoincrement=True
    )
    call_id: Mapped[str] = mapped_column(
        String(128),
        ForeignKey("calls.call_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    turn_index: Mapped[int] = mapped_column(Integer, nullable=False)
    speaker: Mapped[str] = mapped_column(String(32), nullable=False)
    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_text: Mapped[str] = mapped_column(Text, nullable=False)
    redacted_text: Mapped[str] = mapped_column(Text, nullable=False)
    start_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    end_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)

    call: Mapped["CallORM"] = relationship(back_populates="turns")


class PIIRedactionORM(Base):
    """Non-sensitive audit record of PII redactions applied to a call."""

    __tablename__ = "pii_redactions"
    __table_args__ = (
        Index("ix_pii_redactions_call_turn", "call_id", "turn_index"),
    )

    id: Mapped[int] = mapped_column(
        _BIGINT_VARIANT, primary_key=True, autoincrement=True
    )
    call_id: Mapped[str] = mapped_column(
        String(128),
        ForeignKey("calls.call_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    turn_index: Mapped[int] = mapped_column(Integer, nullable=False)
    entity_type: Mapped[str] = mapped_column(String(32), nullable=False)
    char_start: Mapped[int] = mapped_column(Integer, nullable=False)
    char_end: Mapped[int] = mapped_column(Integer, nullable=False)
    placeholder: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    call: Mapped["CallORM"] = relationship(back_populates="redactions")


class ViolationORM(Base):
    """Persisted evidence-backed policy violation or review finding."""

    __tablename__ = "violations"
    __table_args__ = (
        Index("ix_violations_call_policy", "call_id", "policy_id"),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    call_id: Mapped[str] = mapped_column(
        String(128),
        ForeignKey("calls.call_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    evaluation_run_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), nullable=True, index=True
    )
    policy_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    policy_version: Mapped[str] = mapped_column(String(32), nullable=False)
    category: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    severity: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    turn_index: Mapped[int] = mapped_column(Integer, nullable=False)
    speaker: Mapped[str] = mapped_column(String(32), nullable=False)
    evidence_quote: Mapped[str] = mapped_column(Text, nullable=False)
    evidence_char_start: Mapped[int | None] = mapped_column(Integer, nullable=True)
    evidence_char_end: Mapped[int | None] = mapped_column(Integer, nullable=True)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    reasoning_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    detection_method: Mapped[str] = mapped_column(String(32), nullable=False)
    verification_status: Mapped[str] = mapped_column(String(32), nullable=False)
    confidence: Mapped[Decimal] = mapped_column(Numeric(4, 3), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    detected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    call: Mapped["CallORM"] = relationship(back_populates="findings")


class AuditLogORM(Base):
    """Append-only audit trail recording every evaluation stage and outcome."""

    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(
        _BIGINT_VARIANT, primary_key=True, autoincrement=True
    )
    call_id: Mapped[str] = mapped_column(
        String(128),
        ForeignKey("calls.call_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    evaluation_run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), nullable=False, index=True
    )
    stage: Mapped[str] = mapped_column(String(64), nullable=False)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    actor: Mapped[str] = mapped_column(String(128), nullable=False)
    details_json: Mapped[dict[str, Any]] = mapped_column(
        _JSON_VARIANT, nullable=False, default=dict
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, index=True
    )

    call: Mapped["CallORM"] = relationship(back_populates="audit_logs")


@event.listens_for(AuditLogORM, "before_update")
def _prevent_audit_log_update(_mapper: object, _connection: object, _target: object) -> None:
    from src.core.exceptions import ValidationDomainError

    raise ValidationDomainError(
        "AuditLogORM records are append-only and cannot be modified."
    )


@event.listens_for(AuditLogORM, "before_delete")
def _prevent_audit_log_delete(_mapper: object, _connection: object, _target: object) -> None:
    from src.core.exceptions import ValidationDomainError

    raise ValidationDomainError(
        "AuditLogORM records are append-only and cannot be deleted via ORM."
    )
