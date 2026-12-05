"""Create Phase 2 call ingestion, conversation turns, and PII redaction tables.

Revision ID: 0001_phase2_ingestion
Revises:
Create Date: 2026-12-04 22:57:00
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0001_phase2_ingestion"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    json_type = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")
    bigint_type = sa.BigInteger().with_variant(sa.Integer(), "sqlite")

    op.create_table(
        "calls",
        sa.Column("call_id", sa.String(length=128), nullable=False),
        sa.Column("external_agent_id", sa.String(length=128), nullable=True),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.Column("idempotency_key", sa.String(length=128), nullable=True),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("verdict", sa.String(length=32), nullable=True),
        sa.Column("risk_score", sa.Numeric(precision=5, scale=2), nullable=True),
        sa.Column("llm_status", sa.String(length=32), nullable=True),
        sa.Column("policy_bundle_version", sa.String(length=32), nullable=True),
        sa.Column("metadata_json", json_type, nullable=False),
        sa.Column("turn_count", sa.Integer(), nullable=False),
        sa.Column("redaction_count", sa.Integer(), nullable=False),
        sa.Column("pii_redacted", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("call_id", name=op.f("pk_calls")),
        sa.UniqueConstraint("content_hash", name="uq_calls_content_hash"),
        sa.UniqueConstraint("idempotency_key", name="uq_calls_idempotency_key"),
    )
    op.create_index(op.f("ix_calls_created_at"), "calls", ["created_at"], unique=False)
    op.create_index(op.f("ix_calls_external_agent_id"), "calls", ["external_agent_id"], unique=False)
    op.create_index(op.f("ix_calls_status"), "calls", ["status"], unique=False)
    op.create_index("ix_calls_status_created_at", "calls", ["status", "created_at"], unique=False)

    op.create_table(
        "conversation_turns",
        sa.Column("id", bigint_type, autoincrement=True, nullable=False),
        sa.Column("call_id", sa.String(length=128), nullable=False),
        sa.Column("turn_index", sa.Integer(), nullable=False),
        sa.Column("speaker", sa.String(length=32), nullable=False),
        sa.Column("raw_text", sa.Text(), nullable=False),
        sa.Column("normalized_text", sa.Text(), nullable=False),
        sa.Column("redacted_text", sa.Text(), nullable=False),
        sa.Column("start_ms", sa.Integer(), nullable=True),
        sa.Column("end_ms", sa.Integer(), nullable=True),
        sa.ForeignKeyConstraint(
            ["call_id"],
            ["calls.call_id"],
            name=op.f("fk_conversation_turns_call_id_calls"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_conversation_turns")),
        sa.UniqueConstraint("call_id", "turn_index", name="uq_conversation_turns_call_turn"),
    )
    op.create_index(
        op.f("ix_conversation_turns_call_id"),
        "conversation_turns",
        ["call_id"],
        unique=False,
    )

    op.create_table(
        "pii_redactions",
        sa.Column("id", bigint_type, autoincrement=True, nullable=False),
        sa.Column("call_id", sa.String(length=128), nullable=False),
        sa.Column("turn_index", sa.Integer(), nullable=False),
        sa.Column("entity_type", sa.String(length=32), nullable=False),
        sa.Column("char_start", sa.Integer(), nullable=False),
        sa.Column("char_end", sa.Integer(), nullable=False),
        sa.Column("placeholder", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["call_id"],
            ["calls.call_id"],
            name=op.f("fk_pii_redactions_call_id_calls"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_pii_redactions")),
    )
    op.create_index(op.f("ix_pii_redactions_call_id"), "pii_redactions", ["call_id"], unique=False)
    op.create_index("ix_pii_redactions_call_turn", "pii_redactions", ["call_id", "turn_index"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_pii_redactions_call_turn", table_name="pii_redactions")
    op.drop_index(op.f("ix_pii_redactions_call_id"), table_name="pii_redactions")
    op.drop_table("pii_redactions")

    op.drop_index(op.f("ix_conversation_turns_call_id"), table_name="conversation_turns")
    op.drop_table("conversation_turns")

    op.drop_index("ix_calls_status_created_at", table_name="calls")
    op.drop_index(op.f("ix_calls_status"), table_name="calls")
    op.drop_index(op.f("ix_calls_external_agent_id"), table_name="calls")
    op.drop_index(op.f("ix_calls_created_at"), table_name="calls")
    op.drop_table("calls")
