"""Add LLM attribution, finding history flags, and append-only audit_logs table.

Revision ID: 0004_phase4_hybrid_audit
Revises: 0003_phase3_findings
Create Date: 2026-12-04 23:18:00
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0004_phase4_hybrid_audit"
down_revision = "0003_phase3_findings"
branch_labels = None
depends_on = None


def upgrade() -> None:
    json_type = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")
    bigint_type = sa.BigInteger().with_variant(sa.Integer(), "sqlite")

    op.add_column("calls", sa.Column("llm_provider", sa.String(length=32), nullable=True))
    op.add_column("calls", sa.Column("llm_model", sa.String(length=128), nullable=True))
    op.add_column("calls", sa.Column("is_mock_llm", sa.Boolean(), nullable=True))
    op.add_column("calls", sa.Column("llm_failure_kind", sa.String(length=64), nullable=True))
    op.add_column("calls", sa.Column("llm_failure_reason", sa.Text(), nullable=True))

    op.add_column("violations", sa.Column("evaluation_run_id", sa.Uuid(), nullable=True))
    op.add_column("violations", sa.Column("reasoning_summary", sa.Text(), nullable=True))
    op.add_column(
        "violations",
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
    )
    op.create_index(
        op.f("ix_violations_evaluation_run_id"),
        "violations",
        ["evaluation_run_id"],
        unique=False,
    )

    op.create_table(
        "audit_logs",
        sa.Column("id", bigint_type, autoincrement=True, nullable=False),
        sa.Column("call_id", sa.String(length=128), nullable=False),
        sa.Column("evaluation_run_id", sa.Uuid(), nullable=False),
        sa.Column("stage", sa.String(length=64), nullable=False),
        sa.Column("event_type", sa.String(length=64), nullable=False),
        sa.Column("actor", sa.String(length=128), nullable=False),
        sa.Column("details_json", json_type, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["call_id"],
            ["calls.call_id"],
            name=op.f("fk_audit_logs_call_id_calls"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_audit_logs")),
    )
    op.create_index(op.f("ix_audit_logs_call_id"), "audit_logs", ["call_id"], unique=False)
    op.create_index(op.f("ix_audit_logs_created_at"), "audit_logs", ["created_at"], unique=False)
    op.create_index(
        op.f("ix_audit_logs_evaluation_run_id"),
        "audit_logs",
        ["evaluation_run_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(op.f("ix_audit_logs_evaluation_run_id"), table_name="audit_logs")
    op.drop_index(op.f("ix_audit_logs_created_at"), table_name="audit_logs")
    op.drop_index(op.f("ix_audit_logs_call_id"), table_name="audit_logs")
    op.drop_table("audit_logs")

    op.drop_index(op.f("ix_violations_evaluation_run_id"), table_name="violations")
    op.drop_column("violations", "is_active")
    op.drop_column("violations", "reasoning_summary")
    op.drop_column("violations", "evaluation_run_id")

    op.drop_column("calls", "llm_failure_reason")
    op.drop_column("calls", "llm_failure_kind")
    op.drop_column("calls", "is_mock_llm")
    op.drop_column("calls", "llm_model")
    op.drop_column("calls", "llm_provider")
