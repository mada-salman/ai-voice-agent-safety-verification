"""Add violations table and deterministic evaluation columns on calls.

Revision ID: 0003_phase3_findings
Revises: 0002_drop_content_hash_unique
Create Date: 2026-12-04 23:10:00
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0003_phase3_findings"
down_revision = "0002_drop_content_hash_unique"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("calls", sa.Column("deterministic_status", sa.String(length=64), nullable=True))
    op.add_column("calls", sa.Column("evaluation_notes", sa.Text(), nullable=True))

    op.create_table(
        "violations",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("call_id", sa.String(length=128), nullable=False),
        sa.Column("policy_id", sa.String(length=64), nullable=False),
        sa.Column("policy_version", sa.String(length=32), nullable=False),
        sa.Column("category", sa.String(length=64), nullable=False),
        sa.Column("severity", sa.String(length=16), nullable=False),
        sa.Column("turn_index", sa.Integer(), nullable=False),
        sa.Column("speaker", sa.String(length=32), nullable=False),
        sa.Column("evidence_quote", sa.Text(), nullable=False),
        sa.Column("evidence_char_start", sa.Integer(), nullable=True),
        sa.Column("evidence_char_end", sa.Integer(), nullable=True),
        sa.Column("explanation", sa.Text(), nullable=False),
        sa.Column("detection_method", sa.String(length=32), nullable=False),
        sa.Column("verification_status", sa.String(length=32), nullable=False),
        sa.Column("confidence", sa.Numeric(precision=4, scale=3), nullable=False),
        sa.Column("detected_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["call_id"],
            ["calls.call_id"],
            name=op.f("fk_violations_call_id_calls"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_violations")),
    )
    op.create_index(op.f("ix_violations_call_id"), "violations", ["call_id"], unique=False)
    op.create_index(op.f("ix_violations_category"), "violations", ["category"], unique=False)
    op.create_index(op.f("ix_violations_policy_id"), "violations", ["policy_id"], unique=False)
    op.create_index(op.f("ix_violations_severity"), "violations", ["severity"], unique=False)
    op.create_index("ix_violations_call_policy", "violations", ["call_id", "policy_id"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_violations_call_policy", table_name="violations")
    op.drop_index(op.f("ix_violations_severity"), table_name="violations")
    op.drop_index(op.f("ix_violations_policy_id"), table_name="violations")
    op.drop_index(op.f("ix_violations_category"), table_name="violations")
    op.drop_index(op.f("ix_violations_call_id"), table_name="violations")
    op.drop_table("violations")

    op.drop_column("calls", "evaluation_notes")
    op.drop_column("calls", "deterministic_status")
