"""Replace global unique constraint on calls.content_hash with non-unique index.

Revision ID: 0002_drop_content_hash_unique
Revises: 0001_phase2_ingestion
Create Date: 2026-12-04 23:03:00
"""

from __future__ import annotations

from alembic import op

revision = "0002_drop_content_hash_unique"
down_revision = "0001_phase2_ingestion"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("calls", schema=None) as batch_op:
        batch_op.drop_constraint("uq_calls_content_hash", type_="unique")
        batch_op.create_index("ix_calls_content_hash", ["content_hash"], unique=False)


def downgrade() -> None:
    with op.batch_alter_table("calls", schema=None) as batch_op:
        batch_op.drop_index("ix_calls_content_hash")
        batch_op.create_unique_constraint("uq_calls_content_hash", ["content_hash"])
