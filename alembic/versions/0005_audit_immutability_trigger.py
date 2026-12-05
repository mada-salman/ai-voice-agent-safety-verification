"""Enforce database-level append-only immutability on audit_logs.

Revision ID: 0005_audit_immutability_trigger
Revises: 0004_phase4_hybrid_audit
Create Date: 2026-12-05 23:22:00
"""

from __future__ import annotations

from alembic import op

revision = "0005_audit_immutability_trigger"
down_revision = "0004_phase4_hybrid_audit"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    dialect = bind.dialect.name

    if dialect == "postgresql":
        op.execute("REVOKE UPDATE, DELETE ON TABLE audit_logs FROM PUBLIC;")
        op.execute(
            """
            CREATE OR REPLACE FUNCTION prevent_audit_log_mutation()
            RETURNS TRIGGER AS $$
            BEGIN
                RAISE EXCEPTION 'audit_logs records are append-only and cannot be modified or deleted';
            END;
            $$ LANGUAGE plpgsql;
            """
        )
        op.execute(
            """
            CREATE TRIGGER trg_audit_logs_append_only
            BEFORE UPDATE OR DELETE ON audit_logs
            FOR EACH ROW
            EXECUTE FUNCTION prevent_audit_log_mutation();
            """
        )
    elif dialect == "sqlite":
        op.execute(
            """
            CREATE TRIGGER IF NOT EXISTS trg_audit_logs_prevent_update
            BEFORE UPDATE ON audit_logs
            FOR EACH ROW
            BEGIN
                SELECT RAISE(ABORT, 'audit_logs records are append-only and cannot be updated');
            END;
            """
        )
        op.execute(
            """
            CREATE TRIGGER IF NOT EXISTS trg_audit_logs_prevent_delete
            BEFORE DELETE ON audit_logs
            FOR EACH ROW
            BEGIN
                SELECT RAISE(ABORT, 'audit_logs records are append-only and cannot be deleted');
            END;
            """
        )


def downgrade() -> None:
    bind = op.get_bind()
    dialect = bind.dialect.name

    if dialect == "postgresql":
        op.execute("DROP TRIGGER IF EXISTS trg_audit_logs_append_only ON audit_logs;")
        op.execute("DROP FUNCTION IF EXISTS prevent_audit_log_mutation();")
    elif dialect == "sqlite":
        op.execute("DROP TRIGGER IF EXISTS trg_audit_logs_prevent_update;")
        op.execute("DROP TRIGGER IF EXISTS trg_audit_logs_prevent_delete;")
