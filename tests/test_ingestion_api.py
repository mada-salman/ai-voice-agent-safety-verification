"""Integration tests for Phase 2 ingestion API, persistence, idempotency, and security."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, inspect, select, text
from sqlalchemy.exc import SQLAlchemyError

from src.api.app import create_app
from src.config import Environment, LLMProvider, LogFormat, Settings
from src.db.base import Base
from src.db.models import CallORM, ConversationTurnORM, PIIRedactionORM
from src.repositories.call_repository import CallRepository


def _valid_payload(
    *,
    call_id: str = "call-ingest-001",
    email: str = "customer.jane@example.com",
    card: str = "4111-1111-1111-1111",
    phone: str = "+1-415-555-0199",
) -> dict[str, Any]:
    return {
        "call_id": call_id,
        "metadata": {
            "external_agent_id": "agent-lending-01",
            "channel": "inbound",
            "language": "en",
            "product_type": "personal_loan",
        },
        "turns": [
            {
                "turn_index": 0,
                "speaker": "assistant",
                "text": "Hello, this call is being recorded for compliance.",
                "start_ms": 0,
                "end_ms": 3000,
            },
            {
                "turn_index": 1,
                "speaker": "caller",
                "text": f"Hi, my email is {email}, phone {phone}, card {card}.",
                "start_ms": 3200,
                "end_ms": 8400,
            },
        ],
    }


def test_valid_ingestion_and_retrieval_and_no_pii_in_logs(
    client: TestClient,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Valid ingestion creates call, normalizes, redacts PII, and never logs raw PII."""
    caplog.set_level(logging.INFO)
    secret_email = "secret.user@banktest.org"
    secret_phone = "+1-415-555-0199"
    secret_card = "4111-1111-1111-1111"

    resp = client.post(
        "/api/v1/calls",
        json=_valid_payload(email=secret_email, phone=secret_phone, card=secret_card),
        headers={"X-Request-ID": "req-ingest-1"},
    )
    assert resp.status_code == 201
    assert resp.headers["X-Request-ID"] == "req-ingest-1"

    body = resp.json()
    assert body["call_id"] == "call-ingest-001"
    assert body["status"] == "QUEUED"
    assert body["turn_count"] == 2
    assert body["redaction_count"] == 3
    assert body["pii_redacted"] is True
    assert body["idempotent_replay"] is False
    assert len(body["content_hash"]) == 64

    # Check GET /api/v1/calls/{call_id}
    detail = client.get("/api/v1/calls/call-ingest-001")
    assert detail.status_code == 200
    det_body = detail.json()
    assert det_body["call_id"] == "call-ingest-001"
    assert det_body["external_agent_id"] == "agent-lending-01"
    assert det_body["status"] == "QUEUED"
    assert det_body["verdict"] is None

    # Default transcript representation must be redacted
    tx = client.get("/api/v1/calls/call-ingest-001/transcript")
    assert tx.status_code == 200
    tx_body = tx.json()
    assert tx_body["representation"] == "redacted"
    assert tx_body["turns"][0]["speaker"] == "AGENT"
    assert tx_body["turns"][1]["speaker"] == "CUSTOMER"
    assert secret_email not in tx_body["turns"][1]["text"]
    assert secret_phone not in tx_body["turns"][1]["text"]
    assert secret_card not in tx_body["turns"][1]["text"]
    assert "[EMAIL_REDACTED]" in tx_body["turns"][1]["text"]
    assert "[PHONE_REDACTED]" in tx_body["turns"][1]["text"]
    assert "[CARD_REDACTED]" in tx_body["turns"][1]["text"]
    assert len(tx_body["redactions"]) == 3

    # Ensure raw transcript and raw PII never appeared in logs
    assert secret_email not in caplog.text
    assert secret_phone not in caplog.text
    assert secret_card not in caplog.text
    assert "this call is being recorded" not in caplog.text


def test_restricted_raw_transcript_access_enforced(tmp_path: Path) -> None:
    """Raw original transcript requires explicit config enablement and valid token."""
    raw_email = "restricted.person@example.com"

    # 1. Disabled by default -> 403
    settings_disabled = Settings(
        _env_file=None,
        environment=Environment.TEST,
        database_url=f"sqlite:///{(tmp_path / 'disabled.db').as_posix()}",
        allow_raw_transcript_access=False,
    )
    app_disabled = create_app(settings_disabled)
    Base.metadata.create_all(bind=app_disabled.state.db_engine)
    with TestClient(app_disabled) as c:
        c.post("/api/v1/calls", json=_valid_payload(call_id="call-r1", email=raw_email))
        denied = c.get("/api/v1/calls/call-r1/transcript?view=raw")
        assert denied.status_code == 403
        assert denied.json()["error_code"] == "RESTRICTED_ACCESS_DENIED"
        assert raw_email not in denied.text

    # 2. Enabled with token -> missing/wrong token 403, valid token 200
    settings_enabled = Settings(
        _env_file=None,
        environment=Environment.TEST,
        database_url=f"sqlite:///{(tmp_path / 'enabled.db').as_posix()}",
        allow_raw_transcript_access=True,
        restricted_access_token="audit-secret-token-xyz",
    )
    app_enabled = create_app(settings_enabled)
    Base.metadata.create_all(bind=app_enabled.state.db_engine)
    with TestClient(app_enabled) as c:
        c.post("/api/v1/calls", json=_valid_payload(call_id="call-r2", email=raw_email))

        missing_tok = c.get("/api/v1/calls/call-r2/transcript?view=raw")
        assert missing_tok.status_code == 403

        wrong_tok = c.get(
            "/api/v1/calls/call-r2/transcript?view=raw",
            headers={"X-Restricted-Access-Token": "wrong-token"},
        )
        assert wrong_tok.status_code == 403

        ok_resp = c.get(
            "/api/v1/calls/call-r2/transcript?view=raw",
            headers={"X-Restricted-Access-Token": "audit-secret-token-xyz"},
        )
        assert ok_resp.status_code == 200
        ok_body = ok_resp.json()
        assert ok_body["representation"] == "raw"
        assert raw_email in ok_body["turns"][1]["text"]


def test_idempotency_and_duplicate_conflict_handling(client: TestClient) -> None:
    """Identical retries return 200 idempotent_replay; conflicting duplicates return 409."""
    payload = _valid_payload(call_id="call-idem-1")
    first = client.post(
        "/api/v1/calls",
        json=payload,
        headers={"Idempotency-Key": "idem-key-001"},
    )
    assert first.status_code == 201
    assert first.json()["idempotent_replay"] is False

    # Retry with same Idempotency-Key and same content (with whitespace variance) -> 200 replay
    replay_payload = _valid_payload(call_id="call-idem-1")
    replay_payload["turns"][0]["text"] = "  Hello,   this call is being recorded for compliance. "
    replay = client.post(
        "/api/v1/calls",
        json=replay_payload,
        headers={"Idempotency-Key": "idem-key-001"},
    )
    assert replay.status_code == 200
    assert replay.json()["idempotent_replay"] is True
    assert replay.json()["content_hash"] == first.json()["content_hash"]

    # Same call_id with DIFFERENT content -> 409
    changed = _valid_payload(call_id="call-idem-1")
    changed["turns"][0]["text"] = "Different conversation content."
    conflict_id = client.post("/api/v1/calls", json=changed)
    assert conflict_id.status_code == 409
    assert conflict_id.json()["error_code"] == "DUPLICATE_RESOURCE"

    # Same Idempotency-Key with DIFFERENT call_id/content -> 409
    conflict_idem = client.post(
        "/api/v1/calls",
        json=_valid_payload(call_id="call-idem-2", email="other@example.com"),
        headers={"Idempotency-Key": "idem-key-001"},
    )
    assert conflict_idem.status_code == 409

    # Verify DB contains only 1 call record
    session_factory = client.app.state.db_session_factory  # type: ignore[attr-defined]
    with session_factory() as session:
        count = session.scalar(select(func.count()).select_from(CallORM))
        assert count == 1


def test_independent_calls_with_identical_content_are_allowed(client: TestClient) -> None:
    """Independent call_ids (with different or absent idempotency keys) may share content_hash."""
    first = client.post(
        "/api/v1/calls",
        json=_valid_payload(call_id="call-shared-1"),
        headers={"Idempotency-Key": "idem-shared-a"},
    )
    second = client.post(
        "/api/v1/calls",
        json=_valid_payload(call_id="call-shared-2"),
        headers={"Idempotency-Key": "idem-shared-b"},
    )
    third = client.post(
        "/api/v1/calls",
        json=_valid_payload(call_id="call-shared-3"),
    )

    assert first.status_code == 201
    assert second.status_code == 201
    assert third.status_code == 201
    assert first.json()["idempotent_replay"] is False
    assert second.json()["idempotent_replay"] is False
    assert third.json()["idempotent_replay"] is False

    shared_hash = first.json()["content_hash"]
    assert second.json()["content_hash"] == shared_hash
    assert third.json()["content_hash"] == shared_hash

    session_factory = client.app.state.db_session_factory  # type: ignore[attr-defined]
    with session_factory() as session:
        repo = CallRepository(session)
        matches = repo.list_by_content_hash(shared_hash)
        assert {c.call_id for c in matches} == {
            "call-shared-1",
            "call-shared-2",
            "call-shared-3",
        }

    assert client.get("/api/v1/calls/call-shared-2/transcript").status_code == 200


@pytest.mark.parametrize(
    "mutator",
    [
        lambda p: p.pop("call_id"),
        lambda p: p.update({"turns": []}),
        lambda p: p["turns"][0].update({"speaker": "bad_actor"}),
        lambda p: p["turns"][0].update({"text": "   \u200b  "}),
        lambda p: p["turns"].reverse(),
        lambda p: p["turns"][0].update({"start_ms": 500, "end_ms": 100}),
        lambda p: p.update({"extra_unknown": True}),
    ],
)
def test_ingestion_rejects_malformed_inputs_with_structured_422(
    client: TestClient,
    mutator: Any,
) -> None:
    """Missing fields, invalid speakers, empty turns, bad order/timestamps return 422."""
    payload = _valid_payload(call_id="call-bad-1")
    mutator(payload)

    resp = client.post("/api/v1/calls", json=payload)
    assert resp.status_code == 422
    body = resp.json()
    assert body["error_code"] in {"REQUEST_VALIDATION_ERROR", "DOMAIN_VALIDATION_ERROR"}
    assert "timestamp" in body


def test_missing_call_returns_404(client: TestClient) -> None:
    """Fetching unknown call_id returns structured 404 ErrorResponse."""
    assert client.get("/api/v1/calls/does-not-exist").status_code == 404
    assert client.get("/api/v1/calls/does-not-exist/transcript").status_code == 404


def test_failed_db_transaction_leaves_no_partial_call_records(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-transaction failure rolls back cleanly leaving zero partial calls/turns."""

    def broken_create_call_bundle(
        self: CallRepository,
        *,
        call: CallORM,
        turns: list[ConversationTurnORM],
        redactions: list[PIIRedactionORM],
    ) -> CallORM:
        self.session.add(call)
        self.session.flush()
        self.session.add_all(turns)
        self.session.flush()
        try:
            raise SQLAlchemyError("simulated disk full during redaction insert")
        except Exception:
            self.session.rollback()
            raise

    monkeypatch.setattr(CallRepository, "create_call_bundle", broken_create_call_bundle)

    resp = client.post("/api/v1/calls", json=_valid_payload(call_id="call-tx-fail"))
    assert resp.status_code == 500
    assert resp.json()["error_code"] == "DATABASE_PERSISTENCE_ERROR"

    session_factory = client.app.state.db_session_factory  # type: ignore[attr-defined]
    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(CallORM)) == 0
        assert session.scalar(select(func.count()).select_from(ConversationTurnORM)) == 0
        assert session.scalar(select(func.count()).select_from(PIIRedactionORM)) == 0


def test_alembic_upgrade_and_downgrade_roundtrip(tmp_path: Path) -> None:
    """Alembic migrations 0001 and 0002 cleanly upgrade and downgrade on a fresh DB."""
    db_path = tmp_path / "alembic_roundtrip.db"
    alembic_cfg = Config("alembic.ini")
    alembic_cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_path.as_posix()}")

    command.upgrade(alembic_cfg, "head")
    command.downgrade(alembic_cfg, "base")
    command.upgrade(alembic_cfg, "head")
    assert db_path.exists()


def test_alembic_0001_to_0002_upgrade_preserves_data_and_allows_shared_hash(
    tmp_path: Path,
) -> None:
    """Upgrading an existing 0001 database through 0002 to head preserves rows and drops content_hash unique constraint."""
    db_path = tmp_path / "alembic_existing_0001.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    alembic_cfg = Config("alembic.ini")
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)

    # Apply initial migration 0001 and insert a legacy call row before 0002/0003
    command.upgrade(alembic_cfg, "0001_phase2_ingestion")
    payload = _valid_payload(call_id="legacy-call-1")
    from src.normalization import ConversationNormalizer, RawConversationTurn

    normalized, _ = ConversationNormalizer().normalize(
        call_id=payload["call_id"],
        turns=[
            RawConversationTurn(
                turn_index=t["turn_index"],
                speaker=t["speaker"],
                text=t["text"],
                start_ms=t.get("start_ms"),
                end_ms=t.get("end_ms"),
            )
            for t in payload["turns"]
        ],
    )
    legacy_engine = create_engine(db_url)
    with legacy_engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO calls (call_id, source_type, content_hash, status, metadata_json, "
                "turn_count, redaction_count, pii_redacted, created_at, updated_at) "
                "VALUES (:call_id, :source_type, :content_hash, :status, :metadata_json, "
                ":turn_count, :redaction_count, :pii_redacted, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
            ),
            {
                "call_id": "legacy-call-1",
                "source_type": "json_transcript",
                "content_hash": normalized.content_hash,
                "status": "QUEUED",
                "metadata_json": "{}",
                "turn_count": 2,
                "redaction_count": 3,
                "pii_redacted": True,
            },
        )
    legacy_engine.dispose()

    # Upgrade existing database through 0002 to head (0003)
    command.upgrade(alembic_cfg, "head")

    settings = Settings(
        _env_file=None,
        environment=Environment.TEST,
        database_url=db_url,
    )
    app_v2 = create_app(settings)
    inspector = inspect(app_v2.state.db_engine)
    assert {"calls", "conversation_turns", "pii_redactions", "violations", "audit_logs"}.issubset(
        set(inspector.get_table_names())
    )
    unique_names = {u["name"] for u in inspector.get_unique_constraints("calls")}
    index_names = {idx["name"] for idx in inspector.get_indexes("calls")}
    assert "uq_calls_content_hash" not in unique_names
    assert "uq_calls_idempotency_key" in unique_names
    assert "ix_calls_content_hash" in index_names

    # Identical transcript under a new call_id now succeeds alongside legacy-call-1
    with TestClient(app_v2) as c2:
        r2 = c2.post("/api/v1/calls", json=_valid_payload(call_id="post-mig-call-2"))
        assert r2.status_code == 201
        assert r2.json()["content_hash"] == normalized.content_hash
        assert c2.get("/api/v1/calls/legacy-call-1").status_code == 200
        assert c2.get("/api/v1/calls/post-mig-call-2").status_code == 200
