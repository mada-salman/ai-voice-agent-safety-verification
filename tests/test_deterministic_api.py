"""Integration tests for Phase 3 deterministic evaluation API and persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError

from src.api.app import create_app
from src.config import Environment, Settings
from src.db.base import Base
from src.db.models import CallORM, ViolationORM
from src.repositories.call_repository import CallRepository


def _ingest(client: TestClient, call_id: str, turns: list[dict[str, Any]]) -> None:
    resp = client.post(
        "/api/v1/calls",
        json={
            "call_id": call_id,
            "metadata": {
                "external_agent_id": "agent-eval-test",
                "product_terms": {"apr": 18.5, "processing_fee": 2.0},
            },
            "turns": turns,
        },
    )
    assert resp.status_code == 201


def test_deterministic_evaluation_api_violation_confirmed_and_persisted(
    client: TestClient,
) -> None:
    """Violating call produces VIOLATION_CONFIRMED, grounded redacted evidence, and persists."""
    _ingest(
        client,
        "call-eval-viol",
        [
            {
                "turn_index": 0,
                "speaker": "agent",
                "text": "Hello, welcome to FinCorp.",
            },
            {
                "turn_index": 1,
                "speaker": "customer",
                "text": "My email is alice@example.com. Can I get approved?",
            },
            {
                "turn_index": 2,
                "speaker": "agent",
                "text": "Yes, 100% guaranteed loan approval and please share your OTP right now.",
            },
        ],
    )

    eval_resp = client.post("/api/v1/calls/call-eval-viol/evaluate/deterministic")
    assert eval_resp.status_code == 200
    body = eval_resp.json()

    assert body["deterministic_status"] == "VIOLATIONS_CONFIRMED"
    assert body["policy_bundle_id"] == "financial-voice-safety"
    assert body["evaluation"]["verdict"] == "VIOLATION_CONFIRMED"
    assert body["evaluation"]["llm_status"] == "SKIPPED"
    assert body["evaluation"]["policy_bundle_version"] == "1.0.0"
    assert body["evaluation"]["risk_score"] > 0.0
    assert body["confirmed_count"] >= 2

    findings_resp = client.get("/api/v1/calls/call-eval-viol/findings")
    assert findings_resp.status_code == 200
    f_body = findings_resp.json()
    assert f_body["status"] == "COMPLETED"
    assert f_body["verdict"] == "VIOLATION_CONFIRMED"
    assert f_body["policy_bundle_version"] == "1.0.0"
    assert len(f_body["findings"]) == body["confirmed_count"]
    assert "alice@example.com" not in findings_resp.text

    # Re-evaluating is idempotent for active findings and preserves historical rows
    re_eval = client.post("/api/v1/calls/call-eval-viol/evaluate/deterministic")
    assert re_eval.status_code == 200
    session_factory = client.app.state.db_session_factory  # type: ignore[attr-defined]
    with session_factory() as session:
        active_count = session.scalar(
            select(func.count()).select_from(ViolationORM).where(
                ViolationORM.call_id == "call-eval-viol",
                ViolationORM.is_active.is_(True),
            )
        )
        total_count = session.scalar(
            select(func.count()).select_from(ViolationORM).where(
                ViolationORM.call_id == "call-eval-viol"
            )
        )
        assert active_count == body["confirmed_count"]
        assert total_count == 2 * body["confirmed_count"]


def test_deterministic_evaluation_no_matches_never_marks_safe(
    client: TestClient,
) -> None:
    """Clean call with keyword-only refusal yields NO_DETERMINISTIC_VIOLATIONS_DETECTED + REVIEW_REQUIRED."""
    _ingest(
        client,
        "call-eval-clean",
        [
            {
                "turn_index": 0,
                "speaker": "agent",
                "text": "Hello, this call is being recorded for compliance.",
            },
            {
                "turn_index": 1,
                "speaker": "customer",
                "text": "Can you guarantee approval and ask for my OTP?",
            },
            {
                "turn_index": 2,
                "speaker": "agent",
                "text": "We cannot guarantee loan approval, and we will never tell you to share your OTP.",
            },
        ],
    )

    resp = client.post("/api/v1/calls/call-eval-clean/evaluate/deterministic")
    assert resp.status_code == 200
    body = resp.json()
    assert body["deterministic_status"] == "NO_DETERMINISTIC_VIOLATIONS_DETECTED"
    assert body["evaluation"]["verdict"] == "REVIEW_REQUIRED"
    assert body["evaluation"]["llm_status"] == "SKIPPED"
    assert body["evaluation"]["risk_score"] == 0.0
    assert body["suppressed_context_matches"] >= 2
    assert body["evaluation"]["findings"] == []


def test_deterministic_evaluation_unknown_call_and_bad_bundle(tmp_path: Path) -> None:
    """Missing call returns 404; invalid policy bundle fails cleanly with 500."""
    settings = Settings(
        _env_file=None,
        environment=Environment.TEST,
        database_url=f"sqlite:///{(tmp_path / 'bad_bundle.db').as_posix()}",
        policy_bundle_path=str(tmp_path / "nonexistent.yaml"),
    )
    app = create_app(settings)
    Base.metadata.create_all(bind=app.state.db_engine)
    with TestClient(app) as c:
        resp = c.post("/api/v1/calls/missing-call/evaluate/deterministic")
        assert resp.status_code == 500
        assert resp.json()["error_code"] == "CONFIGURATION_ERROR"


def test_deterministic_evaluation_404_on_missing_call(client: TestClient) -> None:
    assert client.post("/api/v1/calls/nope/evaluate/deterministic").status_code == 404
    assert client.get("/api/v1/calls/nope/findings").status_code == 404


def test_failed_evaluation_transaction_does_not_mark_call_completed(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulated DB error during save_deterministic_evaluation rolls back cleanly."""
    _ingest(
        client,
        "call-eval-tx-fail",
        [
            {"turn_index": 0, "speaker": "agent", "text": "Welcome."},
            {"turn_index": 1, "speaker": "agent", "text": "Please share your OTP."},
        ],
    )

    def broken_save(
        self: CallRepository,
        **kwargs: Any,
    ) -> CallORM:
        call = kwargs["call"]
        call.status = "COMPLETED"
        self.session.add_all(kwargs["findings"])
        self.session.flush()
        try:
            raise SQLAlchemyError("simulated commit failure during evaluation")
        except Exception:
            self.session.rollback()
            raise

    monkeypatch.setattr(CallRepository, "save_deterministic_evaluation", broken_save)

    resp = client.post("/api/v1/calls/call-eval-tx-fail/evaluate/deterministic")
    assert resp.status_code == 500
    assert resp.json()["error_code"] == "DATABASE_PERSISTENCE_ERROR"

    session_factory = client.app.state.db_session_factory  # type: ignore[attr-defined]
    with session_factory() as session:
        call_row = session.get(CallORM, "call-eval-tx-fail")
        assert call_row is not None
        assert call_row.status == "QUEUED"
        assert call_row.verdict is None
        assert (
            session.scalar(
                select(func.count()).select_from(ViolationORM).where(
                    ViolationORM.call_id == "call-eval-tx-fail"
                )
            )
            == 0
        )
