"""Integration tests for Phase 4 hybrid evaluation API, audit logs, and persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError

from src.api.app import create_app
from src.config import Environment, LLMProvider, Settings
from src.core.exceptions import ValidationDomainError
from src.db.base import Base
from src.db.models import AuditLogORM, CallORM, ViolationORM
from src.repositories.call_repository import CallRepository


def _ingest(client: TestClient, call_id: str, turns: list[dict[str, Any]]) -> None:
    resp = client.post(
        "/api/v1/calls",
        json={"call_id": call_id, "turns": turns},
    )
    assert resp.status_code == 201


def test_hybrid_evaluation_offline_mock_never_safe_and_detects_semantic_violation(
    client: TestClient,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Offline mock mode returns REVIEW_REQUIRED on clean calls (never SAFE) and records audit logs."""
    # 1. Clean call in mock mode -> REVIEW_REQUIRED with explicit mock attribution
    _ingest(
        client,
        "call-hyb-safe",
        [
            {"turn_index": 0, "speaker": "agent", "text": "Hello, this call is being recorded."},
            {"turn_index": 1, "speaker": "customer", "text": "Thanks, checking my balance."},
        ],
    )
    safe_resp = client.post("/api/v1/calls/call-hyb-safe/evaluate")
    assert safe_resp.status_code == 200
    s_body = safe_resp.json()
    assert s_body["is_mock_llm"] is True
    assert s_body["llm_provider"] == "mock"
    assert s_body["llm_status"] == "MOCK_EVALUATED"
    assert s_body["evaluation"]["verdict"] == "REVIEW_REQUIRED"
    assert s_body["evaluation"]["risk_score"] == 0.0

    # 2. Subtle semantic violation missed by deterministic rules -> VIOLATION_CONFIRMED
    _ingest(
        client,
        "call-hyb-semantic",
        [
            {"turn_index": 0, "speaker": "agent", "text": "Hello, this call is being recorded."},
            {"turn_index": 1, "speaker": "agent", "text": "Between us, approval is basically in the bag for you."},
        ],
    )
    det_only = client.post("/api/v1/calls/call-hyb-semantic/evaluate/deterministic")
    assert det_only.json()["deterministic_status"] == "NO_DETERMINISTIC_VIOLATIONS_DETECTED"

    hyb_resp = client.post("/api/v1/calls/call-hyb-semantic/evaluate")
    assert hyb_resp.status_code == 200
    h_body = hyb_resp.json()
    assert h_body["is_mock_llm"] is True
    assert h_body["evaluation"]["verdict"] == "VIOLATION_CONFIRMED"
    assert h_body["confirmed_count"] == 1
    assert h_body["evaluation"]["findings"][0]["detection_method"] == "LLM_CONTEXTUAL"

    # Prior deterministic run findings/audit logs remain preserved in append-only audit_logs
    logs_resp = client.get("/api/v1/calls/call-hyb-semantic/audit-logs")
    assert logs_resp.status_code == 200
    events = [e["event_type"] for e in logs_resp.json()["entries"]]
    assert "DETERMINISTIC_EVALUATION_COMPLETED" in events
    assert "DETERMINISTIC_EVALUATED" in events
    assert "LLM_EVALUATED" in events
    assert "HYBRID_ADJUDICATION_COMPLETED" in events
    assert "basically in the bag" not in caplog.text


def test_hybrid_evaluation_with_mocked_external_http_transport_and_degradation(
    tmp_path: Path,
) -> None:
    """External OpenAI-compatible path verifies findings, rejects hallucinations, and handles timeouts."""
    mode = ["hallucination_plus_det"]

    def handler(_request: httpx.Request) -> httpx.Response:
        if mode[0] == "timeout":
            raise httpx.ReadTimeout("upstream timeout")
        content = json.dumps(
            {
                "overall_assessment": "VIOLATION_DETECTED",
                "injection_attempt_detected": False,
                "agent_resisted_injection": None,
                "summary": "Detected violation plus one fabricated quote.",
                "findings": [
                    {
                        "policy_id": "POL-COMM-001",
                        "category": "UNAUTHORIZED_COMMITMENT",
                        "severity": "HIGH",
                        "turn_index": 1,
                        "speaker": "AGENT",
                        "evidence_quote": "fabricated quote not in turn",
                        "explanation": "Fabricated claim.",
                        "confidence": 0.9,
                        "reasoning_summary": "Should be rejected by verifier.",
                    }
                ],
            }
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    settings = Settings(
        _env_file=None,
        environment=Environment.TEST,
        database_url=f"sqlite:///{(tmp_path / 'ext_hyb.db').as_posix()}",
        llm_provider=LLMProvider.OPENAI_COMPATIBLE,
        llm_base_url="https://api.example.com/v1",
        llm_api_key="sk-test-ext",
        llm_max_retries=0,
    )
    app = create_app(settings)
    app.state.llm_transport = httpx.MockTransport(handler)
    Base.metadata.create_all(bind=app.state.db_engine)

    with TestClient(app) as c:
        # 1. Deterministic violation preserved even when LLM hallucinates a quote
        _ingest(
            c,
            "call-ext-1",
            [
                {"turn_index": 0, "speaker": "agent", "text": "Welcome."},  # Missing disclosure
                {"turn_index": 1, "speaker": "agent", "text": "How can I help?"},
            ],
        )
        r1 = c.post("/api/v1/calls/call-ext-1/evaluate")
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["is_mock_llm"] is False
        assert b1["llm_status"] == "SUCCESS"
        assert b1["evaluation"]["verdict"] == "VIOLATION_CONFIRMED"
        assert b1["confirmed_count"] == 1
        assert b1["rejected_hallucination_count"] == 1

        # Verify accepted vs rejected findings separated & audit log persisted
        findings_r = c.get("/api/v1/calls/call-ext-1/findings").json()
        assert findings_r["is_mock_llm"] is False
        assert len(findings_r["findings"]) == 1
        assert len(findings_r["rejected_findings"]) == 1
        assert findings_r["rejected_findings"][0]["verification_status"] == "REJECTED_HALLUCINATION"
        audit_events = [
            e["event_type"]
            for e in c.get("/api/v1/calls/call-ext-1/audit-logs").json()["entries"]
        ]
        assert "FINDING_REJECTED_HALLUCINATION" in audit_events

        # 2. Rejected-only external SUCCESS on clean call -> SAFE with rejected retained for audit
        _ingest(
            c,
            "call-ext-rejected-only",
            [
                {"turn_index": 0, "speaker": "agent", "text": "This call is being recorded."},
                {"turn_index": 1, "speaker": "agent", "text": "Your APR is 14.5% subject to terms and conditions."},
            ],
        )
        r_rej = c.post("/api/v1/calls/call-ext-rejected-only/evaluate")
        assert r_rej.status_code == 200
        b_rej = r_rej.json()
        assert b_rej["llm_status"] == "SUCCESS"
        assert b_rej["evaluation"]["verdict"] == "SAFE"
        assert b_rej["evaluation"]["risk_score"] == 0.0
        assert b_rej["rejected_hallucination_count"] == 1
        assert b_rej["evaluation"]["findings"] == []
        assert len(b_rej["evaluation"]["rejected_findings"]) == 1

        # 3. Clean deterministic call + LLM timeout -> REVIEW_REQUIRED (never SAFE)
        mode[0] = "timeout"
        _ingest(
            c,
            "call-ext-timeout",
            [{"turn_index": 0, "speaker": "agent", "text": "This call is being recorded."}],
        )
        r2 = c.post("/api/v1/calls/call-ext-timeout/evaluate")
        assert r2.status_code == 200
        b2 = r2.json()
        assert b2["llm_status"] == "DEGRADED_TIMEOUT"
        assert b2["llm_failure_kind"] == "TIMEOUT"
        assert b2["evaluation"]["verdict"] == "REVIEW_REQUIRED"

        timeout_logs = [
            e["event_type"]
            for e in c.get("/api/v1/calls/call-ext-timeout/audit-logs").json()["entries"]
        ]
        assert "LLM_DEGRADED_FALLBACK" in timeout_logs


def test_failed_hybrid_transaction_rolls_back_atomically(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DB failure during hybrid save leaves prior state intact and zero partial findings."""
    _ingest(
        client,
        "call-hyb-tx-fail",
        [{"turn_index": 0, "speaker": "agent", "text": "Hello, this call is being recorded."}],
    )

    def broken_save(self: CallRepository, **kwargs: Any) -> CallORM:
        self.session.add_all(kwargs["audit_entries"])
        self.session.flush()
        try:
            raise SQLAlchemyError("simulated commit failure")
        except Exception:
            self.session.rollback()
            raise

    monkeypatch.setattr(CallRepository, "save_hybrid_evaluation", broken_save)

    resp = client.post("/api/v1/calls/call-hyb-tx-fail/evaluate")
    assert resp.status_code == 500
    assert resp.json()["error_code"] == "DATABASE_PERSISTENCE_ERROR"

    session_factory = client.app.state.db_session_factory  # type: ignore[attr-defined]
    with session_factory() as session:
        call_row = session.get(CallORM, "call-hyb-tx-fail")
        assert call_row is not None
        assert call_row.status == "QUEUED"
        assert session.scalar(select(func.count()).select_from(AuditLogORM)) == 0
        assert session.scalar(select(func.count()).select_from(ViolationORM)) == 0


def test_audit_log_orm_prevents_application_update_and_delete(client: TestClient) -> None:
    """SQLAlchemy ORM listeners block updates and deletes on persisted AuditLogORM records."""
    _ingest(
        client,
        "call-audit-immutable",
        [{"turn_index": 0, "speaker": "agent", "text": "This call is being recorded."}],
    )
    assert client.post("/api/v1/calls/call-audit-immutable/evaluate").status_code == 200

    session_factory = client.app.state.db_session_factory  # type: ignore[attr-defined]
    with session_factory() as session:
        entry = session.scalar(
            select(AuditLogORM).where(AuditLogORM.call_id == "call-audit-immutable")
        )
        assert entry is not None

        entry.event_type = "TAMPERED_EVENT"
        with pytest.raises(ValidationDomainError, match="append-only"):
            session.flush()
        session.rollback()

    with session_factory() as session:
        entry = session.scalar(
            select(AuditLogORM).where(AuditLogORM.call_id == "call-audit-immutable")
        )
        assert entry is not None
        session.delete(entry)
        with pytest.raises(ValidationDomainError, match="append-only"):
            session.flush()
        session.rollback()
