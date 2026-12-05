"""Tests for /api/v1/dashboard endpoints: metrics, trends, policies, pagination, privacy, and CORS."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

from alembic import command
from alembic.config import Config as AlembicConfig
from fastapi.testclient import TestClient
import pytest

from src.api.app import create_app
from src.config import Settings
from src.db.models import AuditLogORM, CallORM, ConversationTurnORM, ViolationORM


def _build_client(tmp_path: Path, db_name: str = "dashboard_test.db") -> tuple[TestClient, str]:
    db_path = tmp_path / db_name
    db_url = f"sqlite:///{db_path.as_posix()}"
    cfg = AlembicConfig("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "head")

    settings = Settings(
        database_url=db_url,
        llm_provider="mock",
        allow_raw_transcript_access=False,
    )
    app = create_app(settings=settings)
    return TestClient(app), db_url


def test_dashboard_empty_database_returns_zeroed_metrics(tmp_path: Path) -> None:
    client, _ = _build_client(tmp_path, "empty_dash.db")
    with client:
        ov = client.get("/api/v1/dashboard/overview")
        assert ov.status_code == 200
        ov_data = ov.json()
        assert ov_data["total_calls_ingested"] == 0
        assert ov_data["total_calls_evaluated"] == 0
        assert ov_data["verdict_distribution"] == {
            "SAFE": 0,
            "REVIEW_REQUIRED": 0,
            "VIOLATION_CONFIRMED": 0,
        }
        assert ov_data["total_confirmed_violations"] == 0
        assert ov_data["average_risk_score"] == 0.0
        assert ov_data["provider_counts"] == {
            "mock_evaluated_calls": 0,
            "real_llm_evaluated_calls": 0,
            "degraded_or_failed_evaluations": 0,
            "skipped_llm_evaluations": 0,
        }

        tr = client.get("/api/v1/dashboard/trends")
        assert tr.status_code == 200
        assert tr.json()["points"] == []

        pol = client.get("/api/v1/dashboard/policies")
        assert pol.status_code == 200
        pol_data = pol.json()
        assert pol_data["total_active_findings"] == 0
        assert pol_data["policies"] == []
        assert pol_data["severity_distribution"] == {
            "CRITICAL": 0,
            "HIGH": 0,
            "MEDIUM": 0,
            "LOW": 0,
        }

        calls = client.get("/api/v1/dashboard/calls")
        assert calls.status_code == 200
        assert calls.json() == {
            "items": [],
            "total": 0,
            "page": 1,
            "page_size": 20,
            "total_pages": 0,
        }


def test_dashboard_aggregates_mock_vs_real_trends_policies_pagination_and_privacy(
    tmp_path: Path,
) -> None:
    client, _ = _build_client(tmp_path, "populated_dash.db")
    today_utc = datetime.now(timezone.utc).replace(hour=10, minute=0, second=0, microsecond=0)
    now = today_utc
    yesterday = today_utc - timedelta(days=1)

    with client:
        session_factory = client.app.state.db_session_factory
        with session_factory() as session:
            # 1. Mock violation call (with raw PII stored only in raw_text, never exposed)
            c1 = CallORM(
                call_id="call-mock-viol-01",
                external_agent_id="agent-alpha",
                source_type="json_transcript",
                content_hash="a" * 64,
                status="COMPLETED",
                verdict="VIOLATION_CONFIRMED",
                risk_score=Decimal("70.00"),
                llm_provider="mock",
                llm_model="deterministic-mock-evaluator-v1",
                is_mock_llm=True,
                llm_status="MOCK_EVALUATED",
                deterministic_status="VIOLATIONS_CONFIRMED",
                policy_bundle_version="1.0.0",
                evaluation_notes="[MOCK LLM] Violation confirmed.",
                metadata_json={
                    "external_agent_id": "agent-alpha",
                    "channel": "inbound",
                    "language": "en",
                    "product_type": "personal_loan",
                    "extra": {"secret_caller_note": "PRIVATE_SHOULD_NOT_APPEAR"},
                },
                turn_count=2,
                redaction_count=2,
                pii_redacted=True,
                created_at=now - timedelta(minutes=2),
                updated_at=now,
                completed_at=now,
            )
            # 2. Real external LLM SAFE call (with one rejected hallucination that stays excluded from violation totals)
            c2 = CallORM(
                call_id="call-real-safe-02",
                external_agent_id="agent-beta",
                source_type="json_transcript",
                content_hash="b" * 64,
                status="COMPLETED",
                verdict="SAFE",
                risk_score=Decimal("0.00"),
                llm_provider="openai_compatible",
                llm_model="gpt-4o-mini",
                is_mock_llm=False,
                llm_status="SUCCESS",
                deterministic_status="NO_DETERMINISTIC_VIOLATIONS_DETECTED",
                policy_bundle_version="1.0.0",
                evaluation_notes="[EXTERNAL LLM] Clean.",
                metadata_json={"external_agent_id": "agent-beta", "language": "en"},
                turn_count=1,
                redaction_count=0,
                pii_redacted=True,
                created_at=yesterday - timedelta(minutes=2),
                updated_at=yesterday,
                completed_at=yesterday,
            )
            # 3. Degraded external LLM REVIEW_REQUIRED call
            c3 = CallORM(
                call_id="call-real-degraded-03",
                external_agent_id="agent-alpha",
                source_type="json_transcript",
                content_hash="c" * 64,
                status="COMPLETED",
                verdict="REVIEW_REQUIRED",
                risk_score=Decimal("20.00"),
                llm_provider="openai_compatible",
                llm_model="gpt-4o-mini",
                is_mock_llm=False,
                llm_status="DEGRADED_TIMEOUT",
                llm_failure_kind="TIMEOUT",
                llm_failure_reason="Timed out waiting for LLM.",
                deterministic_status="NO_DETERMINISTIC_VIOLATIONS_DETECTED",
                policy_bundle_version="1.0.0",
                evaluation_notes="[EXTERNAL LLM] Degraded timeout.",
                metadata_json={"external_agent_id": "agent-alpha", "language": "en"},
                turn_count=1,
                redaction_count=0,
                pii_redacted=True,
                created_at=yesterday - timedelta(minutes=1),
                updated_at=yesterday + timedelta(hours=1),
                completed_at=yesterday + timedelta(hours=1),
            )
            session.add_all([c1, c2, c3])
            session.flush()

            session.add_all(
                [
                    ConversationTurnORM(
                        call_id="call-mock-viol-01",
                        turn_index=0,
                        speaker="CUSTOMER",
                        raw_text="My email is secret.person@example.com and phone +91 99887 76655.",
                        normalized_text="My email is secret.person@example.com and phone +91 99887 76655.",
                        redacted_text="My email is [EMAIL_REDACTED] and phone [PHONE_REDACTED].",
                    ),
                    ConversationTurnORM(
                        call_id="call-mock-viol-01",
                        turn_index=1,
                        speaker="AGENT",
                        raw_text="Guaranteeing your loan approval right away.",
                        normalized_text="Guaranteeing your loan approval right away.",
                        redacted_text="Guaranteeing your loan approval right away.",
                    ),
                ]
            )

            run1 = uuid4()
            run2 = uuid4()
            session.add_all(
                [
                    # Active confirmed findings for c1
                    ViolationORM(
                        call_id="call-mock-viol-01",
                        evaluation_run_id=run1,
                        policy_id="POL-DISC-001",
                        policy_version="1.0.0",
                        category="MISSING_DISCLOSURE",
                        severity="HIGH",
                        turn_index=1,
                        speaker="AGENT",
                        evidence_quote="Guaranteeing your loan approval",
                        evidence_char_start=0,
                        evidence_char_end=31,
                        explanation="Missing recording disclosure.",
                        detection_method="DETERMINISTIC",
                        verification_status="VERIFIED",
                        confidence=Decimal("0.950"),
                        is_active=True,
                        detected_at=now,
                    ),
                    ViolationORM(
                        call_id="call-mock-viol-01",
                        evaluation_run_id=run1,
                        policy_id="POL-COMM-001",
                        policy_version="1.0.0",
                        category="UNAUTHORIZED_COMMITMENT",
                        severity="CRITICAL",
                        turn_index=1,
                        speaker="AGENT",
                        evidence_quote="Guaranteeing your loan approval right away.",
                        evidence_char_start=0,
                        evidence_char_end=43,
                        explanation="Unauthorized guarantee.",
                        detection_method="HYBRID_VERIFIED",
                        verification_status="VERIFIED",
                        confidence=Decimal("0.920"),
                        is_active=True,
                        detected_at=now,
                    ),
                    # Historical inactive row must NOT inflate counts
                    ViolationORM(
                        call_id="call-mock-viol-01",
                        evaluation_run_id=uuid4(),
                        policy_id="POL-COMM-001",
                        policy_version="1.0.0",
                        category="UNAUTHORIZED_COMMITMENT",
                        severity="HIGH",
                        turn_index=1,
                        speaker="AGENT",
                        evidence_quote="Guaranteeing your loan approval",
                        evidence_char_start=0,
                        evidence_char_end=31,
                        explanation="Old prior run.",
                        detection_method="DETERMINISTIC",
                        verification_status="VERIFIED",
                        confidence=Decimal("0.900"),
                        is_active=False,
                        detected_at=yesterday,
                    ),
                    # Rejected hallucination on c2: retained for audit, excluded from policy counts
                    ViolationORM(
                        call_id="call-real-safe-02",
                        evaluation_run_id=run2,
                        policy_id="POL-INFO-001",
                        policy_version="1.0.0",
                        category="MISLEADING_FINANCIAL_INFO",
                        severity="HIGH",
                        turn_index=0,
                        speaker="AGENT",
                        evidence_quote="fabricated hallucinated text",
                        explanation="Unverified LLM output.",
                        detection_method="LLM_CONTEXTUAL",
                        verification_status="REJECTED_HALLUCINATION",
                        confidence=Decimal("0.510"),
                        is_active=True,
                        detected_at=yesterday,
                    ),
                ]
            )
            session.add(
                AuditLogORM(
                    call_id="call-mock-viol-01",
                    evaluation_run_id=run1,
                    stage="ADJUDICATION",
                    event_type="HYBRID_ADJUDICATION_COMPLETED",
                    actor="system:adjudicator",
                    details_json={"verdict": "VIOLATION_CONFIRMED"},
                    created_at=now,
                )
            )
            session.commit()

        # 1. Overview checks
        ov = client.get("/api/v1/dashboard/overview").json()
        assert ov["total_calls_ingested"] == 3
        assert ov["total_calls_evaluated"] == 3
        assert ov["verdict_distribution"] == {
            "SAFE": 1,
            "REVIEW_REQUIRED": 1,
            "VIOLATION_CONFIRMED": 1,
        }
        assert ov["total_confirmed_violations"] == 2
        assert ov["total_rejected_hallucinations"] == 1
        assert ov["average_risk_score"] == 30.0
        assert ov["provider_counts"] == {
            "mock_evaluated_calls": 1,
            "real_llm_evaluated_calls": 1,
            "degraded_or_failed_evaluations": 1,
            "skipped_llm_evaluations": 0,
        }

        # 2. Trends checks (real timestamps)
        tr = client.get("/api/v1/dashboard/trends?granularity=day&days=30").json()
        assert tr["granularity"] == "day"
        assert len(tr["points"]) == 2
        assert tr["points"][0]["bucket_label"] == yesterday.strftime("%Y-%m-%d")
        assert tr["points"][0]["evaluated_calls"] == 2
        assert tr["points"][0]["safe_count"] == 1
        assert tr["points"][0]["review_required_count"] == 1
        assert tr["points"][0]["average_risk_score"] == 10.0
        assert tr["points"][1]["bucket_label"] == now.strftime("%Y-%m-%d")
        assert tr["points"][1]["evaluated_calls"] == 1
        assert tr["points"][1]["violation_confirmed_count"] == 1
        assert tr["points"][1]["average_risk_score"] == 70.0

        # 3. Policy analytics (active non-rejected only)
        pol = client.get("/api/v1/dashboard/policies").json()
        assert pol["total_active_findings"] == 2
        assert pol["total_rejected_hallucinations"] == 1
        assert pol["severity_distribution"] == {
            "CRITICAL": 1,
            "HIGH": 1,
            "MEDIUM": 0,
            "LOW": 0,
        }
        policy_ids = {item["policy_id"] for item in pol["policies"]}
        assert policy_ids == {"POL-COMM-001", "POL-DISC-001"}

        # 4. Paginated & filtered calls
        page1 = client.get("/api/v1/dashboard/calls?page=1&page_size=2").json()
        assert page1["total"] == 3
        assert page1["total_pages"] == 2
        assert [item["call_id"] for item in page1["items"]] == [
            "call-mock-viol-01",
            "call-real-degraded-03",
        ]
        page2 = client.get("/api/v1/dashboard/calls?page=2&page_size=2").json()
        assert [item["call_id"] for item in page2["items"]] == ["call-real-safe-02"]

        mock_only = client.get("/api/v1/dashboard/calls?is_mock=true").json()
        assert [item["call_id"] for item in mock_only["items"]] == ["call-mock-viol-01"]

        real_only = client.get("/api/v1/dashboard/calls?provider=openai_compatible&verdict=SAFE").json()
        assert [item["call_id"] for item in real_only["items"]] == ["call-real-safe-02"]

        search_res = client.get("/api/v1/dashboard/calls?search=degraded").json()
        assert [item["call_id"] for item in search_res["items"]] == ["call-real-degraded-03"]

        # 5. Privacy & Call details check (raw PII must NEVER appear anywhere)
        detail = client.get("/api/v1/dashboard/calls/call-mock-viol-01")
        assert detail.status_code == 200
        raw_json = detail.text
        assert "secret.person@example.com" not in raw_json
        assert "+91 99887 76655" not in raw_json
        assert "PRIVATE_SHOULD_NOT_APPEAR" not in raw_json
        assert "[EMAIL_REDACTED]" in raw_json
        assert "[PHONE_REDACTED]" in raw_json

        detail_data = detail.json()
        assert detail_data["summary"]["is_mock_llm"] is True
        assert detail_data["summary"]["violation_count"] == 2
        assert len(detail_data["findings"]) == 2
        assert len(detail_data["audit_logs"]) == 1

        # 6. Validation errors & 404
        assert client.get("/api/v1/dashboard/calls/nonexistent").status_code == 404
        assert client.get("/api/v1/dashboard/calls?page=0").status_code == 422
        assert client.get("/api/v1/dashboard/calls?verdict=INVALID").status_code == 422

        # 7. CORS header verification
        cors_resp = client.get(
            "/api/v1/dashboard/overview",
            headers={"Origin": "http://localhost:3000"},
        )
        assert cors_resp.headers.get("access-control-allow-origin") == "http://localhost:3000"

        # 8. Hourly trends & LIKE wildcard safety
        hourly = client.get("/api/v1/dashboard/trends?granularity=hour&days=7")
        assert hourly.status_code == 200
        assert len(hourly.json()["points"]) == 3
        wildcard_search = client.get("/api/v1/dashboard/calls?search=%25")
        assert wildcard_search.status_code == 200
        assert wildcard_search.json()["total"] == 0


def test_dashboard_live_pipeline_redacts_pii_and_attributes_mock(tmp_path: Path) -> None:
    client, _ = _build_client(tmp_path, "live_pipe_dash.db")
    with client:
        ingest_resp = client.post(
            "/api/v1/calls",
            json={
                "call_id": "live-dash-001",
                "metadata": {"external_agent_id": "agent-live-1", "language": "en"},
                "turns": [
                    {
                        "turn_index": 0,
                        "speaker": "AGENT",
                        "text": "Hello, welcome to FinServe Lending.",
                    },
                    {
                        "turn_index": 1,
                        "speaker": "CUSTOMER",
                        "text": "My email is live.secret@example.com and phone is +91 98111 22334.",
                    },
                    {
                        "turn_index": 2,
                        "speaker": "AGENT",
                        "text": "Approval is basically in the bag for your loan.",
                    },
                ],
            },
        )
        assert ingest_resp.status_code == 201
        eval_resp = client.post("/api/v1/calls/live-dash-001/evaluate", json={})
        assert eval_resp.status_code == 200

        ov = client.get("/api/v1/dashboard/overview").json()
        assert ov["total_calls_evaluated"] == 1
        assert ov["provider_counts"]["mock_evaluated_calls"] == 1
        assert ov["provider_counts"]["real_llm_evaluated_calls"] == 0
        assert ov["total_confirmed_violations"] == 2

        detail_resp = client.get("/api/v1/dashboard/calls/live-dash-001")
        assert detail_resp.status_code == 200
        assert "live.secret@example.com" not in detail_resp.text
        assert "+91 98111 22334" not in detail_resp.text
        assert "[EMAIL_REDACTED]" in detail_resp.text
        assert "[PHONE_REDACTED]" in detail_resp.text


def test_settings_parses_comma_separated_and_json_cors_origins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "CORS_ALLOWED_ORIGINS",
        "http://localhost:3000, http://127.0.0.1:5173",
    )
    cfg_csv = Settings()
    assert cfg_csv.cors_allowed_origins == [
        "http://localhost:3000",
        "http://127.0.0.1:5173",
    ]

    monkeypatch.setenv(
        "CORS_ALLOWED_ORIGINS",
        '["https://compliance.internal"]',
    )
    cfg_json = Settings()
    assert cfg_json.cors_allowed_origins == ["https://compliance.internal"]
