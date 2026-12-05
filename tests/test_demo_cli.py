"""Automated tests for Phase 6 Step 2 one-command evaluation demo."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config as AlembicConfig
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.cli import run_demo as run_demo_mod
from src.cli.run_demo import run_demo
from src.config import Settings
from src.models.enums import LLMStatus, Verdict


def _migrate_sqlite(db_path: Path) -> str:
    db_url = f"sqlite:///{db_path.as_posix()}"
    cfg = AlembicConfig("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "head")
    return db_url


def test_demo_end_to_end_persists_redacted_findings_and_audit_logs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    db_path = tmp_path / "demo_test.db"
    db_url = _migrate_sqlite(db_path)
    json_out = tmp_path / "demo_report.json"

    exit_code_1 = run_demo(
        [
            "--database-url",
            db_url,
            "--allow-sqlite",
            "--json-out",
            str(json_out),
        ]
    )
    assert exit_code_1 == 0
    captured_1 = capsys.readouterr().out
    assert "[MOCK EVALUATION - OFFLINE DETERMINISTIC SIMULATOR]" in captured_1
    assert "is_mock_llm=True" in captured_1
    assert "llm_status=MOCK_EVALUATED" in captured_1
    assert "CANNOT issue Verdict.SAFE" in captured_1
    assert "aarav.sharma@example.com" not in captured_1
    assert "+91 98765 43210" not in captured_1
    assert "[EMAIL_REDACTED]" in captured_1
    assert "[PHONE_REDACTED]" in captured_1

    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["ingested"]["pii_redacted"] is True
    assert payload["ingested"]["redaction_count"] == 2
    assert payload["evaluation"]["is_mock_llm"] is True
    assert payload["evaluation"]["llm_provider"] == "mock"
    assert payload["evaluation"]["llm_status"] == LLMStatus.MOCK_EVALUATED.value
    assert payload["evaluation"]["evaluation"]["verdict"] == Verdict.VIOLATION_CONFIRMED.value
    assert payload["evaluation"]["evaluation"]["risk_score"] > 0.0

    persisted_policy_ids = {f["policy_id"] for f in payload["persisted_findings"]["findings"]}
    assert {"POL-DISC-001", "POL-INFO-001", "POL-COMM-001"}.issubset(persisted_policy_ids)
    assert len(payload["audit_logs"]["entries"]) >= 3

    # Verify repeat execution generates a distinct repeatable call_id without collision.
    exit_code_2 = run_demo(
        [
            "--database-url",
            db_url,
            "--allow-sqlite",
            "--json-out",
            str(json_out),
        ]
    )
    assert exit_code_2 == 0
    payload_2 = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload_2["ingested"]["call_id"] != payload["ingested"]["call_id"]
    assert payload_2["ingested"]["idempotent_replay"] is False


def test_demo_clean_sample_never_produces_safe_under_mock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    db_url = _migrate_sqlite(tmp_path / "demo_clean.db")
    json_out = tmp_path / "clean_report.json"

    exit_code = run_demo(
        [
            "--input",
            "data/sample/sample_transcript_minimal.json",
            "--database-url",
            db_url,
            "--allow-sqlite",
            "--json-out",
            str(json_out),
        ]
    )
    assert exit_code == 0
    _ = capsys.readouterr()

    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["evaluation"]["is_mock_llm"] is True
    assert payload["evaluation"]["evaluation"]["verdict"] == Verdict.REVIEW_REQUIRED.value
    assert payload["evaluation"]["evaluation"]["verdict"] != Verdict.SAFE.value


def test_demo_refuses_silent_sqlite_fallback(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_url = _migrate_sqlite(tmp_path / "blocked_sqlite.db")
    exit_code = run_demo(["--database-url", db_url])
    assert exit_code == 2
    err = capsys.readouterr().err
    assert "Refusing silent SQLite fallback" in err
    assert "PostgreSQL" in err


def test_demo_reports_missing_migrations_cleanly(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    empty_db = tmp_path / "unmigrated.db"
    empty_db.touch()
    db_url = f"sqlite:///{empty_db.as_posix()}"
    exit_code = run_demo(["--database-url", db_url, "--allow-sqlite"])
    assert exit_code == 2
    err = capsys.readouterr().err
    assert "migrations are missing or behind head" in err


def test_demo_masks_password_when_postgresql_unreachable(
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret_pw = "super_secret_demo_password_xyz"
    unreachable_pg = f"postgresql+psycopg2://demo_user:{secret_pw}@127.0.0.1:59999/nonexistent"
    exit_code = run_demo(["--database-url", unreachable_pg])
    assert exit_code == 2
    err = capsys.readouterr().err
    assert "PostgreSQL is unreachable" in err
    assert secret_pw not in err


def test_demo_rejects_missing_sample_and_invalid_llm_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code_missing = run_demo(["--input", str(tmp_path / "does_not_exist.json")])
    assert exit_code_missing == 2
    assert "Sample transcript file not found" in capsys.readouterr().err

    monkeypatch.setenv("LLM_PROVIDER", "openai_compatible")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    db_url = _migrate_sqlite(tmp_path / "bad_cfg.db")
    exit_code_cfg = run_demo(["--database-url", db_url, "--allow-sqlite"])
    assert exit_code_cfg == 2
    assert "[DEMO ERROR]" in capsys.readouterr().err


def test_demo_api_url_mode_works_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_url = _migrate_sqlite(tmp_path / "api_mode.db")
    settings = Settings(database_url=db_url, llm_provider="mock")
    app = create_app(settings=settings)
    json_out = tmp_path / "api_demo.json"

    with TestClient(app) as test_client:
        class _ClientShim:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def __enter__(self) -> TestClient:
                return test_client

            def __exit__(self, *_args: object) -> None:
                return None

        monkeypatch.setattr(run_demo_mod.httpx, "Client", _ClientShim)

        # Must reject SQLite API backend unless --allow-sqlite is passed
        blocked = run_demo(["--api-url", "http://testserver"])
        assert blocked == 2
        assert "SQLite" in capsys.readouterr().err

        # Succeeds when --allow-sqlite is explicitly passed for isolated test
        ok = run_demo(
            [
                "--api-url",
                "http://testserver",
                "--allow-sqlite",
                "--json-out",
                str(json_out),
            ]
        )
        assert ok == 0
        out = capsys.readouterr().out
        assert "[MOCK EVALUATION - OFFLINE DETERMINISTIC SIMULATOR]" in out
        payload = json.loads(json_out.read_text(encoding="utf-8"))
        assert payload["execution_target"] == "api:http://testserver"
        assert payload["evaluation"]["evaluation"]["verdict"] == Verdict.VIOLATION_CONFIRMED.value
