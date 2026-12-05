"""One-command end-to-end safety and invariant verification demo runner."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
from alembic.config import Config as AlembicConfig
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.exc import SQLAlchemyError

from src.config import Settings
from src.core.exceptions import PlatformError
from src.db.session import create_db_engine, create_session_factory
from src.models.enums import LLMStatus, Verdict
from src.models.evaluation import CallAuditLogsResponse, CallFindingsResponse, HybridEvaluationResponse
from src.models.ingestion import (
    CallIngestionRequest,
    CallIngestionResponse,
    CallTranscriptResponse,
)
from src.services.evaluation import DeterministicEvaluationService
from src.services.hybrid_evaluation import HybridEvaluationService
from src.services.ingestion import CallIngestionService

DEFAULT_SAMPLE_PATH = Path("data/sample/sample_demo_call.json")
DEFAULT_ALEMBIC_INI = Path("alembic.ini")


class DemoExecutionError(RuntimeError):
    """Actionable failure raised when prerequisites, DB, or invariants fail."""


def _mask_database_url(database_url: str) -> str:
    try:
        return make_url(database_url).render_as_string(hide_password=True)
    except Exception:
        return "<unparseable database_url>"


def _generate_unique_call_id(base_call_id: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = uuid4().hex[:6]
    candidate = f"{base_call_id}-{stamp}-{suffix}"
    return candidate[:128]


def load_sample_request(
    sample_path: Path,
    *,
    call_id_override: str | None = None,
    idempotency_key: str | None = None,
) -> tuple[CallIngestionRequest, str, str]:
    """Load and validate a sample transcript JSON file into CallIngestionRequest."""
    if not sample_path.exists() or not sample_path.is_file():
        raise DemoExecutionError(
            f"Sample transcript file not found: {sample_path}. "
            "Pass a valid JSON transcript with --input."
        )

    try:
        raw_data = json.loads(sample_path.read_text(encoding="utf-8"))
        base_request = CallIngestionRequest.model_validate(raw_data)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise DemoExecutionError(
            f"Sample transcript '{sample_path}' failed validation: {exc}"
        ) from exc

    base_call_id = base_request.call_id or "demo-call"
    effective_call_id = (call_id_override or "").strip() or _generate_unique_call_id(base_call_id)
    effective_idem_key = (idempotency_key or "").strip() or f"demo-{effective_call_id}"

    request = base_request.model_copy(
        update={
            "call_id": effective_call_id,
            "idempotency_key": effective_idem_key,
        }
    )
    return request, effective_call_id, effective_idem_key


def _verify_database_and_migrations(
    engine: Engine,
    *,
    database_url: str,
    alembic_ini_path: Path,
    allow_sqlite: bool,
) -> None:
    """Verify non-SQLite PostgreSQL target (unless explicitly allowed) and Alembic head."""
    masked_url = _mask_database_url(database_url)
    if engine.dialect.name == "sqlite" and not allow_sqlite:
        raise DemoExecutionError(
            f"Refusing silent SQLite fallback ({masked_url}). "
            "This demo targets PostgreSQL. Run 'docker compose exec -T api python -m src.cli.run_demo' "
            "or set DATABASE_URL=postgresql+psycopg2://... (use --allow-sqlite only for isolated tests)."
        )

    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        raise DemoExecutionError(
            f"PostgreSQL is unreachable at {masked_url} ({type(exc).__name__}). "
            "Verify containers with 'docker compose ps' and start services with 'docker compose up -d'."
        ) from exc

    if not alembic_ini_path.exists():
        raise DemoExecutionError(
            f"Alembic configuration not found at '{alembic_ini_path}'."
        )

    alembic_cfg = AlembicConfig(str(alembic_ini_path))
    script = ScriptDirectory.from_config(alembic_cfg)
    expected_heads = tuple(sorted(script.get_heads()))

    try:
        with engine.connect() as conn:
            mig_ctx = MigrationContext.configure(conn)
            current_heads = tuple(sorted(mig_ctx.get_current_heads()))
    except SQLAlchemyError as exc:
        raise DemoExecutionError(
            f"Failed checking Alembic migration state ({type(exc).__name__}). "
            "Ensure migrations have been applied via 'docker compose up migrate' or 'alembic upgrade head'."
        ) from exc

    if not current_heads or current_heads != expected_heads:
        current_label = ", ".join(current_heads) if current_heads else "none"
        expected_label = ", ".join(expected_heads)
        raise DemoExecutionError(
            f"Database migrations are missing or behind head (current={current_label}, expected={expected_label}). "
            "Run 'docker compose up migrate' or 'alembic upgrade head' before running the demo."
        )


def _enforce_demo_invariants(
    evaluation: HybridEvaluationResponse,
    transcript: CallTranscriptResponse,
) -> None:
    """Verify core safety invariants before reporting demo success."""
    if evaluation.is_mock_llm:
        if evaluation.llm_status != LLMStatus.MOCK_EVALUATED:
            raise DemoExecutionError(
                f"Invariant violation: mock provider reported llm_status={evaluation.llm_status.value}."
            )
        if evaluation.evaluation.verdict == Verdict.SAFE:
            raise DemoExecutionError(
                "Invariant violation: mock evaluation must never produce Verdict.SAFE."
            )
    if not transcript.turns:
        raise DemoExecutionError("Invariant violation: persisted call transcript contains no turns.")


def _run_via_services(
    *,
    request: CallIngestionRequest,
    idempotency_key: str,
    settings: Settings,
    alembic_ini_path: Path,
    allow_sqlite: bool,
) -> dict[str, Any]:
    engine = create_db_engine(settings)
    try:
        _verify_database_and_migrations(
            engine,
            database_url=settings.database_url,
            alembic_ini_path=alembic_ini_path,
            allow_sqlite=allow_sqlite,
        )
        session_factory = create_session_factory(engine)

        with session_factory() as session:
            ingestion_service = CallIngestionService(session, settings)
            ingested: CallIngestionResponse = ingestion_service.ingest_call(
                request,
                idempotency_key_header=idempotency_key,
            )
            redacted_transcript: CallTranscriptResponse = ingestion_service.get_call_transcript(
                ingested.call_id,
                view="redacted",
            )

        with session_factory() as session:
            hybrid_service = HybridEvaluationService(session, settings)
            evaluated: HybridEvaluationResponse = hybrid_service.evaluate_call(ingested.call_id)

        with session_factory() as session:
            readback_service = DeterministicEvaluationService(session, settings)
            persisted_findings: CallFindingsResponse = readback_service.get_call_findings(
                ingested.call_id
            )
            audit_logs: CallAuditLogsResponse = readback_service.get_audit_logs(ingested.call_id)

        _enforce_demo_invariants(evaluated, redacted_transcript)
        return {
            "execution_target": f"database:{engine.dialect.name}",
            "database_dialect": engine.dialect.name,
            "ingested": ingested,
            "transcript": redacted_transcript,
            "evaluation": evaluated,
            "persisted_findings": persisted_findings,
            "audit_logs": audit_logs,
        }
    finally:
        engine.dispose()


def _run_via_api(
    *,
    api_url: str,
    request: CallIngestionRequest,
    idempotency_key: str,
    allow_sqlite: bool,
) -> dict[str, Any]:
    base = api_url.rstrip("/")
    try:
        with httpx.Client(base_url=base, timeout=30.0) as client:
            ready_resp = client.get("/api/v1/ready")
            if ready_resp.status_code != 200:
                raise DemoExecutionError(
                    f"API readiness check failed at {base}/api/v1/ready with HTTP {ready_resp.status_code}."
                )
            ready_payload = ready_resp.json()
            db_check = next(
                (c for c in ready_payload.get("checks", []) if c.get("name") == "database"),
                {},
            )
            db_details = str(db_check.get("details", ""))
            if "dialect=sqlite" in db_details and not allow_sqlite:
                raise DemoExecutionError(
                    f"API at {base} is backed by SQLite ({db_details}); PostgreSQL is required."
                )

            ingest_resp = client.post(
                "/api/v1/calls",
                json=request.model_dump(mode="json"),
                headers={"Idempotency-Key": idempotency_key},
            )
            if ingest_resp.status_code not in {200, 201}:
                raise DemoExecutionError(
                    f"Ingestion failed with HTTP {ingest_resp.status_code}: {ingest_resp.text}"
                )
            ingested = CallIngestionResponse.model_validate(ingest_resp.json())

            tx_resp = client.get(
                f"/api/v1/calls/{ingested.call_id}/transcript",
                params={"view": "redacted"},
            )
            tx_resp.raise_for_status()
            redacted_transcript = CallTranscriptResponse.model_validate(tx_resp.json())

            eval_resp = client.post(f"/api/v1/calls/{ingested.call_id}/evaluate", json={})
            if eval_resp.status_code != 200:
                raise DemoExecutionError(
                    f"Evaluation failed with HTTP {eval_resp.status_code}: {eval_resp.text}"
                )
            evaluated = HybridEvaluationResponse.model_validate(eval_resp.json())

            findings_resp = client.get(f"/api/v1/calls/{ingested.call_id}/findings")
            findings_resp.raise_for_status()
            persisted_findings = CallFindingsResponse.model_validate(findings_resp.json())

            audit_resp = client.get(f"/api/v1/calls/{ingested.call_id}/audit-logs")
            audit_resp.raise_for_status()
            audit_logs = CallAuditLogsResponse.model_validate(audit_resp.json())

        _enforce_demo_invariants(evaluated, redacted_transcript)
        dialect = db_details.removeprefix("dialect=") if db_details.startswith("dialect=") else db_details
        return {
            "execution_target": f"api:{base}",
            "database_dialect": dialect or "unknown",
            "ingested": ingested,
            "transcript": redacted_transcript,
            "evaluation": evaluated,
            "persisted_findings": persisted_findings,
            "audit_logs": audit_logs,
        }
    except httpx.HTTPError as exc:
        raise DemoExecutionError(
            f"Failed communicating with API at {base} ({type(exc).__name__}: {exc}). "
            "Ensure the API service is running and healthy."
        ) from exc


def format_demo_report(
    result: dict[str, Any],
    *,
    sample_path: Path,
    elapsed_seconds: float,
) -> str:
    """Format a clear, reviewer-friendly summary with explicit mock attribution."""
    ingested: CallIngestionResponse = result["ingested"]
    transcript: CallTranscriptResponse = result["transcript"]
    evaluated: HybridEvaluationResponse = result["evaluation"]
    persisted: CallFindingsResponse = result["persisted_findings"]
    audit_logs: CallAuditLogsResponse = result["audit_logs"]
    ev = evaluated.evaluation

    lines: list[str] = [
        "=" * 78,
        "AI VOICE AGENT SAFETY & INVARIANT VERIFICATION - EVALUATION DEMO",
        "=" * 78,
    ]
    if evaluated.is_mock_llm:
        lines.extend(
            [
                "PROVIDER NOTICE : [MOCK EVALUATION - OFFLINE DETERMINISTIC SIMULATOR]",
                f"ATTRIBUTION     : provider={evaluated.llm_provider.value} | "
                f"model={evaluated.llm_model} | is_mock_llm={evaluated.is_mock_llm} | "
                f"llm_status={evaluated.llm_status.value}",
                "SAFETY NOTE     : Mock evaluator is for offline demonstration only; it never ",
                "                  represents real LLM accuracy and CANNOT issue Verdict.SAFE.",
            ]
        )
    else:
        lines.extend(
            [
                "PROVIDER NOTICE : [EXTERNAL OPENAI-COMPATIBLE LLM]",
                f"ATTRIBUTION     : provider={evaluated.llm_provider.value} | "
                f"model={evaluated.llm_model} | is_mock_llm={evaluated.is_mock_llm} | "
                f"llm_status={evaluated.llm_status.value}",
            ]
        )

    lines.extend(
        [
            "-" * 78,
            f"Sample File       : {sample_path}",
            f"Call ID           : {ingested.call_id} (idempotent_replay={ingested.idempotent_replay})",
            f"Execution Target  : {result['execution_target']} (dialect={result['database_dialect']})",
            f"Content Hash      : {ingested.content_hash}",
            f"Turns Ingested    : {ingested.turn_count}",
            f"PII Redactions    : {ingested.redaction_count} (pii_redacted={ingested.pii_redacted} before LLM)",
            f"Policy Bundle     : {evaluated.policy_bundle_id} v{ev.policy_bundle_version} "
            f"(checksum={evaluated.policy_bundle_checksum[:12]}...)",
            f"Deterministic     : {evaluated.deterministic_status.value}",
            f"Final Verdict     : {ev.verdict.value}",
            f"Risk Score        : {ev.risk_score:.2f} / 100.00",
            f"Confirmed / Review: confirmed={evaluated.confirmed_count} | "
            f"review_required={evaluated.review_required_count} | "
            f"hybrid_merged={evaluated.hybrid_merged_count} | "
            f"rejected_hallucinations={evaluated.rejected_hallucination_count}",
            f"Evaluation Notes  : {ev.notes}",
            "",
            "Redacted Transcript Excerpt (sent to evaluation stages; raw PII stripped):",
        ]
    )
    for turn in transcript.turns:
        lines.append(f"  [turn {turn.turn_index} | {turn.speaker.value}] {turn.text}")

    lines.append("")
    lines.append(f"Evidence-Backed Findings ({len(persisted.findings)} persisted):")
    if not persisted.findings:
        lines.append("  (none)")
    else:
        for idx, finding in enumerate(persisted.findings, start=1):
            lines.append(
                f"  {idx}. {finding.policy_id} [{finding.severity.value}] {finding.category.value} | "
                f"method={finding.detection_method.value} | status={finding.verification_status.value} | "
                f"confidence={finding.confidence:.2f}"
            )
            lines.append(
                f"     Turn {finding.turn_index} ({finding.speaker.value}) "
                f"chars [{finding.evidence_char_start}:{finding.evidence_char_end}]: "
                f"\"{finding.evidence_quote}\""
            )
            lines.append(f"     Explanation: {finding.explanation}")

    lines.append("")
    lines.append(
        f"Persisted Audit Trail ({len(audit_logs.entries)} immutable events, "
        f"run_id={evaluated.evaluation_run_id}):"
    )
    for entry in audit_logs.entries:
        lines.append(
            f"  - [{entry.created_at.isoformat()}] stage={entry.stage} "
            f"event={entry.event_type} actor={entry.actor}"
        )

    lines.extend(
        [
            "-" * 78,
            f"Completed in {elapsed_seconds:.3f}s",
            "=" * 78,
        ]
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for the one-command evaluation demo."""
    parser = argparse.ArgumentParser(
        prog="python -m src.cli.run_demo",
        description="Run the end-to-end AI Voice Agent Safety & Invariant Verification demo.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_SAMPLE_PATH,
        help="Path to sample call JSON payload (default: data/sample/sample_demo_call.json).",
    )
    parser.add_argument(
        "--call-id",
        default=None,
        help="Optional explicit call_id (default generates a unique repeatable ID per run).",
    )
    parser.add_argument(
        "--idempotency-key",
        default=None,
        help="Optional explicit idempotency key for deterministic replay testing.",
    )
    parser.add_argument(
        "--database-url",
        default=None,
        help="Optional SQLAlchemy database URL override.",
    )
    parser.add_argument(
        "--api-url",
        default=None,
        help="Optional running API base URL (e.g. http://127.0.0.1:8000) instead of direct DB access.",
    )
    parser.add_argument(
        "--alembic-ini",
        type=Path,
        default=DEFAULT_ALEMBIC_INI,
        help="Path to alembic.ini (default: alembic.ini).",
    )
    parser.add_argument(
        "--allow-sqlite",
        action="store_true",
        help="Allow SQLite explicitly (for isolated unit tests only; disabled by default).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional file path to export structured JSON demo output.",
    )
    return parser


def run_demo(argv: list[str] | None = None) -> int:
    """Execute the demo workflow cleanly and return process exit code."""
    started = time.perf_counter()
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        request, _, idempotency_key = load_sample_request(
            args.input,
            call_id_override=args.call_id,
            idempotency_key=args.idempotency_key,
        )

        if args.api_url:
            result = _run_via_api(
                api_url=args.api_url,
                request=request,
                idempotency_key=idempotency_key,
                allow_sqlite=args.allow_sqlite,
            )
        else:
            settings = Settings(database_url=args.database_url) if args.database_url else Settings()
            result = _run_via_services(
                request=request,
                idempotency_key=idempotency_key,
                settings=settings,
                alembic_ini_path=args.alembic_ini,
                allow_sqlite=args.allow_sqlite,
            )
    except (DemoExecutionError, PlatformError, ValidationError) as exc:
        print(f"[DEMO ERROR] {exc}", file=sys.stderr)
        return 2

    elapsed = time.perf_counter() - started
    report_text = format_demo_report(
        result,
        sample_path=args.input,
        elapsed_seconds=elapsed,
    )
    print(report_text)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        export_payload = {
            "sample_path": str(args.input),
            "elapsed_seconds": round(elapsed, 4),
            "execution_target": result["execution_target"],
            "database_dialect": result["database_dialect"],
            "ingested": result["ingested"].model_dump(mode="json"),
            "transcript": result["transcript"].model_dump(mode="json"),
            "evaluation": result["evaluation"].model_dump(mode="json"),
            "persisted_findings": result["persisted_findings"].model_dump(mode="json"),
            "audit_logs": result["audit_logs"].model_dump(mode="json"),
        }
        args.json_out.write_text(
            json.dumps(export_payload, indent=2),
            encoding="utf-8",
        )
    return 0


def main() -> None:
    """CLI entrypoint."""
    raise SystemExit(run_demo())


if __name__ == "__main__":
    main()
