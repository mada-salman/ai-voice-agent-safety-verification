"""Optional CLI utility to upload/transcribe a local audio file into the safety pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from src.cli.run_demo import DEFAULT_ALEMBIC_INI, DemoExecutionError, _verify_database_and_migrations
from src.config import Settings
from src.core.exceptions import PlatformError
from src.db.session import create_db_engine, create_session_factory
from src.services.audio_ingestion import AudioIngestionService
from src.transcription.models import AudioChannelMode


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for optional audio file ingestion."""
    parser = argparse.ArgumentParser(
        prog="python -m src.cli.ingest_audio",
        description="Transcribe an audio call via lazy faster-whisper and ingest into safety verification.",
    )
    parser.add_argument("--input", type=Path, required=True, help="Path to local audio file.")
    parser.add_argument("--call-id", default=None, help="Optional explicit call_id.")
    parser.add_argument(
        "--channel-mode",
        choices=[m.value for m in AudioChannelMode],
        default=AudioChannelMode.AUTO.value,
        help="Channel speaker attribution mode (default: auto).",
    )
    parser.add_argument("--language", default=None, help="Optional ISO language hint (e.g. en).")
    parser.add_argument("--external-agent-id", default=None, help="Optional agent identifier.")
    parser.add_argument("--product-type", default=None, help="Optional product category.")
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run hybrid safety evaluation immediately after ingestion.",
    )
    parser.add_argument("--database-url", default=None, help="Optional SQLAlchemy database URL.")
    parser.add_argument("--alembic-ini", type=Path, default=DEFAULT_ALEMBIC_INI)
    parser.add_argument(
        "--allow-sqlite",
        action="store_true",
        help="Allow SQLite explicitly (for isolated tests only; disabled by default).",
    )
    return parser


def run_audio_ingest(argv: list[str] | None = None) -> int:
    """Execute optional audio transcription + ingestion and print structured JSON summary."""
    args = build_parser().parse_args(argv)
    if not args.input.exists() or not args.input.is_file():
        print(f"[AUDIO ERROR] Audio file not found: {args.input}", file=sys.stderr)
        return 2

    try:
        settings = Settings(database_url=args.database_url) if args.database_url else Settings()
        engine = create_db_engine(settings)
        try:
            _verify_database_and_migrations(
                engine,
                database_url=settings.database_url,
                alembic_ini_path=args.alembic_ini,
                allow_sqlite=args.allow_sqlite,
            )
            session_factory = create_session_factory(engine)
            audio_bytes = args.input.read_bytes()
            with session_factory() as session:
                service = AudioIngestionService(session, settings)
                result = service.ingest_audio(
                    audio_bytes=audio_bytes,
                    filename=args.input.name,
                    content_type=None,
                    call_id=args.call_id,
                    external_agent_id=args.external_agent_id,
                    language=args.language,
                    product_type=args.product_type,
                    channel_mode=AudioChannelMode(args.channel_mode),
                    evaluate=args.evaluate,
                )
        finally:
            engine.dispose()
    except (DemoExecutionError, PlatformError, ValidationError) as exc:
        print(f"[AUDIO ERROR] {exc}", file=sys.stderr)
        return 2

    print(json.dumps(result.model_dump(mode="json"), indent=2))
    return 0


def main() -> None:
    """CLI entrypoint."""
    raise SystemExit(run_audio_ingest())


if __name__ == "__main__":
    main()
