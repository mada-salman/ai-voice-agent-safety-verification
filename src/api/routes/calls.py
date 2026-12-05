"""Versioned call ingestion, evaluation, findings, and audit log endpoints."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, Header, Query, Request, Response, status
from sqlalchemy.orm import Session

from src.api.dependencies import get_app_settings, get_db_session
from src.config import Settings
from src.core.exceptions import AudioTranscriptionError
from src.llm.factory import build_llm_provider
from src.models.evaluation import (
    CallAuditLogsResponse,
    CallFindingsResponse,
    DeterministicEvaluationResponse,
    HybridEvaluationResponse,
)
from src.models.ingestion import (
    CallDetailResponse,
    CallIngestionRequest,
    CallIngestionResponse,
    CallTranscriptResponse,
)
from src.services.audio_ingestion import AudioIngestionService
from src.services.evaluation import DeterministicEvaluationService
from src.services.hybrid_evaluation import HybridEvaluationService
from src.services.ingestion import CallIngestionService
from src.transcription.adapter import FasterWhisperAdapter
from src.transcription.models import AudioChannelMode, AudioIngestionResponse

router = APIRouter(prefix="/calls", tags=["Calls"])


@router.post(
    "",
    response_model=CallIngestionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Ingest and normalize a voice-agent conversation transcript",
)
def ingest_call(
    payload: CallIngestionRequest,
    response: Response,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    session: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> CallIngestionResponse:
    """Validate, normalize, redact PII, and persist a call transcript."""
    service = CallIngestionService(session, settings)
    result = service.ingest_call(payload, idempotency_key_header=idempotency_key)
    if result.idempotent_replay:
        response.status_code = status.HTTP_200_OK
    return result


async def _read_audio_request_bytes(
    request: Request,
    *,
    filename: str | None,
    max_file_bytes: int,
) -> tuple[bytes, str | None, str | None]:
    raw_ct = (request.headers.get("content-type") or "").strip()
    lower_ct = raw_ct.lower()

    if lower_ct.startswith("multipart/form-data"):
        try:
            form = await request.form()
        except Exception as exc:
            raise AudioTranscriptionError(
                "Multipart audio upload requires optional 'python-multipart' or sending raw binary audio bytes with Content-Type: audio/*.",
                error_code="AUDIO_MULTIPART_UNAVAILABLE",
                status_code=415,
            ) from exc
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise AudioTranscriptionError(
                "Multipart form upload must include an audio file field named 'file'.",
                error_code="INVALID_AUDIO_MULTIPART",
                status_code=422,
            )
        buf = bytearray()
        while chunk := await upload.read(65536):
            buf.extend(chunk)
            if len(buf) > max_file_bytes:
                raise AudioTranscriptionError(
                    f"Audio file exceeds maximum allowed size of {max_file_bytes} bytes.",
                    error_code="AUDIO_FILE_TOO_LARGE",
                    status_code=413,
                    details={"max_file_bytes": max_file_bytes},
                )
        resolved_name = filename or getattr(upload, "filename", None)
        resolved_ct = getattr(upload, "content_type", None)
        return bytes(buf), resolved_name, resolved_ct

    content_length_hdr = request.headers.get("content-length")
    if content_length_hdr:
        try:
            declared_len = int(content_length_hdr)
        except ValueError:
            declared_len = 0
        if declared_len > max_file_bytes:
            raise AudioTranscriptionError(
                f"Audio payload Content-Length ({declared_len} bytes) exceeds limit of {max_file_bytes} bytes.",
                error_code="AUDIO_FILE_TOO_LARGE",
                status_code=413,
                details={"size_bytes": declared_len, "max_file_bytes": max_file_bytes},
            )

    chunks = bytearray()
    async for chunk in request.stream():
        chunks.extend(chunk)
        if len(chunks) > max_file_bytes:
            raise AudioTranscriptionError(
                f"Audio file exceeds maximum allowed size of {max_file_bytes} bytes.",
                error_code="AUDIO_FILE_TOO_LARGE",
                status_code=413,
                details={"max_file_bytes": max_file_bytes},
            )

    resolved_name = filename or request.headers.get("x-audio-filename")
    return bytes(chunks), resolved_name, raw_ct or None


@router.post(
    "/audio",
    response_model=AudioIngestionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and transcribe audio via lazy faster-whisper, then normalize, redact PII, and optionally evaluate",
)
async def ingest_audio_call(
    request: Request,
    response: Response,
    call_id: str | None = Query(default=None, min_length=1, max_length=128),
    filename: str | None = Query(default=None, min_length=1, max_length=255),
    external_agent_id: str | None = Query(default=None, max_length=128),
    channel: str | None = Query(default="voice_audio", max_length=64),
    language: str | None = Query(default=None, max_length=32),
    product_type: str | None = Query(default=None, max_length=64),
    channel_mode: AudioChannelMode = Query(default=AudioChannelMode.AUTO),
    evaluate: bool = Query(default=False),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    session: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> AudioIngestionResponse:
    """Ingest raw audio safely off the event loop without retaining unencrypted source files."""
    if not settings.audio_enabled:
        raise AudioTranscriptionError(
            "Audio transcription is disabled (AUDIO_ENABLED=false). "
            "Enable AUDIO_ENABLED=true or use JSON transcript ingestion (/api/v1/calls).",
            error_code="AUDIO_DISABLED",
            status_code=503,
        )

    audio_bytes, resolved_filename, resolved_ct = await _read_audio_request_bytes(
        request,
        filename=filename,
        max_file_bytes=settings.audio_max_file_bytes,
    )

    transcriber = getattr(request.app.state, "audio_transcriber", None)
    if transcriber is None:
        transcriber = FasterWhisperAdapter(settings)
        request.app.state.audio_transcriber = transcriber

    circuit_breaker = getattr(request.app.state, "llm_circuit_breaker", None)
    llm_transport = getattr(request.app.state, "llm_transport", None)
    llm_async_transport = getattr(request.app.state, "llm_async_transport", None) or (
        llm_transport if hasattr(llm_transport, "handle_async_request") else None
    )
    provider = build_llm_provider(
        settings,
        circuit_breaker=circuit_breaker,
        transport=llm_transport,
        async_transport=llm_async_transport,
    )

    service = AudioIngestionService(
        session,
        settings,
        transcriber=transcriber,
        circuit_breaker=circuit_breaker,
        llm_provider=provider,
    )
    result = await service.ingest_audio_async(
        audio_bytes=audio_bytes,
        filename=resolved_filename,
        content_type=resolved_ct,
        call_id=call_id,
        idempotency_key=idempotency_key,
        external_agent_id=external_agent_id,
        channel=channel,
        language=language,
        product_type=product_type,
        channel_mode=channel_mode,
        evaluate=evaluate,
    )
    if result.ingestion.idempotent_replay:
        response.status_code = status.HTTP_200_OK
    return result


@router.get(
    "/{call_id}",
    response_model=CallDetailResponse,
    summary="Retrieve call metadata and processing status",
)
def get_call_detail(
    call_id: str,
    session: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> CallDetailResponse:
    """Retrieve stored metadata and lifecycle status for a call."""
    service = CallIngestionService(session, settings)
    return service.get_call_detail(call_id)


@router.get(
    "/{call_id}/transcript",
    response_model=CallTranscriptResponse,
    summary="Retrieve permitted call transcript representation",
)
def get_call_transcript(
    call_id: str,
    view: Literal["redacted", "raw"] = Query(default="redacted"),
    restricted_token: str | None = Header(
        default=None, alias="X-Restricted-Access-Token"
    ),
    session: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> CallTranscriptResponse:
    """Return PII-redacted transcript by default; gate raw original evidence strictly."""
    service = CallIngestionService(session, settings)
    return service.get_call_transcript(
        call_id,
        view=view,
        restricted_token=restricted_token,
    )


@router.post(
    "/{call_id}/evaluate",
    response_model=HybridEvaluationResponse,
    summary="Execute hybrid deterministic + LLM safety evaluation for an ingested call",
)
async def evaluate_call_hybrid(
    call_id: str,
    request: Request,
    session: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> HybridEvaluationResponse:
    """Run non-blocking deterministic + LLM evaluation, verification, and adjudication."""
    circuit_breaker = getattr(request.app.state, "llm_circuit_breaker", None)
    llm_transport = getattr(request.app.state, "llm_transport", None)
    llm_async_transport = getattr(request.app.state, "llm_async_transport", None) or (
        llm_transport
        if hasattr(llm_transport, "handle_async_request")
        else None
    )

    provider = build_llm_provider(
        settings,
        circuit_breaker=circuit_breaker,
        transport=llm_transport,
        async_transport=llm_async_transport,
    )
    service = HybridEvaluationService(
        session,
        settings,
        circuit_breaker=circuit_breaker,
        llm_provider=provider,
    )
    return await service.evaluate_call_async(call_id)


@router.post(
    "/{call_id}/evaluate/deterministic",
    response_model=DeterministicEvaluationResponse,
    summary="Execute deterministic policy evaluation for an ingested call",
)
def evaluate_call_deterministic(
    call_id: str,
    session: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> DeterministicEvaluationResponse:
    """Evaluate a call's redacted transcript against the active YAML policy bundle."""
    service = DeterministicEvaluationService(session, settings)
    return service.evaluate_call(call_id)


@router.get(
    "/{call_id}/findings",
    response_model=CallFindingsResponse,
    summary="Retrieve persisted evaluation status and violation findings",
)
def get_call_findings(
    call_id: str,
    session: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> CallFindingsResponse:
    """Return persisted evaluation metadata and evidence-backed violation findings."""
    service = DeterministicEvaluationService(session, settings)
    return service.get_call_findings(call_id)


@router.get(
    "/{call_id}/audit-logs",
    response_model=CallAuditLogsResponse,
    summary="Retrieve chronological append-only audit logs for a call",
)
def get_call_audit_logs(
    call_id: str,
    session: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> CallAuditLogsResponse:
    """Return immutable evaluation audit trail entries for a call."""
    service = DeterministicEvaluationService(session, settings)
    return service.get_audit_logs(call_id)
