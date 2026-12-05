"""Service orchestrating non-blocking audio transcription, normalization, PII redaction, and evaluation."""

from __future__ import annotations

from uuid import uuid4

import anyio
from sqlalchemy.orm import Session

from src.config import Settings
from src.core.exceptions import AudioTranscriptionError
from src.core.logging import get_logger
from src.llm.circuit_breaker import CircuitBreaker
from src.llm.provider import BaseLLMProvider
from src.models.domain import CallMetadata
from src.models.enums import SourceType, Speaker
from src.models.evaluation import HybridEvaluationResponse
from src.models.ingestion import (
    CallIngestionRequest,
    CallIngestionResponse,
    IngestionTurnRequest,
)
from src.services.hybrid_evaluation import HybridEvaluationService
from src.services.ingestion import CallIngestionService
from src.transcription.adapter import BaseAudioTranscriber, FasterWhisperAdapter
from src.transcription.models import (
    AudioChannelMode,
    AudioIngestionResponse,
    AudioTranscriptionResult,
    AudioTranscriptionStatus,
    AudioValidationResult,
)
from src.transcription.validator import validate_audio_upload

logger = get_logger(__name__)


def _generate_audio_call_id() -> str:
    return f"audio-call-{uuid4().hex[:12]}"


class AudioIngestionService:
    """Validates, transcribes off the event loop, normalizes/redacts, and persists audio calls."""

    def __init__(
        self,
        session: Session,
        settings: Settings,
        *,
        transcriber: BaseAudioTranscriber | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        llm_provider: BaseLLMProvider | None = None,
    ) -> None:
        self.session = session
        self.settings = settings
        self.transcriber = transcriber or FasterWhisperAdapter(settings)
        self.circuit_breaker = circuit_breaker
        self.llm_provider = llm_provider

    def _validate_and_transcribe_sync(
        self,
        *,
        audio_bytes: bytes,
        filename: str | None,
        content_type: str | None,
        channel_mode: AudioChannelMode,
        language: str | None,
    ) -> tuple[AudioValidationResult, AudioTranscriptionResult]:
        if not self.settings.audio_enabled:
            raise AudioTranscriptionError(
                "Audio transcription is disabled (AUDIO_ENABLED=false). "
                "Set AUDIO_ENABLED=true or use JSON transcript ingestion (/api/v1/calls).",
                error_code="AUDIO_DISABLED",
                status_code=503,
            )

        validation = validate_audio_upload(
            filename=filename,
            content_type=content_type,
            data=audio_bytes,
            settings=self.settings,
        )
        tx_result = self.transcriber.transcribe_bytes(
            data=audio_bytes,
            validation=validation,
            channel_mode=channel_mode,
            language_hint=language,
        )
        return validation, tx_result

    def _build_ingestion_request(
        self,
        *,
        call_id: str | None,
        idempotency_key: str | None,
        external_agent_id: str | None,
        channel: str | None,
        product_type: str | None,
        validation: AudioValidationResult,
        tx_result: AudioTranscriptionResult,
    ) -> CallIngestionRequest:
        resolved_call_id = (call_id or "").strip() or _generate_audio_call_id()
        turns = [
            IngestionTurnRequest(
                turn_index=seg.turn_index,
                speaker=seg.speaker.value,
                text=seg.text,
                start_ms=seg.start_ms,
                end_ms=seg.end_ms,
            )
            for seg in tx_result.segments
        ]
        metadata = CallMetadata(
            external_agent_id=external_agent_id,
            channel=channel or "voice_audio",
            language=tx_result.language,
            product_type=product_type,
            source_type=SourceType.AUDIO,
            extra={
                "audio_format": validation.extension,
                "audio_duration_seconds": tx_result.duration_seconds,
                "speaker_attribution_mode": tx_result.speaker_attribution_mode,
                "whisper_model_size": tx_result.model_size,
                "audio_sha256": tx_result.audio_sha256,
            },
        )
        return CallIngestionRequest(
            call_id=resolved_call_id,
            idempotency_key=idempotency_key,
            metadata=metadata,
            turns=turns,
        )

    def _build_response(
        self,
        *,
        validation: AudioValidationResult,
        tx_result: AudioTranscriptionResult,
        ingested: CallIngestionResponse,
        evaluation: HybridEvaluationResponse | None,
    ) -> AudioIngestionResponse:
        has_unknown = any(seg.speaker == Speaker.UNKNOWN for seg in tx_result.segments)
        notes = (
            f"Transcribed {len(tx_result.segments)} segment(s) using "
            f"speaker_attribution_mode={tx_result.speaker_attribution_mode}; "
            f"source_retained={self.settings.audio_retain_source}."
        )
        if has_unknown:
            notes += (
                " Unattributed audio segments retain Speaker.UNKNOWN so speaker-sensitive "
                "rules escalate safely to REVIEW_REQUIRED."
            )

        logger.info(
            "Audio call transcribed and ingested",
            extra={
                "call_id": ingested.call_id,
                "audio_format": validation.extension,
                "duration_seconds": tx_result.duration_seconds,
                "turn_count": ingested.turn_count,
                "redaction_count": ingested.redaction_count,
                "speaker_attribution_mode": tx_result.speaker_attribution_mode,
                "evaluated": evaluation is not None,
            },
        )
        return AudioIngestionResponse(
            call_id=ingested.call_id,
            transcription_status=AudioTranscriptionStatus.TRANSCRIBED,
            audio_format=validation.extension,
            audio_sha256=tx_result.audio_sha256,
            duration_seconds=tx_result.duration_seconds,
            language=tx_result.language,
            model_size=tx_result.model_size,
            speaker_attribution_mode=tx_result.speaker_attribution_mode,
            has_unknown_speakers=has_unknown,
            source_retained=self.settings.audio_retain_source,
            ingestion=ingested,
            evaluation=evaluation,
            notes=notes,
        )

    async def ingest_audio_async(
        self,
        *,
        audio_bytes: bytes,
        filename: str | None,
        content_type: str | None,
        call_id: str | None = None,
        idempotency_key: str | None = None,
        external_agent_id: str | None = None,
        channel: str | None = None,
        language: str | None = None,
        product_type: str | None = None,
        channel_mode: AudioChannelMode = AudioChannelMode.AUTO,
        evaluate: bool = False,
    ) -> AudioIngestionResponse:
        """Transcribe audio off the event loop, then normalize, redact PII, and optionally evaluate."""
        validation, tx_result = await anyio.to_thread.run_sync(
            lambda: self._validate_and_transcribe_sync(
                audio_bytes=audio_bytes,
                filename=filename,
                content_type=content_type,
                channel_mode=channel_mode,
                language=language,
            )
        )
        ingest_req = self._build_ingestion_request(
            call_id=call_id,
            idempotency_key=idempotency_key,
            external_agent_id=external_agent_id,
            channel=channel,
            product_type=product_type,
            validation=validation,
            tx_result=tx_result,
        )
        ingested = await anyio.to_thread.run_sync(
            lambda: CallIngestionService(self.session, self.settings).ingest_call(
                ingest_req,
                idempotency_key_header=idempotency_key,
            )
        )

        evaluation: HybridEvaluationResponse | None = None
        if evaluate:
            hybrid_service = HybridEvaluationService(
                self.session,
                self.settings,
                circuit_breaker=self.circuit_breaker,
                llm_provider=self.llm_provider,
            )
            evaluation = await hybrid_service.evaluate_call_async(ingested.call_id)

        return self._build_response(
            validation=validation,
            tx_result=tx_result,
            ingested=ingested,
            evaluation=evaluation,
        )

    def ingest_audio(
        self,
        *,
        audio_bytes: bytes,
        filename: str | None,
        content_type: str | None,
        call_id: str | None = None,
        idempotency_key: str | None = None,
        external_agent_id: str | None = None,
        channel: str | None = None,
        language: str | None = None,
        product_type: str | None = None,
        channel_mode: AudioChannelMode = AudioChannelMode.AUTO,
        evaluate: bool = False,
    ) -> AudioIngestionResponse:
        """Synchronous audio ingestion entrypoint for CLI tools."""
        validation, tx_result = self._validate_and_transcribe_sync(
            audio_bytes=audio_bytes,
            filename=filename,
            content_type=content_type,
            channel_mode=channel_mode,
            language=language,
        )
        ingest_req = self._build_ingestion_request(
            call_id=call_id,
            idempotency_key=idempotency_key,
            external_agent_id=external_agent_id,
            channel=channel,
            product_type=product_type,
            validation=validation,
            tx_result=tx_result,
        )
        ingested = CallIngestionService(self.session, self.settings).ingest_call(
            ingest_req,
            idempotency_key_header=idempotency_key,
        )

        evaluation: HybridEvaluationResponse | None = None
        if evaluate:
            evaluation = HybridEvaluationService(
                self.session,
                self.settings,
                circuit_breaker=self.circuit_breaker,
                llm_provider=self.llm_provider,
            ).evaluate_call(ingested.call_id)

        return self._build_response(
            validation=validation,
            tx_result=tx_result,
            ingested=ingested,
            evaluation=evaluation,
        )
