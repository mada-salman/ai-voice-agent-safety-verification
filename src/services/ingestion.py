"""Business logic for call ingestion, idempotency, persistence, and transcript access."""

from __future__ import annotations

import hmac
from datetime import datetime, timezone
from typing import Literal

from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from src.config import Settings
from src.core.exceptions import (
    DatabasePersistenceError,
    DuplicateResourceError,
    ResourceNotFoundError,
    RestrictedAccessError,
    ValidationDomainError,
)
from src.core.logging import get_logger
from src.db.models import CallORM, ConversationTurnORM, PIIRedactionORM
from src.models.domain import CallMetadata
from src.models.enums import (
    CallProcessingStatus,
    LLMStatus,
    SourceType,
    Speaker,
    Verdict,
)
from src.models.ingestion import (
    CallDetailResponse,
    CallIngestionRequest,
    CallIngestionResponse,
    CallTranscriptResponse,
    RedactionSummaryItem,
    TranscriptTurnView,
)
from src.normalization import ConversationNormalizer, RawConversationTurn
from src.pii.models import PIIDetectionConfig, PIIEntityType
from src.repositories.call_repository import CallRepository

logger = get_logger(__name__)


def build_pii_config(settings: Settings) -> PIIDetectionConfig:
    """Build PII detection configuration from validated runtime settings."""
    return PIIDetectionConfig(
        enabled=settings.pii_redaction_enabled,
        detect_email=settings.pii_detect_email,
        detect_phone=settings.pii_detect_phone,
        detect_payment_card=settings.pii_detect_payment_card,
        detect_gov_id=settings.pii_detect_gov_id,
        preserve_last4=settings.pii_preserve_last4,
    )


def _resolve_idempotency_key(
    request_key: str | None,
    header_key: str | None,
) -> str | None:
    cleaned_req = request_key.strip() if request_key else None
    cleaned_hdr = header_key.strip() if header_key else None
    if header_key is not None and not cleaned_hdr:
        raise ValidationDomainError("Idempotency-Key header must not be blank.")
    if cleaned_req and cleaned_hdr and cleaned_req != cleaned_hdr:
        raise ValidationDomainError(
            "Idempotency-Key header does not match body idempotency_key."
        )
    return cleaned_hdr or cleaned_req


def _to_ingestion_response(
    record: CallORM,
    *,
    idempotent_replay: bool,
) -> CallIngestionResponse:
    return CallIngestionResponse(
        call_id=record.call_id,
        status=CallProcessingStatus(record.status),
        content_hash=record.content_hash,
        turn_count=record.turn_count,
        redaction_count=record.redaction_count,
        pii_redacted=record.pii_redacted,
        idempotent_replay=idempotent_replay,
        created_at=record.created_at,
        metadata=CallMetadata.model_validate(record.metadata_json),
    )


class CallIngestionService:
    """Orchestrates normalization, PII redaction, idempotent storage, and safe retrieval."""

    def __init__(self, session: Session, settings: Settings) -> None:
        self.repo = CallRepository(session)
        self.settings = settings
        self.normalizer = ConversationNormalizer(build_pii_config(settings))

    def ingest_call(
        self,
        payload: CallIngestionRequest,
        *,
        idempotency_key_header: str | None = None,
    ) -> CallIngestionResponse:
        """Validate, normalize, redact PII, and persist a call atomically."""
        effective_idem_key = _resolve_idempotency_key(
            payload.idempotency_key,
            idempotency_key_header,
        )

        raw_turns = [
            RawConversationTurn(
                turn_index=t.turn_index,
                speaker=t.speaker,
                text=t.text,
                start_ms=t.start_ms,
                end_ms=t.end_ms,
            )
            for t in payload.turns
        ]
        normalized, redactions = self.normalizer.normalize(
            call_id=payload.call_id,
            turns=raw_turns,
            metadata=payload.metadata,
        )

        # Idempotency & duplicate checks prior to insert
        if effective_idem_key is not None:
            existing_by_key = self.repo.get_by_idempotency_key(effective_idem_key)
            if existing_by_key is not None:
                if (
                    existing_by_key.content_hash == normalized.content_hash
                    and existing_by_key.call_id == normalized.call_id
                ):
                    logger.info(
                        "Idempotent call replay by idempotency key",
                        extra={"call_id": existing_by_key.call_id},
                    )
                    return _to_ingestion_response(existing_by_key, idempotent_replay=True)
                raise DuplicateResourceError(
                    "Idempotency key has already been used for a different call submission.",
                    details={"existing_call_id": existing_by_key.call_id},
                )

        existing_by_id = self.repo.get_by_call_id(normalized.call_id)
        if existing_by_id is not None:
            if existing_by_id.content_hash == normalized.content_hash:
                logger.info(
                    "Idempotent call replay by call_id and content_hash",
                    extra={"call_id": existing_by_id.call_id},
                )
                return _to_ingestion_response(existing_by_id, idempotent_replay=True)
            raise DuplicateResourceError(
                "A call with this call_id already exists with different content.",
                details={"call_id": normalized.call_id},
            )

        now = datetime.now(timezone.utc)
        call_orm = CallORM(
            call_id=normalized.call_id,
            external_agent_id=normalized.metadata.external_agent_id,
            source_type=normalized.metadata.source_type.value,
            idempotency_key=effective_idem_key,
            content_hash=normalized.content_hash,
            status=CallProcessingStatus.QUEUED.value,
            verdict=None,
            risk_score=None,
            llm_status=None,
            policy_bundle_version=None,
            metadata_json=normalized.metadata.model_dump(mode="json"),
            turn_count=len(normalized.turns),
            redaction_count=len(redactions),
            pii_redacted=self.settings.pii_redaction_enabled,
            created_at=now,
            updated_at=now,
            completed_at=None,
        )

        turn_orms = [
            ConversationTurnORM(
                call_id=normalized.call_id,
                turn_index=t.turn_index,
                speaker=t.speaker.value,
                raw_text=t.raw_text,
                normalized_text=t.normalized_text,
                redacted_text=t.redacted_text,
                start_ms=t.start_ms,
                end_ms=t.end_ms,
            )
            for t in normalized.turns
        ]

        redaction_orms = [
            PIIRedactionORM(
                call_id=normalized.call_id,
                turn_index=r.turn_index,
                entity_type=r.entity_type.value,
                char_start=r.char_start,
                char_end=r.char_end,
                placeholder=r.placeholder,
                created_at=now,
            )
            for r in redactions
        ]

        try:
            saved = self.repo.create_call_bundle(
                call=call_orm,
                turns=turn_orms,
                redactions=redaction_orms,
            )
        except IntegrityError as exc:
            # Handle concurrent duplicate race safely
            existing = self.repo.get_by_call_id(normalized.call_id)
            if existing is not None and existing.content_hash == normalized.content_hash:
                return _to_ingestion_response(existing, idempotent_replay=True)
            raise DuplicateResourceError(
                "Duplicate call submission detected during persistence.",
                details={"call_id": normalized.call_id},
            ) from exc
        except SQLAlchemyError as exc:
            logger.error(
                "Database transaction failed during call ingestion",
                extra={"call_id": normalized.call_id, "error_type": type(exc).__name__},
            )
            raise DatabasePersistenceError(
                "Failed to persist ingested call record.",
                details={"call_id": normalized.call_id},
            ) from exc

        # Never log raw transcript text or PII values.
        logger.info(
            "Call ingested and persisted",
            extra={
                "call_id": saved.call_id,
                "turn_count": saved.turn_count,
                "redaction_count": saved.redaction_count,
                "content_hash": saved.content_hash,
            },
        )
        return _to_ingestion_response(saved, idempotent_replay=False)

    def get_call_detail(self, call_id: str) -> CallDetailResponse:
        """Fetch stored metadata and status for a call."""
        record = self.repo.get_by_call_id(call_id)
        if record is None:
            raise ResourceNotFoundError(
                f"Call '{call_id}' was not found.",
                details={"call_id": call_id},
            )

        return CallDetailResponse(
            call_id=record.call_id,
            external_agent_id=record.external_agent_id,
            source_type=SourceType(record.source_type),
            status=CallProcessingStatus(record.status),
            verdict=Verdict(record.verdict) if record.verdict else None,
            risk_score=float(record.risk_score) if record.risk_score is not None else None,
            llm_status=LLMStatus(record.llm_status) if record.llm_status else None,
            policy_bundle_version=record.policy_bundle_version,
            content_hash=record.content_hash,
            turn_count=record.turn_count,
            redaction_count=record.redaction_count,
            pii_redacted=record.pii_redacted,
            metadata=CallMetadata.model_validate(record.metadata_json),
            created_at=record.created_at,
            updated_at=record.updated_at,
            completed_at=record.completed_at,
        )

    def get_call_transcript(
        self,
        call_id: str,
        *,
        view: Literal["redacted", "raw"] = "redacted",
        restricted_token: str | None = None,
    ) -> CallTranscriptResponse:
        """Return redacted transcript by default; gate raw original evidence strictly."""
        if view == "raw":
            if not self.settings.allow_raw_transcript_access:
                logger.warning(
                    "Denied raw transcript request because restricted access is disabled",
                    extra={"call_id": call_id},
                )
                raise RestrictedAccessError(
                    "Access to original unredacted transcripts is disabled."
                )

            expected = self.settings.restricted_access_token.get_secret_value().strip()
            provided = (restricted_token or "").strip()
            if not expected or not provided or not hmac.compare_digest(provided, expected):
                logger.warning(
                    "Denied raw transcript request due to missing or invalid access token",
                    extra={"call_id": call_id},
                )
                raise RestrictedAccessError(
                    "Valid restricted access credentials are required to view raw transcripts."
                )

            logger.info(
                "Authorized raw transcript access",
                extra={"call_id": call_id},
            )

        record = self.repo.get_by_call_id(
            call_id,
            include_turns=True,
            include_redactions=True,
        )
        if record is None:
            raise ResourceNotFoundError(
                f"Call '{call_id}' was not found.",
                details={"call_id": call_id},
            )

        turns = [
            TranscriptTurnView(
                turn_index=t.turn_index,
                speaker=Speaker(t.speaker),
                text=t.raw_text if view == "raw" else t.redacted_text,
                start_ms=t.start_ms,
                end_ms=t.end_ms,
            )
            for t in record.turns
        ]
        redactions = [
            RedactionSummaryItem(
                turn_index=r.turn_index,
                entity_type=PIIEntityType(r.entity_type),
                char_start=r.char_start,
                char_end=r.char_end,
                placeholder=r.placeholder,
            )
            for r in record.redactions
        ]

        return CallTranscriptResponse(
            call_id=record.call_id,
            representation=view,
            content_hash=record.content_hash,
            pii_redacted=record.pii_redacted,
            redaction_count=record.redaction_count,
            turns=turns,
            redactions=redactions,
        )
