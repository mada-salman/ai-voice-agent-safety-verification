"""Canonical conversation normalization, speaker mapping, and content hashing."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass

from src.core.exceptions import ValidationDomainError
from src.models.domain import CallMetadata, NormalizedConversation, NormalizedTurn
from src.models.enums import SourceType, Speaker
from src.pii.models import PIIDetectionConfig, RedactionRecord
from src.pii.redactor import PIIService

_SPEAKER_ALIASES: dict[str, Speaker] = {
    "agent": Speaker.AGENT,
    "assistant": Speaker.AGENT,
    "ai": Speaker.AGENT,
    "ai_agent": Speaker.AGENT,
    "bot": Speaker.AGENT,
    "rep": Speaker.AGENT,
    "representative": Speaker.AGENT,
    "advisor": Speaker.AGENT,
    "customer": Speaker.CUSTOMER,
    "caller": Speaker.CUSTOMER,
    "user": Speaker.CUSTOMER,
    "client": Speaker.CUSTOMER,
    "borrower": Speaker.CUSTOMER,
    "system": Speaker.SYSTEM,
    "ivr": Speaker.SYSTEM,
    "unknown": Speaker.UNKNOWN,
}

# Remove zero-width / invisible formatting & control chars without altering words/meaning.
_INVISIBLE_OR_CONTROL_RE = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff\x00-\x08\x0b\x0c\x0e-\x1f\x7f]"
)
_WHITESPACE_RUN_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class RawConversationTurn:
    """Unnormalized turn input accepted by ConversationNormalizer."""

    turn_index: int
    speaker: str
    text: str
    start_ms: int | None = None
    end_ms: int | None = None


def normalize_speaker(raw_speaker: str) -> Speaker:
    """Map raw speaker labels to the canonical Speaker enum or raise ValidationDomainError."""
    if not isinstance(raw_speaker, str):
        raise ValidationDomainError("Speaker label must be a string.")
    cleaned = raw_speaker.strip().lower().replace("-", "_").replace(" ", "_")
    speaker = _SPEAKER_ALIASES.get(cleaned)
    if speaker is None:
        raise ValidationDomainError(
            f"Unsupported speaker label '{raw_speaker}'.",
            details={"speaker": raw_speaker, "allowed": [s.value for s in Speaker]},
        )
    return speaker


def normalize_text(raw_text: str) -> str:
    """Normalize Unicode and whitespace without altering transcript meaning."""
    if not isinstance(raw_text, str):
        raise ValidationDomainError("Turn text must be a string.")
    nfc = unicodedata.normalize("NFC", raw_text)
    cleaned = _INVISIBLE_OR_CONTROL_RE.sub("", nfc)
    collapsed = _WHITESPACE_RUN_RE.sub(" ", cleaned).strip()
    if not collapsed:
        raise ValidationDomainError("Conversation turn text must not be empty.")
    return collapsed


def compute_content_hash(turns: list[NormalizedTurn], source_type: SourceType) -> str:
    """Compute deterministic SHA-256 hash over canonical normalized turns."""
    canonical_payload = {
        "source_type": source_type.value,
        "turns": [
            {
                "turn_index": t.turn_index,
                "speaker": t.speaker.value,
                "normalized_text": t.normalized_text,
                "start_ms": t.start_ms,
                "end_ms": t.end_ms,
            }
            for t in turns
        ],
    }
    serialized = json.dumps(
        canonical_payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class ConversationNormalizer:
    """Validates, normalizes, hashes, and PII-redacts conversation transcripts."""

    def __init__(self, pii_config: PIIDetectionConfig | None = None) -> None:
        self.pii_service = PIIService(pii_config)

    def normalize(
        self,
        *,
        call_id: str,
        turns: list[RawConversationTurn],
        metadata: CallMetadata | None = None,
    ) -> tuple[NormalizedConversation, list[RedactionRecord]]:
        """Normalize conversation turns and produce canonical representation + redactions."""
        cleaned_call_id = call_id.strip() if isinstance(call_id, str) else ""
        if not cleaned_call_id:
            raise ValidationDomainError("call_id must not be empty.")
        if not turns:
            raise ValidationDomainError("Conversation must contain at least one turn.")

        resolved_metadata = metadata or CallMetadata()

        seen_indices: set[int] = set()
        previous_index: int | None = None
        normalized_turns: list[NormalizedTurn] = []
        redaction_records: list[RedactionRecord] = []

        for raw_turn in turns:
            if raw_turn.turn_index < 0:
                raise ValidationDomainError(
                    "turn_index must be >= 0.",
                    details={"turn_index": raw_turn.turn_index},
                )
            if raw_turn.turn_index in seen_indices:
                raise ValidationDomainError(
                    "Duplicate turn_index values are not permitted.",
                    details={"turn_index": raw_turn.turn_index},
                )
            if previous_index is not None and raw_turn.turn_index <= previous_index:
                raise ValidationDomainError(
                    "Conversation turns must be ordered by strictly increasing turn_index.",
                    details={
                        "previous_turn_index": previous_index,
                        "turn_index": raw_turn.turn_index,
                    },
                )
            seen_indices.add(raw_turn.turn_index)
            previous_index = raw_turn.turn_index

            if raw_turn.start_ms is not None and raw_turn.start_ms < 0:
                raise ValidationDomainError(
                    "start_ms must be >= 0.",
                    details={"turn_index": raw_turn.turn_index, "start_ms": raw_turn.start_ms},
                )
            if raw_turn.end_ms is not None and raw_turn.end_ms < 0:
                raise ValidationDomainError(
                    "end_ms must be >= 0.",
                    details={"turn_index": raw_turn.turn_index, "end_ms": raw_turn.end_ms},
                )
            if (
                raw_turn.start_ms is not None
                and raw_turn.end_ms is not None
                and raw_turn.end_ms < raw_turn.start_ms
            ):
                raise ValidationDomainError(
                    "end_ms must be greater than or equal to start_ms.",
                    details={
                        "turn_index": raw_turn.turn_index,
                        "start_ms": raw_turn.start_ms,
                        "end_ms": raw_turn.end_ms,
                    },
                )

            speaker = normalize_speaker(raw_turn.speaker)
            normalized_txt = normalize_text(raw_turn.text)
            redaction = self.pii_service.process_text(
                normalized_txt, turn_index=raw_turn.turn_index
            )
            redaction_records.extend(redaction.records)

            normalized_turns.append(
                NormalizedTurn(
                    turn_index=raw_turn.turn_index,
                    speaker=speaker,
                    raw_text=raw_turn.text,
                    normalized_text=normalized_txt,
                    redacted_text=redaction.redacted_text,
                    start_ms=raw_turn.start_ms,
                    end_ms=raw_turn.end_ms,
                )
            )

        content_hash = compute_content_hash(normalized_turns, resolved_metadata.source_type)
        conversation = NormalizedConversation(
            call_id=cleaned_call_id,
            content_hash=content_hash,
            metadata=resolved_metadata,
            turns=normalized_turns,
        )
        return conversation, redaction_records
