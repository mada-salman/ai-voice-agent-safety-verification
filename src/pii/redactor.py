"""PII redaction service replacing detected spans with consistent placeholders."""

from __future__ import annotations

from src.pii.detector import PIIDetector
from src.pii.models import (
    PIIDetectionConfig,
    PIIDetectionSpan,
    PIIEntityType,
    RedactionRecord,
    TextRedactionOutcome,
)

_DEFAULT_PLACEHOLDERS: dict[PIIEntityType, str] = {
    PIIEntityType.EMAIL: "[EMAIL_REDACTED]",
    PIIEntityType.PHONE: "[PHONE_REDACTED]",
    PIIEntityType.PAYMENT_CARD: "[CARD_REDACTED]",
    PIIEntityType.GOV_ID: "[GOV_ID_REDACTED]",
}


def _build_placeholder(
    entity_type: PIIEntityType,
    matched_text: str,
    preserve_last4: bool,
) -> str:
    if preserve_last4 and entity_type in {PIIEntityType.PAYMENT_CARD, PIIEntityType.PHONE}:
        digits = "".join(ch for ch in matched_text if ch.isdigit())
        if len(digits) >= 4:
            prefix = "CARD" if entity_type == PIIEntityType.PAYMENT_CARD else "PHONE"
            return f"[{prefix}_REDACTED_****{digits[-4:]}]"
    return _DEFAULT_PLACEHOLDERS[entity_type]


class PIIRedactor:
    """Applies deterministic placeholder replacements for detected PII spans."""

    def __init__(self, config: PIIDetectionConfig | None = None) -> None:
        self.config = config or PIIDetectionConfig()

    def redact(
        self,
        text: str,
        spans: list[PIIDetectionSpan],
        *,
        turn_index: int = 0,
    ) -> TextRedactionOutcome:
        """Replace non-overlapping spans in text and return typed RedactionRecords."""
        if not self.config.enabled or not spans:
            return TextRedactionOutcome(redacted_text=text, records=[])

        ordered_spans = sorted(spans, key=lambda s: s.char_start)
        chunks: list[str] = []
        records: list[RedactionRecord] = []
        cursor = 0

        for span in ordered_spans:
            if span.char_start < cursor or span.char_end > len(text):
                raise ValueError("Spans must be non-overlapping and within text bounds")
            chunks.append(text[cursor : span.char_start])
            matched = text[span.char_start : span.char_end]
            placeholder = _build_placeholder(
                span.entity_type,
                matched,
                self.config.preserve_last4,
            )
            chunks.append(placeholder)
            records.append(
                RedactionRecord(
                    turn_index=turn_index,
                    entity_type=span.entity_type,
                    char_start=span.char_start,
                    char_end=span.char_end,
                    placeholder=placeholder,
                )
            )
            cursor = span.char_end

        chunks.append(text[cursor:])
        return TextRedactionOutcome(redacted_text="".join(chunks), records=records)


class PIIService:
    """Coordinated PII detection and redaction facade."""

    def __init__(self, config: PIIDetectionConfig | None = None) -> None:
        self.config = config or PIIDetectionConfig()
        self.detector = PIIDetector(self.config)
        self.redactor = PIIRedactor(self.config)

    def process_text(self, text: str, *, turn_index: int = 0) -> TextRedactionOutcome:
        """Detect and redact PII in text while returning non-sensitive audit records."""
        if not self.config.enabled:
            return TextRedactionOutcome(redacted_text=text, records=[])
        spans = self.detector.detect(text)
        return self.redactor.redact(text, spans, turn_index=turn_index)
