"""Unit tests for modular PII detection and redaction."""

from __future__ import annotations

import pytest

from src.pii import (
    PIIDetectionConfig,
    PIIDetectionSpan,
    PIIDetector,
    PIIEntityType,
    PIIRedactor,
    PIIService,
)


def test_detector_and_redactor_are_independent_and_typed() -> None:
    text = "Reach me at alice.smith@example.com or +1-415-555-0199."
    detector = PIIDetector()
    spans = detector.detect(text)

    assert len(spans) == 2
    assert spans[0].entity_type == PIIEntityType.EMAIL
    assert spans[1].entity_type == PIIEntityType.PHONE
    # Span model never stores raw matched text
    assert not hasattr(spans[0], "raw_value")

    redactor = PIIRedactor()
    outcome = redactor.redact(text, spans, turn_index=3)
    assert outcome.redacted_text == "Reach me at [EMAIL_REDACTED] or [PHONE_REDACTED]."
    assert len(outcome.records) == 2
    assert outcome.records[0].turn_index == 3
    assert outcome.records[0].placeholder == "[EMAIL_REDACTED]"


def test_payment_card_luhn_filtering_avoids_false_positives() -> None:
    service = PIIService()
    # 4111-1111-1111-1111 passes Luhn; 1234-5678-9012-3456 does NOT pass Luhn.
    text = "Card 4111-1111-1111-1111 vs ref 1234-5678-9012-3456 and APR 18.5%."
    outcome = service.process_text(text, turn_index=0)

    assert "[CARD_REDACTED]" in outcome.redacted_text
    assert "4111-1111-1111-1111" not in outcome.redacted_text
    assert "1234-5678-9012-3456" in outcome.redacted_text
    assert "18.5%" in outcome.redacted_text
    assert len(outcome.records) == 1
    assert outcome.records[0].entity_type == PIIEntityType.PAYMENT_CARD


def test_gov_id_detection_requires_explicit_configuration() -> None:
    text = "My PAN is ABCDE1234F and SSN is 123-45-6789."

    default_service = PIIService(PIIDetectionConfig())
    default_out = default_service.process_text(text)
    assert default_out.records == []
    assert default_out.redacted_text == text

    enabled_service = PIIService(PIIDetectionConfig(detect_gov_id=True))
    enabled_out = enabled_service.process_text(text)
    assert len(enabled_out.records) == 2
    assert all(r.entity_type == PIIEntityType.GOV_ID for r in enabled_out.records)
    assert "ABCDE1234F" not in enabled_out.redacted_text
    assert "123-45-6789" not in enabled_out.redacted_text


def test_configurable_last4_and_disabled_redaction() -> None:
    text = "Call +91 98765 43210 for card 4532 0151 1283 0366."

    last4_service = PIIService(PIIDetectionConfig(preserve_last4=True))
    last4_out = last4_service.process_text(text)
    assert "[PHONE_REDACTED_****3210]" in last4_out.redacted_text
    assert "[CARD_REDACTED_****0366]" in last4_out.redacted_text

    disabled_service = PIIService(PIIDetectionConfig(enabled=False))
    disabled_out = disabled_service.process_text(text)
    assert disabled_out.redacted_text == text
    assert disabled_out.records == []


def test_adversarial_adjacent_and_multi_entity_patterns() -> None:
    service = PIIService(PIIDetectionConfig(detect_gov_id=True))
    text = "bob+tag@sub.bank.co.in,(555) 234-5678,4532015112830366,2345-6789-0123"
    outcome = service.process_text(text)

    assert "bob+tag@sub.bank.co.in" not in outcome.redacted_text
    assert "(555) 234-5678" not in outcome.redacted_text
    assert "4532015112830366" not in outcome.redacted_text
    assert "2345-6789-0123" not in outcome.redacted_text
    assert outcome.redacted_text == (
        "[EMAIL_REDACTED],[PHONE_REDACTED],[CARD_REDACTED],[GOV_ID_REDACTED]"
    )

    overlapping = [
        PIIDetectionSpan(
            entity_type=PIIEntityType.EMAIL,
            char_start=0,
            char_end=6,
            pattern_name="a",
        ),
        PIIDetectionSpan(
            entity_type=PIIEntityType.PHONE,
            char_start=4,
            char_end=10,
            pattern_name="b",
        ),
    ]
    with pytest.raises(ValueError, match="non-overlapping"):
        PIIRedactor().redact("0123456789", overlapping)
