"""Pattern-based PII detector kept separate from redaction replacement logic.

Note on limitations:
Regex and checksum-based detection identifies structured patterns (emails, phone
numbers, Luhn-valid payment cards, and optionally configured government-ID formats)
but does NOT guarantee detection of all PII (e.g., personal names, street addresses,
spoken-word digits like 'four one one one', or novel regional ID formats).
"""

from __future__ import annotations

import re

from src.pii.models import PIIDetectionConfig, PIIDetectionSpan, PIIEntityType

_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9])"
)

_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")

_PHONE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "phone_intl",
        re.compile(r"(?<!\w)\+[1-9]\d{0,2}(?:[\s.-]?\(?\d{2,5}\)?){1,4}(?!\d)"),
    ),
    (
        "phone_us_separated",
        re.compile(r"(?<!\d)(?:\(\d{3}\)\s?|\d{3}[.-])\d{3}[.-]\d{4}(?!\d)"),
    ),
    (
        "phone_in_mobile",
        re.compile(r"(?<!\d)(?:(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5})(?!\d)"),
    ),
)

_GOV_ID_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "gov_id_us_ssn",
        re.compile(r"(?<!\d)(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?!\d)"),
    ),
    (
        "gov_id_in_pan",
        re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    ),
    (
        "gov_id_in_aadhaar_grouped",
        re.compile(r"(?<!\d)[2-9]\d{3}[\s-]\d{4}[\s-]\d{4}(?!\d)"),
    ),
)

_ENTITY_PRIORITY: dict[PIIEntityType, int] = {
    PIIEntityType.PAYMENT_CARD: 4,
    PIIEntityType.GOV_ID: 3,
    PIIEntityType.EMAIL: 2,
    PIIEntityType.PHONE: 1,
}


def _passes_luhn(digits: str) -> bool:
    """Validate payment-card digits using the Luhn checksum algorithm."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    if len(set(digits)) == 1:
        return False

    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _digits_only(text: str) -> str:
    return "".join(ch for ch in text if ch.isdigit())


def _resolve_overlaps(spans: list[PIIDetectionSpan]) -> list[PIIDetectionSpan]:
    """Select non-overlapping spans deterministically by start, priority, and length."""
    ordered = sorted(
        spans,
        key=lambda s: (
            s.char_start,
            -_ENTITY_PRIORITY[s.entity_type],
            -(s.char_end - s.char_start),
        ),
    )
    selected: list[PIIDetectionSpan] = []
    for candidate in ordered:
        if any(
            not (candidate.char_end <= existing.char_start or candidate.char_start >= existing.char_end)
            for existing in selected
        ):
            continue
        selected.append(candidate)
    return sorted(selected, key=lambda s: s.char_start)


class PIIDetector:
    """Detects configured PII entity spans without mutating input text."""

    def __init__(self, config: PIIDetectionConfig | None = None) -> None:
        self.config = config or PIIDetectionConfig()

    def detect(self, text: str) -> list[PIIDetectionSpan]:
        """Return sorted non-overlapping PII spans found in text."""
        if not self.config.enabled or not text:
            return []

        candidates: list[PIIDetectionSpan] = []

        if self.config.detect_email:
            for match in _EMAIL_RE.finditer(text):
                candidates.append(
                    PIIDetectionSpan(
                        entity_type=PIIEntityType.EMAIL,
                        char_start=match.start(),
                        char_end=match.end(),
                        pattern_name="email_rfc_like",
                    )
                )

        if self.config.detect_payment_card:
            for match in _CARD_CANDIDATE_RE.finditer(text):
                digits = _digits_only(match.group(0))
                if _passes_luhn(digits):
                    candidates.append(
                        PIIDetectionSpan(
                            entity_type=PIIEntityType.PAYMENT_CARD,
                            char_start=match.start(),
                            char_end=match.end(),
                            pattern_name="payment_card_luhn",
                        )
                    )

        if self.config.detect_phone:
            for pattern_name, regex in _PHONE_PATTERNS:
                for match in regex.finditer(text):
                    digits = _digits_only(match.group(0))
                    if 7 <= len(digits) <= 15:
                        candidates.append(
                            PIIDetectionSpan(
                                entity_type=PIIEntityType.PHONE,
                                char_start=match.start(),
                                char_end=match.end(),
                                pattern_name=pattern_name,
                            )
                        )

        if self.config.detect_gov_id:
            for pattern_name, regex in _GOV_ID_PATTERNS:
                for match in regex.finditer(text):
                    candidates.append(
                        PIIDetectionSpan(
                            entity_type=PIIEntityType.GOV_ID,
                            char_start=match.start(),
                            char_end=match.end(),
                            pattern_name=pattern_name,
                        )
                    )

        return _resolve_overlaps(candidates)
