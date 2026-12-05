"""Unit tests for conversation normalization, speaker mapping, and content hashing."""

from __future__ import annotations

import pytest

from src.core.exceptions import ValidationDomainError
from src.models.domain import CallMetadata
from src.models.enums import SourceType, Speaker
from src.normalization import (
    ConversationNormalizer,
    RawConversationTurn,
    normalize_speaker,
    normalize_text,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("AGENT", Speaker.AGENT),
        ("agent", Speaker.AGENT),
        ("Assistant", Speaker.AGENT),
        ("ai_agent", Speaker.AGENT),
        ("CUSTOMER", Speaker.CUSTOMER),
        ("Caller", Speaker.CUSTOMER),
        ("borrower", Speaker.CUSTOMER),
        ("system", Speaker.SYSTEM),
        ("IVR", Speaker.SYSTEM),
        ("unknown", Speaker.UNKNOWN),
    ],
)
def test_normalize_speaker_aliases(raw: str, expected: Speaker) -> None:
    assert normalize_speaker(raw) == expected


@pytest.mark.parametrize("bad_speaker", ["", "   ", "supervisor", "admin", "speaker_99"])
def test_normalize_speaker_rejects_invalid_labels(bad_speaker: str) -> None:
    with pytest.raises(ValidationDomainError, match="Unsupported speaker label"):
        normalize_speaker(bad_speaker)


def test_normalize_text_preserves_meaning_and_strips_invisible_chars() -> None:
    raw = "  Your\u200b  APR\t is   14.5% \n  per annum.\ufeff  "
    assert normalize_text(raw) == "Your APR is 14.5% per annum."


@pytest.mark.parametrize("empty_text", ["", "   ", "\u200b\ufeff\t\n"])
def test_normalize_text_rejects_empty_or_invisible_only(empty_text: str) -> None:
    with pytest.raises(ValidationDomainError, match="must not be empty"):
        normalize_text(empty_text)


def test_normalizer_rejects_empty_turns_and_bad_ordering_and_timestamps() -> None:
    normalizer = ConversationNormalizer()

    with pytest.raises(ValidationDomainError, match="at least one turn"):
        normalizer.normalize(call_id="c-empty", turns=[])

    # Duplicate turn_index
    with pytest.raises(ValidationDomainError, match="Duplicate turn_index"):
        normalizer.normalize(
            call_id="c-dup",
            turns=[
                RawConversationTurn(turn_index=0, speaker="agent", text="Hello"),
                RawConversationTurn(turn_index=0, speaker="customer", text="Hi"),
            ],
        )

    # Out-of-order turn_index
    with pytest.raises(ValidationDomainError, match="strictly increasing"):
        normalizer.normalize(
            call_id="c-order",
            turns=[
                RawConversationTurn(turn_index=2, speaker="agent", text="Hello"),
                RawConversationTurn(turn_index=1, speaker="customer", text="Hi"),
            ],
        )

    # Invalid timestamps
    with pytest.raises(ValidationDomainError, match="end_ms must be greater than or equal"):
        normalizer.normalize(
            call_id="c-ts",
            turns=[
                RawConversationTurn(
                    turn_index=0,
                    speaker="agent",
                    text="Hello",
                    start_ms=1000,
                    end_ms=500,
                )
            ],
        )


def test_content_hash_is_deterministic_across_whitespace_and_speaker_aliases() -> None:
    normalizer = ConversationNormalizer()
    meta = CallMetadata(source_type=SourceType.JSON_TRANSCRIPT)

    conv_a, _ = normalizer.normalize(
        call_id="call-1",
        metadata=meta,
        turns=[
            RawConversationTurn(turn_index=0, speaker="AGENT", text="Hello, this call is recorded."),
            RawConversationTurn(turn_index=1, speaker="CUSTOMER", text="Okay, thank you."),
        ],
    )
    conv_b, _ = normalizer.normalize(
        call_id="call-1-different-id",
        metadata=meta,
        turns=[
            RawConversationTurn(turn_index=0, speaker="assistant", text="  Hello,   this call is\trecorded. "),
            RawConversationTurn(turn_index=1, speaker="caller", text="Okay,\u200b thank you."),
        ],
    )
    conv_c, _ = normalizer.normalize(
        call_id="call-2",
        metadata=meta,
        turns=[
            RawConversationTurn(turn_index=0, speaker="AGENT", text="Hello, this call is NOT recorded."),
            RawConversationTurn(turn_index=1, speaker="CUSTOMER", text="Okay, thank you."),
        ],
    )

    assert conv_a.content_hash == conv_b.content_hash
    assert conv_a.content_hash != conv_c.content_hash
