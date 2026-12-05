"""Pydantic schemas and enums for optional lazy-loaded audio transcription."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.models.enums import Speaker
from src.models.evaluation import HybridEvaluationResponse
from src.models.ingestion import CallIngestionResponse


class AudioChannelMode(str, Enum):
    """Speaker attribution mode derived strictly from confirmed channel topology."""

    AUTO = "auto"
    MONO = "mono"
    DUAL_CHANNEL = "dual_channel"


class AudioTranscriptionStatus(str, Enum):
    """Explicit outcome status of the speech-to-text transcription stage."""

    TRANSCRIBED = "TRANSCRIBED"
    FAILED = "FAILED"


class AudioValidationResult(BaseModel):
    """Validated metadata computed from an uploaded audio stream before decoding."""

    model_config = ConfigDict(extra="forbid")

    filename: str
    extension: str
    mime_type: str | None = None
    size_bytes: int = Field(ge=1)
    audio_sha256: str = Field(min_length=64, max_length=64)
    wav_channels: int | None = None
    wav_sample_rate: int | None = None
    wav_sample_width: int | None = None
    wav_duration_seconds: float | None = None


class TranscriptionSegment(BaseModel):
    """Single transcribed speech segment mapped cleanly toward ConversationTurn."""

    model_config = ConfigDict(extra="forbid")

    turn_index: int = Field(ge=0)
    speaker: Speaker
    text: str = Field(min_length=1)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    channel_index: int | None = None
    speaker_attribution_source: Literal[
        "dual_channel_telephony",
        "diarized",
        "unknown_unattributed",
    ]


class AudioTranscriptionResult(BaseModel):
    """Complete output returned by an audio transcription adapter."""

    model_config = ConfigDict(extra="forbid")

    segments: list[TranscriptionSegment] = Field(min_length=1)
    language: str = Field(default="en", min_length=1)
    duration_seconds: float = Field(gt=0.0)
    model_size: str
    device: str
    compute_type: str
    channel_count: int | None = None
    speaker_attribution_mode: Literal[
        "dual_channel_telephony",
        "diarized",
        "unknown_unattributed",
    ]
    audio_sha256: str = Field(min_length=64, max_length=64)


class AudioIngestionResponse(BaseModel):
    """Structured response for audio upload, transcription, ingestion, and optional evaluation."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    transcription_status: AudioTranscriptionStatus
    audio_format: str
    audio_sha256: str
    duration_seconds: float = Field(gt=0.0)
    language: str
    model_size: str
    speaker_attribution_mode: str
    has_unknown_speakers: bool
    source_retained: bool
    ingestion: CallIngestionResponse
    evaluation: HybridEvaluationResponse | None = None
    notes: str
