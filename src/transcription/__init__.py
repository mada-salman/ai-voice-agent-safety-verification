"""Optional lazy-loaded audio validation and transcription module."""

from src.transcription.adapter import BaseAudioTranscriber, FasterWhisperAdapter
from src.transcription.models import (
    AudioChannelMode,
    AudioIngestionResponse,
    AudioTranscriptionResult,
    AudioTranscriptionStatus,
    AudioValidationResult,
    TranscriptionSegment,
)
from src.transcription.validator import SUPPORTED_AUDIO_EXTENSIONS, validate_audio_upload

__all__ = [
    "AudioChannelMode",
    "AudioIngestionResponse",
    "AudioTranscriptionResult",
    "AudioTranscriptionStatus",
    "AudioValidationResult",
    "BaseAudioTranscriber",
    "FasterWhisperAdapter",
    "SUPPORTED_AUDIO_EXTENSIONS",
    "TranscriptionSegment",
    "validate_audio_upload",
]
