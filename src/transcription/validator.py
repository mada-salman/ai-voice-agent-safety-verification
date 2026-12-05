"""Strict audio file type, signature, size, and WAV duration validation."""

from __future__ import annotations

import hashlib
import io
import wave
from pathlib import Path

from src.config import Settings
from src.core.exceptions import AudioTranscriptionError, ValidationDomainError
from src.transcription.models import AudioValidationResult

SUPPORTED_AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".wav", ".mp3", ".m4a", ".mp4", ".ogg", ".flac", ".webm"}
)

MIME_TO_EXTENSION: dict[str, str] = {
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/vnd.wave": ".wav",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/m4a": ".m4a",
    "video/mp4": ".mp4",
    "audio/ogg": ".ogg",
    "application/ogg": ".ogg",
    "audio/flac": ".flac",
    "audio/x-flac": ".flac",
    "audio/webm": ".webm",
}


def _normalize_mime(raw_content_type: str | None) -> str | None:
    if not raw_content_type:
        return None
    cleaned = raw_content_type.split(";", 1)[0].strip().lower()
    return cleaned or None


def _matches_magic_bytes(extension: str, data: bytes) -> bool:
    if extension == ".wav":
        return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"
    if extension == ".mp3":
        if data[:3] == b"ID3":
            return True
        return len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0
    if extension in {".m4a", ".mp4"}:
        return len(data) >= 8 and data[4:8] == b"ftyp"
    if extension == ".ogg":
        return len(data) >= 4 and data[:4] == b"OggS"
    if extension == ".flac":
        return len(data) >= 4 and data[:4] == b"fLaC"
    if extension == ".webm":
        return len(data) >= 4 and data[:4] == b"\x1a\x45\xdf\xa3"
    return False


def validate_audio_upload(
    *,
    filename: str | None,
    content_type: str | None,
    data: bytes,
    settings: Settings,
) -> AudioValidationResult:
    """Validate audio format, magic bytes, file size, and structural WAV limits."""
    normalized_mime = _normalize_mime(content_type)
    safe_name = Path(filename).name if filename else ""
    ext = Path(safe_name).suffix.lower() if safe_name else ""

    if not ext:
        if normalized_mime and normalized_mime in MIME_TO_EXTENSION:
            ext = MIME_TO_EXTENSION[normalized_mime]
            safe_name = safe_name or f"audio{ext}"
        else:
            raise AudioTranscriptionError(
                "Unsupported or unrecognized audio file format. "
                f"Supported extensions: {', '.join(sorted(SUPPORTED_AUDIO_EXTENSIONS))}.",
                error_code="UNSUPPORTED_AUDIO_FORMAT",
                status_code=415,
                details={"filename": safe_name or None, "content_type": normalized_mime},
            )

    if ext not in SUPPORTED_AUDIO_EXTENSIONS:
        raise AudioTranscriptionError(
            f"Unsupported audio extension '{ext}'. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_AUDIO_EXTENSIONS))}.",
            error_code="UNSUPPORTED_AUDIO_FORMAT",
            status_code=415,
            details={"extension": ext},
        )

    if (
        normalized_mime
        and normalized_mime != "application/octet-stream"
        and normalized_mime not in MIME_TO_EXTENSION
    ):
        raise AudioTranscriptionError(
            f"Unsupported audio MIME type '{normalized_mime}'.",
            error_code="UNSUPPORTED_AUDIO_FORMAT",
            status_code=415,
            details={"content_type": normalized_mime, "extension": ext},
        )

    if not data:
        raise ValidationDomainError(
            "Uploaded audio payload is empty.",
            details={"filename": safe_name},
        )

    if len(data) > settings.audio_max_file_bytes:
        raise AudioTranscriptionError(
            f"Audio file size ({len(data)} bytes) exceeds limit of "
            f"{settings.audio_max_file_bytes} bytes.",
            error_code="AUDIO_FILE_TOO_LARGE",
            status_code=413,
            details={
                "size_bytes": len(data),
                "max_file_bytes": settings.audio_max_file_bytes,
            },
        )

    if not _matches_magic_bytes(ext, data):
        raise AudioTranscriptionError(
            f"Audio file content signature does not match '{ext}' format.",
            error_code="UNSUPPORTED_AUDIO_FORMAT",
            status_code=415,
            details={"extension": ext, "filename": safe_name},
        )

    wav_channels: int | None = None
    wav_sample_rate: int | None = None
    wav_sample_width: int | None = None
    wav_duration: float | None = None

    if ext == ".wav":
        try:
            with wave.open(io.BytesIO(data), "rb") as wf:
                wav_channels = wf.getnchannels()
                wav_sample_rate = wf.getframerate()
                wav_sample_width = wf.getsampwidth()
                frame_count = wf.getnframes()
        except (wave.Error, EOFError) as exc:
            raise AudioTranscriptionError(
                f"Corrupt or unreadable WAV audio file: {exc}",
                error_code="CORRUPT_AUDIO_FILE",
                status_code=422,
                details={"filename": safe_name},
            ) from exc

        if wav_channels <= 0 or wav_sample_rate <= 0 or frame_count <= 0:
            raise AudioTranscriptionError(
                "WAV audio file contains zero audio frames or invalid stream parameters.",
                error_code="CORRUPT_AUDIO_FILE",
                status_code=422,
                details={"filename": safe_name},
            )

        wav_duration = round(frame_count / float(wav_sample_rate), 3)
        if wav_duration > settings.audio_max_duration_seconds:
            raise AudioTranscriptionError(
                f"Audio duration ({wav_duration:.2f}s) exceeds maximum allowed "
                f"{settings.audio_max_duration_seconds:.2f}s.",
                error_code="AUDIO_DURATION_EXCEEDED",
                status_code=422,
                details={
                    "duration_seconds": wav_duration,
                    "max_duration_seconds": settings.audio_max_duration_seconds,
                },
            )

    audio_sha256 = hashlib.sha256(data).hexdigest()
    return AudioValidationResult(
        filename=safe_name,
        extension=ext,
        mime_type=normalized_mime,
        size_bytes=len(data),
        audio_sha256=audio_sha256,
        wav_channels=wav_channels,
        wav_sample_rate=wav_sample_rate,
        wav_sample_width=wav_sample_width,
        wav_duration_seconds=wav_duration,
    )
