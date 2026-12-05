"""Optional, lazily loaded faster-whisper audio transcription adapter.

IMPORTANT: `faster_whisper` is never imported at module load time or FastAPI startup.
It is imported lazily only when `AUDIO_ENABLED=true` and an audio file is transcribed.
"""

from __future__ import annotations

import importlib
import io
import os
import tempfile
import threading
import wave
from abc import ABC, abstractmethod
from typing import Any

from src.config import Settings
from src.core.exceptions import AudioTranscriptionError
from src.core.logging import get_logger
from src.models.enums import Speaker
from src.transcription.models import (
    AudioChannelMode,
    AudioTranscriptionResult,
    AudioValidationResult,
    TranscriptionSegment,
)

logger = get_logger(__name__)


def _split_stereo_wav_channels(data: bytes) -> tuple[bytes, bytes, float]:
    """Split a 2-channel PCM WAV into two mono WAV payloads without audioop."""
    with wave.open(io.BytesIO(data), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()
        raw_frames = wf.readframes(nframes)

    if channels != 2:
        raise AudioTranscriptionError(
            f"Dual-channel attribution requires a 2-channel WAV file (got {channels} channel(s)).",
            error_code="DUAL_CHANNEL_UNSUPPORTED",
            status_code=422,
        )

    frame_stride = channels * sampwidth
    ch0_bytes = bytearray()
    ch1_bytes = bytearray()
    for offset in range(0, len(raw_frames) - (len(raw_frames) % frame_stride), frame_stride):
        ch0_bytes.extend(raw_frames[offset : offset + sampwidth])
        ch1_bytes.extend(raw_frames[offset + sampwidth : offset + frame_stride])

    mono_payloads: list[bytes] = []
    for channel_data in (bytes(ch0_bytes), bytes(ch1_bytes)):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as out_wf:
            out_wf.setnchannels(1)
            out_wf.setsampwidth(sampwidth)
            out_wf.setframerate(framerate)
            out_wf.writeframes(channel_data)
        mono_payloads.append(buf.getvalue())

    duration = round(nframes / float(framerate), 3)
    return mono_payloads[0], mono_payloads[1], duration


def _ms(seconds_val: float | None, *, fallback_ms: int = 0) -> int:
    if seconds_val is None:
        return fallback_ms
    return max(0, int(round(float(seconds_val) * 1000)))


class BaseAudioTranscriber(ABC):
    """Provider-independent interface for speech-to-text transcription."""

    @abstractmethod
    def transcribe_bytes(
        self,
        *,
        data: bytes,
        validation: AudioValidationResult,
        channel_mode: AudioChannelMode = AudioChannelMode.AUTO,
        language_hint: str | None = None,
    ) -> AudioTranscriptionResult:
        """Transcribe validated audio bytes into timestamped conversation segments."""


class FasterWhisperAdapter(BaseAudioTranscriber):
    """Lazy-loading faster-whisper adapter protecting startup, memory, and speaker fidelity."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model_lock = threading.Lock()
        self._model: Any = None

    def _get_or_load_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._model_lock:
            if self._model is not None:
                return self._model
            try:
                fw_module = importlib.import_module("faster_whisper")
            except ModuleNotFoundError as exc:
                raise AudioTranscriptionError(
                    "Optional dependency 'faster-whisper' is not installed. "
                    "Install requirements-audio.txt when enabling audio transcription.",
                    error_code="AUDIO_DEPENDENCY_MISSING",
                    status_code=503,
                ) from exc

            logger.info(
                "Lazily loading faster-whisper speech model",
                extra={
                    "model_size": self.settings.whisper_model_size,
                    "device": self.settings.whisper_device,
                    "compute_type": self.settings.whisper_compute_type,
                },
            )
            try:
                self._model = fw_module.WhisperModel(
                    self.settings.whisper_model_size,
                    device=self.settings.whisper_device,
                    compute_type=self.settings.whisper_compute_type,
                )
            except Exception as exc:
                raise AudioTranscriptionError(
                    f"Failed initializing faster-whisper model "
                    f"'{self.settings.whisper_model_size}': {type(exc).__name__}: {exc}",
                    error_code="AUDIO_MODEL_LOAD_FAILED",
                    status_code=503,
                ) from exc
            return self._model

    def _transcribe_temp_file(
        self,
        *,
        data: bytes,
        suffix: str,
        language_hint: str | None,
    ) -> tuple[list[tuple[int, int, str]], str, float]:
        model = self._get_or_load_model()
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix="voice_safety_audio_",
                suffix=suffix,
                delete=False,
            ) as tmp_file:
                tmp_file.write(data)
                tmp_path = tmp_file.name

            raw_segments, info = model.transcribe(
                tmp_path,
                language=language_hint or None,
                vad_filter=True,
            )
            extracted: list[tuple[int, int, str]] = []
            for seg in raw_segments:
                cleaned_text = str(getattr(seg, "text", "") or "").strip()
                if not cleaned_text:
                    continue
                start_ms = _ms(getattr(seg, "start", 0.0))
                end_ms = max(start_ms, _ms(getattr(seg, "end", 0.0), fallback_ms=start_ms))
                extracted.append((start_ms, end_ms, cleaned_text))

            detected_lang = str(getattr(info, "language", None) or language_hint or "en")
            duration = float(getattr(info, "duration", 0.0) or 0.0)
            return extracted, detected_lang, duration
        except AudioTranscriptionError:
            raise
        except Exception as exc:
            raise AudioTranscriptionError(
                f"Audio transcription failed: {type(exc).__name__}: {exc}",
                error_code="AUDIO_TRANSCRIPTION_FAILED",
                status_code=422,
            ) from exc
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    logger.warning("Failed deleting temporary audio file", extra={"path": tmp_path})

    def transcribe_bytes(
        self,
        *,
        data: bytes,
        validation: AudioValidationResult,
        channel_mode: AudioChannelMode = AudioChannelMode.AUTO,
        language_hint: str | None = None,
    ) -> AudioTranscriptionResult:
        """Transcribe validated audio bytes cleanly without fabricating speaker identities."""
        if not self.settings.audio_enabled:
            raise AudioTranscriptionError(
                "Audio transcription is disabled (AUDIO_ENABLED=false). "
                "Enable AUDIO_ENABLED=true or use transcript ingestion (/api/v1/calls).",
                error_code="AUDIO_DISABLED",
                status_code=503,
            )

        if channel_mode == AudioChannelMode.DUAL_CHANNEL:
            if validation.extension != ".wav":
                raise AudioTranscriptionError(
                    "Dual-channel telephony attribution is supported only for 2-channel PCM WAV files.",
                    error_code="DUAL_CHANNEL_UNSUPPORTED",
                    status_code=422,
                )
            ch0_wav, ch1_wav, wav_duration = _split_stereo_wav_channels(data)
            segs_0, lang_0, dur_0 = self._transcribe_temp_file(
                data=ch0_wav,
                suffix=".wav",
                language_hint=language_hint,
            )
            segs_1, _, dur_1 = self._transcribe_temp_file(
                data=ch1_wav,
                suffix=".wav",
                language_hint=language_hint,
            )
            combined: list[tuple[int, int, int, Speaker, str]] = []
            for start_ms, end_ms, text in segs_0:
                combined.append((start_ms, end_ms, 0, Speaker.AGENT, text))
            for start_ms, end_ms, text in segs_1:
                combined.append((start_ms, end_ms, 1, Speaker.CUSTOMER, text))
            combined.sort(key=lambda item: (item[0], item[1], item[2]))

            if not combined:
                raise AudioTranscriptionError(
                    "Transcribed audio produced zero non-empty speech segments.",
                    error_code="EMPTY_AUDIO_TRANSCRIPT",
                    status_code=422,
                )

            duration_sec = max(wav_duration, dur_0, dur_1, 0.001)
            if duration_sec > self.settings.audio_max_duration_seconds:
                raise AudioTranscriptionError(
                    f"Audio duration ({duration_sec:.2f}s) exceeds maximum allowed "
                    f"{self.settings.audio_max_duration_seconds:.2f}s.",
                    error_code="AUDIO_DURATION_EXCEEDED",
                    status_code=422,
                )

            segments = [
                TranscriptionSegment(
                    turn_index=idx,
                    speaker=speaker,
                    text=text,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    channel_index=ch_idx,
                    speaker_attribution_source="dual_channel_telephony",
                )
                for idx, (start_ms, end_ms, ch_idx, speaker, text) in enumerate(combined)
            ]
            return AudioTranscriptionResult(
                segments=segments,
                language=lang_0,
                duration_seconds=round(duration_sec, 3),
                model_size=self.settings.whisper_model_size,
                device=self.settings.whisper_device,
                compute_type=self.settings.whisper_compute_type,
                channel_count=2,
                speaker_attribution_mode="dual_channel_telephony",
                audio_sha256=validation.audio_sha256,
            )

        # Single-channel or unconfirmed stereo layout: NEVER guess AGENT vs CUSTOMER.
        raw_segs, detected_lang, model_duration = self._transcribe_temp_file(
            data=data,
            suffix=validation.extension,
            language_hint=language_hint,
        )
        duration_sec = validation.wav_duration_seconds or model_duration
        if duration_sec <= 0.0:
            duration_sec = max((end_ms / 1000.0 for _, end_ms, _ in raw_segs), default=0.0)

        if duration_sec > self.settings.audio_max_duration_seconds:
            raise AudioTranscriptionError(
                f"Audio duration ({duration_sec:.2f}s) exceeds maximum allowed "
                f"{self.settings.audio_max_duration_seconds:.2f}s.",
                error_code="AUDIO_DURATION_EXCEEDED",
                status_code=422,
            )

        if not raw_segs:
            raise AudioTranscriptionError(
                "Transcribed audio produced zero non-empty speech segments.",
                error_code="EMPTY_AUDIO_TRANSCRIPT",
                status_code=422,
            )

        segments = [
            TranscriptionSegment(
                turn_index=idx,
                speaker=Speaker.UNKNOWN,
                text=text,
                start_ms=start_ms,
                end_ms=end_ms,
                channel_index=None,
                speaker_attribution_source="unknown_unattributed",
            )
            for idx, (start_ms, end_ms, text) in enumerate(raw_segs)
        ]
        return AudioTranscriptionResult(
            segments=segments,
            language=detected_lang,
            duration_seconds=round(max(duration_sec, 0.001), 3),
            model_size=self.settings.whisper_model_size,
            device=self.settings.whisper_device,
            compute_type=self.settings.whisper_compute_type,
            channel_count=validation.wav_channels,
            speaker_attribution_mode="unknown_unattributed",
            audio_sha256=validation.audio_sha256,
        )
