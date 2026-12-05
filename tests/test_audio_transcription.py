"""Tests for Phase 6 Step 4 optional lazy-loaded audio validation and transcription."""

from __future__ import annotations

import io
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest
from alembic import command
from alembic.config import Config as AlembicConfig
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.cli.ingest_audio import run_audio_ingest
from src.config import Settings
from src.core.exceptions import AudioTranscriptionError, ValidationDomainError
from src.models.enums import LLMStatus, Speaker, Verdict
from src.transcription.adapter import FasterWhisperAdapter
from src.transcription.models import AudioChannelMode
from src.transcription.validator import validate_audio_upload


def _build_pcm_wav(
    *,
    channels: int = 1,
    sample_rate: int = 16000,
    duration_seconds: float = 0.5,
) -> bytes:
    buf = io.BytesIO()
    nframes = max(1, int(round(sample_rate * duration_seconds)))
    frame_bytes = b"\x00\x00" * channels * nframes
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(frame_bytes)
    return buf.getvalue()


def _migrate_sqlite(db_path: Path) -> str:
    db_url = f"sqlite:///{db_path.as_posix()}"
    cfg = AlembicConfig("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "head")
    return db_url


def test_faster_whisper_not_imported_on_startup_or_text_ingestion(tmp_path: Path) -> None:
    assert "faster_whisper" not in sys.modules
    db_url = _migrate_sqlite(tmp_path / "text_only.db")
    settings = Settings(database_url=db_url, audio_enabled=False, llm_provider="mock")
    app = create_app(settings=settings)
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/calls",
            json={
                "call_id": "text-only-call-01",
                "metadata": {"language": "en"},
                "turns": [
                    {
                        "turn_index": 0,
                        "speaker": "AGENT",
                        "text": "Hello, this call is being recorded for quality purposes.",
                    }
                ],
            },
        )
        assert resp.status_code == 201
        assert "faster_whisper" not in sys.modules


def test_audio_validator_accepts_valid_signatures_and_rejects_invalid(tmp_path: Path) -> None:
    settings = Settings(
        audio_enabled=True,
        audio_max_file_bytes=65536,
        audio_max_duration_seconds=2.0,
    )

    valid_wav = _build_pcm_wav(channels=1, duration_seconds=0.5)
    res_wav = validate_audio_upload(
        filename="sample.wav",
        content_type="audio/wav",
        data=valid_wav,
        settings=settings,
    )
    assert res_wav.extension == ".wav"
    assert res_wav.wav_channels == 1
    assert res_wav.wav_duration_seconds == pytest.approx(0.5, abs=0.05)

    # Other supported magic byte containers
    for ext, mime, magic in [
        (".mp3", "audio/mpeg", b"ID3\x04\x00\x00"),
        (".ogg", "audio/ogg", b"OggS\x00\x02"),
        (".flac", "audio/flac", b"fLaC\x00\x00"),
        (".m4a", "audio/mp4", b"\x00\x00\x00\x18ftypM4A "),
        (".webm", "audio/webm", b"\x1a\x45\xdf\xa3\x01\x00"),
    ]:
        out = validate_audio_upload(
            filename=f"clip{ext}",
            content_type=mime,
            data=magic,
            settings=settings,
        )
        assert out.extension == ext

    # Empty bytes
    with pytest.raises(ValidationDomainError):
        validate_audio_upload(
            filename="empty.wav",
            content_type="audio/wav",
            data=b"",
            settings=settings,
        )

    # Unsupported extension
    with pytest.raises(AudioTranscriptionError) as exc_ext:
        validate_audio_upload(
            filename="notes.txt",
            content_type="text/plain",
            data=b"hello",
            settings=settings,
        )
    assert exc_ext.value.status_code == 415

    # Spoofed extension (text content masquerading as .wav)
    with pytest.raises(AudioTranscriptionError) as exc_spoof:
        validate_audio_upload(
            filename="fake.wav",
            content_type="audio/wav",
            data=b"NOT_A_REAL_RIFF_WAVE_FILE",
            settings=settings,
        )
    assert exc_spoof.value.status_code == 415

    # Corrupt WAV payload after RIFF header
    with pytest.raises(AudioTranscriptionError) as exc_corrupt:
        validate_audio_upload(
            filename="broken.wav",
            content_type="audio/wav",
            data=b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00",
            settings=settings,
        )
    assert exc_corrupt.value.error_code == "CORRUPT_AUDIO_FILE"

    # Oversized payload
    small_settings = Settings(audio_enabled=True, audio_max_file_bytes=1024)
    big_wav = _build_pcm_wav(channels=1, duration_seconds=0.2)
    with pytest.raises(AudioTranscriptionError) as exc_big:
        validate_audio_upload(
            filename="big.wav",
            content_type="audio/wav",
            data=big_wav,
            settings=small_settings,
        )
    assert exc_big.value.status_code == 413
    assert exc_big.value.error_code == "AUDIO_FILE_TOO_LARGE"

    # Exceeds duration cap
    long_wav = _build_pcm_wav(channels=1, sample_rate=8000, duration_seconds=3.0)
    dur_settings = Settings(
        audio_enabled=True,
        audio_max_file_bytes=25 * 1024 * 1024,
        audio_max_duration_seconds=1.5,
    )
    with pytest.raises(AudioTranscriptionError) as exc_dur:
        validate_audio_upload(
            filename="long.wav",
            content_type="audio/wav",
            data=long_wav,
            settings=dur_settings,
        )
    assert exc_dur.value.error_code == "AUDIO_DURATION_EXCEEDED"


def test_adapter_missing_dependency_and_disabled_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    wav = _build_pcm_wav()
    disabled_cfg = Settings(audio_enabled=False)
    val = validate_audio_upload(
        filename="test.wav",
        content_type="audio/wav",
        data=wav,
        settings=Settings(audio_enabled=True),
    )

    adapter_disabled = FasterWhisperAdapter(disabled_cfg)
    with pytest.raises(AudioTranscriptionError) as exc_dis:
        adapter_disabled.transcribe_bytes(data=wav, validation=val)
    assert exc_dis.value.error_code == "AUDIO_DISABLED"
    assert exc_dis.value.status_code == 503

    monkeypatch.setattr(
        "importlib.import_module",
        lambda name: (_ for _ in ()).throw(ModuleNotFoundError(name))
        if name == "faster_whisper"
        else None,
    )
    adapter_missing = FasterWhisperAdapter(Settings(audio_enabled=True))
    with pytest.raises(AudioTranscriptionError) as exc_miss:
        adapter_missing.transcribe_bytes(data=wav, validation=val)
    assert exc_miss.value.error_code == "AUDIO_DEPENDENCY_MISSING"
    assert exc_miss.value.status_code == 503


def test_adapter_mono_unknown_vs_dual_channel_and_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_temp_paths: list[str] = []

    class _FakeWhisperModel:
        def __init__(self, model_size: str, device: str, compute_type: str) -> None:
            self.model_size = model_size
            self.device = device
            self.compute_type = compute_type
            self.calls = 0

        def transcribe(self, audio_path: str, language: str | None = None, vad_filter: bool = True):
            created_temp_paths.append(audio_path)
            self.calls += 1
            if self.calls == 1:
                segs = [SimpleNamespace(start=0.0, end=1.4, text="Hello, welcome to FinServe.")]
            else:
                segs = [SimpleNamespace(start=0.7, end=2.0, text="My email is caller@example.com.")]
            return segs, SimpleNamespace(language=language or "en", duration=2.2)

    fake_fw = SimpleNamespace(WhisperModel=_FakeWhisperModel)
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)

    settings = Settings(audio_enabled=True, whisper_model_size="tiny")

    # 1. Mono audio NEVER fabricates AGENT/CUSTOMER; assigns Speaker.UNKNOWN
    mono_wav = _build_pcm_wav(channels=1, duration_seconds=0.5)
    mono_val = validate_audio_upload(
        filename="mono.wav",
        content_type="audio/wav",
        data=mono_wav,
        settings=settings,
    )
    mono_adapter = FasterWhisperAdapter(settings)
    mono_res = mono_adapter.transcribe_bytes(
        data=mono_wav,
        validation=mono_val,
        channel_mode=AudioChannelMode.AUTO,
    )
    assert mono_res.speaker_attribution_mode == "unknown_unattributed"
    assert all(seg.speaker == Speaker.UNKNOWN for seg in mono_res.segments)
    assert all(not Path(p).exists() for p in created_temp_paths)

    # 2. Dual-channel requested on mono WAV must fail rather than guessing
    with pytest.raises(AudioTranscriptionError) as exc_dc:
        mono_adapter.transcribe_bytes(
            data=mono_wav,
            validation=mono_val,
            channel_mode=AudioChannelMode.DUAL_CHANNEL,
        )
    assert exc_dc.value.error_code == "DUAL_CHANNEL_UNSUPPORTED"

    # 3. Genuine 2-channel WAV maps ch0->AGENT, ch1->CUSTOMER ordered chronologically
    stereo_wav = _build_pcm_wav(channels=2, duration_seconds=0.5)
    stereo_val = validate_audio_upload(
        filename="stereo.wav",
        content_type="audio/wav",
        data=stereo_wav,
        settings=settings,
    )
    stereo_adapter = FasterWhisperAdapter(settings)
    stereo_res = stereo_adapter.transcribe_bytes(
        data=stereo_wav,
        validation=stereo_val,
        channel_mode=AudioChannelMode.DUAL_CHANNEL,
    )
    assert stereo_res.speaker_attribution_mode == "dual_channel_telephony"
    assert [s.speaker for s in stereo_res.segments] == [Speaker.AGENT, Speaker.CUSTOMER]
    assert [s.turn_index for s in stereo_res.segments] == [0, 1]

    # 4. Empty segments and transcriber exception paths
    class _EmptyModel:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def transcribe(self, *_args: object, **_kwargs: object):
            return [SimpleNamespace(start=0.0, end=0.5, text="   ")], SimpleNamespace(
                language="en", duration=0.5
            )

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=_EmptyModel))
    with pytest.raises(AudioTranscriptionError) as exc_empty:
        FasterWhisperAdapter(settings).transcribe_bytes(data=mono_wav, validation=mono_val)
    assert exc_empty.value.error_code == "EMPTY_AUDIO_TRANSCRIPT"

    class _BoomModel:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def transcribe(self, *_args: object, **_kwargs: object):
            raise RuntimeError("codec decode exploded")

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=_BoomModel))
    with pytest.raises(AudioTranscriptionError) as exc_boom:
        FasterWhisperAdapter(settings).transcribe_bytes(data=mono_wav, validation=mono_val)
    assert exc_boom.value.error_code == "AUDIO_TRANSCRIPTION_FAILED"
    assert exc_boom.value.status_code == 422


def test_audio_endpoint_end_to_end_redacts_pii_and_keeps_dashboard_safe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_url = _migrate_sqlite(tmp_path / "audio_api.db")

    # Verify disabled state returns explicit 503 AUDIO_DISABLED
    disabled_app = create_app(Settings(database_url=db_url, audio_enabled=False, llm_provider="mock"))
    wav_bytes = _build_pcm_wav(channels=2, duration_seconds=0.5)
    with TestClient(disabled_app) as disabled_client:
        dis_resp = disabled_client.post(
            "/api/v1/calls/audio?filename=call.wav",
            content=wav_bytes,
            headers={"Content-Type": "audio/wav"},
        )
        assert dis_resp.status_code == 503
        assert dis_resp.json()["error_code"] == "AUDIO_DISABLED"

    # Mock faster_whisper to simulate realistic dual-channel call containing PII + violation
    class _DialogueWhisperModel:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.call_num = 0

        def transcribe(self, *_args: object, **_kwargs: object):
            self.call_num += 1
            if self.call_num == 1:
                return (
                    [
                        SimpleNamespace(
                            start=0.0,
                            end=2.5,
                            text="Welcome to FinServe Lending, approval is basically in the bag.",
                        )
                    ],
                    SimpleNamespace(language="en", duration=3.5),
                )
            return (
                [
                    SimpleNamespace(
                        start=1.2,
                        end=3.4,
                        text="Thanks, my email is audio.secret@example.com and phone +91 98765 43210.",
                    )
                ],
                SimpleNamespace(language="en", duration=3.5),
            )

    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        SimpleNamespace(WhisperModel=_DialogueWhisperModel),
    )

    enabled_app = create_app(
        Settings(
            database_url=db_url,
            audio_enabled=True,
            audio_max_file_bytes=1024 * 1024,
            llm_provider="mock",
            allow_raw_transcript_access=False,
        )
    )
    with TestClient(enabled_app) as client:
        # Oversized rejection via endpoint
        too_big = client.post(
            "/api/v1/calls/audio?filename=huge.wav",
            content=b"0" * (1024 * 1024 + 5),
            headers={"Content-Type": "audio/wav"},
        )
        assert too_big.status_code == 413
        assert too_big.json()["error_code"] == "AUDIO_FILE_TOO_LARGE"

        # Valid end-to-end dual-channel audio upload + evaluation
        resp = client.post(
            "/api/v1/calls/audio?call_id=audio-call-e2e-01&channel_mode=dual_channel&evaluate=true&filename=sample.wav",
            content=wav_bytes,
            headers={"Content-Type": "audio/wav", "Idempotency-Key": "audio-idem-01"},
        )
        assert resp.status_code == 201
        payload = resp.json()
        assert payload["call_id"] == "audio-call-e2e-01"
        assert payload["transcription_status"] == "TRANSCRIBED"
        assert payload["speaker_attribution_mode"] == "dual_channel_telephony"
        assert payload["source_retained"] is False
        assert payload["ingestion"]["pii_redacted"] is True
        assert payload["ingestion"]["redaction_count"] == 2
        assert payload["evaluation"]["is_mock_llm"] is True
        assert payload["evaluation"]["llm_status"] == LLMStatus.MOCK_EVALUATED.value
        assert payload["evaluation"]["evaluation"]["verdict"] == Verdict.VIOLATION_CONFIRMED.value

        # Raw transcript must still be forbidden & dashboard must never expose raw PII
        raw_resp = client.get("/api/v1/calls/audio-call-e2e-01/transcript?view=raw")
        assert raw_resp.status_code == 403

        dash_detail = client.get("/api/v1/dashboard/calls/audio-call-e2e-01")
        assert dash_detail.status_code == 200
        assert "audio.secret@example.com" not in dash_detail.text
        assert "+91 98765 43210" not in dash_detail.text
        assert "[EMAIL_REDACTED]" in dash_detail.text
        assert "[PHONE_REDACTED]" in dash_detail.text


def test_audio_cli_blocks_sqlite_by_default_and_runs_with_allow_sqlite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wav_path = tmp_path / "cli_sample.wav"
    wav_path.write_bytes(_build_pcm_wav(channels=1, duration_seconds=0.4))
    db_url = _migrate_sqlite(tmp_path / "audio_cli.db")

    assert run_audio_ingest(["--input", str(wav_path), "--database-url", db_url]) == 2
    assert "Refusing silent SQLite fallback" in capsys.readouterr().err

    class _SimpleModel:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def transcribe(self, *_args: object, **_kwargs: object):
            return (
                [SimpleNamespace(start=0.0, end=0.4, text="Checking my loan balance.")],
                SimpleNamespace(language="en", duration=0.4),
            )

    monkeypatch.setenv("AUDIO_ENABLED", "true")
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=_SimpleModel))

    exit_code = run_audio_ingest(
        [
            "--input",
            str(wav_path),
            "--call-id",
            "audio-cli-01",
            "--database-url",
            db_url,
            "--allow-sqlite",
            "--evaluate",
        ]
    )
    assert exit_code == 0
    out_json = __import__("json").loads(capsys.readouterr().out)
    assert out_json["call_id"] == "audio-cli-01"
    assert out_json["has_unknown_speakers"] is True
    assert out_json["evaluation"]["evaluation"]["verdict"] == Verdict.REVIEW_REQUIRED.value
