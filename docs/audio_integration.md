# Audio Processing Integration Guide

## Design Overview

The platform prioritizes **transcript-based evaluation** and does not require audio dependencies or speech-model downloads for startup, testing, CI, Docker builds, or core safety auditing.

Audio ingestion is isolated behind an optional, **lazily imported `faster-whisper` adapter** (`src/transcription/`):

1. **Zero Startup or Build Overhead:**
   - `faster-whisper` is **never** imported at FastAPI startup, CLI startup, or during transcript-only requests.
   - Speech model weights are **never** downloaded during `pip install -r requirements.txt` or default `docker compose build`.
   - When `AUDIO_ENABLED=true`, `FasterWhisperAdapter` imports `faster_whisper` lazily on the first transcription call.

2. **Supported Formats & Validation Limits (`src/transcription/validator.py`):**
   - **Supported Extensions / Containers:** `.wav`, `.mp3`, `.m4a`, `.mp4`, `.ogg`, `.flac`, `.webm` (validated against both extension/MIME and binary magic-byte signatures).
   - **File Size Limit:** Enforced via streaming read and post-upload checks against `AUDIO_MAX_FILE_BYTES` (default `26214400` = 25 MiB; returns HTTP `413 AUDIO_FILE_TOO_LARGE` if exceeded).
   - **Duration Limit:** Enforced against `AUDIO_MAX_DURATION_SECONDS` (default `1800.0` = 30 minutes). WAV duration is checked via Python stdlib `wave` before invoking Whisper; compressed formats are checked from Whisper stream metadata.
   - **Empty / Corrupt Audio:** Empty payloads, mismatched signatures, corrupt headers, or silent files yielding zero speech segments are rejected safely (`422` / `415`).

3. **Optional Installation & Model Selection:**
   ```powershell
   # Optional: install audio extras only when AUDIO_ENABLED=true is required
   pip install -r requirements-audio.txt
   ```
   Configure in `.env` or environment variables:
   ```env
   AUDIO_ENABLED=true
   WHISPER_MODEL_SIZE="base"      # e.g., tiny, base, small, medium
   WHISPER_DEVICE="cpu"           # cpu | cuda
   WHISPER_COMPUTE_TYPE="int8"    # int8 | float16 | float32
   AUDIO_MAX_FILE_BYTES=26214400
   AUDIO_MAX_DURATION_SECONDS=1800.0
   AUDIO_RETAIN_SOURCE=false
   ```
   On the first audio transcription call after startup, `faster-whisper` downloads the configured CTranslate2 Whisper weights into the local Hugging Face cache if not already cached.

4. **API & CLI Audio Upload Path:**
   - **HTTP API (`POST /api/v1/calls/audio`):** Accepts raw audio binary (`Content-Type: audio/wav`, `audio/mpeg`, etc.) or `multipart/form-data` (when `python-multipart` is installed) with query options (`call_id`, `filename`, `channel_mode=auto|mono|dual_channel`, `language`, `external_agent_id`, `product_type`, `evaluate=true|false`). Runs validation and Whisper inference off the FastAPI event loop (`anyio.to_thread.run_sync`), then routes transcribed turns through `CallIngestionService` (normalization + PII redaction) and optionally `HybridEvaluationService`.
   - **CLI (`python -m src.cli.ingest_audio`):**
     ```powershell
     python -m src.cli.ingest_audio --input path\to\call.wav --channel-mode auto --evaluate
     ```
   - **Non-Retention Privacy Default:** With `AUDIO_RETAIN_SOURCE=false` (default), uploaded audio bytes are written only to a short-lived temporary file for decoding and immediately deleted in a `finally` block. Neither raw audio nor `raw_text` turns are exposed through `/api/v1/dashboard/*`.

5. **Speaker Attribution & Accuracy Limitations:**
   - **Mono / Auto (`Speaker.UNKNOWN`):** Single-channel audio without upstream diarization is **never** guessed as `AGENT` or `CUSTOMER`. Unattributed segments remain `Speaker.UNKNOWN`, causing speaker-sensitive policy checks to escalate cleanly to `REVIEW_REQUIRED`.
   - **Dual-Channel Telephony (`--channel-mode dual_channel`):** Supported strictly for 2-channel PCM `.wav` files matching telephony convention (channel 0 = `AGENT`, channel 1 = `CUSTOMER`), split via PCM frame slicing and ordered chronologically.
   - **Transcription Accuracy:** Background noise, overlapping speech, domain acronyms, or non-standard accents can cause ASR errors (`WER`); policy findings grounded solely on noisy transcripts still obey exact substring verification against the redacted transcribed turns.
   - **Failure Isolation:** Disabled audio (`503 AUDIO_DISABLED`), missing optional packages (`503 AUDIO_DEPENDENCY_MISSING`), unsupported formats (`415`), oversized uploads (`413`), empty speech (`422 EMPTY_AUDIO_TRANSCRIPT`), and Whisper decode errors (`422 AUDIO_TRANSCRIPTION_FAILED`) are cleanly separated from compliance evaluation verdicts and never yield `Verdict.SAFE`.
