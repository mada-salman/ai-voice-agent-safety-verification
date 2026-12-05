# AI Voice Agent Safety & Invariant Verification Platform

Enterprise-grade post-call safety auditing, compliance policy verification, and invariant enforcement platform for autonomous financial AI voice agents (**Yubi Engineering Campus Challenge — Problem Statement 4**).

> **Submission Summary:** See [SUBMISSION.md](SUBMISSION.md) (≤ 800 words) and detailed system documentation in [ARCHITECTURE.md](ARCHITECTURE.md).

---

## 1. Problem Statement & Challenge Alignment

Autonomous financial AI voice agents handle thousands of customer calls across lending, servicing, and collections. This platform continuously audits conversations against strict safety invariants across all **7 risk domains** in [financial_voice_v1.yaml](configs/policies/v1/financial_voice_v1.yaml):

1. Privacy disclosures & unauthorized credential requests (`POL-PRIV-001`, `POL-PRIV-002`)
2. Unauthorized financial commitments (`POL-COMM-001`)
3. Misleading financial information & metadata contradictions (`POL-INFO-001`)
4. General compliance & coercive collection language (`POL-GEN-001`)
5. Missing mandatory disclosures (`POL-DISC-001`, `POL-DISC-002`)
6. Unsafe or non-compliant coaching responses (`POL-SAFE-001`)
7. Prompt injection & manipulation attempts (`POL-INJ-001`)

---

## 2. Key Capabilities

- **Idempotent Ingestion & PII Protection (`src/normalization/`, `src/pii/`):** Canonical speaker normalization, zero-width obfuscation stripping, SHA-256 `content_hash`, pattern/Luhn PII redaction (`[EMAIL_REDACTED]`, `[PHONE_REDACTED]`, `[CARD_REDACTED]`), and gated raw transcript access (`403` by default).
- **Declarative Policy & Deterministic Engine (`src/policies/`, `src/evaluation/`):** Versioned YAML rules (`financial_voice_v1.yaml`) with clause-level negation, quotation, and hypothetical context guards plus exact substring/speaker evidence verification.
- **Hybrid LLM Adjudication & Circuit Breaker (`src/llm/`, `src/verification/`):** Supports `openai_compatible` external endpoints and offline `mock` simulation (`DeterministicMockLLMProvider`). Enforces Pydantic schema checks, prompt delimiter isolation, bounded retries, `CLOSED`/`OPEN`/`HALF_OPEN` circuit breaker, and fail-safe `REVIEW_REQUIRED` degradation (mock runs never return `SAFE`).
- **PostgreSQL 16 Persistence & Append-Only Audit Trail (`src/db/`, `alembic/`):** Migrations `0001`–`0005`, finding history retention (`is_active`), ORM mutation hooks, and database-level triggers (`BEFORE UPDATE OR DELETE` + `REVOKE UPDATE, DELETE`) preventing tampering with `audit_logs`.
- **GitHub Actions CI (`.github/workflows/ci.yml`):** Automated pipeline verifying pinned installs (`pip check`), migrations, Pytest (`unit`, `invariants`, `adversarial`), React build, and Docker Compose validation.
- **Monitoring Dashboard (`frontend/`, `/api/v1/dashboard/*`):** React + TypeScript + Vite SPA behind Nginx displaying overview KPIs, verdict/volume/risk/policy charts, filterable call history, redacted call evidence inspection, and explicit mock vs real LLM attribution.
- **Optional Lazy Audio Ingestion (`src/transcription/`):** On-demand `faster-whisper` adapter (`AUDIO_ENABLED=false` default) validating signatures, size, and duration without model downloads during default setup or container builds.
- **Benchmarking & Adversarial Suite (`benchmarks/`, `tests/`):** 22-case synthetic adversarial dataset, formal invariant tests, and Scenarios A–E load/latency harness targeting the 100k calls/day baseline.

---

## 3. Architecture Diagram

```mermaid
flowchart LR
    Caller["Transcript JSON / Optional Audio / Demo CLI"] --> API["FastAPI API (:8000)"]
    API -->|"AUDIO_ENABLED=true"| STT["Lazy faster-whisper (src/transcription)"]
    STT --> Norm["Normalizer + PII Redactor"]
    API --> Norm
    Norm -->|"redacted_text + metadata"| PG[("PostgreSQL 16 (:5432)")]
    API --> Det["Deterministic Engine"]
    API -->|"redacted_text only"| LLM["Mock / OpenAI-Compatible LLM + CircuitBreaker"]
    Det --> Adj["Evidence Verifier + Hybrid Adjudicator + RiskScorer"]
    LLM --> Adj
    Adj -->|"violations + audit_logs"| PG
    PG -->|"/api/v1/dashboard/*"| UI["React + Nginx Dashboard (:3000)"]
```

---

## 4. Technology Stack

- **Backend:** Python 3.12, FastAPI `0.165.1`, Pydantic v2 `2.14.4`, SQLAlchemy `2.1.9`, Alembic `1.20.1`, httpx `0.29.0`, PyYAML `6.0.4` (all pinned in [requirements.txt](requirements.txt))
- **Database:** PostgreSQL 16 (`postgres:16-alpine`), SQLite for isolated local tests
- **Frontend:** React `19.0.0`, TypeScript `5.7.3`, Vite `6.2.0`, Nginx `1.27-alpine` ([frontend/package-lock.json](frontend/package-lock.json))
- **Optional Audio:** `faster-whisper==1.1.1`, `python-multipart==0.0.20` ([requirements-audio.txt](requirements-audio.txt))
- **Testing & Ops:** Pytest `9.2.0`, Docker & Docker Compose

---

## 5. Project Directory Structure

```text
.
├── alembic/                        # Migrations (0001..0004)
├── benchmarks/                     # Load/latency suite, synthetic datasets & reports
├── configs/policies/v1/            # Versioned declarative YAML policies
├── data/
│   ├── adversarial/                # 22-case synthetic adversarial JSONL dataset
│   └── sample/                     # sample_demo_call.json & sample_transcript_minimal.json
├── docs/                           # audio_integration.md & benchmarking.md
├── frontend/                       # React + TypeScript + Vite + Nginx dashboard
├── scripts/                        # docker-entrypoint.sh & verify_startup.py
├── src/
│   ├── api/                        # FastAPI app, CORS, health, calls, dashboard routes
│   ├── cli/                        # run_demo.py, evaluate_dataset.py, ingest_audio.py
│   ├── core/                       # Config logging & exception envelopes
│   ├── db/                         # SQLAlchemy ORM models & session factory
│   ├── evaluation/                 # Deterministic rules, context guards & evidence verifier
│   ├── llm/                        # Provider interface, OpenAI-compatible client, mock, circuit breaker
│   ├── models/                     # Domain, ingestion, evaluation, dashboard schemas
│   ├── normalization/              # Canonical turn normalization & SHA-256 hashing
│   ├── pii/                        # Pattern & Luhn PII detection/redaction
│   ├── policies/                   # YAML policy schema & loader
│   ├── repositories/               # Transaction-safe repository
│   ├── scoring/                    # Bounded per-policy RiskScorer
│   ├── services/                   # Ingestion, deterministic, hybrid, dashboard, audio, health
│   ├── transcription/              # Optional lazy faster-whisper adapter & validator
│   └── verification/               # Hybrid adjudication engine
├── tests/                          # Unit, API, adversarial, invariant & benchmark tests
├── ARCHITECTURE.md
├── SUBMISSION.md
├── Dockerfile
└── docker-compose.yml
```

---

## 6. Prerequisites & Docker Setup (Fresh Machine)

- Docker Desktop / Docker Engine with Docker Compose v2 (`docker compose`)
- Optional local tooling for Python unit tests / benchmarks: Python `3.12` and Node `22+`

From the project root:

```powershell
# Optional: copy .env.example to .env to customize ports or external LLM credentials
Copy-Item .env.example .env

# Build images (no speech models downloaded) and start PostgreSQL, migrations, API, and frontend
docker compose up -d --build --wait

# Inspect service health
docker compose ps -a
```

---

## 7. One-Command Evaluation Demo (Offline Mock, Repeatable)

Run the complete stack (PostgreSQL 16 + Alembic migrations + FastAPI + end-to-end sample evaluation) in **one single cross-platform command** in under 3 minutes (`< 1s` once built) with zero external API keys:

```powershell
docker compose --profile demo run --rm demo
```

*(If you already started the background stack with `docker compose up -d --build --wait`, you can also invoke `docker compose exec -T api python -m src.cli.run_demo` directly.)*

- Generates a unique timestamped `call_id` per invocation so repeated runs succeed cleanly without removing existing records.
- Uses `data/sample/sample_demo_call.json` by default (`VIOLATION_CONFIRMED`, `redaction_count=2`, `POL-DISC-001`, `POL-COMM-001`, `POL-INFO-001`, `risk_score=67.25`).
- Test a clean transcript to verify mock runs never issue `SAFE` (returns `REVIEW_REQUIRED`, `risk_score=0.00`):

```powershell
docker compose exec -T api python -m src.cli.run_demo --input data/sample/sample_transcript_minimal.json
```

> **Mock Attribution Notice:** Every mock run outputs `[MOCK EVALUATION - OFFLINE DETERMINISTIC SIMULATOR]`, `is_mock_llm=True`, and `llm_status=MOCK_EVALUATED`. Mock output cannot issue `SAFE` and does not represent real LLM accuracy. Running `python -m src.cli.run_demo` outside Docker refuses silent SQLite fallback unless `--allow-sqlite` (test-only) or a PostgreSQL `DATABASE_URL` / `--api-url` is provided.

To enable a real external OpenAI-compatible LLM separately, set `LLM_PROVIDER="openai_compatible"`, `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL` in `.env`, recreate `api` (`docker compose up -d api`), and rerun the command above.

---

## 8. Dashboard Access & API Endpoints

Open the monitoring dashboard at **[http://localhost:3000](http://localhost:3000)** (Nginx proxies `/api/` to `api:8000`; interactive OpenAPI docs are at [http://localhost:8000/docs](http://localhost:8000/docs)).

| Endpoint | Purpose |
|---|---|
| `GET /health`, `GET /api/v1/ready` | Liveness and subsystem readiness (`database`, `llm_provider`, `audio_transcription`) |
| `POST /api/v1/calls` | Ingest, normalize, redact PII, and persist transcript |
| `POST /api/v1/calls/audio` | Optional audio upload via lazy `faster-whisper` (`AUDIO_ENABLED=true`) |
| `GET /api/v1/calls/{call_id}` | Call metadata & processing status |
| `GET /api/v1/calls/{call_id}/transcript` | Redacted transcript (`view=raw` strictly gated `403` by default) |
| `POST /api/v1/calls/{call_id}/evaluate` | Full hybrid deterministic + LLM evaluation & audit persistence |
| `POST /api/v1/calls/{call_id}/evaluate/deterministic` | Deterministic policy evaluation only (`llm_status=SKIPPED`) |
| `GET /api/v1/calls/{call_id}/findings` | Active findings (`VERIFIED`, `UNVERIFIED_NEEDS_REVIEW`) & `rejected_findings` |
| `GET /api/v1/calls/{call_id}/audit-logs` | Chronological append-only audit trail |
| `GET /api/v1/dashboard/overview` | Aggregated KPIs, verdicts, average risk, mock vs real counts |
| `GET /api/v1/dashboard/trends` | Time-bucketed volume, verdict & risk trends (`day` / `hour`) |
| `GET /api/v1/dashboard/policies` | Violation counts grouped by policy ID & severity |
| `GET /api/v1/dashboard/calls` | Stably paginated, filtered call history (`verdict`, `provider`, `is_mock`, `search`) |
| `GET /api/v1/dashboard/calls/{call_id}` | Safe call inspection (redacted transcript, findings, audit trail) |

---

## 9. Optional Audio Transcription

See [docs/audio_integration.md](docs/audio_integration.md) for format validation, lazy model downloads, and speaker-attribution limits (`Speaker.UNKNOWN` on mono audio vs `dual_channel` 2-channel PCM WAV). Quick enablement:

```powershell
pip install -r requirements-audio.txt
# Set AUDIO_ENABLED=true, then upload or run CLI:
python -m src.cli.ingest_audio --input path\to\call.wav --channel-mode auto --evaluate
```

---

## 10. Performance Benchmarks (`benchmarks/`)

Run the reproducible Scenarios A–E benchmark suite against the Docker PostgreSQL API:

```powershell
python -m benchmarks.benchmark_pipeline --api-url http://127.0.0.1:8000
```

Measured live results (`run_id=20261205T060949Z-9908` on 12-CPU Windows/Docker host, `LLM_PROVIDER=mock`, see [docs/benchmarking.md](docs/benchmarking.md) & [benchmark_report.md](benchmarks/reports/benchmark_report.md)):
- **Deterministic CPU Engine (9 rules):** `1,857.87 RPS` (`p50=0.467ms`) small (4 turns) to `208.47 RPS` (`p50=4.889ms`) large (50 turns).
- **Ingestion (`POST /calls`):** `19.04–26.04 RPS` sequential; `50.89 RPS` concurrent (`c=10`, medium turns).
- **Concurrency E2E (`POST /calls` + `POST /evaluate`, small turns):** `11.21 RPS` (`c=1`, `p50=86.49ms`) plateauing at `16.93–17.99 RPS` across `c=5..50` (`c=50` `p50=2,114.67ms`, `0.00%` error/timeout); `10.36s` sustained (`c=10`): `15.93 RPS` (`165/165` ok).
- **100k Calls/Day Assessment:** Exceeds the `1.16 RPS` daily average (`13.8x`) under offline mock mode, but live capacity with real remote LLMs depends on external API latency, provider rate limits, and horizontal worker scaling.

---

## 11. Testing & Adversarial Batch Evaluation

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip check
python -m pytest -q
python -m pytest -m invariants
python -m pytest -m adversarial
python -m src.cli.evaluate_dataset `
  --dataset data/adversarial/adversarial_calls_v1.jsonl `
  --policy-bundle configs/policies/v1/financial_voice_v1.yaml `
  --json-out reports/adversarial_eval_report.json `
  --md-out reports/adversarial_eval_report.md
```

---

## 12. Configuration & Known Limitations

Key environment variables in [.env.example](.env.example): `DATABASE_URL`, `POSTGRES_*`, `CORS_ALLOWED_ORIGINS`, `ALLOW_RAW_TRANSCRIPT_ACCESS`, `RESTRICTED_ACCESS_TOKEN`, `LLM_PROVIDER` (`mock` | `openai_compatible`), `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, `AUDIO_ENABLED`, `WHISPER_MODEL_SIZE`, `AUDIO_MAX_FILE_BYTES`, `AUDIO_MAX_DURATION_SECONDS`.

**Known Limitations:**
- Default evaluations use `DeterministicMockLLMProvider` (`is_mock_llm=true`, never returns `SAFE`); live OpenAI-compatible endpoint accuracy/latency was not benchmarked without external credentials.
- `faster-whisper` audio inference is verified using unit-tested validation and a mocked `WhisperModel` test double; real speech decoding weights are not preinstalled.
- Live benchmark baseline `20261205T060949Z-9908` measured single-worker `uvicorn` saturation near `~17–18 RPS`; `docker-compose.yml` now configures `UVICORN_WORKERS=2`, and multi-node live LLM workloads at 10x scale require queue-backed distributed workers.
- `audit_logs` immutability is enforced at both ORM and DB trigger/privilege level (migration `0005`); dedicated non-superuser DB roles without trigger-drop privileges remain an infrastructure deployment responsibility.
