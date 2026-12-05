# System Architecture & Engineering Design Document

**Project:** AI Voice Agent Safety & Invariant Verification Platform  
**Challenge:** Yubi Engineering Campus Challenge — Problem Statement 4  
**Status:** Phases 1–6 Implemented and Verified (Reproducible Docker + PostgreSQL Deployment)

---

## 1. Problem Context & Architectural Principles

Autonomous AI voice agents handling financial workflows (loan servicing, collections, advisory) expose institutions to regulatory and security risks that manual QA (1–2% call sampling) cannot cover reliably: missing mandatory disclosures, unauthorized financial commitments, misleading rate/fee explanations, PII leakage, unsafe coercion, and caller prompt injection.

This platform is built as an **independent safety auditing and invariant verification control plane**:
- **Hybrid Dual-Path Evaluation:** Deterministic rules (`src/evaluation/`) enforce structural, temporal-sequence, and boundary invariants; an abstracted LLM stage (`src/llm/`) captures nuanced semantic context.
- **Evidence-Grounded Verification:** Every violation must anchor to verbatim text spans inside the normalized, PII-redacted transcript (`src/evaluation/evidence.py`). Fabricated LLM quotes or mismatched speakers are classified as `REJECTED_HALLUCINATION` and retained solely for audit telemetry.
- **Three-State Verdict & Fail-Safe Invariants:** Calls resolve to `VIOLATION_CONFIRMED`, `REVIEW_REQUIRED`, or `SAFE`. LLM timeouts, HTTP 5xx/429 errors, malformed JSON, open circuit breakers, or mock evaluations (`is_mock_llm=true`) **never** yield `SAFE`.

---

## 2. End-to-End Data Flow

```mermaid
flowchart LR
    Client["Transcript JSON / Optional Audio / CLI"] -->|"POST /calls or /calls/audio"| API["FastAPI REST API (src/api)"]
    API -->|"Audio only when AUDIO_ENABLED=true"| Audio["Lazy faster-whisper Adapter (src/transcription)"]
    Audio -->|"Speaker.UNKNOWN (mono) or Dual-Ch"| Norm["Normalizer & PII Redactor (src/normalization, src/pii)"]
    API -->|"JSON transcript"| Norm
    Norm -->|"SHA-256 hash + raw_text + redacted_text"| PG[("PostgreSQL 16 (calls, turns, pii_redactions)")]

    API -->|"POST /evaluate"| Det["DeterministicRuleEngine (src/evaluation)"]
    API -->|"redacted_text only inside XML delimiters"| LLM["LLM Provider (Mock or OpenAI-Compatible + CircuitBreaker)"]
    Det -->|"VERIFIED / UNVERIFIED"| Adjudicator["HybridAdjudicationService (src/verification)"]
    LLM -->|"Evidence Grounding Check"| Adjudicator
    Adjudicator -->|"RiskScorer (0..100)"| Persist["PostgreSQL (violations + append-only audit_logs)"]
    PG -->|"Read-only /api/v1/dashboard/*"| UI["React + Vite + Nginx Dashboard (frontend/)"]
```

### Evaluation Lifecycle Sequence

```mermaid
sequenceDiagram
    autonumber
    participant C as Caller / Demo CLI
    participant API as FastAPI App
    participant PII as Normalizer & PII Redactor
    participant DB as PostgreSQL 16
    participant Det as Deterministic Engine
    participant LLM as LLM + CircuitBreaker
    participant Adj as Adjudicator & Scorer

    C->>API: POST /api/v1/calls (with optional Idempotency-Key)
    API->>PII: Normalize Unicode/speakers & redact PII
    PII->>DB: Store calls, conversation_turns, pii_redactions (QUEUED)
    API-->>C: 201 Created / 200 Idempotent Replay

    C->>API: POST /api/v1/calls/{call_id}/evaluate
    API->>DB: Load redacted turns + active YAML policy bundle
    API->>Det: Evaluate deterministic rules & context guards
    Det-->>Adj: Verified / Review deterministic findings
    API->>LLM: Evaluate <untrusted_transcript> (redacted_text only)
    alt External LLM Success & Schema Valid
        LLM-->>Adj: LLMStructuredResponse candidate findings
    else Mock Mode / Timeout / Error / Circuit Open
        LLM-->>Adj: MOCK_EVALUATED or DEGRADED_* signal
    end
    Adj->>Adj: Verify quotes/speakers, merge overlaps, score risk
    Adj->>DB: Persist verdict, violations (is_active), immutable audit_logs
    API-->>C: 200 HybridEvaluationResponse
```

---

## 3. Implemented Components & Responsibilities

| Module | Responsibility |
|---|---|
| `src/config.py` | Pydantic v2 `Settings` (`NoDecode` comma/JSON CORS origins, DB URL, LLM config, lazy Whisper settings, restricted raw access flag). |
| `src/core/` | Structured JSON/text logging (`logging.py`) with secret/header redaction and centralized HTTP error envelopes (`exceptions.py`). |
| `src/models/` | Strict domain models (`domain.py`, `enums.py`) and API DTOs (`ingestion.py`, `evaluation.py`, `dashboard.py`, `responses.py`). |
| `src/pii/` | Pattern + Luhn checksum PII detector (`detector.py`) and span replacement (`redactor.py`: `[EMAIL_REDACTED]`, `[PHONE_REDACTED]`, `[CARD_REDACTED]`, opt-in `[GOV_ID_REDACTED]`). |
| `src/normalization/` | Zero-width character/whitespace normalization, speaker aliasing, turn/timestamp validation, and deterministic SHA-256 `content_hash`. |
| `src/policies/` | Fail-fast YAML policy bundle loader (`loader.py`) validating unique IDs, regex syntax, categories, severities, and computing SHA-256 bundle checksums (`configs/policies/v1/financial_voice_v1.yaml`). |
| `src/evaluation/` | Deterministic rules (`deterministic.py`), clause-level negation/quotation/hypothetical guards (`context.py`), and exact substring/speaker grounders (`evidence.py`). |
| `src/llm/` | `BaseLLMProvider`, async/sync `OpenAICompatibleLLMProvider` with bounded backoff retries, `CLOSED`/`OPEN`/`HALF_OPEN` `CircuitBreaker`, prompt injection isolation (`prompt.py`), and `DeterministicMockLLMProvider`. |
| `src/verification/` | `HybridAdjudicationService` merging overlapping deterministic+LLM findings into `HYBRID_VERIFIED`, separating `REJECTED_HALLUCINATION` for audit, and enforcing mock/degraded invariants. |
| `src/scoring/` | Explainable bounded `RiskScorer` (`risk_scorer.py`). |
| `src/db/` & `src/repositories/` | SQLAlchemy 2.x PostgreSQL/SQLite models, connection pooling, Alembic migrations (`0001`–`0004`), and transaction-safe `CallRepository`. |
| `src/services/` | `ingestion.py`, `evaluation.py`, `hybrid_evaluation.py`, `dashboard.py`, `audio_ingestion.py`, and `health.py`. |
| `src/transcription/` | Optional, lazily loaded `FasterWhisperAdapter` and strict header/magic-byte/WAV-duration validator (`validator.py`). |
| `src/cli/` | One-command demo (`run_demo.py`), adversarial batch harness (`evaluate_dataset.py`), and optional audio upload CLI (`ingest_audio.py`). |
| `frontend/` | React + TypeScript + Vite monitoring SPA served via Nginx reverse-proxy in Docker Compose (`:3000`). |
| `benchmarks/` | Reproducible Scenarios A–E load harness (`benchmark_pipeline.py`), workload YAML, stats collector, and JSON/Markdown reporters. |

---

## 4. Database Schema (PostgreSQL 16 + Alembic `0001`–`0005`)

```mermaid
erDiagram
    CALLS ||--o{ CONVERSATION_TURNS : contains
    CALLS ||--o{ PII_REDACTIONS : tracks
    CALLS ||--o{ VIOLATIONS : produces
    CALLS ||--o{ AUDIT_LOGS : logs
```

1. **`calls`**: `call_id` (PK), `external_agent_id`, `source_type` (`json_transcript` | `text_transcript` | `audio`), `idempotency_key` (UNIQUE NULL), `content_hash` (non-unique index `ix_calls_content_hash` per migration `0002`), `status`, `verdict`, `risk_score` (`NUMERIC(5,2)`), `llm_provider`, `llm_model`, `is_mock_llm`, `llm_status`, `llm_failure_kind`, `llm_failure_reason`, `policy_bundle_version`, `deterministic_status`, `evaluation_notes`, `metadata_json` (`JSONB` on Postgres), `turn_count`, `redaction_count`, `pii_redacted`, `created_at`, `updated_at`, `completed_at`.
2. **`conversation_turns`**: `id` (PK), `call_id` (FK CASCADE), `turn_index`, `speaker`, `raw_text` (restricted), `normalized_text`, `redacted_text` (default serving & LLM copy), `start_ms`, `end_ms`. Unique `(call_id, turn_index)`.
3. **`pii_redactions`**: `id` (PK), `call_id` (FK CASCADE), `turn_index`, `entity_type`, `char_start`, `char_end`, `placeholder`, `created_at`. Records redaction metadata without storing raw PII strings.
4. **`violations`**: `id` (UUID PK), `call_id` (FK CASCADE), `evaluation_run_id` (UUID), `policy_id`, `policy_version`, `category`, `severity`, `turn_index`, `speaker`, `evidence_quote`, `evidence_char_start`, `evidence_char_end`, `explanation`, `reasoning_summary`, `detection_method`, `verification_status`, `confidence` (`NUMERIC(4,3)`), `is_active` (prior runs archived to `false`, never deleted), `detected_at`.
5. **`audit_logs`**: `id` (PK), `call_id` (FK non-cascading in ORM), `evaluation_run_id` (UUID), `stage`, `event_type`, `actor`, `details_json`, `created_at`. Append-only immutability is enforced at **both** the ORM layer (`before_update`/`before_delete` hooks) and database engine level via migration `0005_audit_immutability_trigger` (`REVOKE UPDATE, DELETE ... FROM PUBLIC` + PostgreSQL `prevent_audit_log_mutation()` trigger / SQLite `BEFORE UPDATE` & `BEFORE DELETE` abort triggers).

*(Note: Separate relational `policy_bundles` / `alerts` tables and Redis/Celery queues from early design exploration are not present in the current v1 schema; policy versions and checksums are pinned directly per evaluation from YAML bundles.)*

---

## 5. Deterministic Rules, LLM Abstraction, Verification & Risk Formula

- **Deterministic Policy Engine:** Evaluates 9 enabled rules across all 7 domains (`configs/policies/v1/financial_voice_v1.yaml`), including `required_disclosure`, `sequence_invariant`, `pattern_prohibition`, `prompt_injection_resilience`, and `numeric_metadata_contradiction`. Context guards (`context.py`) split turns into clauses and inspect negation/refusal/quotation/hypothetical framing before confirming or escalating to review.
- **Prompt Isolation & Evidence Verification:** `build_evaluation_messages()` includes **only `redacted_text`** inside `<untrusted_transcript>` and `<untrusted_call_metadata>` delimiters, escaping XML-like control tags (`[ESCAPED_TAG:...]`). Every LLM finding must pass `verify_llm_finding()`: matching `policy_id`, category, valid `turn_index`, compatible speaker, non-empty substring match against `redacted_text`, and agent attribution rules; ungrounded quotes become `REJECTED_HALLUCINATION`.
- **Hybrid Adjudication Matrix:**
  - Any `VERIFIED` finding -> `VIOLATION_CONFIRMED`.
  - Overlapping deterministic `VERIFIED` + LLM `VERIFIED` on `(policy_id, turn_index)` -> `HYBRID_VERIFIED` (confidence boosted cleanly without double-counting severity penalty).
  - Clean deterministic + `LLMStatus.MOCK_EVALUATED` -> `REVIEW_REQUIRED` (**invariant:** mock runs never yield `SAFE`).
  - Clean deterministic + external `LLMStatus.SUCCESS` + zero review findings (even if audit-retained `REJECTED_HALLUCINATION` findings were discarded) -> `SAFE`.
  - Any LLM degradation (`DEGRADED_TIMEOUT`, `DEGRADED_API_ERROR`, `DEGRADED_SCHEMA_ERROR`, `DEGRADED_CIRCUIT_OPEN`), `SKIPPED`, or `UNVERIFIED_NEEDS_REVIEW` -> `REVIEW_REQUIRED` (or `VIOLATION_CONFIRMED` if deterministic `VERIFIED` findings exist).
- **Risk-Scoring Formula (`RiskScorer`):**
  - Severity base weights: `CRITICAL = 45.0`, `HIGH = 25.0`, `MEDIUM = 12.0`, `LOW = 5.0`.
  - Verification multipliers: `VERIFIED = 1.0`, `UNVERIFIED_NEEDS_REVIEW = 0.5`, `REJECTED_HALLUCINATION = 0.0`.
  - For each triggered `policy_id`, findings are sorted descending by `w = severity_weight * verification_multiplier * confidence`. Per-policy score is `capped_p = min(w_max + 0.10 * sum(w_rest), 1.20 * severity_weight)` to prevent repeated matches from inflating scores artificially. Total score is `min(sum(capped_p), 100.0)` (capped at `100.0`, with non-zero floor `5.0` when `VERIFIED` findings exist and `<= 99.0` ceiling if only unverified findings exist).

---

## 6. Security, PII Protection & Concurrency Behavior

- **PII & Raw Transcript Protection:** PII detection/redaction runs before persistence of `redacted_text` and before all deterministic/LLM stages. `GET /api/v1/calls/{call_id}/transcript?view=raw` returns HTTP `403` unless `ALLOW_RAW_TRANSCRIPT_ACCESS=true` and `X-Restricted-Access-Token` passes constant-time `hmac.compare_digest` verification. `/api/v1/dashboard/*` never projects `raw_text`, custom `extra` metadata, or uploaded audio bytes.
- **Non-Blocking I/O & Connection Pooling:** `evaluate_call_async` runs deterministic/ORM work in worker threads (`anyio.to_thread.run_sync`) while external LLM requests run via non-blocking `httpx.AsyncClient` and `asyncio.sleep`; `ingest_audio_async` similarly offloads `faster-whisper` decoding off the event loop. PostgreSQL uses `pool_size=10`, `max_overflow=20`, and `pool_pre_ping=True`; SQLite (local tests/dev only) configures `PRAGMA foreign_keys=ON` and `PRAGMA busy_timeout=5000`.
