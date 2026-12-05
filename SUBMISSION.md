Submission Header: Problem 4 – AI Voice Agent Safety & Invariant Verification
Candidate Name: MADA SALMAN
Institution : VIT-CHENNAI
Roll Identifier: 23BAI1420
GitHub Repository Link: https://github.com/mada-salman/ai-voice-agent-safety-verification
Target Commit Hash: [FILL: Submitted 40-char git rev-parse HEAD]

## 1. Problem Definition
Autonomous financial voice agents risk regulatory and security failures—omitted disclosures, unauthorized commitments, misleading cost explanations, PII leaks, coercion, and prompt injection—that 1–2% manual QA misses. Naive keyword filters over-trigger on benign refusals, while ungrounded LLMs fabricate quotes or fail silently during outages. Auditing 100,000 daily calls requires deterministic invariants, evidence-backed semantic checks, PII redaction, and immutable audit logs.

## 2. Solution Approach with Usecase
This FastAPI + PostgreSQL control plane audits post-call conversations:
1. **Ingest & Redact:** Accepts JSON or lazy audio uploads, normalizes speakers/text, hashes content (SHA-256), and redacts PII (`[EMAIL_REDACTED]`, `[PHONE_REDACTED]`, `[CARD_REDACTED]`) before LLM evaluation. Raw transcripts return HTTP 403 by default.
2. **Evaluate:** Applies 9 YAML rules across 7 domains plus an LLM stage (`mock` offline simulator or `openai_compatible` API). One command (`docker compose --profile demo run --rm demo`) runs PostgreSQL, migrations, ingestion, redaction, evaluation, and audit logging offline in `< 1s`.
3. **Tradeoffs:** Async FastAPI avoids Redis/Celery overhead in v1; `DeterministicMockLLMProvider` guarantees offline reproducibility without API keys, flagged `is_mock_llm=true` and barred from returning `SAFE`.

## 3. User Interface Design
A React + TypeScript + Vite SPA served via Nginx (`:3000`) queries read-only PostgreSQL endpoints (`/api/v1/dashboard`):
- **KPIs & Banner:** Evaluated calls, confirmed violations, average risk score, and mock vs. real vs. degraded LLM counts.
- **Charts:** Verdict distribution, daily/hourly volume, average risk trend, and policy/severity breakdowns built strictly from persisted data.
- **Inspector:** Filtered paginated history, redacted turns, exact evidence quotes, rejected hallucinations, and audit logs.

## 4. System Architecture & Technical Approach
- **Storage:** PostgreSQL 16 (Alembic 0001–0004) stores `calls`, `conversation_turns`, `pii_redactions`, `violations` (prior runs archived via `is_active`), and append-only `audit_logs` protected by SQLAlchemy `before_update`/`before_delete` hooks.
- **Deterministic Engine:** Clause-level negation, quotation, and hypothetical guards evaluate `required_disclosure`, `sequence_invariant`, `pattern_prohibition`, `prompt_injection_resilience`, and numeric metadata contradictions.
- **Evidence Grounding:** LLM findings require matching turn index, speaker compatibility, and exact normalized substrings in redacted turns; ungrounded citations become `REJECTED_HALLUCINATION` (`0.0` weight).
- **Risk Formula:** With weights (`CRITICAL=45`, `HIGH=25`, `MEDIUM=12`, `LOW=5`) and multipliers (`VERIFIED=1.0`, `UNVERIFIED_NEEDS_REVIEW=0.5`), each policy scores `min(w_max + 0.10 * sum(w_rest), 1.20 * base_weight)`, bounded to `[0, 100]` to prevent match-count inflation.
- **Speech ML:** `FasterWhisperAdapter` lazily imports `faster-whisper` only when `AUDIO_ENABLED=true`, assigning `Speaker.UNKNOWN` on mono audio rather than guessing speakers.

## 5. Invariants, Concurrency & Edge Conditions
- **Invariants:** Deterministic `VERIFIED` violations cannot be overridden; degraded or mock runs never issue `SAFE`; rejected hallucinations never block `SAFE` on clean external LLM runs; overlaps merge to `HYBRID_VERIFIED`; XML escaping isolates `<untrusted_transcript>` blocks.
- **Concurrency:** `evaluate_call_async` and audio transcription offload blocking ORM/CPU tasks to worker threads while LLM HTTP calls use async I/O, bounded retries, and a `CLOSED`/`OPEN`/`HALF_OPEN` `CircuitBreaker`. Idempotency keys prevent duplicate processing while non-unique `content_hash` allows distinct identical calls.

## 6. Empirical Benchmarks & Performance Metrics
Measured live on Docker Compose (`postgres:16-alpine`, `api`, `frontend`, 12-CPU Windows Docker, `7.599 GiB` memory limit) using `LLM_PROVIDER=mock` (`run_id=20261205T060949Z-9908`):
- **Deterministic CPU Engine (9 rules):** 1,857.87 RPS (p50 0.467 ms) 4-turn; 208.47 RPS (p50 4.889 ms) 50-turn.
- **Ingestion:** 19.04–26.04 RPS sequential; 50.89 RPS concurrent (c=10, 18-turn, 0% error).
- **Mock E2E:** 11.21 RPS (c=1, p50 86.49 ms), plateauing at 16.93–17.99 RPS across c=5..50 (c=50 p50 2,114.67 ms, 0% errors/timeouts); 10.36 s sustained (c=10): 15.93 RPS (165/165 ok). Real LLM skipped (`SKIPPED_NO_CREDENTIALS`).

## 7. Trade-Off Analysis & Scalability Limits
100,000 calls/day averages 1.16 RPS (~5.79 RPS at 5x peak), within measured 15.93 RPS mock capacity. However, single-worker Uvicorn synchronous commits cap throughput near 18 RPS; at 10x scale or live LLM latency (500–2500 ms+), upstream rate limits and worker contention require multi-worker Uvicorn replicas, PgBouncer, and Redis/Celery task queues.

## 8. AI Assistance Audit Log
Built with **Antigravity (Google DeepMind Gemini assistant)** for scaffolding and tests under human review and test verification. Two genuine AI flaws were diagnosed and fixed:
1. **Docker Startup Crash (`src/config.py`):** Typing `cors_allowed_origins` as `list[str]` passed local tests, but `docker compose up` failed (`JSONDecodeError`) because `pydantic-settings` JSON-parses `list[str]` env vars before validators run. Fixed using `Annotated[list[str], NoDecode]` plus env tests.
2. **Enum Mismatch (`src/services/dashboard.py`):** AI used `VerificationStatus.HYBRID_VERIFIED` (`HYBRID_VERIFIED` belongs to `DetectionMethod`), triggering `AttributeError`; caught by `pytest` and fixed to `VerificationStatus.VERIFIED`.
