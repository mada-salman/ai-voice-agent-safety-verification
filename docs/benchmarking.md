# Performance & Load Benchmarking (Phase 6 – Step 5)

## 1. Benchmark Commands

Run isolated unit and integration benchmark tests (uses a temporary SQLite DB and does not touch PostgreSQL):

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_benchmarks.py -v
```

Run the full reproducible benchmark suite (Scenarios A–E) against the running Docker Compose PostgreSQL deployment (`http://127.0.0.1:8000`):

```powershell
.\.venv\Scripts\python.exe -m benchmarks.benchmark_pipeline --api-url http://127.0.0.1:8000
```

Generated artifacts:
- Configuration: `benchmarks/configs/workload_profiles.yaml`
- Synthetic dataset export: `benchmarks/datasets/synthetic_workload_v1.jsonl`
- JSON & Markdown reports: `benchmarks/reports/benchmark_report.json` and `benchmarks/reports/benchmark_report.md`

Optional external LLM check (not executed without valid credentials): pass `--include-real-llm` only when `LLM_PROVIDER=openai_compatible`, `LLM_BASE_URL`, and `LLM_API_KEY` are configured.

---

## 2. Hardware & Docker Resource Allocation

Measured during live run `20261205T060949Z-9908` (`2026-12-05T06:10:26Z`):
- **Host CPU & OS:** 12th Gen Intel Core i5-12450H (8 physical cores, 12 logical processors), Windows 11, Python `3.12.0`
- **Docker Linux Engine (`29.10.1`):** `12 CPUs`, `7.599 GiB` shared memory (`8,159,150,080` bytes)
- **Container Resource Usage (`docker stats --no-stream`):**
  - `api`: single `uvicorn` worker (`src.main:app`); idle `65.9 MiB` / `2` PIDs -> post-load `80.62 MiB` / `15` PIDs (`24.60%` CPU snapshot)
  - `postgres` (`postgres:16-alpine`): idle `37.56 MiB` / `7` PIDs -> post-load `63.93 MiB` / `16` PIDs (`0.51%` CPU), `DB_POOL_SIZE=10`, `DB_MAX_OVERFLOW=20`, observed steady pooled connections `10` idle + `1` diagnostic query (`numbackends=11`)
  - `frontend` (`nginx:1.27-alpine`): `~10.0–10.3 MiB`, `13` PIDs

---

## 3. Workload Profile & Data Integrity

Defined in `benchmarks/configs/workload_profiles.yaml`:
- **Transcript sizes (with synthetic PII):** `small` = `4` turns, `medium` = `18` turns, `large` = `50` turns.
- **Scenario A (Ingestion):** `15` sequential calls per transcript size + `30` concurrent `medium` calls at `10` concurrent clients.
- **Scenario B (Deterministic Engine + Risk Scorer):** `20` iterations per `(size x rule_count)` across `[3, 6, 9]` policy rules (`financial_voice_v1.yaml`).
- **Scenario C (Hybrid Provider & Failure Path):** `20` API `POST /evaluate` calls (`LLM_PROVIDER=mock`), in-process provider/internal split timing, and `5` simulated HTTP timeout/circuit-breaker calls.
- **Scenario D (End-to-End):** `25` complete call lifecycles (`POST /calls` -> `POST /evaluate` -> `GET /transcript?view=redacted` -> `GET /audit-logs`).
- **Scenario E (Concurrency & Sustained Load):** Burst E2E (`POST /calls` + `POST /evaluate`) at `[1, 5, 10, 25, 50]` concurrent clients plus a `10s` sustained run at `10` concurrent clients.
- **Safety & Non-Destructive DB Check:** Pre-benchmark calls = `4`, benchmark calls inserted = `465`, post-benchmark calls = `469` (`preserved_existing_records=true`), `all_invariants_passed=true` (all raw synthetic PII redacted before LLM stage, deterministic violations preserved, `0` mock `SAFE` verdicts, `>= 3` immutable audit log entries per call).

---

## 4. Actual Measured Results (`20261205T060949Z-9908`)

### Scenario A — Ingestion (`POST /api/v1/calls`)
- `sequential_small` (4 turns, 15 reqs): `25.79 RPS`, p50 `28.90ms`, p95 `74.12ms`, p99 `131.05ms`, `0.00%` error
- `sequential_medium` (18 turns, 15 reqs): `19.04 RPS`, p50 `34.01ms`, p95 `123.79ms`, p99 `272.72ms`, `0.00%` error
- `sequential_large` (50 turns, 15 reqs): `26.04 RPS`, p50 `36.95ms`, p95 `48.74ms`, p99 `52.38ms`, `0.00%` error
- `concurrent_medium` (18 turns, 30 reqs @ c=10): `50.89 RPS`, p50 `180.60ms`, p95 `288.05ms`, p99 `290.64ms`, `0.00%` error

### Scenario B — Deterministic Rule Engine + Evidence Verification + Scoring (CPU)
- `small` (4 turns): 3 rules `5,616.87 RPS` (p50 `0.132ms`) | 6 rules `3,222.43 RPS` (p50 `0.265ms`) | 9 rules `1,857.87 RPS` (p50 `0.467ms`)
- `medium` (18 turns): 3 rules `1,652.76 RPS` (p50 `0.455ms`) | 6 rules `1,226.24 RPS` (p50 `0.685ms`) | 9 rules `702.54 RPS` (p50 `1.483ms`)
- `large` (50 turns): 3 rules `339.09 RPS` (p50 `2.972ms`) | 6 rules `249.76 RPS` (p50 `3.980ms`) | 9 rules `208.47 RPS` (p50 `4.889ms`)

### Scenario C — Hybrid Evaluation Provider & Failure Latency
- **Mock API `POST /evaluate` (`is_mock_llm=true`, 20 reqs):** `15.18 RPS`, p50 `61.01ms`, p95 `87.96ms`, p99 `115.66ms`, `0.00%` error, `saw_mock_safe_verdict=false`
- **Isolated latency split:** internal deterministic + adjudication = `1.913ms`; mock provider = `1.329ms`
- **Simulated upstream timeout + circuit breaker (threshold=2, 5 reqs):** transitioned `DEGRADED_TIMEOUT` (x2) -> `DEGRADED_CIRCUIT_OPEN` (x3), preserving deterministic `VIOLATION_CONFIRMED` and ending in `OPEN` state
- **Real external LLM:** `SKIPPED_NO_CREDENTIALS`

### Scenario D — Full End-to-End Verification (25 reqs)
- `25/25` succeeded (`0.00%` error), `7.71 RPS`, p50 `124.28ms`, p95 `170.86ms`, p99 `195.00ms` (`REVIEW_REQUIRED=12`, `VIOLATION_CONFIRMED=13`, `SAFE=0`)

### Scenario E — Concurrency Scaling (`POST /calls` + `POST /evaluate`, small turns)
- `c=1` (15 reqs): `11.21 RPS`, p50 `86.49ms`, p95 `106.27ms`, p99 `112.69ms`, `0.00%` error/timeout
- `c=5` (25 reqs): `17.99 RPS`, p50 `261.54ms`, p95 `352.58ms`, p99 `359.28ms`, `0.00%` error/timeout
- `c=10` (40 reqs): `17.07 RPS`, p50 `574.88ms`, p95 `672.62ms`, p99 `683.14ms`, `0.00%` error/timeout
- `c=25` (50 reqs): `17.83 RPS`, p50 `1,219.10ms`, p95 `1,874.67ms`, p99 `1,881.01ms`, `0.00%` error/timeout
- `c=50` (50 reqs): `16.93 RPS`, p50 `2,114.67ms`, p95 `2,913.65ms`, p99 `2,938.09ms`, `0.00%` error/timeout
- **Sustained `10.36s` run (`c=10`):** `165/165` succeeded (`0.00%` error), `15.93 RPS`, p50 `624.91ms`, p95 `768.57ms`, p99 `796.81ms`

---

## 5. Bottlenecks, Limitations & 100,000 Calls/Day Assessment

### Observed Bottlenecks
1. **Single Uvicorn Worker & Synchronous DB Commits (`~17–18 RPS` Ceiling):** Pure deterministic evaluation ran at `208–1,858 RPS` in Python, whereas E2E throughput plateaued at `16.9–18.0 RPS` from `c=5` through `c=50` while p50 latency climbed linearly from `86.5ms` to `2,114.7ms`. Each E2E call executes two HTTP round-trips (`POST /calls` + `POST /evaluate`) backed by synchronous SQLAlchemy ORM transactions on a single container worker process.
2. **External LLM Latency Dominance (Unmeasured Live):** With `LLM_PROVIDER=mock` (`1.33ms` in-process), database persistence dominates latency (~`60–86ms`). With a live external OpenAI-compatible LLM (`typically 500–2500ms+` network/inference latency plus provider rate limits), end-to-end latency and upstream concurrency become the dominant constraint rather than CPU rule checks.
3. **Host-Local Loopback & Mock Scope:** All live measurements ran over Docker Desktop Windows loopback using `LLM_PROVIDER=mock` without multi-hour soak duration, external LLM API calls, or concurrent `faster-whisper` ASR load.

### Can the Platform Support 100,000 Calls/Day?
- **Daily Throughput Math:** `100,000 calls/day` averages **`1.16 RPS`** across 24 hours, or **`~5.79 RPS`** assuming a 5x peak-hour burst.
- **Measured Offline/Mock Headroom:** Even as a **single Uvicorn worker** container paired with PostgreSQL 16, sustained E2E throughput measured **`15.93 RPS`** (`0%` error) — `13.8x` the 24-hour average and `2.75x` a 5x peak — with deterministic rule evaluation consuming `< 5ms` CPU.
- **Production Caveat (No Extrapolation Beyond Tested Assumptions):** Achieving 100,000 calls/day with a **real external LLM** is **not proven** by offline mock runs alone. In real external LLM deployments, horizontal Uvicorn workers (`--workers N` or multiple API replicas), connection-pool sizing, LLM provider rate-limit tiers, and asynchronous post-call job queuing (when peak traffic exceeds external API concurrency limits) determine actual production capacity.
