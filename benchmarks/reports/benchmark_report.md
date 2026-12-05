# Performance & Load Benchmark Report (Phase 6 – Step 5)

- **Generated (UTC):** `2026-12-05T06:10:26.067665+00:00`
- **Benchmark Run ID:** `20261205T060949Z-9908`
- **Target Endpoint:** `http://127.0.0.1:8000`
- **Mode Notice:** API hybrid benchmark evaluations used `LLM_PROVIDER=mock (offline deterministic evaluator)` (`is_mock_llm=true`).

## 1. Machine & Docker Environment

- **Platform / CPU:** `Windows-11-10.0.26300-SP0` | `Intel64 Family 6 Model 154 Stepping 3, GenuineIntel` (12 logical CPUs)
- **Python:** `3.12.0`
- **Docker Engine:** `CPUs=12 MemBytes=8159150080 Server=29.10.1`

## 2. Scenario A — Ingestion Latency & PostgreSQL Persistence

| Case | Turns | Reqs | RPS | Avg (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Error Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sequential_small | 4 | 15 | 25.79 | 38.666 | 28.895 | 74.121 | 131.048 | 0.00% |
| sequential_medium | 18 | 15 | 19.04 | 52.384 | 34.01 | 123.789 | 272.715 | 0.00% |
| sequential_large | 50 | 15 | 26.04 | 38.243 | 36.946 | 48.741 | 52.383 | 0.00% |
| concurrent_medium | 18 | 30 | 50.89 | 180.75 | 180.6 | 288.054 | 290.644 | 0.00% |

## 3. Scenario B — Deterministic Rule Engine + Scoring (CPU)

| Size | Turns | Rules | Findings | RPS | Avg (ms) | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| small | 4 | 3 | 1 | 5616.87 | 0.177 | 0.132 | 0.303 | 0.47 |
| small | 4 | 6 | 1 | 3222.43 | 0.31 | 0.265 | 0.566 | 0.607 |
| small | 4 | 9 | 1 | 1857.87 | 0.536 | 0.467 | 1.015 | 1.018 |
| medium | 18 | 3 | 1 | 1652.76 | 0.604 | 0.455 | 0.973 | 1.032 |
| medium | 18 | 6 | 1 | 1226.24 | 0.815 | 0.685 | 1.38 | 1.513 |
| medium | 18 | 9 | 1 | 702.54 | 1.422 | 1.483 | 1.89 | 1.926 |
| large | 50 | 3 | 1 | 339.09 | 2.947 | 2.972 | 3.85 | 4.028 |
| large | 50 | 6 | 1 | 249.76 | 4.002 | 3.98 | 5.6 | 6.084 |
| large | 50 | 9 | 1 | 208.47 | 4.795 | 4.889 | 6.236 | 6.436 |

## 4. Scenario C — Hybrid Evaluation Provider & Failure Latency

- **Mock API `POST /evaluate` (`is_mock_llm=true`):** 20 reqs, `15.18 RPS`, p50=`61.013ms`, p95=`87.96ms`, p99=`115.661ms`, error_rate=`0.00%`
- **Isolated Processing Split:** internal deterministic+adjudication=`1.913ms`, mock provider=`1.329ms`
- **Simulated Timeout + Circuit Breaker:** statuses=['DEGRADED_TIMEOUT', 'DEGRADED_TIMEOUT', 'DEGRADED_CIRCUIT_OPEN', 'DEGRADED_CIRCUIT_OPEN', 'DEGRADED_CIRCUIT_OPEN'], verdicts=['VIOLATION_CONFIRMED', 'VIOLATION_CONFIRMED', 'VIOLATION_CONFIRMED', 'VIOLATION_CONFIRMED', 'VIOLATION_CONFIRMED'], final_circuit=`OPEN`
- **Real External LLM:** `SKIPPED_NO_CREDENTIALS`

## 5. Scenario D — End-to-End Pipeline

- **E2E (`POST /calls` -> `POST /evaluate` -> `GET /transcript` -> `GET /audit-logs`):** 25/25 succeeded, `7.71 RPS`, p50=`124.275ms`, p95=`170.856ms`, p99=`194.999ms`, verdicts={'SAFE': 0, 'REVIEW_REQUIRED': 12, 'VIOLATION_CONFIRMED': 13}

## 6. Scenario E — Concurrency & Load Scaling (`POST /calls` + `POST /evaluate`)

| Concurrency | Reqs | Wall (s) | RPS | Avg (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Error Rate | Timeout Rate |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 15 | 1.3377 | 11.21 | 89.106 | 86.491 | 106.267 | 112.694 | 0.00% | 0.00% |
| 5 | 25 | 1.3895 | 17.99 | 270.077 | 261.537 | 352.575 | 359.282 | 0.00% | 0.00% |
| 10 | 40 | 2.3427 | 17.07 | 563.976 | 574.884 | 672.621 | 683.141 | 0.00% | 0.00% |
| 25 | 50 | 2.8044 | 17.83 | 1236.885 | 1219.101 | 1874.672 | 1881.008 | 0.00% | 0.00% |
| 50 | 50 | 2.9527 | 16.93 | 2107.44 | 2114.668 | 2913.653 | 2938.085 | 0.00% | 0.00% |

- **Sustained Run (c=10, 10.3601s):** 165 ok, 0 errs, `15.93 RPS`, p50=`624.909ms`, p95=`768.569ms`, p99=`796.814ms`

## 7. Data Integrity, Safety & Non-Destructive DB Verification

- **Pre-existing calls before benchmark:** `4`
- **Benchmark calls created:** `465`
- **Total persisted calls after benchmark:** `469` (preserved_existing=`True`)
- **All safety invariants verified (PII redacted, mock never SAFE, audit logs persisted):** `True`
