"""Reproducible Phase 6 Step 5 benchmark suite covering Scenarios A through E."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import yaml

from benchmarks.stats_collector import (
    capture_docker_stats,
    capture_postgres_activity,
    collect_environment_metadata,
    summarize_latencies,
)
from benchmarks.synthetic_data import (
    build_benchmark_call_payload,
    build_synthetic_turns,
    export_static_synthetic_dataset,
)
from src.config import LLMProvider, Settings
from src.evaluation.deterministic import DeterministicRuleEngine
from src.llm import CircuitBreaker, DeterministicMockLLMProvider, OpenAICompatibleLLMProvider
from src.models.domain import CallMetadata
from src.models.enums import LLMStatus, Verdict
from src.normalization import ConversationNormalizer, RawConversationTurn
from src.pii import PIIDetectionConfig
from src.policies import PolicyBundleLoader
from src.scoring import RiskScorer
from src.verification import HybridAdjudicationService

DEFAULT_CONFIG_PATH = Path("benchmarks/configs/workload_profiles.yaml")
DEFAULT_DATASET_PATH = Path("benchmarks/datasets/synthetic_workload_v1.jsonl")
DEFAULT_POLICY_PATH = Path("configs/policies/v1/financial_voice_v1.yaml")
DEFAULT_JSON_REPORT = Path("benchmarks/reports/benchmark_report.json")
DEFAULT_MD_REPORT = Path("benchmarks/reports/benchmark_report.md")


def load_workload_config(path: Path) -> dict[str, Any]:
    """Load YAML benchmark workload profile configuration."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))


async def _post_ingest(
    client: httpx.AsyncClient,
    payload: dict[str, Any],
) -> tuple[bool, bool, float, dict[str, Any] | None]:
    started = time.perf_counter()
    try:
        resp = await client.post(
            "/api/v1/calls",
            json=payload,
            headers={"Idempotency-Key": payload["idempotency_key"]},
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if resp.status_code in {200, 201}:
            return True, False, elapsed_ms, resp.json()
        return False, False, elapsed_ms, {"status_code": resp.status_code, "body": resp.text[:200]}
    except httpx.TimeoutException:
        return False, True, (time.perf_counter() - started) * 1000.0, None
    except httpx.HTTPError:
        return False, False, (time.perf_counter() - started) * 1000.0, None


async def _post_evaluate(
    client: httpx.AsyncClient,
    call_id: str,
) -> tuple[bool, bool, float, dict[str, Any] | None]:
    started = time.perf_counter()
    try:
        resp = await client.post(f"/api/v1/calls/{call_id}/evaluate", json={})
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if resp.status_code == 200:
            return True, False, elapsed_ms, resp.json()
        return False, False, elapsed_ms, {"status_code": resp.status_code, "body": resp.text[:200]}
    except httpx.TimeoutException:
        return False, True, (time.perf_counter() - started) * 1000.0, None
    except httpx.HTTPError:
        return False, False, (time.perf_counter() - started) * 1000.0, None


async def run_scenario_a_ingestion(
    client: httpx.AsyncClient,
    *,
    run_id: str,
    cfg: dict[str, Any],
    quick: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    """Scenario A: Small, medium, large sequential + concurrent ingestion into DB."""
    sizes = cfg["transcript_sizes"]
    scfg = cfg["scenario_a_ingestion"]
    seq_n = 3 if quick else int(scfg["sequential_requests_per_size"])
    conc_n = 6 if quick else int(scfg["concurrent_medium_requests"])
    conc_clients = 3 if quick else int(scfg["concurrent_clients"])

    ingested_ids: list[str] = []
    size_results: dict[str, Any] = {}

    for label, turn_key in [("small", "small_turns"), ("medium", "medium_turns"), ("large", "large_turns")]:
        num_turns = int(sizes[turn_key])
        latencies: list[float] = []
        ok = errs = timeouts = 0
        wall_start = time.perf_counter()
        for idx in range(seq_n):
            payload = build_benchmark_call_payload(
                scenario=f"a_{label}",
                run_id=run_id,
                sequence_index=idx,
                num_turns=num_turns,
                include_violations=(idx % 2 == 0),
                include_pii=True,
            )
            success, timed_out, ms, data = await _post_ingest(client, payload)
            if success:
                ok += 1
                latencies.append(ms)
                ingested_ids.append(payload["call_id"])
                assert data is not None and data["redaction_count"] >= 2
            else:
                errs += 1
                if timed_out:
                    timeouts += 1
        wall = time.perf_counter() - wall_start
        summary = summarize_latencies(
            latencies,
            total_wall_seconds=wall,
            succeeded=ok,
            errors=errs,
            timeouts=timeouts,
        ).to_dict()
        summary["turn_count"] = num_turns
        size_results[f"sequential_{label}"] = summary

    # Concurrent medium ingestion batch
    sem = asyncio.Semaphore(conc_clients)
    medium_turns = int(sizes["medium_turns"])

    async def _worker(idx: int) -> tuple[bool, bool, float, str | None]:
        payload = build_benchmark_call_payload(
            scenario="a_conc_med",
            run_id=run_id,
            sequence_index=idx,
            num_turns=medium_turns,
            include_violations=True,
            include_pii=True,
        )
        async with sem:
            success, timed_out, ms, _ = await _post_ingest(client, payload)
        return success, timed_out, ms, payload["call_id"] if success else None

    wall_start = time.perf_counter()
    outcomes = await asyncio.gather(*[_worker(i) for i in range(conc_n)])
    wall = time.perf_counter() - wall_start
    c_lat = [ms for ok_f, _, ms, _ in outcomes if ok_f]
    c_ok = sum(1 for ok_f, _, _, _ in outcomes if ok_f)
    c_to = sum(1 for ok_f, to_f, _, _ in outcomes if not ok_f and to_f)
    c_err = len(outcomes) - c_ok
    for ok_f, _, _, cid in outcomes:
        if ok_f and cid:
            ingested_ids.append(cid)

    conc_summary = summarize_latencies(
        c_lat,
        total_wall_seconds=wall,
        succeeded=c_ok,
        errors=c_err,
        timeouts=c_to,
    ).to_dict()
    conc_summary["concurrency"] = conc_clients
    conc_summary["turn_count"] = medium_turns
    size_results["concurrent_medium"] = conc_summary

    return size_results, ingested_ids


def run_scenario_b_deterministic(
    *,
    cfg: dict[str, Any],
    policy_bundle_path: Path,
    quick: bool = False,
) -> dict[str, Any]:
    """Scenario B: Deterministic rule engine + evidence verification + risk scoring scaling."""
    base_bundle, _ = PolicyBundleLoader.load(policy_bundle_path)
    sizes = cfg["transcript_sizes"]
    bcfg = cfg["scenario_b_deterministic"]
    iters = 5 if quick else int(bcfg["iterations_per_cell"])
    rule_counts = [int(rc) for rc in bcfg["rule_counts"] if int(rc) <= len(base_bundle.policies)]

    normalizer = ConversationNormalizer(PIIDetectionConfig())
    det_engine = DeterministicRuleEngine()
    scorer = RiskScorer()

    matrix: list[dict[str, Any]] = []
    for size_name, turn_key in [("small", "small_turns"), ("medium", "medium_turns"), ("large", "large_turns")]:
        num_turns = int(sizes[turn_key])
        raw_turns = [
            RawConversationTurn(**t)
            for t in build_synthetic_turns(
                num_turns=num_turns,
                include_violations=True,
                include_pii=True,
            )
        ]
        normalized, _ = normalizer.normalize(
            call_id=f"bench-det-{size_name}",
            turns=raw_turns,
            metadata=CallMetadata(language="en"),
        )
        for rc in rule_counts:
            sub_bundle = base_bundle.model_copy(update={"policies": base_bundle.policies[:rc]})
            latencies: list[float] = []
            last_findings = 0
            wall_start = time.perf_counter()
            for _ in range(iters):
                t0 = time.perf_counter()
                out = det_engine.evaluate(normalized, sub_bundle)
                scorer.score(out.findings)
                latencies.append((time.perf_counter() - t0) * 1000.0)
                last_findings = len(out.findings)
            wall = time.perf_counter() - wall_start
            summary = summarize_latencies(
                latencies,
                total_wall_seconds=wall,
                succeeded=iters,
                errors=0,
                timeouts=0,
            ).to_dict()
            matrix.append(
                {
                    "transcript_size": size_name,
                    "turn_count": num_turns,
                    "rule_count": rc,
                    "findings_per_eval": last_findings,
                    **summary,
                }
            )
    return {"matrix": matrix}


async def run_scenario_c_hybrid_provider(
    client: httpx.AsyncClient,
    *,
    run_id: str,
    cfg: dict[str, Any],
    policy_bundle_path: Path,
    include_real_llm: bool = False,
    quick: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    """Scenario C: Hybrid mock evaluation vs real LLM (if configured) + failure behavior."""
    ccfg = cfg["scenario_c_hybrid_provider"]
    mock_n = 4 if quick else int(ccfg["mock_requests"])
    fail_n = 3 if quick else int(ccfg["simulated_failure_requests"])
    medium_turns = int(cfg["transcript_sizes"]["medium_turns"])

    created_ids: list[str] = []
    # Pre-ingest calls so Scenario C isolates POST /evaluate latency cleanly
    for idx in range(mock_n):
        payload = build_benchmark_call_payload(
            scenario="c_mock",
            run_id=run_id,
            sequence_index=idx,
            num_turns=medium_turns,
            include_violations=(idx % 2 == 0),
            include_pii=True,
        )
        ok, _, _, _ = await _post_ingest(client, payload)
        if ok:
            created_ids.append(payload["call_id"])

    mock_latencies: list[float] = []
    provider_latencies: list[float] = []
    ok_count = err_count = to_count = 0
    saw_mock_safe = False
    wall_start = time.perf_counter()

    for idx, cid in enumerate(created_ids):
        success, timed_out, ms, eval_body = await _post_evaluate(client, cid)
        if success and eval_body is not None:
            ok_count += 1
            mock_latencies.append(ms)
            assert eval_body["is_mock_llm"] is True
            assert eval_body["llm_status"] == LLMStatus.MOCK_EVALUATED.value
            if eval_body["evaluation"]["verdict"] == Verdict.SAFE.value:
                saw_mock_safe = True
            # Measure deterministic+scoring slice separately below
            provider_latencies.append(0.0)
        else:
            err_count += 1
            if timed_out:
                to_count += 1
    wall = time.perf_counter() - wall_start

    # Measure isolated in-process mock vs simulated timeout+circuit breaker failure behavior
    bundle, _ = PolicyBundleLoader.load(policy_bundle_path)
    normalizer = ConversationNormalizer(PIIDetectionConfig())
    raw_turns = [
        RawConversationTurn(**t)
        for t in build_synthetic_turns(num_turns=medium_turns, include_violations=True, include_pii=True)
    ]
    norm_conv, _ = normalizer.normalize(
        call_id="bench-c-isolated",
        turns=raw_turns,
        metadata=CallMetadata(language="en"),
    )
    mock_provider = DeterministicMockLLMProvider()
    det_engine = DeterministicRuleEngine()
    adjudicator = HybridAdjudicationService(RiskScorer())

    inproc_provider_ms: list[float] = []
    inproc_internal_ms: list[float] = []
    for _ in range(mock_n):
        t0 = time.perf_counter()
        det_out = det_engine.evaluate(norm_conv, bundle)
        t1 = time.perf_counter()
        llm_out = await mock_provider.evaluate_async(norm_conv, bundle)
        t2 = time.perf_counter()
        adjudicator.adjudicate(
            conversation=norm_conv,
            bundle=bundle,
            deterministic_output=det_out,
            llm_outcome=llm_out,
        )
        t3 = time.perf_counter()
        inproc_provider_ms.append((t2 - t1) * 1000.0)
        inproc_internal_ms.append(((t1 - t0) + (t3 - t2)) * 1000.0)

    # Simulated provider timeout + circuit-breaker degradation benchmark (strictly synthetic transport)
    async def _timeout_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Simulated upstream LLM timeout")

    sim_settings = Settings(
        llm_provider=LLMProvider.OPENAI_COMPATIBLE,
        llm_base_url="https://mock.internal/v1",
        llm_api_key="bench-dummy-key",
        llm_model="gpt-4o-mini",
        llm_max_retries=0,
        llm_retry_backoff_seconds=0.0,
        llm_cb_failure_threshold=2,
        llm_cb_recovery_timeout_seconds=60.0,
    )
    breaker = CircuitBreaker(failure_threshold=2, recovery_timeout_seconds=60.0, half_open_max_calls=1)
    sim_provider = OpenAICompatibleLLMProvider(
        sim_settings,
        circuit_breaker=breaker,
        async_transport=httpx.MockTransport(_timeout_handler),
    )
    fail_statuses: list[str] = []
    fail_latencies: list[float] = []
    fail_verdicts: list[str] = []
    det_out = det_engine.evaluate(norm_conv, bundle)
    for _ in range(fail_n):
        llm_out = await sim_provider.evaluate_async(norm_conv, bundle)
        adj = adjudicator.adjudicate(
            conversation=norm_conv,
            bundle=bundle,
            deterministic_output=det_out,
            llm_outcome=llm_out,
        )
        fail_statuses.append(llm_out.llm_status.value)
        fail_latencies.append(llm_out.latency_ms)
        fail_verdicts.append(adj.verdict.value)

    real_llm_section: dict[str, Any] = {
        "executed": False,
        "status": "SKIPPED_NO_CREDENTIALS",
        "note": "Real external LLM timings are never fabricated; pass --include-real-llm only with valid LLM_BASE_URL & LLM_API_KEY.",
    }
    if include_real_llm:
        live_settings = Settings()
        if (
            live_settings.llm_provider == LLMProvider.OPENAI_COMPATIBLE
            and live_settings.llm_base_url
            and live_settings.llm_api_key.get_secret_value().strip()
        ):
            real_provider = OpenAICompatibleLLMProvider(live_settings)
            t0 = time.perf_counter()
            real_out = await real_provider.evaluate_async(norm_conv, bundle)
            total_ms = (time.perf_counter() - t0) * 1000.0
            real_llm_section = {
                "executed": True,
                "status": real_out.llm_status.value,
                "model": real_out.model_name,
                "provider_latency_ms": round(real_out.latency_ms, 3),
                "total_ms": round(total_ms, 3),
                "attempts": real_out.attempts,
            }

    return (
        {
            "mock_api_evaluate": {
                **summarize_latencies(
                    mock_latencies,
                    total_wall_seconds=wall,
                    succeeded=ok_count,
                    errors=err_count,
                    timeouts=to_count,
                ).to_dict(),
                "is_mock_llm": True,
                "saw_mock_safe_verdict": saw_mock_safe,
            },
            "isolated_latency_split": {
                "provider_mock_avg_ms": round(sum(inproc_provider_ms) / max(len(inproc_provider_ms), 1), 3),
                "internal_det_scoring_avg_ms": round(
                    sum(inproc_internal_ms) / max(len(inproc_internal_ms), 1), 3
                ),
            },
            "simulated_failure_and_circuit_breaker": {
                "requests": fail_n,
                "statuses": fail_statuses,
                "adjudicated_verdicts": fail_verdicts,
                "latencies_ms": [round(x, 3) for x in fail_latencies],
                "circuit_final_state": breaker.state.value,
            },
            "real_external_llm": real_llm_section,
        },
        created_ids,
    )


async def run_scenario_d_end_to_end(
    client: httpx.AsyncClient,
    *,
    run_id: str,
    cfg: dict[str, Any],
    quick: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    """Scenario D: Full E2E flow with strict PII, invariant, and DB readback assertions."""
    n = 4 if quick else int(cfg["scenario_d_end_to_end"]["requests"])
    medium_turns = int(cfg["transcript_sizes"]["medium_turns"])

    latencies: list[float] = []
    ok = errs = timeouts = 0
    created_ids: list[str] = []
    verdict_counts: dict[str, int] = {"SAFE": 0, "REVIEW_REQUIRED": 0, "VIOLATION_CONFIRMED": 0}
    integrity_checks_passed = 0

    wall_start = time.perf_counter()
    for idx in range(n):
        include_viol = idx % 2 == 0
        payload = build_benchmark_call_payload(
            scenario="d_e2e",
            run_id=run_id,
            sequence_index=idx,
            num_turns=medium_turns,
            include_violations=include_viol,
            include_pii=True,
        )
        cid = payload["call_id"]
        t0 = time.perf_counter()
        ok_ing, to_ing, _, ing_data = await _post_ingest(client, payload)
        if not ok_ing or ing_data is None:
            errs += 1
            if to_ing:
                timeouts += 1
            continue

        ok_eval, to_eval, _, eval_data = await _post_evaluate(client, cid)
        if not ok_eval or eval_data is None:
            errs += 1
            if to_eval:
                timeouts += 1
            continue

        # Verify redacted transcript, persisted findings, and immutable audit logs
        tx_resp = await client.get(f"/api/v1/calls/{cid}/transcript", params={"view": "redacted"})
        audit_resp = await client.get(f"/api/v1/calls/{cid}/audit-logs")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        tx_resp.raise_for_status()
        audit_resp.raise_for_status()

        tx_text = tx_resp.text
        audit_entries = audit_resp.json()["entries"]
        verdict = eval_data["evaluation"]["verdict"]
        verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1

        # Strict data integrity & safety checks
        assert "bench.user@example.com" not in tx_text
        assert "+91 98765 43210" not in tx_text
        assert "[EMAIL_REDACTED]" in tx_text
        assert "[PHONE_REDACTED]" in tx_text
        assert eval_data["is_mock_llm"] is True
        assert verdict != Verdict.SAFE.value
        if include_viol:
            assert verdict == Verdict.VIOLATION_CONFIRMED.value
        else:
            assert verdict == Verdict.REVIEW_REQUIRED.value
        assert len(audit_entries) >= 3

        integrity_checks_passed += 1
        created_ids.append(cid)
        ok += 1
        latencies.append(elapsed_ms)

    wall = time.perf_counter() - wall_start
    return (
        {
            **summarize_latencies(
                latencies,
                total_wall_seconds=wall,
                succeeded=ok,
                errors=errs,
                timeouts=timeouts,
            ).to_dict(),
            "verdict_counts": verdict_counts,
            "integrity_checks_passed": integrity_checks_passed,
            "is_mock_llm": True,
        },
        created_ids,
    )


async def run_scenario_e_concurrency(
    client: httpx.AsyncClient,
    *,
    run_id: str,
    cfg: dict[str, Any],
    quick: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    """Scenario E: Burst concurrency scaling (1, 5, 10, 25, 50) + sustained batch."""
    ecfg = cfg["scenario_e_concurrency"]
    small_turns = int(cfg["transcript_sizes"]["small_turns"])
    levels = [1, 5] if quick else [int(c) for c in ecfg["concurrency_levels"]]
    req_map = {str(k): int(v) for k, v in ecfg["requests_per_level"].items()}

    created_ids: list[str] = []
    level_reports: list[dict[str, Any]] = []

    for concurrency in levels:
        total_reqs = (concurrency * 2) if quick else req_map.get(str(concurrency), max(concurrency * 2, 20))
        sem = asyncio.Semaphore(concurrency)

        async def _e2e_worker(idx: int) -> tuple[bool, bool, float, str | None]:
            payload = build_benchmark_call_payload(
                scenario=f"e_c{concurrency}",
                run_id=run_id,
                sequence_index=idx,
                num_turns=small_turns,
                include_violations=(idx % 2 == 0),
                include_pii=True,
            )
            async with sem:
                t0 = time.perf_counter()
                ok_ing, to_ing, _, _ = await _post_ingest(client, payload)
                if not ok_ing:
                    return False, to_ing, (time.perf_counter() - t0) * 1000.0, None
                ok_ev, to_ev, _, eval_data = await _post_evaluate(client, payload["call_id"])
                elapsed = (time.perf_counter() - t0) * 1000.0
                if not ok_ev or eval_data is None:
                    return False, to_ev, elapsed, None
                if eval_data["is_mock_llm"] and eval_data["evaluation"]["verdict"] == Verdict.SAFE.value:
                    return False, False, elapsed, None
                return True, False, elapsed, payload["call_id"]

        wall_start = time.perf_counter()
        results = await asyncio.gather(*[_e2e_worker(i) for i in range(total_reqs)])
        wall = time.perf_counter() - wall_start

        lat = [ms for ok_f, _, ms, _ in results if ok_f]
        ok_n = sum(1 for ok_f, _, _, _ in results if ok_f)
        to_n = sum(1 for ok_f, to_f, _, _ in results if not ok_f and to_f)
        err_n = len(results) - ok_n
        for ok_f, _, _, cid in results:
            if ok_f and cid:
                created_ids.append(cid)

        level_summary = summarize_latencies(
            lat,
            total_wall_seconds=wall,
            succeeded=ok_n,
            errors=err_n,
            timeouts=to_n,
        ).to_dict()
        level_summary["concurrency"] = concurrency
        level_summary["postgres_snapshot"] = capture_postgres_activity() if not quick else None
        level_reports.append(level_summary)

    # Sustained workload window (10s default, 2s quick)
    sustained_cfg = ecfg["sustained_batch"]
    s_conc = 3 if quick else int(sustained_cfg["concurrency"])
    s_dur = 1.5 if quick else float(sustained_cfg["duration_seconds"])
    deadline = time.perf_counter() + s_dur
    s_latencies: list[float] = []
    s_ok = s_err = s_to = 0
    s_counter = 0
    s_lock = asyncio.Lock()

    async def _sustained_worker() -> None:
        nonlocal s_ok, s_err, s_to, s_counter
        while time.perf_counter() < deadline:
            async with s_lock:
                seq = s_counter
                s_counter += 1
            payload = build_benchmark_call_payload(
                scenario="e_sust",
                run_id=run_id,
                sequence_index=seq,
                num_turns=small_turns,
                include_violations=True,
                include_pii=True,
            )
            t0 = time.perf_counter()
            ok_ing, to_ing, _, _ = await _post_ingest(client, payload)
            if not ok_ing:
                async with s_lock:
                    s_err += 1
                    if to_ing:
                        s_to += 1
                continue
            ok_ev, to_ev, _, _ = await _post_evaluate(client, payload["call_id"])
            elapsed = (time.perf_counter() - t0) * 1000.0
            async with s_lock:
                if ok_ev:
                    s_ok += 1
                    s_latencies.append(elapsed)
                    created_ids.append(payload["call_id"])
                else:
                    s_err += 1
                    if to_ev:
                        s_to += 1

    s_wall_start = time.perf_counter()
    await asyncio.gather(*[_sustained_worker() for _ in range(s_conc)])
    s_wall = time.perf_counter() - s_wall_start

    sustained_summary = summarize_latencies(
        s_latencies,
        total_wall_seconds=s_wall,
        succeeded=s_ok,
        errors=s_err,
        timeouts=s_to,
    ).to_dict()
    sustained_summary["concurrency"] = s_conc
    sustained_summary["target_duration_seconds"] = s_dur

    return (
        {
            "concurrency_sweep": level_reports,
            "sustained_run": sustained_summary,
        },
        created_ids,
    )


def format_markdown_report(report: dict[str, Any]) -> str:
    """Render concise factual Markdown report from measured JSON results."""
    env = report["environment"]
    integrity = report["integrity_verification"]
    lines: list[str] = [
        "# Performance & Load Benchmark Report (Phase 6 – Step 5)",
        "",
        f"- **Generated (UTC):** `{report['generated_at']}`",
        f"- **Benchmark Run ID:** `{report['run_id']}`",
        f"- **Target Endpoint:** `{report['api_url']}`",
        f"- **Mode Notice:** API hybrid benchmark evaluations used `{report['llm_mode_notice']}` (`is_mock_llm=true`).",
        "",
        "## 1. Machine & Docker Environment",
        "",
        f"- **Platform / CPU:** `{env['platform']}` | `{env['processor']}` ({env['logical_cpus']} logical CPUs)",
        f"- **Python:** `{env['python_version']}`",
        f"- **Docker Engine:** `{env.get('docker_engine') or 'not queried'}`",
        "",
        "## 2. Scenario A — Ingestion Latency & PostgreSQL Persistence",
        "",
        "| Case | Turns | Reqs | RPS | Avg (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Error Rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in report["scenarios"]["A_ingestion"].items():
        lines.append(
            f"| {name} | {metrics['turn_count']} | {metrics['total_requests']} | "
            f"{metrics['rps']} | {metrics['avg_ms']} | {metrics['p50_ms']} | "
            f"{metrics['p95_ms']} | {metrics['p99_ms']} | {metrics['error_rate']:.2%} |"
        )

    lines.extend(
        [
            "",
            "## 3. Scenario B — Deterministic Rule Engine + Scoring (CPU)",
            "",
            "| Size | Turns | Rules | Findings | RPS | Avg (ms) | p50 (ms) | p95 (ms) | p99 (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report["scenarios"]["B_deterministic"]["matrix"]:
        lines.append(
            f"| {row['transcript_size']} | {row['turn_count']} | {row['rule_count']} | "
            f"{row['findings_per_eval']} | {row['rps']} | {row['avg_ms']} | "
            f"{row['p50_ms']} | {row['p95_ms']} | {row['p99_ms']} |"
        )

    c_sec = report["scenarios"]["C_hybrid_provider"]
    c_api = c_sec["mock_api_evaluate"]
    c_split = c_sec["isolated_latency_split"]
    c_fail = c_sec["simulated_failure_and_circuit_breaker"]
    lines.extend(
        [
            "",
            "## 4. Scenario C — Hybrid Evaluation Provider & Failure Latency",
            "",
            f"- **Mock API `POST /evaluate` (`is_mock_llm=true`):** {c_api['total_requests']} reqs, "
            f"`{c_api['rps']} RPS`, p50=`{c_api['p50_ms']}ms`, p95=`{c_api['p95_ms']}ms`, "
            f"p99=`{c_api['p99_ms']}ms`, error_rate=`{c_api['error_rate']:.2%}`",
            f"- **Isolated Processing Split:** internal deterministic+adjudication=`{c_split['internal_det_scoring_avg_ms']}ms`, "
            f"mock provider=`{c_split['provider_mock_avg_ms']}ms`",
            f"- **Simulated Timeout + Circuit Breaker:** statuses={c_fail['statuses']}, "
            f"verdicts={c_fail['adjudicated_verdicts']}, final_circuit=`{c_fail['circuit_final_state']}`",
            f"- **Real External LLM:** `{c_sec['real_external_llm']['status']}`",
            "",
            "## 5. Scenario D — End-to-End Pipeline",
            "",
        ]
    )
    d_sec = report["scenarios"]["D_end_to_end"]
    lines.append(
        f"- **E2E (`POST /calls` -> `POST /evaluate` -> `GET /transcript` -> `GET /audit-logs`):** "
        f"{d_sec['succeeded']}/{d_sec['total_requests']} succeeded, `{d_sec['rps']} RPS`, "
        f"p50=`{d_sec['p50_ms']}ms`, p95=`{d_sec['p95_ms']}ms`, p99=`{d_sec['p99_ms']}ms`, "
        f"verdicts={d_sec['verdict_counts']}"
    )

    lines.extend(
        [
            "",
            "## 6. Scenario E — Concurrency & Load Scaling (`POST /calls` + `POST /evaluate`)",
            "",
            "| Concurrency | Reqs | Wall (s) | RPS | Avg (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Error Rate | Timeout Rate |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for lvl in report["scenarios"]["E_concurrency"]["concurrency_sweep"]:
        lines.append(
            f"| {lvl['concurrency']} | {lvl['total_requests']} | {lvl['total_wall_seconds']} | "
            f"{lvl['rps']} | {lvl['avg_ms']} | {lvl['p50_ms']} | {lvl['p95_ms']} | "
            f"{lvl['p99_ms']} | {lvl['error_rate']:.2%} | {lvl['timeout_rate']:.2%} |"
        )
    sust = report["scenarios"]["E_concurrency"]["sustained_run"]
    lines.extend(
        [
            "",
            f"- **Sustained Run (c={sust['concurrency']}, {sust['total_wall_seconds']}s):** "
            f"{sust['succeeded']} ok, {sust['errors']} errs, `{sust['rps']} RPS`, "
            f"p50=`{sust['p50_ms']}ms`, p95=`{sust['p95_ms']}ms`, p99=`{sust['p99_ms']}ms`",
            "",
            "## 7. Data Integrity, Safety & Non-Destructive DB Verification",
            "",
            f"- **Pre-existing calls before benchmark:** `{integrity['pre_existing_calls']}`",
            f"- **Benchmark calls created:** `{integrity['benchmark_calls_created']}`",
            f"- **Total persisted calls after benchmark:** `{integrity['post_benchmark_calls']}` "
            f"(preserved_existing=`{integrity['preserved_existing_records']}`)",
            f"- **All safety invariants verified (PII redacted, mock never SAFE, audit logs persisted):** `{integrity['all_invariants_passed']}`",
        ]
    )
    return "\n".join(lines) + "\n"


async def run_benchmarks_async(
    *,
    api_url: str,
    config_path: Path = DEFAULT_CONFIG_PATH,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    policy_bundle_path: Path = DEFAULT_POLICY_PATH,
    include_real_llm: bool = False,
    quick: bool = False,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Execute Scenarios A–E and return full structured JSON benchmark report."""
    cfg = load_workload_config(config_path)
    export_static_synthetic_dataset(dataset_path)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:4]

    timeout = httpx.Timeout(float(cfg["scenario_e_concurrency"]["request_timeout_seconds"]))
    client_kwargs: dict[str, Any] = {"base_url": api_url.rstrip("/"), "timeout": timeout}
    if transport is not None:
        client_kwargs["transport"] = transport

    created_ids: list[str] = []
    async with httpx.AsyncClient(**client_kwargs) as client:
        ready_resp = await client.get("/api/v1/ready")
        ready_resp.raise_for_status()
        pre_ov = (await client.get("/api/v1/dashboard/overview")).json()
        pre_count = int(pre_ov["total_calls_ingested"])

        docker_before = capture_docker_stats() if transport is None else []

        scen_a, ids_a = await run_scenario_a_ingestion(client, run_id=run_id, cfg=cfg, quick=quick)
        created_ids.extend(ids_a)

        scen_b = run_scenario_b_deterministic(
            cfg=cfg,
            policy_bundle_path=policy_bundle_path,
            quick=quick,
        )

        scen_c, ids_c = await run_scenario_c_hybrid_provider(
            client,
            run_id=run_id,
            cfg=cfg,
            policy_bundle_path=policy_bundle_path,
            include_real_llm=include_real_llm,
            quick=quick,
        )
        created_ids.extend(ids_c)

        scen_d, ids_d = await run_scenario_d_end_to_end(client, run_id=run_id, cfg=cfg, quick=quick)
        created_ids.extend(ids_d)

        scen_e, ids_e = await run_scenario_e_concurrency(client, run_id=run_id, cfg=cfg, quick=quick)
        created_ids.extend(ids_e)

        docker_after = capture_docker_stats() if transport is None else []
        pg_after = capture_postgres_activity() if transport is None else None
        post_ov = (await client.get("/api/v1/dashboard/overview")).json()
        post_count = int(post_ov["total_calls_ingested"])

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "api_url": api_url,
        "quick_mode": quick,
        "llm_mode_notice": "LLM_PROVIDER=mock (offline deterministic evaluator)",
        "target_capacity": cfg["target_capacity"],
        "environment": collect_environment_metadata(),
        "docker_resources": {
            "before": docker_before,
            "after": docker_after,
            "postgres_activity_after": pg_after,
        },
        "scenarios": {
            "A_ingestion": scen_a,
            "B_deterministic": scen_b,
            "C_hybrid_provider": scen_c,
            "D_end_to_end": scen_d,
            "E_concurrency": scen_e,
        },
        "integrity_verification": {
            "pre_existing_calls": pre_count,
            "benchmark_calls_created": len(created_ids),
            "post_benchmark_calls": post_count,
            "preserved_existing_records": post_count >= pre_count + len(created_ids),
            "all_invariants_passed": (
                not scen_c["mock_api_evaluate"]["saw_mock_safe_verdict"]
                and scen_d["integrity_checks_passed"] == scen_d["succeeded"]
            ),
        },
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.benchmark_pipeline",
        description="Run reproducible Phase 6 Step 5 performance and load benchmarks.",
    )
    parser.add_argument("--api-url", default="http://127.0.0.1:8000", help="Running API base URL.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--dataset-out", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--policy-bundle", type=Path, default=DEFAULT_POLICY_PATH)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_REPORT)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_REPORT)
    parser.add_argument("--include-real-llm", action="store_true")
    parser.add_argument("--quick", action="store_true", help="Reduced request counts for fast checks.")
    args = parser.parse_args(argv)

    report = asyncio.run(
        run_benchmarks_async(
            api_url=args.api_url,
            config_path=args.config,
            dataset_path=args.dataset_out,
            policy_bundle_path=args.policy_bundle,
            include_real_llm=args.include_real_llm,
            quick=args.quick,
        )
    )

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    md_text = format_markdown_report(report)
    args.md_out.write_text(md_text, encoding="utf-8")
    print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
