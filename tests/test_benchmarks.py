"""Unit and integration tests for Phase 6 Step 5 benchmark suite."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest
from alembic import command
from alembic.config import Config as AlembicConfig

from benchmarks.benchmark_pipeline import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_POLICY_PATH,
    format_markdown_report,
    load_workload_config,
    run_benchmarks_async,
    run_scenario_b_deterministic,
)
from benchmarks.stats_collector import percentile, summarize_latencies
from benchmarks.synthetic_data import build_synthetic_turns, export_static_synthetic_dataset
from src.api.app import create_app
from src.config import Settings


def _migrate_sqlite(db_path: Path) -> str:
    db_url = f"sqlite:///{db_path.as_posix()}"
    cfg = AlembicConfig("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "head")
    return db_url


def test_latency_percentiles_and_summary_math() -> None:
    vals = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert percentile(vals, 50.0) == pytest.approx(30.0)
    assert percentile(vals, 95.0) == pytest.approx(48.0)
    assert percentile([], 99.0) == 0.0

    summary = summarize_latencies(
        vals,
        total_wall_seconds=2.0,
        succeeded=5,
        errors=1,
        timeouts=1,
    )
    assert summary.total_requests == 6
    assert summary.rps == pytest.approx(3.0)
    assert summary.error_rate == pytest.approx(1.0 / 6.0)
    assert summary.timeout_rate == pytest.approx(1.0 / 6.0)
    assert summary.p50_ms == pytest.approx(30.0)


def test_synthetic_data_and_scenario_b_deterministic_scaling(tmp_path: Path) -> None:
    turns_small = build_synthetic_turns(num_turns=4, include_violations=True, include_pii=True)
    turns_large = build_synthetic_turns(num_turns=50, include_violations=False, include_pii=True)
    assert len(turns_small) == 4
    assert len(turns_large) == 50
    assert any("bench.user@example.com" in t["text"] for t in turns_small)

    exported = export_static_synthetic_dataset(tmp_path / "dataset.jsonl")
    assert exported.exists()
    assert len(exported.read_text(encoding="utf-8").splitlines()) == 4

    cfg = load_workload_config(DEFAULT_CONFIG_PATH)
    scen_b = run_scenario_b_deterministic(
        cfg=cfg,
        policy_bundle_path=DEFAULT_POLICY_PATH,
        quick=True,
    )
    matrix = scen_b["matrix"]
    assert len(matrix) == 9  # 3 transcript sizes x 3 rule counts
    assert {row["rule_count"] for row in matrix} == {3, 6, 9}
    assert all(row["p95_ms"] >= 0.0 for row in matrix)


def test_quick_benchmark_runner_enforces_invariants_and_preserves_db(tmp_path: Path) -> None:
    db_url = _migrate_sqlite(tmp_path / "bench_int.db")
    app = create_app(Settings(database_url=db_url, llm_provider="mock"))
    dataset_out = tmp_path / "synthetic.jsonl"

    async def _execute() -> dict:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            return await run_benchmarks_async(
                api_url="http://testserver",
                config_path=DEFAULT_CONFIG_PATH,
                dataset_path=dataset_out,
                policy_bundle_path=DEFAULT_POLICY_PATH,
                include_real_llm=False,
                quick=True,
                transport=transport,
            )

    report = asyncio.run(_execute())
    assert report["integrity_verification"]["pre_existing_calls"] == 0
    assert report["integrity_verification"]["benchmark_calls_created"] > 0
    assert report["integrity_verification"]["preserved_existing_records"] is True
    assert report["integrity_verification"]["all_invariants_passed"] is True
    assert report["scenarios"]["C_hybrid_provider"]["mock_api_evaluate"]["saw_mock_safe_verdict"] is False
    assert (
        report["scenarios"]["C_hybrid_provider"]["simulated_failure_and_circuit_breaker"]["circuit_final_state"]
        == "OPEN"
    )
    assert report["scenarios"]["D_end_to_end"]["integrity_checks_passed"] == 4

    md = format_markdown_report(report)
    assert "Performance & Load Benchmark Report" in md
    assert "MOCK_OFFLINE" in md or "LLM_PROVIDER=mock" in md
