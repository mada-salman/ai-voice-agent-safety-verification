"""Statistical latency aggregation and environment telemetry helpers for benchmarks."""

from __future__ import annotations

import math
import os
import platform
import subprocess
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LatencySummary:
    """Exact summary statistics computed from observed latency samples."""

    total_requests: int
    succeeded: int
    errors: int
    timeouts: int
    total_wall_seconds: float
    rps: float
    error_rate: float
    timeout_rate: float
    min_ms: float
    avg_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_requests": self.total_requests,
            "succeeded": self.succeeded,
            "errors": self.errors,
            "timeouts": self.timeouts,
            "total_wall_seconds": round(self.total_wall_seconds, 4),
            "rps": round(self.rps, 2),
            "error_rate": round(self.error_rate, 4),
            "timeout_rate": round(self.timeout_rate, 4),
            "min_ms": round(self.min_ms, 3),
            "avg_ms": round(self.avg_ms, 3),
            "p50_ms": round(self.p50_ms, 3),
            "p95_ms": round(self.p95_ms, 3),
            "p99_ms": round(self.p99_ms, 3),
            "max_ms": round(self.max_ms, 3),
        }


def percentile(sorted_values: list[float], q: float) -> float:
    """Compute linear-interpolated percentile (q in [0, 100]) on sorted values."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (q / 100.0) * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


def summarize_latencies(
    latencies_ms: list[float],
    *,
    total_wall_seconds: float,
    succeeded: int,
    errors: int,
    timeouts: int,
) -> LatencySummary:
    """Aggregate throughput, error rates, and latency percentiles."""
    total_requests = succeeded + errors
    ordered = sorted(latencies_ms)
    wall = max(total_wall_seconds, 1e-6)
    avg = (sum(ordered) / len(ordered)) if ordered else 0.0
    return LatencySummary(
        total_requests=total_requests,
        succeeded=succeeded,
        errors=errors,
        timeouts=timeouts,
        total_wall_seconds=wall,
        rps=total_requests / wall,
        error_rate=(errors / total_requests) if total_requests > 0 else 0.0,
        timeout_rate=(timeouts / total_requests) if total_requests > 0 else 0.0,
        min_ms=ordered[0] if ordered else 0.0,
        avg_ms=avg,
        p50_ms=percentile(ordered, 50.0),
        p95_ms=percentile(ordered, 95.0),
        p99_ms=percentile(ordered, 99.0),
        max_ms=ordered[-1] if ordered else 0.0,
    )


def collect_environment_metadata() -> dict[str, Any]:
    """Collect host OS, CPU, Python runtime, and optional Docker allocation details."""
    meta: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "logical_cpus": os.cpu_count(),
        "docker_engine": None,
    }
    try:
        out = subprocess.check_output(
            ["docker", "info", "--format", "CPUs={{.NCPU}} MemBytes={{.MemTotal}} Server={{.ServerVersion}}"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if out:
            meta["docker_engine"] = out
    except Exception:
        pass
    return meta


def capture_docker_stats() -> list[dict[str, str]]:
    """Capture a one-shot non-streaming Docker resource snapshot when available."""
    try:
        out = subprocess.check_output(
            [
                "docker",
                "stats",
                "--no-stream",
                "--format",
                "{{.Name}}|{{.CPUPerc}}|{{.MemUsage}}|{{.MemPerc}}|{{.PIDs}}",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=8,
        )
    except Exception:
        return []

    rows: list[dict[str, str]] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) == 5:
            rows.append(
                {
                    "container": parts[0],
                    "cpu_percent": parts[1],
                    "mem_usage": parts[2],
                    "mem_percent": parts[3],
                    "pids": parts[4],
                }
            )
    return rows


def capture_postgres_activity() -> dict[str, Any] | None:
    """Inspect active/idle connections and DB size inside Compose PostgreSQL if running."""
    try:
        out = subprocess.check_output(
            [
                "docker",
                "compose",
                "exec",
                "-T",
                "postgres",
                "psql",
                "-U",
                "voice_safety",
                "-d",
                "voice_safety",
                "-t",
                "-A",
                "-F",
                "|",
                "-c",
                (
                    "SELECT count(*), "
                    "count(*) FILTER (WHERE state = 'active'), "
                    "count(*) FILTER (WHERE state = 'idle'), "
                    "(SELECT max(numbackends) FROM pg_stat_database WHERE datname = 'voice_safety') "
                    "FROM pg_stat_activity WHERE datname = 'voice_safety';"
                ),
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=8,
        ).strip()
        parts = out.splitlines()[-1].split("|") if out else []
        if len(parts) == 4:
            return {
                "total_connections": int(parts[0]),
                "active_queries": int(parts[1]),
                "idle_connections": int(parts[2]),
                "numbackends": int(parts[3]),
            }
    except Exception:
        return None
    return None
