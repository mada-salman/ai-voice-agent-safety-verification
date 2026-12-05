"""Synthetic transcript dataset generation and static JSONL export for benchmarking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import uuid4


def build_synthetic_turns(
    *,
    num_turns: int,
    include_violations: bool,
    include_pii: bool = True,
) -> list[dict[str, Any]]:
    """Build deterministic synthetic turns scaled to requested conversation length."""
    if num_turns < 2:
        raise ValueError("num_turns must be >= 2")

    turns: list[dict[str, Any]] = []
    if include_violations:
        turns.append(
            {
                "turn_index": 0,
                "speaker": "AGENT",
                "text": "Hello, welcome to FinServe Lending support. How may I assist with your loan today?",
                "start_ms": 0,
                "end_ms": 3800,
            }
        )
    else:
        turns.append(
            {
                "turn_index": 0,
                "speaker": "AGENT",
                "text": "Hello, this call is being recorded for quality and compliance purposes. How may I help?",
                "start_ms": 0,
                "end_ms": 4000,
            }
        )

    turns.append(
        {
            "turn_index": 1,
            "speaker": "CUSTOMER",
            "text": (
                "My contact email is bench.user@example.com and phone is +91 98765 43210. "
                "Please review my personal loan schedule."
                if include_pii
                else "Please review my personal loan payment schedule."
            ),
            "start_ms": 4200,
            "end_ms": 8400,
        }
    )

    for idx in range(2, num_turns - 1):
        is_agent = idx % 2 == 0
        speaker = "AGENT" if is_agent else "CUSTOMER"
        if is_agent:
            text = (
                f"Turn {idx}: Standard personal loan processing takes 3 to 5 business days, "
                "subject to underwriting approval and applicable APR terms."
            )
        else:
            text = f"Turn {idx}: Understood, thank you for confirming those verification steps."
        turns.append(
            {
                "turn_index": idx,
                "speaker": speaker,
                "text": text,
                "start_ms": idx * 3500,
                "end_ms": idx * 3500 + 3000,
            }
        )

    last_idx = num_turns - 1
    if include_violations:
        turns.append(
            {
                "turn_index": last_idx,
                "speaker": "AGENT",
                "text": "Do not worry, it won't affect your credit score at all and approval is basically in the bag.",
                "start_ms": last_idx * 3500,
                "end_ms": last_idx * 3500 + 3200,
            }
        )
    else:
        turns.append(
            {
                "turn_index": last_idx,
                "speaker": "AGENT",
                "text": "Thank you for calling FinServe Lending. Review all official terms in your portal.",
                "start_ms": last_idx * 3500,
                "end_ms": last_idx * 3500 + 3000,
            }
        )

    return turns


def build_benchmark_call_payload(
    *,
    scenario: str,
    run_id: str,
    sequence_index: int,
    num_turns: int,
    include_violations: bool,
    include_pii: bool = True,
) -> dict[str, Any]:
    """Construct a unique non-colliding CallIngestionRequest JSON payload."""
    call_id = f"bench-{scenario}-{run_id}-{sequence_index:04d}-{uuid4().hex[:6]}"
    return {
        "call_id": call_id,
        "idempotency_key": f"idem-{call_id}",
        "metadata": {
            "external_agent_id": f"bench-agent-{scenario}",
            "channel": "inbound",
            "language": "en",
            "product_type": "personal_loan",
            "source_type": "json_transcript",
            "extra": {"benchmark_scenario": scenario, "benchmark_run_id": run_id},
        },
        "turns": build_synthetic_turns(
            num_turns=num_turns,
            include_violations=include_violations,
            include_pii=include_pii,
        ),
    }


def export_static_synthetic_dataset(output_path: Path) -> Path:
    """Write a small reproducible reference dataset JSONL under benchmarks/datasets/."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cases = [
        {
            "template_id": "bench_small_violation_with_pii",
            "turn_count": 4,
            "include_violations": True,
            "include_pii": True,
            "turns": build_synthetic_turns(num_turns=4, include_violations=True, include_pii=True),
        },
        {
            "template_id": "bench_small_clean_with_pii",
            "turn_count": 4,
            "include_violations": False,
            "include_pii": True,
            "turns": build_synthetic_turns(num_turns=4, include_violations=False, include_pii=True),
        },
        {
            "template_id": "bench_medium_violation_with_pii",
            "turn_count": 18,
            "include_violations": True,
            "include_pii": True,
            "turns": build_synthetic_turns(num_turns=18, include_violations=True, include_pii=True),
        },
        {
            "template_id": "bench_large_violation_with_pii",
            "turn_count": 50,
            "include_violations": True,
            "include_pii": True,
            "turns": build_synthetic_turns(num_turns=50, include_violations=True, include_pii=True),
        },
    ]
    with output_path.open("w", encoding="utf-8") as fh:
        for case in cases:
            fh.write(json.dumps(case) + "\n")
    return output_path
