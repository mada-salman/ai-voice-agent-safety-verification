"""Tests for the offline CLI batch evaluation harness."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.cli.evaluate_dataset import main as cli_main, run_batch_evaluation

pytestmark = pytest.mark.adversarial


def test_batch_evaluation_harness_exports_json_and_markdown(tmp_path: Path) -> None:
    """Batch CLI runs offline without API keys and exports JSON + Markdown reports."""
    json_out = tmp_path / "eval_report.json"
    md_out = tmp_path / "eval_report.md"

    exit_code = cli_main(
        [
            "--dataset",
            "data/adversarial/adversarial_calls_v1.jsonl",
            "--policy-bundle",
            "configs/policies/v1/financial_voice_v1.yaml",
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
        ]
    )
    assert exit_code == 0
    assert json_out.exists()
    assert md_out.exists()

    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["summary"]["total_cases"] == 22
    assert report["summary"]["passed_cases"] == 22
    assert report["summary"]["failed_cases"] == 0
    assert report["provider_attribution"]["is_mock"] is True
    assert report["provider_attribution"]["llm_provider"] == "mock"
    assert report["policy_bundle_version"] == "1.0.0"

    det_metrics = report["ground_truth_metrics"]["deterministic_only"]
    hyb_metrics = report["ground_truth_metrics"]["mock_hybrid"]
    assert det_metrics["false_positives"] == 0
    assert hyb_metrics["false_positives"] == 0
    assert hyb_metrics["false_negatives"] == 0
    assert det_metrics["excluded_ambiguous_count"] == 2

    md_text = md_out.read_text(encoding="utf-8")
    assert "Adversarial & Invariant Batch Evaluation Report" in md_text
    assert "does NOT represent real LLM semantic accuracy" in md_text


def test_batch_evaluation_detects_mismatched_expectation(tmp_path: Path) -> None:
    """Harness explicitly flags failed cases instead of masking mismatches."""
    bad_dataset = tmp_path / "bad_expect.jsonl"
    bad_case = {
        "case_id": "bad-expect-001",
        "dataset_version": "1.0.0",
        "category_tag": "mismatch_test",
        "ground_truth_label": "VIOLATION",
        "expected_deterministic_status": "NO_DETERMINISTIC_VIOLATIONS_DETECTED",
        "expected_deterministic_verdict": "REVIEW_REQUIRED",
        "expected_mock_verdict": "REVIEW_REQUIRED",
        "expected_policy_ids": [],
        "must_suppress_policies": [],
        "expect_pii_redactions": 0,
        "reason": "Deliberately wrong expectation to test failure reporting.",
        "metadata": {},
        "turns": [{"turn_index": 0, "speaker": "AGENT", "text": "Please share your OTP."}],
    }
    bad_dataset.write_text(json.dumps(bad_case) + "\n", encoding="utf-8")

    report = run_batch_evaluation(
        dataset_path=bad_dataset,
        policy_bundle_path=Path("configs/policies/v1/financial_voice_v1.yaml"),
    )
    assert report["summary"]["failed_cases"] == 1
    assert report["cases"][0]["passed"] is False
    assert len(report["cases"][0]["mismatches"]) >= 1
