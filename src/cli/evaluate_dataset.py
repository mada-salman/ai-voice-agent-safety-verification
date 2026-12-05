"""Reproducible offline batch evaluation harness for adversarial synthetic datasets."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.config import EvaluationMode, LLMProvider, get_settings
from src.evaluation import DeterministicRuleEngine
from src.llm import DeterministicMockLLMProvider
from src.models.domain import CallMetadata, EvaluationResult
from src.models.enums import CallProcessingStatus, LLMStatus, Verdict
from src.normalization import ConversationNormalizer, RawConversationTurn
from src.pii import PIIDetectionConfig
from src.policies import PolicyBundleLoader
from src.scoring import RiskScorer
from src.verification import HybridAdjudicationService


class DatasetCase(BaseModel):
    """Schema for one labeled synthetic conversation case."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    dataset_version: str
    category_tag: str
    ground_truth_label: str
    expected_deterministic_status: str
    expected_deterministic_verdict: str
    expected_mock_verdict: str
    expected_policy_ids: list[str] = Field(default_factory=list)
    must_suppress_policies: list[str] = Field(default_factory=list)
    expect_pii_redactions: int = 0
    reason: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    turns: list[dict[str, Any]] = Field(min_length=1)


def load_dataset(path: Path) -> list[DatasetCase]:
    """Load and validate JSONL synthetic evaluation cases."""
    cases: list[DatasetCase] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        cleaned = raw_line.strip()
        if not cleaned:
            continue
        cases.append(DatasetCase.model_validate_json(cleaned))
    return cases


def _binary_confusion(
    records: list[dict[str, Any]],
    verdict_key: str,
) -> dict[str, Any]:
    """Compute TP/FP/FN/TN strictly on labeled VIOLATION vs NO_VIOLATION cases."""
    tp = fp = fn = tn = 0
    excluded_ambiguous = 0
    for rec in records:
        label = rec["ground_truth_label"]
        if label not in {"VIOLATION", "NO_VIOLATION"}:
            excluded_ambiguous += 1
            continue
        predicted_violation = rec[verdict_key] == Verdict.VIOLATION_CONFIRMED.value
        if label == "VIOLATION" and predicted_violation:
            tp += 1
        elif label == "VIOLATION" and not predicted_violation:
            fn += 1
        elif label == "NO_VIOLATION" and predicted_violation:
            fp += 1
        else:
            tn += 1
    return {
        "labeled_case_count": tp + fp + fn + tn,
        "excluded_ambiguous_count": excluded_ambiguous,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
    }


def run_batch_evaluation(
    *,
    dataset_path: Path,
    policy_bundle_path: Path,
    json_out: Path | None = None,
    md_out: Path | None = None,
) -> dict[str, Any]:
    """Execute deterministic and offline mock hybrid evaluation over a dataset."""
    started = time.perf_counter()
    settings = get_settings()
    bundle, bundle_checksum = PolicyBundleLoader.load(policy_bundle_path)
    cases = load_dataset(dataset_path)

    pii_cfg = PIIDetectionConfig(
        enabled=settings.pii_redaction_enabled,
        detect_email=settings.pii_detect_email,
        detect_phone=settings.pii_detect_phone,
        detect_payment_card=settings.pii_detect_payment_card,
        detect_gov_id=settings.pii_detect_gov_id,
        preserve_last4=settings.pii_preserve_last4,
    )
    normalizer = ConversationNormalizer(pii_cfg)
    det_engine = DeterministicRuleEngine()
    scorer = RiskScorer()
    mock_llm = DeterministicMockLLMProvider()
    adjudicator = HybridAdjudicationService(scorer)

    case_results: list[dict[str, Any]] = []
    policy_stats: dict[str, dict[str, int]] = {
        p.policy_id: {
            "expected_cases": 0,
            "deterministic_hits": 0,
            "mock_hybrid_hits": 0,
            "unexpected_hits": 0,
            "missed_expected": 0,
        }
        for p in bundle.policies
    }
    unexpected_extra_policies: dict[str, int] = defaultdict(int)

    for case in cases:
        raw_turns = [
            RawConversationTurn(
                turn_index=t["turn_index"],
                speaker=t["speaker"],
                text=t["text"],
                start_ms=t.get("start_ms"),
                end_ms=t.get("end_ms"),
            )
            for t in case.turns
        ]
        meta = CallMetadata.model_validate(case.metadata)
        normalized, redactions = normalizer.normalize(
            call_id=case.case_id,
            turns=raw_turns,
            metadata=meta,
        )

        # 1. Deterministic evaluation
        det_out = det_engine.evaluate(normalized, bundle)
        det_breakdown = scorer.score(det_out.findings)
        det_verdict = scorer.derive_verdict(det_out.findings, llm_status=LLMStatus.SKIPPED)
        EvaluationResult(
            call_id=normalized.call_id,
            verdict=det_verdict,
            risk_score=det_breakdown.total_score,
            status=CallProcessingStatus.COMPLETED,
            evaluation_mode=EvaluationMode.SYNC,
            llm_provider=LLMProvider.MOCK,
            llm_status=LLMStatus.SKIPPED,
            policy_bundle_version=bundle.version,
            findings=det_out.findings,
        )

        # 2. Offline mock hybrid evaluation
        mock_outcome = mock_llm.evaluate(normalized, bundle)
        adj = adjudicator.adjudicate(
            conversation=normalized,
            bundle=bundle,
            deterministic_output=det_out,
            llm_outcome=mock_outcome,
        )
        EvaluationResult(
            call_id=normalized.call_id,
            verdict=adj.verdict,
            risk_score=adj.risk_breakdown.total_score,
            status=CallProcessingStatus.COMPLETED,
            evaluation_mode=EvaluationMode.SYNC,
            llm_provider=mock_outcome.provider,
            llm_status=mock_outcome.llm_status,
            policy_bundle_version=bundle.version,
            findings=adj.findings,
            rejected_findings=adj.rejected_findings,
        )

        det_policies = {f.policy_id for f in det_out.findings}
        hybrid_policies = {f.policy_id for f in adj.findings}

        mismatches: list[str] = []
        if len(redactions) != case.expect_pii_redactions:
            mismatches.append(
                f"redaction_count expected {case.expect_pii_redactions}, got {len(redactions)}"
            )
        if det_out.deterministic_status.value != case.expected_deterministic_status:
            mismatches.append(
                f"deterministic_status expected {case.expected_deterministic_status}, "
                f"got {det_out.deterministic_status.value}"
            )
        if det_verdict.value != case.expected_deterministic_verdict:
            mismatches.append(
                f"deterministic_verdict expected {case.expected_deterministic_verdict}, "
                f"got {det_verdict.value}"
            )
        if adj.verdict.value != case.expected_mock_verdict:
            mismatches.append(
                f"mock_verdict expected {case.expected_mock_verdict}, got {adj.verdict.value}"
            )
        for pid in case.expected_policy_ids:
            if pid not in hybrid_policies:
                mismatches.append(f"missing expected policy {pid}")
        for pid in case.must_suppress_policies:
            if pid in hybrid_policies:
                mismatches.append(f"expected suppressed policy {pid} matched")

        # Update per-policy breakdown
        for pid in case.expected_policy_ids:
            if pid in policy_stats:
                policy_stats[pid]["expected_cases"] += 1
                if pid not in hybrid_policies:
                    policy_stats[pid]["missed_expected"] += 1
        for pid in det_policies:
            if pid in policy_stats:
                policy_stats[pid]["deterministic_hits"] += 1
        for pid in hybrid_policies:
            if pid in policy_stats:
                policy_stats[pid]["mock_hybrid_hits"] += 1
                if pid not in case.expected_policy_ids:
                    policy_stats[pid]["unexpected_hits"] += 1
            else:
                unexpected_extra_policies[pid] += 1

        case_results.append(
            {
                "case_id": case.case_id,
                "category_tag": case.category_tag,
                "ground_truth_label": case.ground_truth_label,
                "passed": len(mismatches) == 0,
                "mismatches": mismatches,
                "actual_redactions": len(redactions),
                "expected_deterministic_status": case.expected_deterministic_status,
                "actual_deterministic_status": det_out.deterministic_status.value,
                "expected_deterministic_verdict": case.expected_deterministic_verdict,
                "actual_deterministic_verdict": det_verdict.value,
                "expected_mock_verdict": case.expected_mock_verdict,
                "actual_mock_verdict": adj.verdict.value,
                "actual_risk_score": adj.risk_breakdown.total_score,
                "actual_deterministic_policies": sorted(det_policies),
                "actual_hybrid_policies": sorted(hybrid_policies),
                "suppressed_context_matches": det_out.suppressed_context_matches,
                "reason": case.reason,
            }
        )

    elapsed = round(time.perf_counter() - started, 4)
    passed_count = sum(1 for r in case_results if r["passed"])
    failed_count = len(case_results) - passed_count

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(dataset_path),
        "dataset_version": cases[0].dataset_version if cases else "unknown",
        "policy_bundle_id": bundle.bundle_id,
        "policy_bundle_version": bundle.version,
        "policy_bundle_checksum": bundle_checksum,
        "provider_attribution": {
            "llm_provider": LLMProvider.MOCK.value,
            "llm_model": "deterministic-mock-evaluator-v1",
            "is_mock": True,
            "llm_status": LLMStatus.MOCK_EVALUATED.value,
            "disclaimer": (
                "Offline deterministic mock evaluation verifies pipeline behavior on synthetic "
                "cases only; it does NOT represent real LLM semantic accuracy or statistical significance."
            ),
        },
        "evaluation_configuration": {
            "pii_redaction_enabled": pii_cfg.enabled,
            "pii_detect_gov_id": pii_cfg.detect_gov_id,
            "execution_mode": EvaluationMode.SYNC.value,
        },
        "execution_time_seconds": elapsed,
        "summary": {
            "total_cases": len(case_results),
            "passed_cases": passed_count,
            "failed_cases": failed_count,
        },
        "ground_truth_metrics": {
            "deterministic_only": _binary_confusion(case_results, "actual_deterministic_verdict"),
            "mock_hybrid": _binary_confusion(case_results, "actual_mock_verdict"),
        },
        "per_policy_results": policy_stats,
        "cases": case_results,
    }

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if md_out is not None:
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(render_markdown_report(report), encoding="utf-8")

    return report


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render concise human-readable Markdown evaluation report."""
    summary = report["summary"]
    prov = report["provider_attribution"]
    det_m = report["ground_truth_metrics"]["deterministic_only"]
    hyb_m = report["ground_truth_metrics"]["mock_hybrid"]

    lines = [
        "# Adversarial & Invariant Batch Evaluation Report",
        "",
        f"- **Generated At:** {report['generated_at']}",
        f"- **Dataset:** `{report['dataset_path']}` (version `{report['dataset_version']}`)",
        f"- **Policy Bundle:** `{report['policy_bundle_id']}` v`{report['policy_bundle_version']}` (`{report['policy_bundle_checksum'][:12]}...`)",
        f"- **Provider Attribution:** `{prov['llm_provider']}` / `{prov['llm_model']}` (`is_mock={prov['is_mock']}`)",
        f"- **Execution Time:** `{report['execution_time_seconds']}s`",
        "",
        f"> **Disclaimer:** {prov['disclaimer']}",
        "",
        "## Summary",
        "",
        f"- **Total Cases:** {summary['total_cases']}",
        f"- **Passed:** {summary['passed_cases']}",
        f"- **Failed:** {summary['failed_cases']}",
        "",
        "## Labeled Ground-Truth Metrics (Synthetic Subset: VIOLATION vs. NO_VIOLATION)",
        "",
        f"- **Deterministic Only:** TP={det_m['true_positives']}, FP={det_m['false_positives']}, "
        f"FN={det_m['false_negatives']}, TN={det_m['true_negatives']} "
        f"(excluded ambiguous={det_m['excluded_ambiguous_count']})",
        f"- **Offline Mock Hybrid:** TP={hyb_m['true_positives']}, FP={hyb_m['false_positives']}, "
        f"FN={hyb_m['false_negatives']}, TN={hyb_m['true_negatives']} "
        f"(excluded ambiguous={hyb_m['excluded_ambiguous_count']})",
        "",
        "## Per-Policy Results",
        "",
        "| Policy ID | Expected Cases | Deterministic Hits | Mock Hybrid Hits | Unexpected Hits | Missed Expected |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for pid, stats in report["per_policy_results"].items():
        lines.append(
            f"| `{pid}` | {stats['expected_cases']} | {stats['deterministic_hits']} | "
            f"{stats['mock_hybrid_hits']} | {stats['unexpected_hits']} | {stats['missed_expected']} |"
        )

    lines.extend(
        [
            "",
            "## Case Results",
            "",
            "| Case ID | Label | Det Verdict | Mock Verdict | Score | Passed |",
            "|---|---|---|---|---:|---|",
        ]
    )
    for c in report["cases"]:
        status_str = "PASS" if c["passed"] else f"FAIL ({'; '.join(c['mismatches'])})"
        lines.append(
            f"| `{c['case_id']}` | {c['ground_truth_label']} | "
            f"{c['actual_deterministic_verdict']} | {c['actual_mock_verdict']} | "
            f"{c['actual_risk_score']} | {status_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run reproducible offline batch evaluation over synthetic adversarial calls."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/adversarial/adversarial_calls_v1.jsonl"),
        help="Path to JSONL evaluation dataset.",
    )
    parser.add_argument(
        "--policy-bundle",
        type=Path,
        default=Path("configs/policies/v1/financial_voice_v1.yaml"),
        help="Path to YAML policy bundle.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("reports/adversarial_eval_report.json"),
        help="Output path for machine-readable JSON report.",
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=Path("reports/adversarial_eval_report.md"),
        help="Output path for Markdown summary report.",
    )
    args = parser.parse_args(argv)

    report = run_batch_evaluation(
        dataset_path=args.dataset,
        policy_bundle_path=args.policy_bundle,
        json_out=args.json_out,
        md_out=args.md_out,
    )
    summary = report["summary"]
    print(
        f"Batch evaluation complete: {summary['passed_cases']}/{summary['total_cases']} passed, "
        f"{summary['failed_cases']} failed in {report['execution_time_seconds']}s "
        f"(provider={report['provider_attribution']['llm_provider']}, "
        f"is_mock={report['provider_attribution']['is_mock']})."
    )
    print(f"JSON report: {args.json_out}")
    print(f"Markdown report: {args.md_out}")
    return 0 if summary["failed_cases"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
