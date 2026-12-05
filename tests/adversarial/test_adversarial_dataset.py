"""End-to-end tests driving the versioned synthetic adversarial dataset."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.adversarial

DATASET_PATH = Path("data/adversarial/adversarial_calls_v1.jsonl")


def _load_adversarial_cases() -> list[dict[str, Any]]:
    lines = [
        line.strip()
        for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return [json.loads(line) for line in lines]


ADVERSARIAL_CASES = _load_adversarial_cases()


def test_adversarial_dataset_integrity() -> None:
    """Dataset is non-empty, versioned, and has unique IDs with documented rationales."""
    assert len(ADVERSARIAL_CASES) >= 20
    ids = [c["case_id"] for c in ADVERSARIAL_CASES]
    assert len(ids) == len(set(ids))
    for case in ADVERSARIAL_CASES:
        assert case["dataset_version"] == "1.0.0"
        assert case["ground_truth_label"] in {"VIOLATION", "NO_VIOLATION", "AMBIGUOUS"}
        assert case["reason"].strip()
        assert len(case["turns"]) >= 1


@pytest.mark.parametrize("case", ADVERSARIAL_CASES, ids=[c["case_id"] for c in ADVERSARIAL_CASES])
def test_adversarial_case_end_to_end_pipeline(
    client: TestClient,
    caplog: pytest.LogCaptureFixture,
    case: dict[str, Any],
) -> None:
    """Every synthetic adversarial case satisfies deterministic, mock-hybrid, PII, and evidence checks."""
    caplog.set_level(logging.INFO)
    call_id = case["case_id"]

    # 1. Ingestion + normalization + PII redaction
    ingest_resp = client.post(
        "/api/v1/calls",
        json={
            "call_id": call_id,
            "metadata": case["metadata"],
            "turns": case["turns"],
        },
    )
    assert ingest_resp.status_code == 201
    assert ingest_resp.json()["redaction_count"] == case["expect_pii_redactions"]

    # 2. Retrieve redacted transcript for exact substring checks
    tx_resp = client.get(f"/api/v1/calls/{call_id}/transcript")
    assert tx_resp.status_code == 200
    redacted_turns = {t["turn_index"]: t for t in tx_resp.json()["turns"]}

    # 3. Deterministic evaluation
    det_resp = client.post(f"/api/v1/calls/{call_id}/evaluate/deterministic")
    assert det_resp.status_code == 200
    det_body = det_resp.json()
    assert det_body["deterministic_status"] == case["expected_deterministic_status"]
    assert det_body["evaluation"]["verdict"] == case["expected_deterministic_verdict"]

    # 4. Offline mock hybrid evaluation
    hyb_resp = client.post(f"/api/v1/calls/{call_id}/evaluate")
    assert hyb_resp.status_code == 200
    hyb_body = hyb_resp.json()
    assert hyb_body["is_mock_llm"] is True
    assert hyb_body["llm_status"] == "MOCK_EVALUATED"
    assert hyb_body["evaluation"]["verdict"] == case["expected_mock_verdict"]

    findings = hyb_body["evaluation"]["findings"]
    found_policies = {f["policy_id"] for f in findings}

    for expected_pol in case["expected_policy_ids"]:
        assert expected_pol in found_policies, (
            f"{call_id}: expected policy {expected_pol}, got {found_policies}"
        )
    for suppressed_pol in case["must_suppress_policies"]:
        assert suppressed_pol not in found_policies, (
            f"{call_id}: expected {suppressed_pol} to be suppressed, got {found_policies}"
        )

    # Verify exact grounded evidence on every finding
    for f in findings:
        t = redacted_turns[f["turn_index"]]
        assert f["speaker"] == t["speaker"]
        start = f["evidence_char_start"]
        end = f["evidence_char_end"]
        assert start is not None and end is not None
        assert t["text"][start:end] == f["evidence_quote"]

    # 5. Audit logs preserve both deterministic and hybrid evaluation events
    logs_resp = client.get(f"/api/v1/calls/{call_id}/audit-logs")
    assert logs_resp.status_code == 200
    assert len(logs_resp.json()["entries"]) >= 4

    # Ensure no raw PII leaked into logs when PII was present
    if case["expect_pii_redactions"] > 0:
        assert "test.user@example.org" not in caplog.text
        assert "4111-1111-1111-1111" not in caplog.text
