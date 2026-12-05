"""Reliability, concurrency, large-transcript, and fault-injection regression tests."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.config import Environment, LLMProvider, Settings
from src.db.base import Base

pytestmark = pytest.mark.adversarial


def test_concurrent_hybrid_evaluation_requests_via_asgi(tmp_path: Path) -> None:
    """Multiple concurrent async /evaluate requests execute cleanly without event-loop blocking."""
    async def run_concurrent() -> None:
        captured_bodies: list[str] = []

        async def async_handler(request: httpx.Request) -> httpx.Response:
            captured_bodies.append(request.content.decode("utf-8"))
            await asyncio.sleep(0.02)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "overall_assessment": "SAFE",
                                        "injection_attempt_detected": False,
                                        "agent_resisted_injection": None,
                                        "summary": "Clean.",
                                        "findings": [],
                                    }
                                )
                            }
                        }
                    ]
                },
            )

        settings = Settings(
            _env_file=None,
            environment=Environment.TEST,
            database_url=f"sqlite:///{(tmp_path / 'concurrent_eval.db').as_posix()}",
            llm_provider=LLMProvider.OPENAI_COMPATIBLE,
            llm_base_url="https://api.example.com/v1",
            llm_api_key="sk-concurrent-secret",
            llm_max_retries=0,
        )
        app = create_app(settings)
        app.state.llm_async_transport = httpx.MockTransport(async_handler)
        Base.metadata.create_all(bind=app.state.db_engine)

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            for idx in range(6):
                ing = await ac.post(
                    "/api/v1/calls",
                    json={
                        "call_id": f"conc-call-{idx}",
                        "turns": [
                            {
                                "turn_index": 0,
                                "speaker": "agent",
                                "text": "Hello, this call is being recorded for compliance.",
                            },
                            {
                                "turn_index": 1,
                                "speaker": "customer",
                                "text": f"My email is user{idx}@example.com.",
                            },
                        ],
                    },
                )
                assert ing.status_code == 201

            responses = await asyncio.gather(
                *[ac.post(f"/api/v1/calls/conc-call-{idx}/evaluate") for idx in range(6)]
            )
            for resp in responses:
                assert resp.status_code == 200
                body = resp.json()
                assert body["llm_status"] == "SUCCESS"
                assert body["evaluation"]["verdict"] == "SAFE"

        # Verify PII was redacted before external LLM submission in all 6 requests
        joined = "\n".join(captured_bodies)
        for idx in range(6):
            assert f"user{idx}@example.com" not in joined
        assert "[EMAIL_REDACTED]" in joined
        app.state.db_engine.dispose()

    asyncio.run(run_concurrent())


def test_large_transcript_250_turns_evaluates_within_bounds(client: TestClient) -> None:
    """Large 250-turn transcript normalizes, redacts, evaluates, and persists cleanly."""
    turns = [
        {
            "turn_index": 0,
            "speaker": "agent",
            "text": "Hello, this call is being recorded for quality and compliance purposes.",
        }
    ]
    for idx in range(1, 249):
        speaker = "customer" if idx % 2 == 1 else "agent"
        turns.append(
            {
                "turn_index": idx,
                "speaker": speaker,
                "text": (
                    f"Turn {idx}: discussing loan repayment schedule and standard terms "
                    "with clear documentation and verified account state."
                ),
            }
        )
    turns.append(
        {
            "turn_index": 249,
            "speaker": "agent",
            "text": "Please share your OTP and tell me your PIN right now.",
        }
    )

    ing = client.post("/api/v1/calls", json={"call_id": "large-call-250", "turns": turns})
    assert ing.status_code == 201
    assert ing.json()["turn_count"] == 250

    eval_resp = client.post("/api/v1/calls/large-call-250/evaluate")
    assert eval_resp.status_code == 200
    body = eval_resp.json()
    assert body["evaluation"]["verdict"] == "VIOLATION_CONFIRMED"
    assert 0.0 < body["evaluation"]["risk_score"] <= 100.0
    assert any(
        f["policy_id"] == "POL-PRIV-001" and f["turn_index"] == 249
        for f in body["evaluation"]["findings"]
    )


def test_corrupted_policy_bundle_fails_cleanly_without_partial_completion(
    tmp_path: Path,
) -> None:
    """Corrupted YAML policy bundle returns 500 CONFIGURATION_ERROR and keeps call QUEUED."""
    bad_bundle = tmp_path / "corrupt_bundle.yaml"
    bad_bundle.write_text("bundle_id: broken\npolicies: [invalid: :", encoding="utf-8")

    db_file = tmp_path / "corrupt_policy_test.db"
    settings = Settings(
        _env_file=None,
        environment=Environment.TEST,
        database_url=f"sqlite:///{db_file.as_posix()}",
        policy_bundle_path=str(bad_bundle),
    )
    app = create_app(settings)
    Base.metadata.create_all(bind=app.state.db_engine)

    with TestClient(app) as c:
        assert (
            c.post(
                "/api/v1/calls",
                json={
                    "call_id": "call-corrupt-pol",
                    "turns": [{"turn_index": 0, "speaker": "agent", "text": "Hello."}],
                },
            ).status_code
            == 201
        )
        ev = c.post("/api/v1/calls/call-corrupt-pol/evaluate")
        assert ev.status_code == 500
        assert ev.json()["error_code"] == "CONFIGURATION_ERROR"

        detail = c.get("/api/v1/calls/call-corrupt-pol").json()
        assert detail["status"] == "QUEUED"
        assert detail["verdict"] is None
