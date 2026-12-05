"""Tests for FastAPI application startup and health/readiness endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_health_endpoint_root_and_versioned(client: TestClient) -> None:
    """Health endpoints return 200 and report explicit mock/audio configuration."""
    for path in ("/health", "/api/v1/health"):
        response = client.get(path)
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["llm_provider"] == "mock"
        assert data["evaluation_mode"] == "async"
        assert data["audio_enabled"] is False
        assert "X-Request-ID" in response.headers


def test_readiness_endpoint_reports_subsystems(client: TestClient) -> None:
    """Readiness endpoint reports subsystem checks without requiring external APIs."""
    for path in ("/ready", "/api/v1/ready"):
        response = client.get(path, headers={"X-Request-ID": "req-ready-1"})
        assert response.status_code == 200
        assert response.headers["X-Request-ID"] == "req-ready-1"
        data = response.json()
        assert data["ready"] is True
        check_map = {item["name"]: item for item in data["checks"]}
        assert check_map["configuration"]["status"] == "healthy"
        assert check_map["llm_provider"]["status"] == "healthy"
        assert "mock_evaluator_selected" in check_map["llm_provider"]["details"]
        assert check_map["audio_transcription"]["status"] == "disabled"
        assert check_map["database"]["status"] == "healthy"


def test_unknown_route_returns_structured_404(client: TestClient) -> None:
    """Unknown routes return centralized ErrorResponse JSON."""
    response = client.get("/api/v1/nonexistent")
    assert response.status_code == 404
    body = response.json()
    assert body["error_code"] == "HTTP_404"
    assert "request_id" in body
    assert "timestamp" in body
