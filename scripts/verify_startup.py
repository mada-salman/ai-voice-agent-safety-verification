"""Smoke verification script for Phase 1 application startup and health probes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.app import create_app


def main() -> None:
    app = create_app()
    with TestClient(app) as client:
        health = client.get("/health")
        ready = client.get("/api/v1/ready")
        health.raise_for_status()
        ready.raise_for_status()
        print("GET /health ->", json.dumps(health.json(), indent=2))
        print("GET /api/v1/ready ->", json.dumps(ready.json(), indent=2))


if __name__ == "__main__":
    main()
