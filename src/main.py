"""Application entry point for ASGI servers and CLI invocation."""

from __future__ import annotations

import uvicorn

from src.api.app import create_app
from src.config import get_settings

app = create_app()


def run() -> None:
    """Start the FastAPI server using validated environment configuration."""
    settings = get_settings()
    uvicorn.run(
        "src.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
        log_config=None,
    )


if __name__ == "__main__":
    run()
