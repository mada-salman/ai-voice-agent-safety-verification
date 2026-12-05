"""Factory selecting the configured LLM evaluation provider."""

from __future__ import annotations

import httpx

from src.config import LLMProvider, Settings
from src.llm.circuit_breaker import CircuitBreaker
from src.llm.mock_provider import DeterministicMockLLMProvider
from src.llm.openai_provider import OpenAICompatibleLLMProvider
from src.llm.provider import BaseLLMProvider


def build_llm_provider(
    settings: Settings,
    *,
    circuit_breaker: CircuitBreaker | None = None,
    transport: httpx.BaseTransport | None = None,
    async_transport: httpx.AsyncBaseTransport | None = None,
) -> BaseLLMProvider:
    """Instantiate the explicitly configured LLM provider."""
    if settings.llm_provider == LLMProvider.MOCK:
        return DeterministicMockLLMProvider()
    return OpenAICompatibleLLMProvider(
        settings,
        circuit_breaker=circuit_breaker,
        transport=transport,
        async_transport=async_transport,
    )
