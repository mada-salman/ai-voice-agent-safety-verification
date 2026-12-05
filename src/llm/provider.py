"""Provider-independent interface for contextual LLM safety evaluation."""

from __future__ import annotations

from abc import ABC, abstractmethod

import anyio

from src.llm.schemas import LLMEvaluationOutcome
from src.models.domain import NormalizedConversation
from src.policies.models import PolicyBundle


class BaseLLMProvider(ABC):
    """Abstract interface implemented by mock and external LLM evaluators."""

    @abstractmethod
    def evaluate(
        self,
        conversation: NormalizedConversation,
        bundle: PolicyBundle,
    ) -> LLMEvaluationOutcome:
        """Synchronously evaluate a redacted conversation against active policies."""

    async def evaluate_async(
        self,
        conversation: NormalizedConversation,
        bundle: PolicyBundle,
    ) -> LLMEvaluationOutcome:
        """Asynchronously evaluate without blocking the event loop."""
        return await anyio.to_thread.run_sync(self.evaluate, conversation, bundle)
