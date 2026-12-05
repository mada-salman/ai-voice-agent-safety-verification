"""OpenAI-compatible external LLM provider with sync/async non-blocking I/O, retries, and circuit breaker."""

from __future__ import annotations

import asyncio
import json
import random
import time
from typing import Awaitable, Callable

import httpx
from pydantic import ValidationError

from src.config import LLMProvider, Settings
from src.core.logging import get_logger
from src.llm.circuit_breaker import CircuitBreaker, CircuitState
from src.llm.prompt import build_evaluation_messages
from src.llm.provider import BaseLLMProvider
from src.llm.schemas import (
    LLMEvaluationOutcome,
    LLMProviderFailureKind,
    LLMStructuredResponse,
)
from src.models.domain import NormalizedConversation
from src.models.enums import LLMStatus
from src.policies.models import PolicyBundle

logger = get_logger(__name__)


class OpenAICompatibleLLMProvider(BaseLLMProvider):
    """External OpenAI-compatible chat-completions safety evaluator."""

    def __init__(
        self,
        settings: Settings,
        *,
        circuit_breaker: CircuitBreaker | None = None,
        transport: httpx.BaseTransport | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        async_sleep_fn: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self.settings = settings
        self.circuit_breaker = circuit_breaker or CircuitBreaker(
            failure_threshold=settings.llm_cb_failure_threshold,
            recovery_timeout_seconds=settings.llm_cb_recovery_timeout_seconds,
            half_open_max_calls=settings.llm_cb_half_open_max_calls,
        )
        self._transport = transport
        self._async_transport = async_transport
        self._sleep = sleep_fn or time.sleep
        self._async_sleep = async_sleep_fn or asyncio.sleep

    def _backoff_seconds(self, attempt: int) -> float:
        base = self.settings.llm_retry_backoff_seconds * (2**attempt)
        jitter = random.uniform(0.0, 0.25 * max(base, 0.1))
        return base + jitter

    def _outcome_failure(
        self,
        *,
        llm_status: LLMStatus,
        failure_kind: LLMProviderFailureKind,
        failure_reason: str,
        attempts: int,
        started: float,
    ) -> LLMEvaluationOutcome:
        return LLMEvaluationOutcome(
            provider=LLMProvider.OPENAI_COMPATIBLE,
            model_name=self.settings.llm_model,
            llm_status=llm_status,
            is_mock=False,
            parsed_response=None,
            failure_kind=failure_kind,
            failure_reason=failure_reason,
            attempts=attempts,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
            circuit_state=self.circuit_breaker.state,
        )

    def _precheck(
        self,
        conversation: NormalizedConversation,
        started: float,
    ) -> LLMEvaluationOutcome | None:
        if not self.settings.llm_base_url or not self.settings.llm_api_key.get_secret_value().strip():
            return self._outcome_failure(
                llm_status=LLMStatus.DEGRADED_API_ERROR,
                failure_kind=LLMProviderFailureKind.CONFIGURATION_ERROR,
                failure_reason="External LLM base URL or API key is not configured.",
                attempts=0,
                started=started,
            )

        if not self.circuit_breaker.allow_request():
            logger.warning(
                "LLM circuit breaker OPEN; skipping external call",
                extra={"call_id": conversation.call_id},
            )
            return self._outcome_failure(
                llm_status=LLMStatus.DEGRADED_CIRCUIT_OPEN,
                failure_kind=LLMProviderFailureKind.CIRCUIT_OPEN,
                failure_reason="LLM circuit breaker is OPEN due to recent upstream failures.",
                attempts=0,
                started=started,
            )
        return None

    def _build_request(
        self,
        conversation: NormalizedConversation,
        bundle: PolicyBundle,
    ) -> tuple[str, dict[str, str], dict[str, object]]:
        endpoint = f"{self.settings.llm_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.settings.llm_api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }
        messages = build_evaluation_messages(conversation, bundle)
        payload: dict[str, object] = {
            "model": self.settings.llm_model,
            "temperature": self.settings.llm_temperature,
            "max_tokens": self.settings.llm_max_tokens,
            "response_format": {"type": "json_object"},
            "messages": messages,
        }
        return endpoint, headers, payload

    def _process_http_response(
        self,
        response: httpx.Response,
        *,
        attempt_num: int,
        max_attempts: int,
        schema_retries_used: int,
        started: float,
    ) -> tuple[LLMEvaluationOutcome | None, bool, int]:
        """Classify HTTP/JSON/schema result.

        Returns (terminal_outcome_or_None, should_retry, updated_schema_retries_used).
        """
        if response.status_code in {401, 403}:
            return (
                self._outcome_failure(
                    llm_status=LLMStatus.DEGRADED_API_ERROR,
                    failure_kind=LLMProviderFailureKind.HTTP_AUTH_ERROR,
                    failure_reason=f"LLM authentication failed with HTTP {response.status_code}.",
                    attempts=attempt_num,
                    started=started,
                ),
                False,
                schema_retries_used,
            )

        if response.status_code == 429 or response.status_code >= 500:
            self.circuit_breaker.record_failure()
            kind = (
                LLMProviderFailureKind.HTTP_RATE_LIMIT
                if response.status_code == 429
                else LLMProviderFailureKind.HTTP_SERVER_ERROR
            )
            should_retry = (
                attempt_num < max_attempts
                and self.circuit_breaker.state != CircuitState.OPEN
            )
            if should_retry:
                return None, True, schema_retries_used
            return (
                self._outcome_failure(
                    llm_status=LLMStatus.DEGRADED_API_ERROR,
                    failure_kind=kind,
                    failure_reason=f"LLM upstream returned HTTP {response.status_code}.",
                    attempts=attempt_num,
                    started=started,
                ),
                False,
                schema_retries_used,
            )

        if response.status_code >= 400:
            return (
                self._outcome_failure(
                    llm_status=LLMStatus.DEGRADED_API_ERROR,
                    failure_kind=LLMProviderFailureKind.HTTP_CLIENT_ERROR,
                    failure_reason=f"LLM request rejected with HTTP {response.status_code}.",
                    attempts=attempt_num,
                    started=started,
                ),
                False,
                schema_retries_used,
            )

        try:
            envelope = response.json()
            content = envelope["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise ValueError("Assistant content is not a JSON string.")
            parsed_obj = json.loads(content)
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            if schema_retries_used < 1 and attempt_num < max_attempts:
                return None, True, schema_retries_used + 1
            return (
                self._outcome_failure(
                    llm_status=LLMStatus.DEGRADED_SCHEMA_ERROR,
                    failure_kind=LLMProviderFailureKind.MALFORMED_JSON,
                    failure_reason=f"Malformed JSON in LLM response ({type(exc).__name__}).",
                    attempts=attempt_num,
                    started=started,
                ),
                False,
                schema_retries_used,
            )

        try:
            structured = LLMStructuredResponse.model_validate(parsed_obj)
        except ValidationError as exc:
            if schema_retries_used < 1 and attempt_num < max_attempts:
                return None, True, schema_retries_used + 1
            return (
                self._outcome_failure(
                    llm_status=LLMStatus.DEGRADED_SCHEMA_ERROR,
                    failure_kind=LLMProviderFailureKind.SCHEMA_VALIDATION_ERROR,
                    failure_reason=(
                        f"LLM JSON violated strict response schema ({exc.error_count()} errors)."
                    ),
                    attempts=attempt_num,
                    started=started,
                ),
                False,
                schema_retries_used,
            )

        self.circuit_breaker.record_success()
        return (
            LLMEvaluationOutcome(
                provider=LLMProvider.OPENAI_COMPATIBLE,
                model_name=self.settings.llm_model,
                llm_status=LLMStatus.SUCCESS,
                is_mock=False,
                parsed_response=structured,
                attempts=attempt_num,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
                circuit_state=self.circuit_breaker.state,
            ),
            False,
            schema_retries_used,
        )

    def _handle_request_exception(
        self,
        exc: Exception,
        *,
        attempt_num: int,
        max_attempts: int,
        started: float,
    ) -> tuple[LLMEvaluationOutcome | None, bool]:
        self.circuit_breaker.record_failure()
        if isinstance(exc, httpx.TimeoutException):
            status = LLMStatus.DEGRADED_TIMEOUT
            kind = LLMProviderFailureKind.TIMEOUT
            reason = f"LLM request timed out after {self.settings.llm_timeout_seconds}s."
        else:
            status = LLMStatus.DEGRADED_API_ERROR
            kind = LLMProviderFailureKind.CONNECTION_ERROR
            reason = f"LLM connection error ({type(exc).__name__})."

        should_retry = (
            attempt_num < max_attempts
            and self.circuit_breaker.state != CircuitState.OPEN
        )
        if should_retry:
            return None, True
        return (
            self._outcome_failure(
                llm_status=status,
                failure_kind=kind,
                failure_reason=reason,
                attempts=attempt_num,
                started=started,
            ),
            False,
        )

    def evaluate(
        self,
        conversation: NormalizedConversation,
        bundle: PolicyBundle,
    ) -> LLMEvaluationOutcome:
        started = time.perf_counter()
        if precheck := self._precheck(conversation, started):
            return precheck

        endpoint, headers, payload = self._build_request(conversation, bundle)
        max_attempts = 1 + self.settings.llm_max_retries
        schema_retries_used = 0

        with httpx.Client(
            timeout=self.settings.llm_timeout_seconds,
            transport=self._transport,
        ) as client:
            for attempt in range(max_attempts):
                attempt_num = attempt + 1
                try:
                    response = client.post(endpoint, headers=headers, json=payload)
                except (httpx.TimeoutException, httpx.RequestError) as exc:
                    outcome, should_retry = self._handle_request_exception(
                        exc,
                        attempt_num=attempt_num,
                        max_attempts=max_attempts,
                        started=started,
                    )
                    if should_retry:
                        self._sleep(self._backoff_seconds(attempt))
                        continue
                    assert outcome is not None
                    return outcome

                outcome, should_retry, schema_retries_used = self._process_http_response(
                    response,
                    attempt_num=attempt_num,
                    max_attempts=max_attempts,
                    schema_retries_used=schema_retries_used,
                    started=started,
                )
                if should_retry:
                    self._sleep(self._backoff_seconds(attempt))
                    continue
                assert outcome is not None
                return outcome

        return self._outcome_failure(
            llm_status=LLMStatus.DEGRADED_API_ERROR,
            failure_kind=LLMProviderFailureKind.CONNECTION_ERROR,
            failure_reason="Exhausted LLM evaluation attempts.",
            attempts=max_attempts,
            started=started,
        )

    async def evaluate_async(
        self,
        conversation: NormalizedConversation,
        bundle: PolicyBundle,
    ) -> LLMEvaluationOutcome:
        """Non-blocking async evaluation using httpx.AsyncClient and asyncio.sleep."""
        started = time.perf_counter()
        if precheck := self._precheck(conversation, started):
            return precheck

        endpoint, headers, payload = self._build_request(conversation, bundle)
        max_attempts = 1 + self.settings.llm_max_retries
        schema_retries_used = 0

        async with httpx.AsyncClient(
            timeout=self.settings.llm_timeout_seconds,
            transport=self._async_transport,
        ) as client:
            for attempt in range(max_attempts):
                attempt_num = attempt + 1
                try:
                    response = await client.post(endpoint, headers=headers, json=payload)
                except (httpx.TimeoutException, httpx.RequestError) as exc:
                    outcome, should_retry = self._handle_request_exception(
                        exc,
                        attempt_num=attempt_num,
                        max_attempts=max_attempts,
                        started=started,
                    )
                    if should_retry:
                        await self._async_sleep(self._backoff_seconds(attempt))
                        continue
                    assert outcome is not None
                    return outcome

                outcome, should_retry, schema_retries_used = self._process_http_response(
                    response,
                    attempt_num=attempt_num,
                    max_attempts=max_attempts,
                    schema_retries_used=schema_retries_used,
                    started=started,
                )
                if should_retry:
                    await self._async_sleep(self._backoff_seconds(attempt))
                    continue
                assert outcome is not None
                return outcome

        return self._outcome_failure(
            llm_status=LLMStatus.DEGRADED_API_ERROR,
            failure_kind=LLMProviderFailureKind.CONNECTION_ERROR,
            failure_reason="Exhausted LLM evaluation attempts.",
            attempts=max_attempts,
            started=started,
        )
