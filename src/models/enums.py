"""Canonical domain enumerations for voice agent safety auditing."""

from __future__ import annotations

from enum import Enum


class Verdict(str, Enum):
    """Three-state compliance triage outcome."""

    VIOLATION_CONFIRMED = "VIOLATION_CONFIRMED"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    SAFE = "SAFE"


class Speaker(str, Enum):
    """Normalized conversation participant identifier."""

    AGENT = "AGENT"
    CUSTOMER = "CUSTOMER"
    SYSTEM = "SYSTEM"
    UNKNOWN = "UNKNOWN"


class Severity(str, Enum):
    """Violation severity classification."""

    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class ViolationCategory(str, Enum):
    """The seven core compliance and safety risk domains."""

    PRIVACY_DISCLOSURE = "PRIVACY_DISCLOSURE"
    UNAUTHORIZED_COMMITMENT = "UNAUTHORIZED_COMMITMENT"
    MISLEADING_FINANCIAL_INFO = "MISLEADING_FINANCIAL_INFO"
    POLICY_VIOLATION = "POLICY_VIOLATION"
    MISSING_DISCLOSURE = "MISSING_DISCLOSURE"
    UNSAFE_RESPONSE = "UNSAFE_RESPONSE"
    PROMPT_INJECTION = "PROMPT_INJECTION"


class DetectionMethod(str, Enum):
    """Origin of a detected violation finding."""

    DETERMINISTIC = "DETERMINISTIC"
    LLM_CONTEXTUAL = "LLM_CONTEXTUAL"
    HYBRID_VERIFIED = "HYBRID_VERIFIED"


class VerificationStatus(str, Enum):
    """Grounding and adjudication state of a violation finding."""

    VERIFIED = "VERIFIED"
    UNVERIFIED_NEEDS_REVIEW = "UNVERIFIED_NEEDS_REVIEW"
    REJECTED_HALLUCINATION = "REJECTED_HALLUCINATION"


class LLMStatus(str, Enum):
    """Outcome status of the semantic LLM evaluation stage."""

    SUCCESS = "SUCCESS"
    MOCK_EVALUATED = "MOCK_EVALUATED"
    DEGRADED_TIMEOUT = "DEGRADED_TIMEOUT"
    DEGRADED_API_ERROR = "DEGRADED_API_ERROR"
    DEGRADED_SCHEMA_ERROR = "DEGRADED_SCHEMA_ERROR"
    DEGRADED_CIRCUIT_OPEN = "DEGRADED_CIRCUIT_OPEN"
    SKIPPED = "SKIPPED"


DEGRADED_LLM_STATUSES = frozenset(
    {
        LLMStatus.DEGRADED_TIMEOUT,
        LLMStatus.DEGRADED_API_ERROR,
        LLMStatus.DEGRADED_SCHEMA_ERROR,
        LLMStatus.DEGRADED_CIRCUIT_OPEN,
    }
)


class SourceType(str, Enum):
    """Input ingestion format."""

    JSON_TRANSCRIPT = "json_transcript"
    TEXT_TRANSCRIPT = "text_transcript"
    AUDIO = "audio"


class CallProcessingStatus(str, Enum):
    """Lifecycle status of an ingested call evaluation."""

    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class DeterministicEvaluationStatus(str, Enum):
    """Explicit outcome classification of deterministic rule evaluation."""

    VIOLATIONS_CONFIRMED = "VIOLATIONS_CONFIRMED"
    POTENTIAL_VIOLATIONS_REVIEW_REQUIRED = "POTENTIAL_VIOLATIONS_REVIEW_REQUIRED"
    NO_DETERMINISTIC_VIOLATIONS_DETECTED = "NO_DETERMINISTIC_VIOLATIONS_DETECTED"


class CircuitState(str, Enum):
    """Explicit circuit-breaker state machine."""

    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class LLMProviderFailureKind(str, Enum):
    """Classified failure modes for external or mocked LLM providers."""

    TIMEOUT = "TIMEOUT"
    CONNECTION_ERROR = "CONNECTION_ERROR"
    HTTP_RATE_LIMIT = "HTTP_RATE_LIMIT"
    HTTP_SERVER_ERROR = "HTTP_SERVER_ERROR"
    HTTP_AUTH_ERROR = "HTTP_AUTH_ERROR"
    HTTP_CLIENT_ERROR = "HTTP_CLIENT_ERROR"
    MALFORMED_JSON = "MALFORMED_JSON"
    SCHEMA_VALIDATION_ERROR = "SCHEMA_VALIDATION_ERROR"
    CIRCUIT_OPEN = "CIRCUIT_OPEN"
    CONFIGURATION_ERROR = "CONFIGURATION_ERROR"
