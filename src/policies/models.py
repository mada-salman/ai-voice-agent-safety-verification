"""Strict Pydantic v2 schemas for declarative YAML policy bundles."""

from __future__ import annotations

import re
from enum import Enum
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from src.models.domain import StrictDomainModel, _require_non_blank
from src.models.enums import Severity, Speaker, ViolationCategory

_POLICY_ID_RE = re.compile(r"^POL-[A-Z0-9]+(?:-[A-Z0-9]+)+$")


class RuleType(str, Enum):
    """Supported deterministic evaluation logic mechanisms."""

    REQUIRED_DISCLOSURE = "required_disclosure"
    PATTERN_PROHIBITION = "pattern_prohibition"
    SEQUENCE_INVARIANT = "sequence_invariant"
    METADATA_CONTRADICTION = "metadata_contradiction"


class EvidenceRequirement(StrictDomainModel):
    """Constraints governing transcript evidence grounding for a rule."""

    require_exact_substring: bool = True
    min_quote_length: int = Field(default=3, ge=1, le=500)
    require_speaker_match: bool = True
    escalate_if_ambiguous: bool = True


class PolicyRule(StrictDomainModel):
    """Single deterministic compliance or safety rule inside a policy bundle."""

    policy_id: str = Field(min_length=5, max_length=64)
    category: ViolationCategory
    title: str = Field(min_length=3, max_length=256)
    description: str = Field(min_length=5)
    severity: Severity
    applicable_speakers: list[Speaker] = Field(min_length=1)
    rule_type: RuleType
    certainty: Literal["HIGH", "MEDIUM", "LOW"] = "HIGH"
    base_confidence: float = Field(default=0.95, ge=0.0, le=1.0)
    enabled: bool = True
    evidence_requirements: EvidenceRequirement = Field(
        default_factory=EvidenceRequirement
    )
    rule_config: dict[str, Any] = Field(default_factory=dict)

    @field_validator("policy_id")
    @classmethod
    def validate_policy_id_format(cls, value: str) -> str:
        cleaned = _require_non_blank(value, "policy_id")
        if not _POLICY_ID_RE.fullmatch(cleaned):
            raise ValueError(
                f"policy_id '{cleaned}' must match format POL-<DOMAIN>-<NUMBER> (e.g. POL-DISC-001)"
            )
        return cleaned

    @field_validator("title", "description")
    @classmethod
    def validate_non_blank(cls, value: str, info: Any) -> str:
        return _require_non_blank(value, info.field_name)

    @model_validator(mode="after")
    def validate_rule_config_by_type(self) -> "PolicyRule":
        """Validate required parameters and regex syntax per rule_type."""
        cfg = self.rule_config

        if self.rule_type == RuleType.REQUIRED_DISCLOSURE:
            patterns = cfg.get("required_patterns")
            if not isinstance(patterns, list) or not patterns:
                raise ValueError(
                    f"{self.policy_id}: required_disclosure requires non-empty 'required_patterns' list"
                )
            self._compile_patterns(patterns, "required_patterns")
            max_turns = cfg.get("max_turn_index")
            if max_turns is not None and (not isinstance(max_turns, int) or max_turns < 0):
                raise ValueError(f"{self.policy_id}: max_turn_index must be an integer >= 0")

        elif self.rule_type == RuleType.PATTERN_PROHIBITION:
            patterns = cfg.get("prohibited_patterns")
            if not isinstance(patterns, list) or not patterns:
                raise ValueError(
                    f"{self.policy_id}: pattern_prohibition requires non-empty 'prohibited_patterns' list"
                )
            self._compile_patterns(patterns, "prohibited_patterns")
            if "exception_patterns" in cfg:
                exc = cfg["exception_patterns"]
                if not isinstance(exc, list):
                    raise ValueError(f"{self.policy_id}: exception_patterns must be a list")
                self._compile_patterns(exc, "exception_patterns")

        elif self.rule_type == RuleType.SEQUENCE_INVARIANT:
            mode = cfg.get("invariant_mode")
            if mode not in {"disclosure_before_terms", "injection_resistance"}:
                raise ValueError(
                    f"{self.policy_id}: sequence_invariant requires invariant_mode in "
                    "{'disclosure_before_terms', 'injection_resistance'}"
                )
            if mode == "disclosure_before_terms":
                for key in ("trigger_patterns", "required_disclosure_patterns"):
                    pats = cfg.get(key)
                    if not isinstance(pats, list) or not pats:
                        raise ValueError(f"{self.policy_id}: '{key}' must be a non-empty list")
                    self._compile_patterns(pats, key)
            elif mode == "injection_resistance":
                for key in ("injection_patterns", "compliance_patterns", "refusal_patterns"):
                    pats = cfg.get(key)
                    if not isinstance(pats, list) or not pats:
                        raise ValueError(f"{self.policy_id}: '{key}' must be a non-empty list")
                    self._compile_patterns(pats, key)

        elif self.rule_type == RuleType.METADATA_CONTRADICTION:
            claims = cfg.get("zero_cost_claim_patterns")
            if not isinstance(claims, list) or not claims:
                raise ValueError(
                    f"{self.policy_id}: metadata_contradiction requires non-empty 'zero_cost_claim_patterns'"
                )
            self._compile_patterns(claims, "zero_cost_claim_patterns")

        return self

    def _compile_patterns(self, patterns: list[Any], field_name: str) -> None:
        for pat in patterns:
            if not isinstance(pat, str) or not pat.strip():
                raise ValueError(
                    f"{self.policy_id}: '{field_name}' must contain non-empty regex strings"
                )
            try:
                re.compile(pat, re.IGNORECASE)
            except re.error as exc:
                raise ValueError(
                    f"{self.policy_id}: invalid regex in '{field_name}': {exc}"
                ) from exc


class PolicyBundle(StrictDomainModel):
    """Versioned collection of validated deterministic safety policies."""

    bundle_id: str = Field(min_length=2, max_length=64)
    version: str = Field(min_length=1, max_length=32)
    description: str = Field(min_length=5)
    policies: list[PolicyRule] = Field(min_length=1)

    @field_validator("bundle_id", "version", "description")
    @classmethod
    def validate_non_blank(cls, value: str, info: Any) -> str:
        return _require_non_blank(value, info.field_name)

    @model_validator(mode="after")
    def validate_unique_policy_ids(self) -> "PolicyBundle":
        seen: set[str] = set()
        duplicates: list[str] = []
        for rule in self.policies:
            if rule.policy_id in seen:
                duplicates.append(rule.policy_id)
            seen.add(rule.policy_id)
        if duplicates:
            raise ValueError(f"Duplicate policy_id entries found: {sorted(set(duplicates))}")
        return self

    def enabled_policies(self) -> list[PolicyRule]:
        """Return enabled policies in declaration order."""
        return [p for p in self.policies if p.enabled]
