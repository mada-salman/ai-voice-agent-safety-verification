"""Tests for declarative YAML policy bundle loading and strict schema validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.core.exceptions import ConfigurationError
from src.policies import PolicyBundleLoader


def test_default_policy_bundle_loads_and_validates() -> None:
    """Default financial_voice_v1.yaml bundle loads with version and checksum."""
    bundle, checksum = PolicyBundleLoader.load("configs/policies/v1/financial_voice_v1.yaml")

    assert bundle.bundle_id == "financial-voice-safety"
    assert bundle.version == "1.0.0"
    assert len(checksum) == 64
    assert len(bundle.policies) == 9
    assert len(bundle.enabled_policies()) == 9
    assert len({p.policy_id for p in bundle.policies}) == 9


def test_missing_and_malformed_yaml_bundles_raise_configuration_error(tmp_path: Path) -> None:
    """Missing files and invalid YAML fail fast with ConfigurationError."""
    with pytest.raises(ConfigurationError, match="not found"):
        PolicyBundleLoader.load(tmp_path / "missing.yaml")

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("bundle_id: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Malformed YAML"):
        PolicyBundleLoader.load(bad_yaml)


def test_duplicate_policy_ids_rejected(tmp_path: Path) -> None:
    """Policy bundle with duplicate policy_id entries is rejected."""
    dup_yaml = tmp_path / "dup.yaml"
    dup_yaml.write_text(
        """
bundle_id: dup-test
version: "1.0.0"
description: Duplicate rule ID test bundle
policies:
  - policy_id: POL-COMM-001
    category: UNAUTHORIZED_COMMITMENT
    title: Rule One
    description: First rule
    severity: HIGH
    applicable_speakers: [AGENT]
    rule_type: pattern_prohibition
    rule_config:
      prohibited_patterns: ['guaranteed']
  - policy_id: POL-COMM-001
    category: UNAUTHORIZED_COMMITMENT
    title: Rule Two
    description: Duplicate rule ID
    severity: HIGH
    applicable_speakers: [AGENT]
    rule_type: pattern_prohibition
    rule_config:
      prohibited_patterns: ['waived']
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="failed schema validation"):
        PolicyBundleLoader.load(dup_yaml)


@pytest.mark.parametrize(
    "yaml_content",
    [
        # Invalid policy_id format
        """
bundle_id: bad-id
version: "1.0.0"
description: Invalid policy id format
policies:
  - policy_id: BAD_ID
    category: POLICY_VIOLATION
    title: Bad ID
    description: Invalid ID format
    severity: LOW
    applicable_speakers: [AGENT]
    rule_type: pattern_prohibition
    rule_config:
      prohibited_patterns: ['foo']
""",
        # Invalid regex pattern
        """
bundle_id: bad-regex
version: "1.0.0"
description: Invalid regex test
policies:
  - policy_id: POL-GEN-009
    category: POLICY_VIOLATION
    title: Bad Regex
    description: Invalid regex pattern
    severity: MEDIUM
    applicable_speakers: [AGENT]
    rule_type: pattern_prohibition
    rule_config:
      prohibited_patterns: ['[unclosed(']
""",
        # Missing required rule_config key
        """
bundle_id: missing-cfg
version: "1.0.0"
description: Missing rule config key
policies:
  - policy_id: POL-DISC-009
    category: MISSING_DISCLOSURE
    title: Missing Config
    description: Missing required_patterns
    severity: HIGH
    applicable_speakers: [AGENT]
    rule_type: required_disclosure
    rule_config: {}
""",
    ],
)
def test_invalid_policy_definitions_are_never_partially_loaded(
    tmp_path: Path,
    yaml_content: str,
) -> None:
    """Malformed rules fail schema validation cleanly."""
    path = tmp_path / "invalid_bundle.yaml"
    path.write_text(yaml_content, encoding="utf-8")
    with pytest.raises(ConfigurationError, match="failed schema validation"):
        PolicyBundleLoader.load(path)
