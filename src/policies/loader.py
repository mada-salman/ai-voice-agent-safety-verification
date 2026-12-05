"""Fail-fast YAML policy bundle loader with checksum verification."""

from __future__ import annotations

import hashlib
from pathlib import Path

import yaml
from pydantic import ValidationError

from src.core.exceptions import ConfigurationError
from src.policies.models import PolicyBundle


class PolicyBundleLoader:
    """Loads and validates declarative YAML policy bundles strictly."""

    @staticmethod
    def load(path: str | Path) -> tuple[PolicyBundle, str]:
        """Load, validate, and checksum a YAML policy bundle.

        Never silently loads invalid or partial bundles; raises ConfigurationError.
        """
        bundle_path = Path(path)
        if not bundle_path.exists() or not bundle_path.is_file():
            raise ConfigurationError(
                f"Policy bundle file not found: '{bundle_path}'.",
                details={"policy_bundle_path": str(bundle_path)},
            )

        try:
            raw_bytes = bundle_path.read_bytes()
            raw_text = raw_bytes.decode("utf-8")
        except OSError as exc:
            raise ConfigurationError(
                f"Unable to read policy bundle '{bundle_path}'.",
                details={"error": type(exc).__name__},
            ) from exc

        try:
            parsed = yaml.safe_load(raw_text)
        except yaml.YAMLError as exc:
            raise ConfigurationError(
                f"Malformed YAML in policy bundle '{bundle_path}'.",
                details={"error": str(exc)},
            ) from exc

        if not isinstance(parsed, dict):
            raise ConfigurationError(
                f"Policy bundle '{bundle_path}' must parse to a YAML mapping/object."
            )

        try:
            bundle = PolicyBundle.model_validate(parsed)
        except ValidationError as exc:
            raise ConfigurationError(
                f"Policy bundle '{bundle_path}' failed schema validation.",
                details={"validation_errors": exc.errors()},
            ) from exc

        checksum = hashlib.sha256(raw_bytes).hexdigest()
        return bundle, checksum


def load_policy_bundle(path: str | Path) -> tuple[PolicyBundle, str]:
    """Convenience wrapper around PolicyBundleLoader.load."""
    return PolicyBundleLoader.load(path)
