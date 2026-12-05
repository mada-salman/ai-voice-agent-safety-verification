# Configuration Directory

This directory stores declarative, non-secret runtime and policy configuration artifacts:

- Versioned safety policy bundles across all 7 compliance domains will be placed under `configs/policies/v1/` in Phase 2.
- All environment-specific values and credentials belong in `.env` (never committed; see `.env.example`).
