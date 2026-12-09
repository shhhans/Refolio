"""RunConfig: serializable, versioned configuration with a stable hash.

A RunConfig pins everything a repair run needs: strategy identity and
parameters, model/budget slots, and which invariant checks are active. It
serializes to canonical JSON and exposes ``config_hash`` — the same logical
config always yields the same SHA-256 regardless of dict insertion order.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from refolio.core.hashing import canonical_json, sha256_of_json

CONFIG_VERSION = "1"


class StrategySpec(BaseModel):
    """Which repair strategy runs and with which parameters."""

    model_config = ConfigDict(extra="forbid")

    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class ModelBudget(BaseModel):
    """Model call budget slots (accumulated against AuditRecord telemetry)."""

    model_config = ConfigDict(extra="forbid")

    max_requests: int | None = None
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None


class ModelPricing(BaseModel):
    """Model unit-price table used to estimate run cost (USD per 1M tokens).

    Cost estimation is fail-closed: a report may only attach a non-zero
    cost estimate when BOTH unit prices are configured. Runs without model
    consumption (``total_tokens == 0``) cost exactly ``0.0`` regardless.
    """

    model_config = ConfigDict(extra="forbid")

    prompt_usd_per_1m: float | None = None
    completion_usd_per_1m: float | None = None

    @property
    def is_configured(self) -> bool:
        """True when both unit prices are present (cost becomes computable)."""
        return self.prompt_usd_per_1m is not None and self.completion_usd_per_1m is not None


class InvariantOptions(BaseModel):
    """Toggle switches for the hard invariant checks (immutability is not
    optional: the transaction enforces it structurally)."""

    model_config = ConfigDict(extra="forbid")

    check_refs: bool = True
    check_tree: bool = True
    check_geometry: bool = True
    check_image_uris: bool = True


class RunConfig(BaseModel):
    """Full configuration of one Refolio run."""

    model_config = ConfigDict(extra="forbid")

    config_version: str = CONFIG_VERSION
    strategy: StrategySpec
    model_budget: ModelBudget | None = None
    #: Unit-price table for cost estimation (USD per 1M tokens); ``None``
    #: means unpriced — reports then carry ``est_cost_usd=None`` whenever
    #: real tokens were consumed (fail-closed, never a misleading 0.0).
    model_pricing: ModelPricing | None = None
    invariants: InvariantOptions = Field(default_factory=InvariantOptions)
    notes: str | None = None

    def normalized(self) -> RunConfig:
        """Copy with defaults applied (stable input for hashing)."""
        return self.model_copy(deep=True)

    def canonical_json(self) -> str:
        return canonical_json(self.normalized().model_dump(mode="json"))

    def config_hash(self) -> str:
        """Deterministic SHA-256 over the canonical JSON of this config."""
        return sha256_of_json(self.normalized().model_dump(mode="json"))

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> RunConfig:
        """Parse a serialized config, validating its version marker."""
        if not isinstance(data, dict):
            raise ValueError("RunConfig payload must be a JSON object")
        version = data.get("config_version")
        if version != CONFIG_VERSION:
            raise ValueError(
                f"unsupported config_version {version!r}; expected {CONFIG_VERSION!r}"
            )
        return cls.model_validate(data)

    def to_json_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")
