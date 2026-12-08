"""Strategy interface: context passed to strategies and the protocol they implement."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from refolio.core.audit import ModelTelemetry
from refolio.core.page_ir import PageIR
from refolio.core.patches import Patch
from refolio.core.run_config import RunConfig

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Sequence


class StrategyContext(BaseModel):
    """Everything a strategy may look at when proposing patches."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    page_ir: PageIR
    run_config: RunConfig
    #: Shared telemetry accumulator; strategies record real model calls here.
    telemetry: ModelTelemetry


@runtime_checkable
class RepairStrategy(Protocol):
    """A repair strategy: inspect the page, propose semantic patches.

    Implementations must be side-effect free with respect to the raw
    document (they only ever return patches) and must record any model
    usage on ``context.telemetry``.
    """

    name: str

    def propose_patches(self, context: StrategyContext) -> Sequence[Patch]:
        """Propose semantic patches for the page described by ``context``."""
        ...
