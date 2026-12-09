"""Strategy interface: context passed to strategies and the protocol they implement."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from refolio.core.audit import ModelTelemetry
from refolio.core.page_ir import PageIR
from refolio.core.patches import Patch
from refolio.core.run_config import RunConfig

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Sequence


class StrategyContext(BaseModel):
    """Everything a strategy may look at when proposing patches.

    ``page_image_path`` is an optional read-only pointer to the single-page
    render (``page.png``) of the page under repair. Strategies may read it
    (e.g. to build a multimodal model request) but never write it, and it
    must never carry the gold path: the context is built strictly before any
    gold read (anti-cheating boundary).
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    page_ir: PageIR
    run_config: RunConfig
    #: Shared telemetry accumulator; strategies record real model calls here.
    telemetry: ModelTelemetry
    #: Optional path to the page render; ``None`` when no render exists or
    #: the runner does not provide one. Read-only by convention.
    page_image_path: Path | None = None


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
