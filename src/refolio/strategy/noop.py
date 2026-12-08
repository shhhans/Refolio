"""The identity strategy: proposes nothing, calls no model.

It is the baseline every experiment is compared against and doubles as the
safe default for the service skeleton: a NoOp run produces a byte-faithful
round trip of the input document.
"""

from __future__ import annotations

from collections.abc import Sequence

from refolio.core.patches import Patch
from refolio.strategy.base import StrategyContext


class NoOpStrategy:
    """Proposes zero patches; never performs a model call."""

    name: str = "noop"

    def propose_patches(self, context: StrategyContext) -> Sequence[Patch]:
        return []
