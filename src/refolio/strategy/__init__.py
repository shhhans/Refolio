"""Pluggable repair strategies (the mutable experiment surface).

A strategy sees the PageIR view of the current page and proposes semantic
patches; it never touches the raw document itself — application happens
exclusively through the core transaction, so every strategy output passes
the same hard invariants and lands in the same audit record.

Dependency rule: this package imports ``refolio.core`` and must never import
``refolio.eval`` (one-way boundary, enforced by test).
"""

from refolio.strategy.base import RepairStrategy, StrategyContext
from refolio.strategy.noop import NoOpStrategy

__all__ = ["NoOpStrategy", "RepairStrategy", "StrategyContext"]
