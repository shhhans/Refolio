"""Pluggable repair strategies (the mutable experiment surface).

A strategy sees the PageIR view of the current page and proposes semantic
patches; it never touches the raw document itself — application happens
exclusively through the core transaction, so every strategy output passes
the same hard invariants and lands in the same audit record.

Dependency rule: this package imports ``refolio.core`` and must never import
``refolio.eval`` (one-way boundary, enforced by test).

Slice #3 ships four registered strategies (see :mod:`refolio.strategy.registry`):

- ``noop``            the identity baseline (zero patches, zero requests);
- ``rule_baseline``   deterministic geometric furniture/order repair;
- ``llm_baseline``    one OpenAI-compatible model call per page;
- ``hybrid_baseline`` rule + model with explicit conflict resolution.
"""

from refolio.strategy.base import RepairStrategy, StrategyContext
from refolio.strategy.geometry import PageGeometry, to_top_left
from refolio.strategy.hybrid_baseline import HybridBaselineStrategy
from refolio.strategy.llm_baseline import LLMBaselineStrategy
from refolio.strategy.noop import NoOpStrategy
from refolio.strategy.registry import (
    STRATEGY_FACTORIES,
    UnknownStrategyError,
    available_strategy_names,
    create_strategy,
)
from refolio.strategy.rule_baseline import RuleBaselineStrategy

__all__ = [
    "STRATEGY_FACTORIES",
    "HybridBaselineStrategy",
    "LLMBaselineStrategy",
    "NoOpStrategy",
    "PageGeometry",
    "RepairStrategy",
    "RuleBaselineStrategy",
    "StrategyContext",
    "UnknownStrategyError",
    "available_strategy_names",
    "create_strategy",
    "to_top_left",
]
