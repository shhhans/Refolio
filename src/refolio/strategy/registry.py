"""Strategy registry: the single place strategies are constructed by name.

``refolio eval run --strategy <name>``, :mod:`refolio.service.pipeline` and
any future CLI entry point all load strategies through this registry, so a
strategy is always constructed exactly one way and the set of usable
strategies is discoverable (``available_strategy_names``) and reported in
full when an unknown name is requested.
"""

from __future__ import annotations

from collections.abc import Callable

from refolio.core.errors import RefolioError
from refolio.strategy.base import RepairStrategy
from refolio.strategy.hybrid_baseline import HybridBaselineStrategy
from refolio.strategy.llm_baseline import LLMBaselineStrategy
from refolio.strategy.noop import NoOpStrategy
from refolio.strategy.rule_baseline import RuleBaselineStrategy


class UnknownStrategyError(RefolioError):
    """A strategy name is not registered."""


#: Built-in strategy factories (name -> zero-arg constructor). Strategies are
#: stateless; constructing per run keeps runs isolated.
STRATEGY_FACTORIES: dict[str, Callable[[], RepairStrategy]] = {
    NoOpStrategy.name: NoOpStrategy,
    RuleBaselineStrategy.name: RuleBaselineStrategy,
    LLMBaselineStrategy.name: LLMBaselineStrategy,
    HybridBaselineStrategy.name: HybridBaselineStrategy,
}


def available_strategy_names() -> list[str]:
    """Sorted registered strategy names (stable, user-facing)."""
    return sorted(STRATEGY_FACTORIES)


def create_strategy(name: str) -> RepairStrategy:
    """Instantiate a registered strategy; unknown names list the options."""
    factory = STRATEGY_FACTORIES.get(name)
    if factory is None:
        raise UnknownStrategyError(
            f"unknown strategy {name!r}; available strategies: {available_strategy_names()}"
        )
    return factory()
