"""Hybrid baseline (``hybrid_baseline``): rule + model with explicit resolution.

Runs the deterministic rule baseline and the model baseline over the same
context, then merges their proposals through
:func:`refolio.strategy.conflicts.merge_with_conflict_resolution` under an
explicit, configurable policy:

- ``llm_wins``   (default): colliding rule patches are rejected, the model
  patch is kept;
- ``rule_wins``: the model patch is rejected;
- ``defer_on_conflict``: neither side applies for the contested scope.

Every rejected or deferred entry is written to the audit notes together
with the colliding patch descriptions and the policy — the legacy failure
mode (a rule silently overriding the model, or a compiler silently
dropping a proposal) is structurally impossible here.

After resolution the merged batch passes the shared furniture/reorder
reconciliation so the transaction receives a self-consistent batch.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, cast

from refolio.core.patches import Patch
from refolio.strategy.base import StrategyContext
from refolio.strategy.conflicts import (
    CONFLICT_POLICIES,
    DEFAULT_CONFLICT_POLICY,
    ConflictPolicy,
    merge_with_conflict_resolution,
    reconcile_furniture_and_reorder,
)
from refolio.strategy.llm_baseline import LLMBaselineStrategy
from refolio.strategy.llm_client import collect_audit_secrets, sanitize
from refolio.strategy.rule_baseline import RuleBaselineStrategy

STRATEGY_NAME = "hybrid_baseline"


class HybridBaselineStrategy:
    """Compose ``rule_baseline`` + ``llm_baseline`` with explicit conflict policy."""

    name: str = STRATEGY_NAME

    def __init__(self) -> None:
        self._rule = RuleBaselineStrategy()
        self._llm = LLMBaselineStrategy()

    def propose_patches(self, context: StrategyContext) -> Sequence[Patch]:
        params = context.run_config.strategy.params
        notes = context.telemetry.strategy_notes
        # unified credential collection: conflict/resolution/reconciliation
        # notes interpolate patch ids, targets and parameter values — every
        # note is redacted before it reaches the audit
        secrets = list(collect_audit_secrets(params))

        def audit(note: str) -> str:
            return sanitize(note, secrets)

        policy = _policy_of(params, notes, audit)

        rule_patches = list(self._rule.propose_patches(context))
        llm_patches = list(self._llm.propose_patches(context))

        merged, resolutions = merge_with_conflict_resolution(rule_patches, llm_patches, policy)
        notes.extend(audit(note) for note in resolutions)
        merged, reconcile_notes = reconcile_furniture_and_reorder(merged)
        notes.extend(audit(note) for note in reconcile_notes)
        notes.append(
            audit(
                f"hybrid_baseline: policy={policy}; rule={len(rule_patches)} "
                f"llm={len(llm_patches)} -> merged={len(merged)} patches"
            )
        )
        return merged


def _policy_of(
    params: dict[str, Any],
    notes: list[str],
    audit: Callable[[str], str],
) -> ConflictPolicy:
    value = params.get("conflict_policy", DEFAULT_CONFLICT_POLICY)
    if value in CONFLICT_POLICIES:
        return cast(ConflictPolicy, value)
    notes.append(
        audit(
            f"hybrid_baseline: invalid conflict_policy {value!r}; "
            f"using default {DEFAULT_CONFLICT_POLICY!r}"
        )
    )
    return DEFAULT_CONFLICT_POLICY
