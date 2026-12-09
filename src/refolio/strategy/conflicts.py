"""Explicit patch-conflict resolution (shared by the baselines and merger).

The legacy system's pain point was *silent* override: a rule patch quietly
overwriting a model patch, or the compiler silently dropping a conflicting
entry. This module makes conflicts explicit:

- :func:`conflict_scope` maps every patch onto a hashable *state scope* —
  the part of the document state it writes. Two patches conflict exactly
  when their scopes collide (same label/state target, same caption pair,
  two global reorders, ...).
- :func:`merge_with_conflict_resolution` combines two patch lists under an
  explicit, configurable policy (``llm_wins`` / ``rule_wins`` /
  ``defer_on_conflict``) and returns the merged batch plus a full human-
  readable resolution log for the audit trail. Nothing is dropped silently:
  every rejected or deferred entry appears in the notes with its reason.
- :func:`reconcile_furniture_and_reorder` keeps a merged batch
  self-consistent: blocks bound for the furniture layer leave every
  ``reorder`` permutation (the transaction validates reorder against the
  live top-level body set *after* the furniture patches applied).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from refolio.core.patches import Patch

ConflictPolicy = Literal["llm_wins", "rule_wins", "defer_on_conflict"]
CONFLICT_POLICIES: tuple[ConflictPolicy, ...] = ("llm_wins", "rule_wins", "defer_on_conflict")
DEFAULT_CONFLICT_POLICY: ConflictPolicy = "llm_wins"

#: Ops that both write the reader-facing role/label of the same block.
_LABEL_OPS = frozenset({"set_furniture", "change_role"})
#: Ops that redefine block boundaries over the same target set.
_BOUNDARY_OPS = frozenset({"split_block", "merge_blocks"})


def conflict_scope(patch: Patch) -> tuple[str | frozenset[str], ...]:
    """Hashable state scope a patch writes; equal scopes are conflicting."""
    if patch.op == "reorder":
        return ("reorder",)  # mutually exclusive global operation
    if patch.op in ("bind_caption", "unbind_caption"):
        target = patch.target_ids[0] if patch.target_ids else ""
        caption = patch.payload.get("caption_id")
        caption_key = caption if isinstance(caption, str) else ""
        return ("caption", target, caption_key)
    if patch.op in _LABEL_OPS:
        return ("label", frozenset(patch.target_ids))
    if patch.op in _BOUNDARY_OPS:
        return ("boundary", frozenset(patch.target_ids))
    return (patch.op, frozenset(patch.target_ids))


def merge_with_conflict_resolution(
    rule_patches: Sequence[Patch],
    llm_patches: Sequence[Patch],
    policy: ConflictPolicy,
) -> tuple[list[Patch], list[str]]:
    """Merge rule and model patches with explicit conflict resolution.

    Returns ``(merged_patches, resolution_notes)``. Notes carry one entry
    per conflict: the colliding patches, the policy applied, the winner and
    the rejected/deferred entries — the complete audit trail, never silent.
    """
    notes: list[str] = []
    by_scope: dict[tuple[str | frozenset[str], ...], list[Patch]] = {}
    for patch in rule_patches:
        by_scope.setdefault(conflict_scope(patch), []).append(patch)

    merged: list[Patch] = []
    for patch in llm_patches:
        scope = conflict_scope(patch)
        rule_conflicts = by_scope.pop(scope, [])
        if not rule_conflicts:
            merged.append(patch)
            continue
        if policy == "llm_wins":
            merged.append(patch)
            notes.append(
                f"conflict[{_fmt_scope(scope)}]: policy=llm_wins; "
                f"kept llm {patch.describe()}; rejected rule "
                f"{_describe_all(rule_conflicts)}"
            )
        elif policy == "rule_wins":
            notes.append(
                f"conflict[{_fmt_scope(scope)}]: policy=rule_wins; "
                f"kept rule {_describe_all(rule_conflicts)}; rejected llm {patch.describe()}"
            )
            merged.extend(rule_conflicts)
        else:  # defer_on_conflict: no side decides; nothing is applied
            notes.append(
                f"conflict[{_fmt_scope(scope)}]: policy=defer_on_conflict; deferred llm "
                f"{patch.describe()} and rule {_describe_all(rule_conflicts)}"
            )

    # remaining rule patches never collided with the model side
    for remaining in by_scope.values():
        merged.extend(remaining)
    notes.sort()
    return merged, notes


def reconcile_furniture_and_reorder(
    patches: Sequence[Patch],
) -> tuple[list[Patch], list[str]]:
    """Drop furniture-bound blocks from reorder permutations; furniture first.

    Returns ``(patches, reconciliation_notes)``. Every rewrite or rejection
    of a ``reorder`` patch is reported explicitly (original patch, removed
    target ids, reason) — never silently swallowed.
    """
    furniture_ids = {
        target
        for patch in patches
        if patch.op == "set_furniture" and patch.payload.get("furniture") is True
        for target in patch.target_ids
    }
    furniture: list[Patch] = []
    others: list[Patch] = []
    notes: list[str] = []
    for patch in patches:
        if patch.op == "reorder":
            order = patch.payload.get("order")
            raw_order = [
                item
                for item in (order if isinstance(order, list) else [])
                if isinstance(item, str)
            ]
            removed = [item for item in raw_order if item in furniture_ids]
            kept = [item for item in raw_order if item not in furniture_ids]
            if not removed:
                others.append(patch)
                continue
            if len(kept) < 2:
                notes.append(
                    f"reorder-reconcile: rejected {patch.describe()} — after removing "
                    f"furniture-bound targets {sorted(removed)} only {len(kept)} target(s) "
                    "remain (reorder requires >= 2); the whole patch is dropped"
                )
                continue  # nothing left to reorder: explicit rejection
            notes.append(
                f"reorder-reconcile: rewrote {patch.describe()} — removed "
                f"furniture-bound targets {sorted(removed)} (they re-parent to the "
                "furniture layer before reorder validates its permutation); "
                f"effective order {kept}"
            )
            others.append(
                patch.model_copy(update={"payload": {"order": kept}, "target_ids": list(kept)})
            )
        elif patch.op == "set_furniture":
            furniture.append(patch)
        else:
            others.append(patch)
    if not furniture:
        return list(others), notes
    return [*furniture, *others], notes


def _describe_all(patches: list[Patch]) -> str:
    return "; ".join(p.describe() for p in patches) if patches else "(none)"


def _fmt_scope(scope: tuple[str | frozenset[str], ...]) -> str:
    parts = []
    for item in scope:
        if isinstance(item, frozenset):
            parts.append("{" + ",".join(sorted(item)) + "}")
        else:
            parts.append(str(item))
    return ":".join(parts)
