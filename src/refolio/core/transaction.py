"""Atomic patch transactions over a source DoclingDocument.

Guarantees (slice #1 hard contract):

- The source object is *never* mutated: all work happens on a deep copy.
- ``all-or-nothing`` (default): the first invalid/conflicting patch rejects
  the whole batch; nothing is emitted. ``best-effort``: failing patches are
  skipped and recorded; the batch still applies the rest — but a hard
  invariant failure at the end always rejects the entire batch (the output
  of a broken structure is never emitted).
- Conflicts and rejections are recorded with patch id/index and a precise
  reason.
- Geometry/image fidelity accounting: nodes removed by structural ops are
  recorded so the invariants distinguish explicit removal from silent loss.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Literal

from refolio.core.audit import Conflict, ConflictKind, PatchOutcome
from refolio.core.docling_codec import decode_page, encode_page
from refolio.core.docling_document import NodeStore
from refolio.core.errors import PatchConflictError
from refolio.core.invariants import InvariantReport, validate_output
from refolio.core.page_ir import PageIR
from refolio.core.patch_ops import OPS, OpState, RemovedNode
from refolio.core.patches import Patch
from refolio.core.run_config import InvariantOptions

ApplyMode = Literal["all-or-nothing", "best-effort"]

#: Heuristic mapping from conflict messages to the structured taxonomy.
_CONFLICT_KINDS: dict[str, ConflictKind] = {
    "unknown block id": "invalid_target",
    "unknown op": "invalid_payload",
    "payload requires": "invalid_payload",
    "requires exactly one target": "invalid_payload",
    "'order' must be": "invalid_payload",
    "'levels' must": "invalid_payload",
    "'row_order' must": "invalid_payload",
    "'column_header_row' must": "invalid_payload",
    "'text' must": "invalid_payload",
    "must be {'text'": "invalid_payload",
}


def _conflict_kind(exc: PatchConflictError) -> ConflictKind:
    for needle, kind in _CONFLICT_KINDS.items():
        if needle in exc.reason:
            return kind
    return "state_conflict"


@dataclass
class TransactionResult:
    """Outcome of one patch batch over one source document."""

    accepted: bool
    #: Final output DoclingDocument; ``None`` when the batch was rejected.
    output_doc: dict[str, Any] | None
    #: PageIR view of the source (rejected) or of the output (accepted).
    page_ir: PageIR
    applied_patches: list[PatchOutcome] = field(default_factory=list)
    rejected_patches: list[PatchOutcome] = field(default_factory=list)
    conflicts: list[Conflict] = field(default_factory=list)
    invariant_report: InvariantReport = field(default_factory=InvariantReport)
    removed_nodes: list[RemovedNode] = field(default_factory=list)


def apply_patches(
    source: dict[str, Any],
    patches: list[Patch],
    *,
    mode: ApplyMode = "all-or-nothing",
    options: InvariantOptions | None = None,
) -> TransactionResult:
    """Apply ``patches`` to ``source`` atomically and validate the output."""
    opts = options or InvariantOptions()
    source_snapshot = copy.deepcopy(source)
    working = copy.deepcopy(source)
    store = NodeStore(working)
    state = OpState(store=store, ir=decode_page(store))

    applied: list[PatchOutcome] = []
    rejected: list[PatchOutcome] = []
    conflicts: list[Conflict] = []

    def reject_all(outcome: PatchOutcome, conflict: Conflict) -> TransactionResult:
        rejected.append(outcome)
        conflicts.append(conflict)
        return TransactionResult(
            accepted=False,
            output_doc=None,
            page_ir=decode_page(NodeStore(source_snapshot)),
            applied_patches=applied,
            rejected_patches=rejected,
            conflicts=conflicts,
            invariant_report=InvariantReport(),
            removed_nodes=[],
        )

    for index, patch in enumerate(patches):
        op = OPS.get(patch.op)
        if op is None:
            return reject_all(
                PatchOutcome(
                    patch_id=patch.id,
                    op=patch.op,
                    index=index,
                    target_ids=patch.target_ids,
                    status="rejected",
                    reason=f"unknown op {patch.op!r}",
                ),
                Conflict(
                    patch_id=patch.id,
                    index=index,
                    op=patch.op,
                    kind="invalid_payload",
                    message=f"unknown op {patch.op!r}",
                ),
            )
        try:
            op(state, patch)
        except PatchConflictError as exc:
            outcome = PatchOutcome(
                patch_id=patch.id,
                op=patch.op,
                index=index,
                target_ids=patch.target_ids,
                status="rejected",
                reason=exc.reason,
            )
            conflict = Conflict(
                patch_id=patch.id,
                index=index,
                op=patch.op,
                kind=_conflict_kind(exc),
                message=exc.reason,
            )
            if mode == "all-or-nothing":
                return reject_all(outcome, conflict)
            rejected.append(outcome)
            conflicts.append(conflict)
            continue
        applied.append(
            PatchOutcome(
                patch_id=patch.id,
                op=patch.op,
                index=index,
                target_ids=patch.target_ids,
                status="applied",
            )
        )
        state.ir = decode_page(store)

    output = encode_page(state.ir, working)
    report = validate_output(
        source_snapshot,
        output,
        removed=state.removed,
        source_after=source,
        options=opts,
    )
    if not report.passed:
        message = "; ".join(report.violations) or "invariant failure"
        conflict = Conflict(
            patch_id="*batch*",
            index=len(patches),
            op="validate",
            kind="invariant",
            message=message,
        )
        return TransactionResult(
            accepted=False,
            output_doc=None,
            page_ir=decode_page(NodeStore(source_snapshot)),
            applied_patches=applied,
            rejected_patches=rejected,
            conflicts=[*conflicts, conflict],
            invariant_report=report,
            removed_nodes=[],
        )
    return TransactionResult(
        accepted=True,
        output_doc=output,
        page_ir=state.ir,
        applied_patches=applied,
        rejected_patches=rejected,
        conflicts=conflicts,
        invariant_report=report,
        removed_nodes=state.removed,
    )
