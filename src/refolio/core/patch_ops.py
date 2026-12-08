"""Implementations of the slice #1 semantic patch operations.

Every op mutates the raw working document through :class:`NodeStore` only.
The transaction re-decodes the PageIR after each op, so ops never hand-sync
the IR view. Ops raise :class:`PatchConflictError` with a precise reason on any
invalid target or payload; the transaction decides batch semantics
(all-or-nothing vs best-effort).

Nodes removed by structural ops (merge/split) are recorded in
``OpState.removed`` with their provenance tuples and image URIs so the
geometry/resource fidelity invariants can distinguish *explicit* removal
from silent loss.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from refolio.core.docling_document import REF_KEY, NodeStore
from refolio.core.errors import PatchConflictError
from refolio.core.page_ir import IRBlock, ListPayload, PageIR
from refolio.core.patches import Patch

#: Roles ``change_role`` may assign, mapped to Docling labels.
ROLE_LABELS: dict[str, str] = {
    "paragraph": "text",
    "caption": "caption",
    "footnote": "footnote",
    "code": "code",
    "formula": "formula",
}
TEXT_BLOCK_KINDS = ("heading", "paragraph")


@dataclass
class RemovedNode:
    """Accounting record for a node a patch explicitly removed."""

    ref: str
    reason: str
    prov_entries: list[dict[str, Any]] = field(default_factory=list)
    image_uris: list[str] = field(default_factory=list)


@dataclass
class OpState:
    """Mutable state the ops operate on (owned by the transaction)."""

    store: NodeStore
    ir: PageIR
    removed: list[RemovedNode] = field(default_factory=list)


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _one_target(patch: Patch) -> str:
    ids = patch.target_ids
    if len(ids) != 1 or not ids[0]:
        raise PatchConflictError(
            f"op {patch.op} requires exactly one target id, got {ids!r}"
        )
    return ids[0]


def _get_block(state: OpState, block_id: str) -> IRBlock:
    block = state.ir.block(block_id)
    if block is None:
        raise PatchConflictError(f"unknown block id {block_id!r}")
    return block


def _require_kind(block: IRBlock, allowed: tuple[str, ...], action: str) -> None:
    if block.kind not in allowed:
        raise PatchConflictError(
            f"{action}: block {block.id!r} has kind {block.kind!r}, expected one of {allowed}"
        )


def _anchor_ref(block: IRBlock) -> str:
    if block.raw_anchor is None:
        raise PatchConflictError(f"block {block.id!r} has no raw anchor")
    return block.raw_anchor.self_ref


def _record_removal(state: OpState, ref: str, reason: str) -> None:
    node = state.store.node(ref)
    raw_prov = node.get("prov")
    prov_entries = copy.deepcopy(raw_prov) if isinstance(raw_prov, list) else []
    image = node.get("image") or {}
    uri = image.get("uri") if isinstance(image, dict) else None
    uris = [uri] if isinstance(uri, str) else []
    state.removed.append(
        RemovedNode(ref=ref, reason=reason, prov_entries=prov_entries, image_uris=uris)
    )


def _node_children_empty(state: OpState, ref: str) -> None:
    if state.store.children(ref):
        raise PatchConflictError(
            f"node {ref!r} still has children; restructuring it is unsupported"
        )


def _pop_level(node: dict[str, Any]) -> None:
    node.pop("level", None)


# ----------------------------------------------------------------------
# ops
# ----------------------------------------------------------------------
def op_change_role(state: OpState, patch: Patch) -> None:
    """Change a text block's role (heading level / paragraph family label).

    Payload: ``{"role": "heading"|"paragraph"|"caption"|"footnote"|"code"|
    "formula", "level"?: int}``

    Body-resident caption blocks (bound via ``captions`` arrays) may change
    role freely: the node identity is preserved, so caption $refs stay valid.
    """
    block = _get_block(state, _one_target(patch))
    _require_kind(block, TEXT_BLOCK_KINDS, "change_role")
    role = patch.payload.get("role")
    if role == "heading":
        level = patch.payload.get("level")
        if not isinstance(level, int) or level < 1:
            raise PatchConflictError(
                "change_role: heading role requires integer 'level' >= 1"
            )
    elif role not in ROLE_LABELS:
        raise PatchConflictError(
            f"change_role: unknown role {role!r}; "
            f"expected 'heading' or one of {sorted(ROLE_LABELS)}"
        )
    node = state.store.node(_anchor_ref(block))
    if role == "heading":
        level = patch.payload["level"]
        if level == 1:
            node["label"] = "title"
            _pop_level(node)
        else:
            node["label"] = "section_header"
            node["level"] = level
    else:
        node["label"] = ROLE_LABELS[role]
        _pop_level(node)


def op_set_furniture(state: OpState, patch: Patch) -> None:
    """Move a text block into (or out of) the furniture layer.

    Payload: ``{"furniture": bool, "sub_role"?: "page_header"|"page_footer"|"page_number"}``

    Into furniture: node gets ``content_layer: "furniture"`` and the given
    sub-role label, and is re-attached under the furniture root. Out of
    furniture: node gets ``content_layer: "body"``, label ``"text"`` and is
    re-attached at the end of the body root.
    """
    block = _get_block(state, _one_target(patch))
    to_furniture = patch.payload.get("furniture")
    if not isinstance(to_furniture, bool):
        raise PatchConflictError("set_furniture: payload requires boolean 'furniture'")
    if to_furniture:
        _require_kind(block, TEXT_BLOCK_KINDS, "set_furniture")
        sub_role = patch.payload.get("sub_role")
        if sub_role not in ("page_header", "page_footer", "page_number"):
            raise PatchConflictError(
                "set_furniture: moving into furniture requires 'sub_role' of "
                "page_header/page_footer/page_number"
            )
    else:
        _require_kind(block, (*TEXT_BLOCK_KINDS, "furniture"), "set_furniture")
    ref = _anchor_ref(block)
    node = state.store.node(ref)
    # ---- validation phase ends here: nothing below may fail a precondition
    if to_furniture:
        if state.store.parent_ref(ref) == "#/furniture":
            raise PatchConflictError(
                f"set_furniture: block {block.id!r} is already a furniture block"
            )
    elif state.store.parent_ref(ref) == "#/body":
        raise PatchConflictError(f"set_furniture: block {block.id!r} is already a body block")
    # ---- mutation phase (validate-before-mutate: ensure_furniture_root is
    # the first mutation and runs strictly after every check) ----
    if to_furniture:
        root_ref = state.store.ensure_furniture_root()
        state.store.detach(ref)
        node["content_layer"] = "furniture"
        node["label"] = patch.payload["sub_role"]
        state.store.attach(ref, root_ref)
    else:
        state.store.detach(ref)
        node["content_layer"] = "body"
        node["label"] = "text"
        _pop_level(node)
        state.store.attach(ref, "#/body")


def _top_level_body_block_refs(state: OpState, block: IRBlock) -> list[str]:
    """Body-root slot refs a top-level block occupies.

    List blocks may span containers after cross-container merges: each item
    ref is climbed to its ``#/body``-root ancestor (the item itself, or the
    group container carrying it) so reorder moves the *top-level* nodes.
    Non-list blocks occupy their own anchor slot.
    """
    if not isinstance(block.payload, ListPayload):
        return [_anchor_ref(block)]
    out: list[str] = []
    seen: set[str] = set()
    for ref in block.payload.item_refs:
        carrier = state.store.body_root_carrier(ref)
        if carrier is None:
            raise PatchConflictError(
                f"reorder: block {block.id!r} item {ref!r} is not attached under "
                "the body root and cannot be reordered"
            )
        if carrier not in seen:
            seen.add(carrier)
            out.append(carrier)
    return out


def op_reorder(state: OpState, patch: Patch) -> None:
    """Reorder the top-level reading sequence of the body (slot-preserving).

    Payload: ``{"order": [block_id, ...]}`` — a full permutation of the
    current top-level body blocks (furniture blocks and blocks nested in
    groups cannot be reordered).

    Non-reorderable ``#/body`` children (transparent group containers,
    furniture-labeled nodes) keep their *original slot indices*; the
    reorderable blocks fill, in payload order, exactly the slots those
    blocks occupy now. Nothing is ever pushed to the end of the body.
    """
    order = patch.payload.get("order")
    if not isinstance(order, list) or not order:
        raise PatchConflictError("reorder: payload requires non-empty 'order' list of block ids")
    top_level = [
        b
        for b in state.ir.body_blocks()
        if b.raw_anchor is not None and state.store.parent_ref(b.raw_anchor.self_ref) == "#/body"
    ]
    top_ids = {b.id for b in top_level}
    requested = list(order)
    if len(requested) != len(top_ids) or set(requested) != top_ids:
        raise PatchConflictError(
            f"reorder: 'order' must be a permutation of the current top-level body "
            f"blocks {sorted(top_ids)}, got {requested!r}"
        )
    by_id = {b.id: b for b in top_level}
    # participating refs in the requested order; several blocks may share an
    # anchor (list segments split from one group), so dedupe.
    participating_order: list[str] = []
    seen: set[str] = set()
    for block_id in requested:
        for ref in _top_level_body_block_refs(state, by_id[block_id]):
            if ref not in seen:
                seen.add(ref)
                participating_order.append(ref)
    current = state.store.children("#/body")
    participating = set(participating_order)
    free_slots = [i for i, ref in enumerate(current) if ref in participating]
    if len(free_slots) != len(participating_order):
        raise PatchConflictError(
            f"reorder: participating blocks occupy {len(free_slots)} body slots "
            f"but the requested order covers {len(participating_order)} refs"
        )
    new_children = list(current)
    for slot, ref in zip(free_slots, participating_order, strict=True):
        new_children[slot] = ref
    state.store.set_children_order("#/body", new_children)


def op_split_block(state: OpState, patch: Patch) -> None:
    """Split one text block into several blocks.

    Payload: ``{"parts": [{"text": str, "level"?: int}, ...]}`` (>= 2 parts).

    The first part inherits the original node's provenance (and ``orig``);
    later parts carry no provenance (no geometry is invented). The original
    node is removed (recorded for invariant accounting).
    """
    block = _get_block(state, _one_target(patch))
    _require_kind(block, TEXT_BLOCK_KINDS, "split_block")
    if block.caption_of is not None:
        raise PatchConflictError(
            f"split_block: block {block.id!r} is bound as a caption; unbind it first"
        )
    parts = patch.payload.get("parts")
    if not isinstance(parts, list) or len(parts) < 2:
        raise PatchConflictError("split_block: payload requires 'parts' with >= 2 entries")
    for part in parts:
        if not isinstance(part, dict) or not isinstance(part.get("text"), str):
            raise PatchConflictError("split_block: each part must be {'text': str, 'level'?: int}")
    ref = _anchor_ref(block)
    node = state.store.node(ref)
    _node_children_empty(state, ref)
    container = state.store.container_of(ref)
    if container is None:
        raise PatchConflictError(f"split_block: node {ref!r} is not in a known container")
    original_prov = copy.deepcopy(node.get("prov") or [])
    original_orig = node.get("orig")
    original_level = node.get("level")
    original_label = node.get("label")
    parent_ref = state.store.parent_ref(ref)
    if parent_ref is None:
        raise PatchConflictError(f"split_block: node {ref!r} has no parent")
    insert_index = state.store.children(parent_ref).index(ref)

    _record_removal(state, ref, patch.describe())
    state.store.remove_node(ref)
    for i, part in enumerate(parts):
        part_node = copy.deepcopy(node)
        part_ref = state.store.new_synthetic_ref(container)
        part_node["self_ref"] = part_ref
        part_node["text"] = part["text"]
        part_node["children"] = []
        part_node.pop("parent", None)
        if i == 0:
            part_node["prov"] = copy.deepcopy(original_prov)
            if original_orig is not None:
                part_node["orig"] = original_orig
            else:
                part_node.pop("orig", None)
        else:
            part_node["prov"] = []
            part_node.pop("orig", None)
        if original_label == "section_header":
            level = part.get("level")
            if isinstance(level, int) and level >= 1:
                part_node["level"] = level
            elif isinstance(original_level, int):
                part_node["level"] = original_level
        elif original_label == "title":
            _pop_level(part_node)
        state.store.add_node(container, part_node, parent_ref, index=insert_index + i)


def op_merge_blocks(state: OpState, patch: Patch) -> None:
    """Merge several adjacent text blocks into one.

    Payload: ``{"text"?: str}`` — merged text defaults to the source texts
    joined with a blank line. All targets must be text-family blocks with a
    common parent and contiguous in reading order. The first node survives;
    the others are removed (recorded for invariant accounting).
    """
    ids = patch.target_ids
    if len(ids) < 2:
        raise PatchConflictError("merge_blocks: requires at least two target block ids")
    blocks: list[IRBlock] = []
    for block_id in ids:
        block = state.ir.block(block_id)
        if block is None:
            raise PatchConflictError(f"merge_blocks: unknown block id {block_id!r}")
        blocks.append(block)
    for b in blocks:
        _require_kind(b, TEXT_BLOCK_KINDS, "merge_blocks")
        if b.caption_of is not None:
            raise PatchConflictError(
                f"merge_blocks: block {b.id!r} is bound as a caption; unbind it first"
            )
    refs = [_anchor_ref(b) for b in blocks]
    parent_refs: list[str] = []
    for ref in refs:
        current = state.store.parent_ref(ref)
        if current is None:
            raise PatchConflictError("merge_blocks: all targets must share one parent")
        parent_refs.append(current)
    if len(set(parent_refs)) != 1:
        raise PatchConflictError("merge_blocks: all targets must share one parent")
    parent_ref = parent_refs[0]
    siblings = state.store.children(parent_ref)
    positions = [siblings.index(ref) for ref in refs]
    if len(set(positions)) != len(positions):
        raise PatchConflictError("merge_blocks: duplicate targets")
    if max(positions) - min(positions) != len(positions) - 1:
        raise PatchConflictError("merge_blocks: targets must be contiguous in reading order")
    ordered_refs = [siblings[p] for p in sorted(positions)]
    # validate-before-mutate: every node that will be removed must be
    # childless, otherwise the transaction's structural contract would break
    # mid-mutation (and a raw DoclingDecodeError would pierce the conflict
    # recording).
    for ref in ordered_refs[1:]:
        _node_children_empty(state, ref)
    texts = [state.store.node(ref).get("text") or "" for ref in ordered_refs]
    merged_text = patch.payload.get("text")
    if merged_text is not None and not isinstance(merged_text, str):
        raise PatchConflictError("merge_blocks: payload 'text' must be a string when present")

    keep_ref = ordered_refs[0]
    for ref in ordered_refs[1:]:
        _record_removal(state, ref, patch.describe())
        state.store.remove_node(ref)
    keep_node = state.store.node(keep_ref)
    keep_node["text"] = merged_text if isinstance(merged_text, str) else "\n\n".join(texts)


def op_update_list_hierarchy(state: OpState, patch: Patch) -> None:
    """Adjust list item nesting depths.

    Payload: ``{"levels": [int, ...]}`` — one level (0 = top) per item. The
    depth is written to the ``level`` field of each ``list_item`` node; the
    IR payload is the authoritative view. Consumers that ignore ``level``
    still render the items in order (Readeva-compatible).
    """
    block = _get_block(state, _one_target(patch))
    _require_kind(block, ("list",), "update_list_hierarchy")
    levels = patch.payload.get("levels")
    if not isinstance(block.payload, ListPayload):
        raise PatchConflictError("update_list_hierarchy: payload is not a list payload")
    item_refs = block.payload.item_refs
    if not isinstance(levels, list) or len(levels) != len(item_refs):
        raise PatchConflictError(
            f"update_list_hierarchy: 'levels' must list one integer per item "
            f"({len(item_refs)} items)"
        )
    if any(not isinstance(lv, int) or lv < 0 for lv in levels):
        raise PatchConflictError("update_list_hierarchy: levels must be integers >= 0")
    if not item_refs:
        raise PatchConflictError("update_list_hierarchy: list has no items")
    for ref, level in zip(item_refs, levels, strict=True):
        state.store.node(ref)["level"] = level


def op_reorganize_table(state: OpState, patch: Patch) -> None:
    """Reorganize table geometry: row order and header-row designation.

    Payload: ``{"row_order"?: [int, ...]}`` (permutation of row indices) and
    ``"column_header_row"?: int | None`` (new header row index; ``None``
    clears the header flag). Cell texts and provenance are untouched.

    Strictly validate-first: both payload keys are fully validated before
    any mutation, so a rejected patch can never leave a half-reorganized
    grid behind (atomicity relies on it).
    """
    block = _get_block(state, _one_target(patch))
    _require_kind(block, ("table",), "reorganize_table")
    ref = _anchor_ref(block)
    node = state.store.node(ref)
    data = node.get("data")
    if not isinstance(data, dict) or not isinstance(data.get("grid"), list):
        raise PatchConflictError(f"reorganize_table: table {ref!r} has no grid data")
    grid: list[Any] = data["grid"]
    n_rows = len(grid)

    # ---- full validation phase (no mutation) ----
    row_order = patch.payload.get("row_order")
    validated_row_order: list[int] | None = None
    if row_order is not None:
        if (
            not isinstance(row_order, list)
            or len(row_order) != n_rows
            or any(not isinstance(i, int) or isinstance(i, bool) for i in row_order)
            or sorted(row_order) != list(range(n_rows))
        ):
            raise PatchConflictError(
                f"reorganize_table: 'row_order' must be a permutation of 0..{n_rows - 1}"
            )
        validated_row_order = row_order
    has_header_update = "column_header_row" in patch.payload
    validated_header_row: int | None = None
    if has_header_update:
        header_row = patch.payload["column_header_row"]
        if header_row is not None and (
            not isinstance(header_row, int)
            or isinstance(header_row, bool)
            or not 0 <= header_row < n_rows
        ):
            raise PatchConflictError(
                f"reorganize_table: 'column_header_row' must be an int in 0..{n_rows - 1} or None"
            )
        validated_header_row = header_row

    # ---- mutation phase (validation complete) ----
    if validated_row_order is not None:
        data["grid"] = [
            copy.deepcopy(grid[i]) if isinstance(grid[i], list) else [] for i in validated_row_order
        ]
        _update_row_offsets(node, data["grid"])
    if has_header_update:
        _apply_header_flags(node, data["grid"], validated_header_row)


def _update_row_offsets(table_node: dict[str, Any], grid: list[Any]) -> None:
    """Recompute ``start/end_row_offset_idx`` after a row permutation."""
    table_cells = table_node.get("data", {}).get("table_cells") or []
    for row_idx, row in enumerate(grid):
        if not isinstance(row, list):
            continue
        for wrapper in row:
            cell = _resolve_cell_dict(wrapper, table_node, table_cells)
            if cell is None:
                continue
            old_start = cell.get("start_row_offset_idx", row_idx)
            span = max(int(cell.get("end_row_offset_idx", old_start + 1)) - int(old_start), 1)
            cell["start_row_offset_idx"] = row_idx
            cell["end_row_offset_idx"] = row_idx + span


def _apply_header_flags(
    table_node: dict[str, Any], grid: list[Any], header_row: int | None
) -> None:
    """Set/clear ``column_header`` on grid cells (inline copies and $refs)."""
    table_cells = table_node.get("data", {}).get("table_cells") or []
    for row_idx, row in enumerate(grid):
        if not isinstance(row, list):
            continue
        for wrapper in row:
            cell = _resolve_cell_dict(wrapper, table_node, table_cells)
            if cell is None:
                continue
            cell["column_header"] = header_row is not None and row_idx == header_row


def _resolve_cell_dict(
    wrapper: Any, table_node: dict[str, Any], table_cells: list[dict[str, Any]]
) -> dict[str, Any] | None:
    from refolio.core.refs import ref_head, ref_tail

    if isinstance(wrapper, dict) and REF_KEY in wrapper:
        ref = wrapper[REF_KEY]
        if not isinstance(ref, str) or ref_head(ref) != table_node.get("self_ref"):
            return None
        parts = ref_tail(ref).strip("/").split("/")
        if len(parts) == 3 and parts[0] == "data" and parts[1] == "table_cells":
            idx = int(parts[2])
            if 0 <= idx < len(table_cells):
                return table_cells[idx]
        return None
    if isinstance(wrapper, dict):
        return wrapper
    return None


def op_bind_caption(state: OpState, patch: Patch) -> None:
    """Bind a caption block to a table/picture via the target's captions array.

    Payload: ``{"caption_id": str}`` (target = the table/image block).
    """
    target = _get_block(state, _one_target(patch))
    _require_kind(target, ("table", "image"), "bind_caption")
    caption_id = patch.payload.get("caption_id")
    if not isinstance(caption_id, str):
        raise PatchConflictError("bind_caption: payload requires 'caption_id'")
    caption = _get_block(state, caption_id)
    if caption.kind not in TEXT_BLOCK_KINDS:
        raise PatchConflictError(f"bind_caption: caption block {caption_id!r} must be a text block")
    if caption.caption_of is not None and caption.caption_of != target.id:
        raise PatchConflictError(
            f"bind_caption: caption {caption_id!r} is already bound to {caption.caption_of!r}"
        )
    caption_ref = _anchor_ref(caption)
    target_ref = _anchor_ref(target)
    node = state.store.node(target_ref)
    captions = node.get("captions")
    if captions is None:
        captions = []
        node["captions"] = captions
    if not isinstance(captions, list):
        raise PatchConflictError(f"bind_caption: {target_ref!r} has a malformed captions array")
    if any(isinstance(w, dict) and w.get(REF_KEY) == caption_ref for w in captions):
        raise PatchConflictError(
            f"bind_caption: caption {caption_ref!r} is already in {target_ref!r}.captions"
        )
    captions.append({REF_KEY: caption_ref})


def op_unbind_caption(state: OpState, patch: Patch) -> None:
    """Remove a caption binding from a table/picture captions array.

    Payload: ``{"caption_id": str}``. Captions that are structural children
    of the target cannot be unbound (that is a tree change, not a binding).
    """
    target = _get_block(state, _one_target(patch))
    _require_kind(target, ("table", "image"), "unbind_caption")
    caption_id = patch.payload.get("caption_id")
    if not isinstance(caption_id, str):
        raise PatchConflictError("unbind_caption: payload requires 'caption_id'")
    caption = _get_block(state, caption_id)
    caption_ref = _anchor_ref(caption)
    target_ref = _anchor_ref(target)
    if state.store.parent_ref(caption_ref) == target_ref:
        raise PatchConflictError(
            f"unbind_caption: caption {caption_ref!r} is a structural child of "
            f"{target_ref!r}; binding cannot be removed without moving the node"
        )
    node = state.store.node(target_ref)
    captions = node.get("captions")
    if not isinstance(captions, list) or not any(
        isinstance(w, dict) and w.get(REF_KEY) == caption_ref for w in captions
    ):
        raise PatchConflictError(
            f"unbind_caption: caption {caption_ref!r} is not bound to {target_ref!r}"
        )
    node["captions"] = [
        w for w in captions if not (isinstance(w, dict) and w.get(REF_KEY) == caption_ref)
    ]


OPS: dict[str, Callable[[OpState, Patch], None]] = {
    "change_role": op_change_role,
    "set_furniture": op_set_furniture,
    "reorder": op_reorder,
    "split_block": op_split_block,
    "merge_blocks": op_merge_blocks,
    "update_list_hierarchy": op_update_list_hierarchy,
    "reorganize_table": op_reorganize_table,
    "bind_caption": op_bind_caption,
    "unbind_caption": op_unbind_caption,
}
