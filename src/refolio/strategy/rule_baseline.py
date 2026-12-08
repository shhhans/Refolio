"""Deterministic geometric rule baseline (``rule_baseline``).

A zero-model-request strategy: purely generic, geometry/layout heuristics
over the PageIR and its provenance bboxes. It hardcodes no document text,
no page identifiers and no dataset literals — everything derives from
normalized geometry and generic document conventions (page numbers look
like numbers, furniture lines are short, headers sit in the top band).

Proposals (structure only, never text rewrites):

1. **Furniture recognition** — body text blocks fully inside the top or
   bottom content band *and separated from the rest of the body content by
   a clear vertical gap* (a missed header/footer line sits outside the
   content flow; ordinary content never does), corroborated by generic
   signals (a page-number-shaped text, or existing furniture in the same
   band), become ``set_furniture`` patches. Ambiguous geometry alone
   (e.g. a sparse page's bottom row) never fires without such a signal.
2. **Reading-order correction** — when the current reading order clearly
   conflicts with the geometric order (single column: vertical inversions
   beyond a minimum gap; validated multi-column layouts: column-major
   reading), one ``reorder`` patch proposes the full permutation of
   top-level body blocks. Cross-column spanning blocks (titles, banners)
   act as section separators and are never swallowed into a column.

Edge bands are computed against the **physical page dimensions** from the
PageIR (``pages[...].size``). When the document carries no usable physical
size, furniture detection is disabled entirely (a conservative no-harm
default: the content bounding box never impersonates the page edge). Any
furniture/reorder reconciliation rewrite or rejection is reported
explicitly in the audit notes.

Conservative no-harm defaults: pages without clear signals get empty
patch lists (clean pages are never touched), every threshold is a
``RunConfig.strategy_params`` entry, and any untrustworthy geometry
(mixed coordinate origins, degenerate spans, blocks without provenance)
suppresses the affected proposal entirely.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from itertools import pairwise
from typing import Any

from refolio.core.page_ir import IRBlock, PageIR, ParagraphPayload
from refolio.core.patches import Patch
from refolio.strategy.base import StrategyContext
from refolio.strategy.conflicts import reconcile_furniture_and_reorder
from refolio.strategy.geometry import GeomBox, PageGeometry

STRATEGY_NAME = "rule_baseline"

#: Generic page-number shapes (no document-specific literals): bare numbers,
#: ``n / m``, ``page n``, ``- n -``, roman numerals. Case-insensitive.
_PAGE_NUMBER_RE = re.compile(
    r"""^(?:[-\u2013\u2014]?\s*\d{1,4}\s*[-\u2013\u2014]?|  # 12 / - 12 / dash-framed
        \d{1,4}\s*/\s*\d{1,4}|                              # 3/12
        p{1,2}\.?\s*\d{1,4}|                                # p 3 / pp. 12
        page\s+\d{1,4}(?:\s+of\s+\d{1,4})?|                 # page 3 / Page 3 of 12
        [ivxlcdm]{1,7})$""",                                 # roman numerals
    re.IGNORECASE | re.VERBOSE,
)

#: Strategy params with conservative defaults (all overridable via
#: ``RunConfig.strategy.params``; keys are stable configuration surface).
DEFAULT_PARAMS: dict[str, Any] = {
    "furniture_enabled": True,
    "furniture_band": 0.10,
    "furniture_gap_frac": 0.02,
    "furniture_max_chars": 120,
    "furniture_min_signals": 1,
    "reorder_enabled": True,
    "reorder_min_blocks": 4,
    "reorder_min_inversion_gap": 0.05,
    "spanning_width_frac": 0.85,
    "column_min_blocks": 2,
    "column_gap_frac": 0.10,
    "column_min_vertical_overlap": 0.30,
    "section_tolerance": 0.01,
}


class RuleBaselineStrategy:
    """Pure-geometry furniture recognition and reading-order correction."""

    name: str = STRATEGY_NAME

    def propose_patches(self, context: StrategyContext) -> Sequence[Patch]:
        params = _params_of(context)
        page_ir = context.page_ir
        geometry = PageGeometry.from_page_ir(page_ir)
        notes = context.telemetry.strategy_notes
        patches: list[Patch] = []
        if not geometry.usable:
            notes.append(f"rule_baseline: no proposals ({geometry.unusable_reason})")
            return patches
        if params["furniture_enabled"]:
            if geometry.has_physical_size:
                patches.extend(_furniture_patches(page_ir, geometry, params))
            else:
                # conservative: without physical page dimensions the content
                # bounding box must not impersonate page edges
                notes.append(
                    "rule_baseline: no physical page size in PageIR; edge-band furniture "
                    "detection disabled (no content-bbox page-edge impersonation)"
                )
        if params["reorder_enabled"]:
            reorder = _reorder_patch(page_ir, geometry, params)
            if reorder is not None:
                patches.append(reorder)
        patches, reconcile_notes = reconcile_furniture_and_reorder(patches)
        notes.extend(reconcile_notes)
        if not patches:
            notes.append("rule_baseline: no clear geometric signal; proposing nothing")
        return patches


def _params_of(context: StrategyContext) -> dict[str, Any]:
    merged = dict(DEFAULT_PARAMS)
    overrides = context.run_config.strategy.params
    for key in merged:
        if key in overrides:
            merged[key] = overrides[key]
    return merged


# ----------------------------------------------------------------------
# furniture recognition
# ----------------------------------------------------------------------
def _furniture_patches(
    page_ir: PageIR,
    geometry: PageGeometry,
    params: dict[str, Any],
) -> list[Patch]:
    band = float(params["furniture_band"])
    gap = float(params["furniture_gap_frac"]) * geometry.vertical_scale()
    max_chars = int(params["furniture_max_chars"])
    min_signals = int(params["furniture_min_signals"])

    existing_furniture = [
        box for block in page_ir.furniture_blocks() if (box := geometry.box(block.id))
    ]
    furniture_ids = {block.id for block in page_ir.furniture_blocks()}

    candidates: list[tuple[IRBlock, GeomBox, str, str]] = []
    for block in page_ir.blocks:
        if block.id in furniture_ids or block.kind != "paragraph":
            continue
        payload = block.payload
        if block.caption_of is not None or not isinstance(payload, ParagraphPayload):
            continue
        text = payload.text.strip()
        if not text or len(text) > max_chars:
            continue
        box = geometry.box(block.id)
        if box is None:
            continue
        zone: str | None = None
        if geometry.norm_bottom(box) <= band:
            zone = "page_header"
        elif geometry.norm_top(box) >= 1.0 - band:
            zone = "page_footer"
        if zone is None:
            continue
        candidates.append((block, box, zone, text))

    candidate_boxes = {block.id: box for block, box, _zone, _text in candidates}
    content_boxes = [
        box
        for block_id, box in geometry.boxes.items()
        if block_id not in candidate_boxes and block_id not in furniture_ids
    ]

    patches: list[Patch] = []
    for block, box, zone, text in candidates:
        # a missed header/footer sits OUTSIDE the body content flow; ordinary
        # content never does (clean-page no-harm guard)
        if not _separated_from_content(box, zone, content_boxes, gap):
            continue
        signals = 0
        sub_role = zone
        if _PAGE_NUMBER_RE.match(text):
            signals += 2
            sub_role = "page_number"
        if any(_in_zone(fbox, geometry, zone, band) for fbox in existing_furniture):
            signals += 1
            if not _PAGE_NUMBER_RE.match(text):
                sub_role = _inherited_sub_role(page_ir, geometry, zone, band)
        if signals < min_signals:
            continue
        patches.append(
            Patch(
                id=f"rule-furniture-{block.id}",
                op="set_furniture",
                target_ids=[block.id],
                payload={"furniture": True, "sub_role": sub_role},
            )
        )
    return patches


def _in_zone(box: GeomBox, geometry: PageGeometry, zone: str, band: float) -> bool:
    if zone == "page_header":
        return geometry.norm_bottom(box) <= band
    return geometry.norm_top(box) >= 1.0 - band


def _inherited_sub_role(page_ir: PageIR, geometry: PageGeometry, zone: str, band: float) -> str:
    """Sub-role of existing furniture in the same zone (parser convention)."""
    for block in page_ir.furniture_blocks():
        box = geometry.box(block.id)
        if box is not None and _in_zone(box, geometry, zone, band):
            payload = block.payload
            sub_role = getattr(payload, "sub_role", "")
            if sub_role in ("page_header", "page_footer", "page_number"):
                return sub_role
    return zone


def _separated_from_content(
    box: GeomBox,
    zone: str,
    content_boxes: list[GeomBox],
    gap: float,
) -> bool:
    """True when the candidate is fully outside the body content flow.

    A header candidate must sit entirely above every remaining body box
    (by at least ``gap``); a footer candidate entirely below. ``content_boxes``
    excludes the band candidates themselves (header lines cluster) and the
    furniture layer (existing furniture is not content flow), so a content
    block that merely follows a whitespace gap is never flagged: on a clean
    page the first content block always has other content on its flow side
    and can never satisfy the separation.
    """
    if zone == "page_header":
        body_top = min((other.y_top for other in content_boxes), default=None)
        return body_top is not None and box.y_bottom + gap <= body_top
    body_bottom = max((other.y_bottom for other in content_boxes), default=None)
    return body_bottom is not None and box.y_top >= body_bottom + gap


# ----------------------------------------------------------------------
# reading order
# ----------------------------------------------------------------------
def _reorder_patch(
    page_ir: PageIR,
    geometry: PageGeometry,
    params: dict[str, Any],
) -> Patch | None:
    top_level = [b for b in page_ir.body_blocks() if _is_top_level(b)]
    min_blocks = int(params["reorder_min_blocks"])
    if len(top_level) < min_blocks:
        return None
    boxes: dict[str, GeomBox] = {}
    for block in top_level:
        box = geometry.box(block.id)
        if box is None:
            return None  # cannot place every reorderable block geometrically
        boxes[block.id] = box
    current = [
        b.id
        for b in sorted(top_level, key=lambda b: b.order if b.order is not None else 0)
    ]
    spanning_frac = float(params["spanning_width_frac"])
    spanning_ids = {
        block_id
        for block_id, box in boxes.items()
        if box.width >= spanning_frac * geometry.content_width
    }

    result = _geometric_order(boxes, spanning_ids, params, geometry)
    if result is None:
        return None
    geometric, mode = result
    if geometric == current:
        return None
    if mode == "single":
        # single column: only clear vertical inversions justify a reorder
        gap = float(params["reorder_min_inversion_gap"]) * geometry.content_height
        if not _has_clear_inversion(current, geometric, boxes, gap):
            return None
    # validated multi-column layout: any difference from column-major
    # reading order is a clear structural conflict
    return Patch(
        id="rule-reorder",
        op="reorder",
        target_ids=list(geometric),
        payload={"order": list(geometric)},
    )


def _is_top_level(block: IRBlock) -> bool:
    anchor = block.raw_anchor
    return anchor is not None and anchor.parent_ref == "#/body"


def _has_clear_inversion(
    current: list[str],
    geometric: list[str],
    boxes: dict[str, GeomBox],
    gap: float,
) -> bool:
    """True when some pair reads strictly against gravity beyond ``gap``."""
    position = {block_id: index for index, block_id in enumerate(geometric)}
    for i, earlier in enumerate(current):
        for later in current[i + 1 :]:
            if position[earlier] <= position[later]:
                continue
            first, second = boxes[earlier], boxes[later]
            if first is None or second is None:  # pragma: no cover - filtered earlier
                continue
            if second.y_top < first.y_top - gap:
                return True
    return False


def _geometric_order(
    boxes: dict[str, GeomBox],
    spanning_ids: set[str],
    params: dict[str, Any],
    geometry: PageGeometry,
) -> tuple[list[str], str] | None:
    """Column-major geometric reading order; ``None`` when unsure.

    Returns ``(order, mode)`` with ``mode`` ``"single"`` (pure y/x sweep) or
    ``"multi"`` (validated multi-column layout).
    """
    column_ids = [block_id for block_id in boxes if block_id not in spanning_ids]
    if not column_ids:
        return _single_column_order(boxes, list(boxes)), "single"
    columns = _detect_columns(
        boxes,
        column_ids,
        geometry,
        min_blocks=int(params["column_min_blocks"]),
        gap_frac=float(params["column_gap_frac"]),
        min_overlap=float(params["column_min_vertical_overlap"]),
    )
    if columns is None:
        return _single_column_order(boxes, list(boxes)), "single"
    order = _multi_column_order(boxes, spanning_ids, columns, params, geometry)
    if order is None:
        return None
    return order, "multi"


def _single_column_order(boxes: dict[str, GeomBox], ids: list[str]) -> list[str]:
    return [block_id for block_id, _ in sorted(((i, boxes[i]) for i in ids), key=_reading_key)]


def _reading_key(item: tuple[str, GeomBox]) -> tuple[float, float, str]:
    block_id, box = item
    return (box.y_top, box.x_left, block_id)


def _detect_columns(
    boxes: dict[str, GeomBox],
    column_ids: list[str],
    geometry: PageGeometry,
    *,
    min_blocks: int,
    gap_frac: float,
    min_overlap: float,
) -> list[list[str]] | None:
    """Union-find clustering of blocks by x-interval overlap.

    Returns the validated column clusters (sorted left to right) or ``None``
    when the layout does not prove a multi-column structure.
    """
    parent = {block_id: block_id for block_id in column_ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    tolerance = 0.02 * geometry.content_width
    ordered = sorted(column_ids, key=lambda i: boxes[i].x_left)
    for i, a in enumerate(ordered):
        for b in ordered[i + 1 :]:
            box_a, box_b = boxes[a], boxes[b]
            overlaps = (
                box_a.x_left - tolerance <= box_b.x_right
                and box_b.x_left - tolerance <= box_a.x_right
            )
            if overlaps:
                union(a, b)

    clusters: dict[str, list[str]] = {}
    for block_id in column_ids:
        clusters.setdefault(find(block_id), []).append(block_id)
    column_list = [
        sorted(members, key=lambda i: (boxes[i].y_top, boxes[i].x_left, i))
        for members in clusters.values()
    ]
    column_list.sort(key=lambda members: min(boxes[i].x_left for i in members))
    if len(column_list) < 2:
        return None
    if any(len(members) < min_blocks for members in column_list):
        return None
    gap = gap_frac * geometry.content_width
    extents = [
        (
            min(boxes[i].x_left for i in members),
            max(boxes[i].x_right for i in members),
            min(boxes[i].y_top for i in members),
            max(boxes[i].y_bottom for i in members),
        )
        for members in column_list
    ]
    for (_la, r_a, t_a, b_a), (l_b, _rb, t_b, b_b) in pairwise(extents):
        if l_b - r_a < gap:
            return None
        overlap = min(b_a, b_b) - max(t_a, t_b)
        if overlap <= 0 or overlap / max(min(b_a - t_a, b_b - t_b), 1e-9) < min_overlap:
            return None
    return column_list


def _multi_column_order(
    boxes: dict[str, GeomBox],
    spanning_ids: set[str],
    columns: list[list[str]],
    params: dict[str, Any],
    geometry: PageGeometry,
) -> list[str] | None:
    """Section sweep: spanning blocks separate column-major sections."""
    eps = float(params["section_tolerance"]) * geometry.content_height
    spanning_sorted = sorted(spanning_ids, key=lambda i: (boxes[i].y_top, boxes[i].x_left, i))
    column_ids = [i for members in columns for i in members]

    order: list[str] = []
    section_top = min(boxes[i].y_top for i in [*column_ids, *spanning_ids])
    for span_id in spanning_sorted:
        span_box = boxes[span_id]
        section = [
            i
            for i in column_ids
            if boxes[i].y_top >= section_top - eps and boxes[i].y_bottom <= span_box.y_top + eps
        ]
        leftover = [
            i for i in column_ids if i not in section and boxes[i].y_bottom <= span_box.y_top + eps
        ]
        if leftover:
            return None  # block straddles a section boundary: stay conservative
        order.extend(_column_major(section, columns))
        order.append(span_id)
        section_top = span_box.y_bottom
    tail = [i for i in column_ids if i not in set(order)]
    if tail:
        lowest = max(boxes[i].y_bottom for i in spanning_sorted) if spanning_sorted else section_top
        if any(boxes[i].y_top < lowest - eps for i in tail):
            return None  # tail block overlaps the last spanning block
        order.extend(_column_major(tail, columns))
    if sorted(order) != sorted(boxes):
        return None
    return order


def _column_major(section_ids: list[str], columns: list[list[str]]) -> list[str]:
    out: list[str] = []
    section = set(section_ids)
    for members in columns:
        out.extend(i for i in members if i in section)
    return out
