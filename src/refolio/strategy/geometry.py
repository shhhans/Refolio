"""Deterministic geometry view of a PageIR for rule-based repair.

Coordinate normalization (the single place where Docling's ``coord_origin``
conventions are handled):

- Docling provenance bboxes carry ``coord_origin``: ``TOPLEFT`` (y grows
  downward from the page top) or ``BOTTOMLEFT`` (y grows upward from the
  page bottom — the Docling default). The strategy layer has no access to
  the raw document's page size, so BOTTOMLEFT boxes are mapped to a
  top-left-oriented space via ``y = -t`` / ``y = -b``: this differs from the
  exact ``page_height - t`` transform by the *constant* page height, and all
  relative geometry (ordering, content-span-relative band positions,
  column clustering) is invariant under that constant shift. TOPLEFT boxes
  map via ``y = t``. x coordinates are identical in both conventions.
- All positions are then normalized against the observed *content span*
  (min/max over the page's provenance-bearing blocks), so band thresholds
  are fractions of the content extent rather than of an invented page size.

A page mixing several coordinate origins cannot be reconciled without the
page size; :class:`PageGeometry` marks such pages ``usable = False`` and
rule strategies conservatively propose nothing (zero-harm default).
"""

from __future__ import annotations

from dataclasses import dataclass

from refolio.core.page_ir import IRBlock, PageIR

#: Docling's default coordinate origin when a bbox omits ``coord_origin``.
DEFAULT_COORD_ORIGIN = "BOTTOMLEFT"


@dataclass(frozen=True)
class GeomBox:
    """One block's bbox in the top-left-oriented content space."""

    block_id: str
    x_left: float
    x_right: float
    y_top: float
    y_bottom: float

    @property
    def width(self) -> float:
        return self.x_right - self.x_left

    @property
    def height(self) -> float:
        return self.y_bottom - self.y_top


def to_top_left(
    *,
    l: float,
    t: float,
    r: float,
    b: float,
    coord_origin: str | None,
) -> tuple[float, float, float, float]:
    """Map one raw bbox to ``(x_left, y_top, x_right, y_bottom)`` orientation.

    BOTTOMLEFT y values are negated (top-left orientation up to a constant
    page-height shift — see module docstring); TOPLEFT values pass through.
    An unknown origin string is treated as the Docling default BOTTOMLEFT.
    """
    origin = coord_origin or DEFAULT_COORD_ORIGIN
    if origin == "TOPLEFT":
        return l, t, r, b
    return l, -t, r, -b


@dataclass
class PageGeometry:
    """Content-span-normalized geometry of one page's provenance-bearing blocks."""

    #: Boxes in block-listing order (page_ir.blocks order, deduplicated).
    boxes: dict[str, GeomBox]
    #: Normalized coordinates in [0, 1]: 0 = content top, 1 = content bottom.
    content_top: float
    content_height: float
    content_left: float
    content_width: float
    #: False when geometry cannot be trusted (mixed origins, degenerate span).
    usable: bool
    unusable_reason: str = ""

    @classmethod
    def from_page_ir(cls, page_ir: PageIR) -> PageGeometry:
        boxes: dict[str, GeomBox] = {}
        origins: set[str] = set()
        for block in page_ir.blocks:
            box = _box_of(block)
            if box is None:
                continue
            boxes.setdefault(block.id, box)
            origins.add(_origin_of(block))
        if not boxes:
            return cls(
                boxes={}, content_top=0.0, content_height=0.0, content_left=0.0,
                content_width=0.0, usable=False, unusable_reason="no provenance-bearing blocks",
            )
        if len(origins) > 1:
            return cls(
                boxes=boxes, content_top=0.0, content_height=0.0, content_left=0.0,
                content_width=0.0, usable=False,
                unusable_reason=f"mixed coordinate origins {sorted(origins)}",
            )
        top = min(box.y_top for box in boxes.values())
        bottom = max(box.y_bottom for box in boxes.values())
        left = min(box.x_left for box in boxes.values())
        right = max(box.x_right for box in boxes.values())
        height = bottom - top
        width = right - left
        if height <= 0 or width <= 0:
            return cls(
                boxes=boxes, content_top=top, content_height=height, content_left=left,
                content_width=width, usable=False,
                unusable_reason="degenerate content span",
            )
        return cls(
            boxes=boxes, content_top=top, content_height=height, content_left=left,
            content_width=width, usable=True,
        )

    def box(self, block_id: str) -> GeomBox | None:
        return self.boxes.get(block_id)

    def norm_top(self, box: GeomBox) -> float:
        """Block top edge as a fraction of the content span (0 = top)."""
        return (box.y_top - self.content_top) / self.content_height

    def norm_bottom(self, box: GeomBox) -> float:
        """Block bottom edge as a fraction of the content span (1 = bottom)."""
        return (box.y_bottom - self.content_top) / self.content_height

    def norm_left(self, box: GeomBox) -> float:
        return (box.x_left - self.content_left) / self.content_width

    def norm_right(self, box: GeomBox) -> float:
        return (box.x_right - self.content_left) / self.content_width


def _origin_of(block: IRBlock) -> str:
    for entry in block.provenance:
        return entry.coord_origin or DEFAULT_COORD_ORIGIN
    return DEFAULT_COORD_ORIGIN


def _box_of(block: IRBlock) -> GeomBox | None:
    """First provenance bbox of a block, in top-left orientation."""
    for entry in block.provenance:
        raw = entry.bbox
        x_left, y_top, x_right, y_bottom = to_top_left(
            l=raw.l, t=raw.t, r=raw.r, b=raw.b, coord_origin=entry.coord_origin
        )
        if y_bottom < y_top:
            # Degenerate/rotated bbox convention; skip rather than guess.
            continue
        return GeomBox(
            block_id=block.id, x_left=x_left, x_right=x_right, y_top=y_top, y_bottom=y_bottom
        )
    return None
