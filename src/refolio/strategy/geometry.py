"""Deterministic geometry view of a PageIR for rule-based repair.

Coordinate normalization (the single place where Docling's ``coord_origin``
conventions are handled):

- Docling provenance bboxes carry ``coord_origin``: ``TOPLEFT`` (y grows
  downward from the page top) or ``BOTTOMLEFT`` (y grows upward from the
  page bottom — the Docling default). When the PageIR carries physical page
  dimensions (``PageIR.page_size`` from the source document's
  ``pages[...].size``), boxes are converted to *exact physical top-left
  coordinates*: ``y = t`` for TOPLEFT, ``y = page_height - t`` for
  BOTTOMLEFT. Edge-band ratios are then computed against the physical page
  extent ``[0, page_height]`` — never against the observed content bounding
  box, which would misclassify isolated body content near the content edges
  as page furniture.
- When the document carries no usable physical size metadata, geometry
  stays usable for *relative* work (reading-order sweeps, column
  clustering) via the shift-invariant mapping ``y = -t`` for BOTTOMLEFT
  (differs from the exact transform only by the constant page height), but
  ``has_physical_size`` is ``False`` and band-based furniture detection
  must be disabled by the caller (conservative: no content-bbox page-edge
  impersonation).

A page mixing several coordinate origins cannot be reconciled;
:class:`PageGeometry` marks such pages ``usable = False`` and rule
strategies conservatively propose nothing (zero-harm default).
"""

from __future__ import annotations

from dataclasses import dataclass

from refolio.core.page_ir import IRBlock, PageIR

#: Docling's default coordinate origin when a bbox omits ``coord_origin``.
DEFAULT_COORD_ORIGIN = "BOTTOMLEFT"


@dataclass(frozen=True)
class GeomBox:
    """One block's bbox in the top-left-oriented geometry space.

    ``y_top`` / ``y_bottom`` are *physical* page coordinates (page top = 0)
    when the PageIR carries physical dimensions; otherwise they live in the
    shift-invariant negated space (module docstring).
    """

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
    page_height: float | None = None,
) -> tuple[float, float, float, float]:
    """Map one raw bbox to ``(x_left, y_top, x_right, y_bottom)`` orientation.

    With ``page_height`` given, BOTTOMLEFT boxes convert to exact physical
    coordinates (``y = page_height - t``); TOPLEFT boxes pass through. The
    unknown ``page_height`` fallback negates BOTTOMLEFT y values — a pure
    constant shift of the exact transform, preserving all relative geometry.
    An unknown origin string is treated as the Docling default BOTTOMLEFT.
    """
    origin = coord_origin or DEFAULT_COORD_ORIGIN
    if origin == "TOPLEFT":
        return l, t, r, b
    if page_height is not None:
        return l, page_height - t, r, page_height - b
    return l, -t, r, -b


@dataclass
class PageGeometry:
    """Geometry of one page's provenance-bearing blocks.

    ``physical_page_height`` / ``physical_page_width`` come from the PageIR
    (``None`` when the document lacks ``pages[...].size``). Normalized
    positions (``norm_*``) are fractions of the *physical* page extent when
    available and fractions of the observed content span otherwise; rule
    strategies must gate edge-band logic on :attr:`has_physical_size`.
    """

    #: Boxes in block-listing order (page_ir.blocks order, deduplicated).
    boxes: dict[str, GeomBox]
    #: Observed content span (in the same space as the boxes).
    content_top: float
    content_height: float
    content_left: float
    content_width: float
    #: Physical page dimensions when the source document provides them.
    physical_page_width: float | None = None
    physical_page_height: float | None = None
    #: False when geometry cannot be trusted (mixed origins, degenerate span).
    usable: bool = True
    unusable_reason: str = ""

    @classmethod
    def from_page_ir(cls, page_ir: PageIR) -> PageGeometry:
        physical_width: float | None = None
        physical_height: float | None = None
        if page_ir.page_size is not None:
            physical_width = page_ir.page_size.width
            physical_height = page_ir.page_size.height
        boxes: dict[str, GeomBox] = {}
        origins: set[str] = set()
        for block in page_ir.blocks:
            box = _box_of(block, physical_height)
            if box is None:
                continue
            boxes.setdefault(block.id, box)
            origins.add(_origin_of(block))
        if not boxes:
            return cls(
                boxes={},
                content_top=0.0,
                content_height=0.0,
                content_left=0.0,
                content_width=0.0,
                physical_page_width=physical_width,
                physical_page_height=physical_height,
                usable=False,
                unusable_reason="no provenance-bearing blocks",
            )
        if len(origins) > 1:
            return cls(
                boxes=boxes,
                content_top=0.0,
                content_height=0.0,
                content_left=0.0,
                content_width=0.0,
                physical_page_width=physical_width,
                physical_page_height=physical_height,
                usable=False,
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
                boxes=boxes,
                content_top=top,
                content_height=height,
                content_left=left,
                content_width=width,
                physical_page_width=physical_width,
                physical_page_height=physical_height,
                usable=False,
                unusable_reason="degenerate content span",
            )
        return cls(
            boxes=boxes,
            content_top=top,
            content_height=height,
            content_left=left,
            content_width=width,
            physical_page_width=physical_width,
            physical_page_height=physical_height,
            usable=True,
        )

    @property
    def has_physical_size(self) -> bool:
        """True when band ratios can be computed against the physical page."""
        return (
            self.physical_page_height is not None
            and self.physical_page_width is not None
            and self.physical_page_height > 0
        )

    def box(self, block_id: str) -> GeomBox | None:
        return self.boxes.get(block_id)

    def norm_top(self, box: GeomBox) -> float:
        """Block top edge as a page/content fraction (0 = top edge)."""
        if self.has_physical_size:
            return box.y_top / self.physical_page_height  # type: ignore[operator]
        return (box.y_top - self.content_top) / self.content_height

    def norm_bottom(self, box: GeomBox) -> float:
        """Block bottom edge as a page/content fraction (1 = bottom edge)."""
        if self.has_physical_size:
            return box.y_bottom / self.physical_page_height  # type: ignore[operator]
        return (box.y_bottom - self.content_top) / self.content_height

    def norm_left(self, box: GeomBox) -> float:
        if self.has_physical_size:
            return box.x_left / self.physical_page_width  # type: ignore[operator]
        return (box.x_left - self.content_left) / self.content_width

    def norm_right(self, box: GeomBox) -> float:
        if self.has_physical_size:
            return box.x_right / self.physical_page_width  # type: ignore[operator]
        return (box.x_right - self.content_left) / self.content_width

    def vertical_scale(self) -> float:
        """Reference height for gap thresholds (physical page preferred)."""
        if self.has_physical_size:
            return float(self.physical_page_height)  # type: ignore[arg-type]
        return self.content_height


def _origin_of(block: IRBlock) -> str:
    for entry in block.provenance:
        return entry.coord_origin or DEFAULT_COORD_ORIGIN
    return DEFAULT_COORD_ORIGIN


def _box_of(block: IRBlock, page_height: float | None) -> GeomBox | None:
    """First provenance bbox of a block, in top-left orientation."""
    for entry in block.provenance:
        raw = entry.bbox
        x_left, y_top, x_right, y_bottom = to_top_left(
            l=raw.l,
            t=raw.t,
            r=raw.r,
            b=raw.b,
            coord_origin=entry.coord_origin,
            page_height=page_height,
        )
        if y_bottom < y_top:
            # Degenerate/rotated bbox convention; skip rather than guess.
            continue
        return GeomBox(
            block_id=block.id, x_left=x_left, x_right=x_right, y_top=y_top, y_bottom=y_bottom
        )
    return None
