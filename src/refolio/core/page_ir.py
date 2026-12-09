"""PageIR: the reader-visible semantic view of a single parsed page.

PageIR is a *view*, not a storage format: the raw DoclingDocument dict stays
the single source of truth, and :mod:`refolio.core.docling_codec` derives a
PageIR from it deterministically. Every block carries a ``raw_anchor`` back
to its original Docling node so untouched blocks can pass through encoding
byte-for-byte (no round-trip loss).

Reading-order semantics (slice #1, single page):

- ``order``      index among body (non-furniture) blocks in body-tree DFS
                 order; ``None`` for furniture blocks.
- ``furniture_order`` sequence index among furniture blocks; ``None`` for
                 body blocks.
- Furniture = nodes with ``content_layer == "furniture"`` or labels
  ``page_header`` / ``page_footer`` / ``page_number``.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

BlockKind = Literal["heading", "paragraph", "list", "table", "image", "furniture"]

#: Docling labels that always denote page furniture.
FURNITURE_LABELS: tuple[str, ...] = ("page_header", "page_footer", "page_number")


class BBox(BaseModel):
    """Original document bounding box, unitless floats as parsed."""

    model_config = ConfigDict(extra="forbid")

    l: float
    t: float
    r: float
    b: float


class PageSize(BaseModel):
    """Physical page dimensions from the source document ``pages[...].size``."""

    model_config = ConfigDict(extra="forbid")

    width: float
    height: float


class ProvEntry(BaseModel):
    """One provenance entry kept verbatim from the source document."""

    model_config = ConfigDict(extra="forbid")

    bbox: BBox
    #: Coordinate system as written in the source ("BOTTOMLEFT", "TOPLEFT", ...).
    coord_origin: str | None = None
    page_no: int
    charspan: list[int] | None = None
    #: Raw refs backing this provenance (e.g. ["#/texts/4"]).
    source_refs: list[str] = Field(default_factory=list)


class RawAnchor(BaseModel):
    """Pointer to the original DoclingDocument node backing a block."""

    model_config = ConfigDict(extra="forbid")

    #: Node ref in the raw document, e.g. "#/texts/4" or "#/groups/0".
    self_ref: str
    #: Which snapshot holds the node ("source" for decoded input; the
    #: transaction's working copy shares the same node identities).
    snapshot_id: str = "source"
    #: Parent ref of the anchored node ("#/body", "#/furniture", or a node
    #: ref); ``None`` for synthetic nodes not yet attached.
    parent_ref: str | None = None


class HeadingPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["heading"] = "heading"
    text: str
    level: int = Field(ge=1)


class ParagraphPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["paragraph"] = "paragraph"
    text: str


class ListItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    #: Nesting depth inside the list (0 = top level).
    level: int = 0
    marker: str | None = None
    ordered: bool = False
    #: Raw ref of the list_item node.
    item_ref: str | None = None


class ListPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["list"] = "list"
    items: list[ListItem] = Field(default_factory=list)
    ordered: bool = False
    #: Raw refs of the item nodes, in payload order (for run-anchored lists
    #: this spans several sibling nodes; for group-anchored lists it equals
    #: the group's children).
    item_refs: list[str] = Field(default_factory=list)
    #: True when the block is anchored at a Docling list group node.
    group_anchored: bool = False


class TableCell(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    row: int
    col: int
    row_span: int = 1
    col_span: int = 1
    column_header: bool = False
    row_header: bool = False


class TablePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["table"] = "table"
    rows: int
    cols: int
    cells: list[TableCell] = Field(default_factory=list)
    #: First grid row is a header row (Readeva's ``columnHeader`` flag).
    column_header: bool = False


class ImagePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["image"] = "image"
    #: Legal URIs are ``data:`` or ``http(s)://`` (Readeva display contract).
    image_uri: str | None = None
    mime_type: str | None = None
    #: Placeholder for future visual enrichment (not used in slice #1).
    description: str | None = None


class FurniturePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["furniture"] = "furniture"
    text: str
    #: Original sub-role, e.g. "page_header" / "page_footer" / "page_number".
    sub_role: str


BlockPayload = Annotated[
    HeadingPayload
    | ParagraphPayload
    | ListPayload
    | TablePayload
    | ImagePayload
    | FurniturePayload,
    Field(discriminator="kind"),
]


class IRBlock(BaseModel):
    """One reader-visible semantic block of the page."""

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: BlockKind
    order: int | None = None
    furniture_order: int | None = None
    payload: BlockPayload
    #: Block id of the table/image this block captions, when known.
    caption_of: str | None = None
    #: Raw ref of the Docling group/section container the block lives in.
    group_id: str | None = None
    provenance: list[ProvEntry] = Field(default_factory=list)
    raw_anchor: RawAnchor | None = None

    @property
    def is_furniture(self) -> bool:
        return self.kind == "furniture"


class PageIR(BaseModel):
    """Semantic view of exactly one page.

    ``page_size`` carries the physical page dimensions from the source
    document's ``pages[...].size`` when available; ``None`` means the
    document has no usable physical size metadata (geometry consumers must
    then stay conservative and never approximate page edges from the
    observed content bounding box).
    """

    model_config = ConfigDict(extra="forbid")

    page_no: int | None = None
    page_size: PageSize | None = None
    blocks: list[IRBlock] = Field(default_factory=list)

    def block(self, block_id: str) -> IRBlock | None:
        for block in self.blocks:
            if block.id == block_id:
                return block
        return None

    def body_blocks(self) -> list[IRBlock]:
        """Blocks in reading order (furniture excluded)."""
        return [b for b in self.blocks if not b.is_furniture]

    def furniture_blocks(self) -> list[IRBlock]:
        return [b for b in self.blocks if b.is_furniture]

    @field_validator("blocks")
    @classmethod
    def _kinds_match_payloads(cls, value: list[IRBlock]) -> list[IRBlock]:
        for block in value:
            if block.payload.kind != block.kind:
                msg = (
                    f"block {block.id!r}: kind {block.kind!r} != "
                    f"payload kind {block.payload.kind!r}"
                )
                raise ValueError(msg)
        return value
