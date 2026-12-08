"""DoclingDocument <-> PageIR bidirectional codec.

Decode (:func:`decode_page`) walks the raw document trees and derives the
reader-visible :class:`~refolio.core.page_ir.PageIR`. Encode
(:func:`encode_page`) re-serializes the *raw working document* (the
transaction's mutated deep copy) back into a clean, re-indexed
DoclingDocument.

Design notes
------------
- The raw dict is the single source of truth. Patches mutate it; the PageIR
  is a pure deterministic view. Encode therefore never regenerates content
  from payloads: untouched nodes pass through byte-for-byte, and identity
  linkage (``self_ref`` / ``parent`` / ``children`` / ``captions`` / grid
  cell refs) is rewritten only where re-indexing demands it.
- For an untouched document the emission order equals the original array
  order, so ``encode_page(decode_page(doc), doc)`` is deep-equal to ``doc``
  (no round-trip loss at all).
- Encode refuses a stale PageIR: it re-decodes the working document and
  requires the result to equal the supplied view.
- Compatibility contract (Readeva ``server/docling.js``): body/furniture
  trees stay separated; standard labels (``title``/``section_header``,
  ``text``/``paragraph``/``caption``/``footnote``, ``list_item`` + list
  groups, ``table`` + ``table_cells``/grid, ``picture``) are preserved;
  ``prov[0].bbox`` with ``coord_origin`` is kept verbatim; image resources
  keep legal ``data:`` / ``http(s)://`` URIs.

Single-page boundary (slice #1): exactly one page; the four Readeva-visible
containers (``texts`` / ``tables`` / ``pictures`` / ``groups``) only. Any
wider document fails with a typed ``UnsupportedDocumentError`` instead of
being silently mis-decoded.
"""

from __future__ import annotations

import copy
from typing import Any

from refolio.core.docling_document import ITEM_CONTAINERS, REF_KEY, NodeStore
from refolio.core.errors import CodecError, StalePageIRError
from refolio.core.page_ir import (
    FURNITURE_LABELS,
    BBox,
    FurniturePayload,
    HeadingPayload,
    ImagePayload,
    IRBlock,
    ListItem,
    ListPayload,
    PageIR,
    ParagraphPayload,
    ProvEntry,
    RawAnchor,
    TableCell,
    TablePayload,
)
from refolio.core.refs import (
    is_ref,
    node_ref,
    parse_node_ref,
    ref_head,
    ref_tail,
    rewrite_refs_in,
)

# Unknown labels fall into paragraph blocks; they are never dropped, they
# surface as paragraphs and their raw node passes through untouched.
_LIST_GROUP_LABELS = ("list",)
_TRANSPARENT_GROUP_LABELS = ("group", "section")


def block_id_from_ref(ref: str) -> str:
    """Deterministic block id from a node ref: ``#/texts/4`` -> ``t4``."""
    container, key = parse_node_ref(ref)
    prefix = {
        "texts": "t",
        "tables": "tb",
        "pictures": "p",
        "groups": "g",
    }.get(container, container[:2])
    return f"{prefix}{key}"


def is_furniture_node(node: dict[str, Any]) -> bool:
    if node.get("content_layer") == "furniture":
        return True
    return node.get("label") in FURNITURE_LABELS


def is_list_group_node(node: dict[str, Any]) -> bool:
    return node.get("label") in _LIST_GROUP_LABELS or node.get("name") in _LIST_GROUP_LABELS


# ----------------------------------------------------------------------
# decode
# ----------------------------------------------------------------------
def decode_page(source: dict[str, Any] | NodeStore) -> PageIR:
    """Decode a single-page DoclingDocument into its PageIR view."""
    store = source if isinstance(source, NodeStore) else NodeStore(source)
    decoder = _Decoder(store)
    decoder.walk()
    decoder.link_captions_arrays()
    return PageIR(page_no=store.page_no(), blocks=decoder.blocks)


class _Decoder:
    def __init__(self, store: NodeStore) -> None:
        self.store = store
        self.blocks: list[IRBlock] = []
        self._body_order = 0
        self._furniture_order = 0

    # -- helpers -------------------------------------------------------
    def _provenance_of(self, node: dict[str, Any]) -> list[ProvEntry]:
        entries: list[ProvEntry] = []
        raw_prov = node.get("prov") or []
        if not isinstance(raw_prov, list):
            return entries
        ref = node.get("self_ref", "")
        for entry in raw_prov:
            if not isinstance(entry, dict):
                continue
            bbox_raw = entry.get("bbox") or {}
            entries.append(
                ProvEntry(
                    bbox=BBox(
                        l=float(bbox_raw.get("l", 0.0)),
                        t=float(bbox_raw.get("t", 0.0)),
                        r=float(bbox_raw.get("r", 0.0)),
                        b=float(bbox_raw.get("b", 0.0)),
                    ),
                    coord_origin=bbox_raw.get("coord_origin"),
                    page_no=int(entry.get("page_no", self.store.page_no())),
                    charspan=entry.get("charspan"),
                    source_refs=[ref] if ref else [],
                )
            )
        return entries

    def _anchor(self, ref: str) -> RawAnchor:
        return RawAnchor(
            self_ref=ref,
            snapshot_id="source",
            parent_ref=self.store.parent_ref(ref),
        )

    def _add_block(self, block: IRBlock) -> IRBlock:
        self.blocks.append(block)
        if block.kind == "furniture":
            block.furniture_order = self._furniture_order
            self._furniture_order += 1
        else:
            block.order = self._body_order
            self._body_order += 1
        return block

    def _furniture_block(self, ref: str) -> IRBlock:
        node = self.store.node(ref)
        label = node.get("label") or "unspecified"
        return self._add_block(
            IRBlock(
                id=block_id_from_ref(ref),
                kind="furniture",
                order=None,
                payload=FurniturePayload(text=node.get("text") or "", sub_role=label),
                provenance=self._provenance_of(node),
                raw_anchor=self._anchor(ref),
            )
        )

    # -- body walk -----------------------------------------------------
    def walk(self) -> None:
        self._walk_body("#/body", group_ref=None)
        for ref in self.store.children("#/furniture"):
            self._emit_furniture_subtree(ref)

    def _emit_furniture_subtree(self, ref: str) -> None:
        self._furniture_block(ref)
        for child in self.store.children(ref):
            self._emit_furniture_subtree(child)

    def _walk_body(self, parent_ref: str, group_ref: str | None) -> None:
        """Route the children of one tree level, buffering list_item runs."""
        run: list[str] = []

        def flush_run() -> None:
            if run:
                self._emit_run_list(list(run), parent_ref, group_ref)
                run.clear()

        for ref in self.store.children(parent_ref):
            node = self.store.node(ref)
            if is_furniture_node(node):
                flush_run()
                self._furniture_block(ref)
                continue
            label = node.get("label")
            if label == "list_item":
                run.append(ref)
                continue
            flush_run()
            if is_list_group_node(node):
                self._emit_group_list(ref, group_ref)
            elif label == "table":
                self._emit_table(ref, group_ref)
            elif label == "picture":
                self._emit_picture(ref, group_ref)
            elif label == "title":
                self._emit_heading(ref, group_ref, default_level=1)
            elif label == "section_header":
                self._emit_heading(ref, group_ref, default_level=2)
            elif self._is_transparent_container(ref, node):
                # group/section containers recurse transparently; blocks
                # inside keep a group_id pointing at this container.
                self._walk_body(ref, group_ref=ref)
            else:
                self._emit_paragraph_like(ref, group_ref)
        flush_run()

    def _is_transparent_container(self, ref: str, node: dict[str, Any]) -> bool:
        if self.store.container_of(ref) == "groups":
            return True
        return node.get("label") in _TRANSPARENT_GROUP_LABELS or node.get("name") in (
            "group",
            "section",
        )

    def _emit_heading(self, ref: str, group_ref: str | None, *, default_level: int) -> None:
        node = self.store.node(ref)
        level = node.get("level")
        level_int = int(level) if isinstance(level, int) and level >= 1 else default_level
        self._add_block(
            IRBlock(
                id=block_id_from_ref(ref),
                kind="heading",
                payload=HeadingPayload(text=node.get("text") or "", level=level_int),
                group_id=group_ref,
                provenance=self._provenance_of(node),
                raw_anchor=self._anchor(ref),
            )
        )

    def _emit_paragraph_like(self, ref: str, group_ref: str | None) -> IRBlock:
        node = self.store.node(ref)
        return self._add_block(
            IRBlock(
                id=block_id_from_ref(ref),
                kind="paragraph",
                payload=ParagraphPayload(text=node.get("text") or ""),
                group_id=group_ref,
                provenance=self._provenance_of(node),
                raw_anchor=self._anchor(ref),
            )
        )

    def _emit_run_list(self, item_refs: list[str], parent_ref: str, group_ref: str | None) -> None:
        """A run of sibling ``list_item`` nodes outside a list group."""
        anchor = item_refs[0]
        first = self.store.node(anchor)
        items = [self._list_item(r) for r in item_refs]
        self._add_block(
            IRBlock(
                id=block_id_from_ref(anchor),
                kind="list",
                payload=ListPayload(
                    items=items,
                    ordered=first.get("enumerated") is True,
                    item_refs=list(item_refs),
                    group_anchored=False,
                ),
                group_id=group_ref,
                provenance=self._provenance_of(first),
                raw_anchor=RawAnchor(self_ref=anchor, snapshot_id="source", parent_ref=parent_ref),
            )
        )

    def _emit_group_list(self, group_ref: str, enclosing_group: str | None) -> None:
        """A Docling list group node: one list block anchored at the group."""
        item_refs: list[str] = []
        others: list[str] = []
        for child in self.store.children(group_ref):
            child_node = self.store.node(child)
            if child_node.get("label") == "list_item" and not is_furniture_node(child_node):
                item_refs.append(child)
            else:
                others.append(child)
        first_item = self.store.node(item_refs[0]) if item_refs else {}
        self._add_block(
            IRBlock(
                id=block_id_from_ref(group_ref),
                kind="list",
                payload=ListPayload(
                    items=[self._list_item(r) for r in item_refs],
                    ordered=first_item.get("enumerated") is True if item_refs else False,
                    item_refs=item_refs,
                    group_anchored=True,
                ),
                group_id=enclosing_group,
                provenance=self._provenance_of(first_item) if item_refs else [],
                raw_anchor=self._anchor(group_ref),
            )
        )
        for ref in others:
            node = self.store.node(ref)
            if is_furniture_node(node):
                self._furniture_block(ref)
            else:
                self._walk_body(ref, group_ref=group_ref)

    def _list_item(self, ref: str) -> ListItem:
        node = self.store.node(ref)
        return ListItem(
            text=node.get("text") or "",
            level=int(node.get("level") or 0),
            marker=node.get("marker"),
            ordered=node.get("enumerated") is True,
            item_ref=ref,
        )

    def _emit_table(self, ref: str, group_ref: str | None) -> None:
        node = self.store.node(ref)
        data = node.get("data") or {}
        grid = data.get("grid") or []
        table_cells = data.get("table_cells") or []
        cells: list[TableCell] = []
        for row_idx, row in enumerate(grid):
            if not isinstance(row, list):
                continue
            for col_idx, cell_wrapper in enumerate(row):
                cell = self._resolve_table_cell(cell_wrapper, node, table_cells)
                if cell is None:
                    continue
                cells.append(
                    TableCell(
                        text=cell.get("text") or "",
                        row=row_idx,
                        col=col_idx,
                        row_span=max(int(cell.get("end_row_offset_idx", row_idx + 1)) - row_idx, 1),
                        col_span=max(
                            int(cell.get("end_col_offset_idx", col_idx + 1)) - col_idx, 1
                        ),
                        column_header=cell.get("column_header") is True,
                        row_header=cell.get("row_header") is True,
                    )
                )
        first_row = grid[0] if grid and isinstance(grid[0], list) else []
        resolved_first = [self._resolve_table_cell(c, node, table_cells) for c in first_row]
        column_header = bool(resolved_first) and all(
            c is not None and c.get("column_header") is True for c in resolved_first
        )
        num_rows = int(data.get("num_rows") or len(grid))
        num_cols = int(
            data.get("num_cols")
            or max((len(r) for r in grid if isinstance(r, list)), default=0)
        )
        block = self._add_block(
            IRBlock(
                id=block_id_from_ref(ref),
                kind="table",
                payload=TablePayload(
                    rows=num_rows, cols=num_cols, cells=cells, column_header=column_header
                ),
                group_id=group_ref,
                provenance=self._provenance_of(node),
                raw_anchor=self._anchor(ref),
            )
        )
        self._emit_inner_captions(ref, block)

    def _resolve_table_cell(
        self,
        wrapper: Any,
        table_node: dict[str, Any],
        table_cells: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        """Resolve a grid cell that may be inline or a ``#/tables/N/data/table_cells/M`` ref."""
        if isinstance(wrapper, dict) and REF_KEY in wrapper:
            ref = wrapper[REF_KEY]
            if not isinstance(ref, str) or not is_ref(ref):
                return None
            if ref_head(ref) != table_node.get("self_ref"):
                return None
            tail = ref_tail(ref)  # "/data/table_cells/M"
            parts = tail.strip("/").split("/")
            if len(parts) != 3 or parts[0] != "data" or parts[1] != "table_cells":
                return None
            idx = int(parts[2])
            if 0 <= idx < len(table_cells):
                return table_cells[idx]
            return None
        if isinstance(wrapper, dict):
            return wrapper
        return None

    def _emit_picture(self, ref: str, group_ref: str | None) -> None:
        node = self.store.node(ref)
        image = node.get("image") or {}
        uri = image.get("uri") if isinstance(image, dict) else None
        block = self._add_block(
            IRBlock(
                id=block_id_from_ref(ref),
                kind="image",
                payload=ImagePayload(
                    image_uri=uri if isinstance(uri, str) else None,
                    mime_type=image.get("mimetype") if isinstance(image, dict) else None,
                ),
                group_id=group_ref,
                provenance=self._provenance_of(node),
                raw_anchor=self._anchor(ref),
            )
        )
        self._emit_inner_captions(ref, block)

    def _emit_inner_captions(self, owner_ref: str, owner_block: IRBlock) -> None:
        """Caption nodes nested under a table/picture become caption blocks.

        Other nested nodes (e.g. OCR text inside a picture region) are *not*
        reader-visible blocks; they stay anchored to their owner and pass
        through encoding untouched.
        """
        for child in self.store.children(owner_ref):
            node = self.store.node(child)
            if node.get("label") == "caption":
                caption_block = self._emit_paragraph_like(child, None)
                caption_block.caption_of = owner_block.id
            # non-caption nested nodes are intentionally not blocks

    def link_captions_arrays(self) -> None:
        """Derive ``caption_of`` from table/picture ``captions`` ref arrays.

        This makes ``bind_caption`` / ``unbind_caption`` visible in the IR
        even when the caption node is a body-level sibling rather than a
        structural child of its target.
        """
        by_anchor = {b.raw_anchor.self_ref if b.raw_anchor else None: b for b in self.blocks}
        for ref, node in self.store.nodes.items():
            if node.get("label") not in ("table", "picture"):
                continue
            for wrapper in node.get("captions") or []:
                if not isinstance(wrapper, dict):
                    continue
                target_ref = wrapper.get(REF_KEY)
                caption_block = by_anchor.get(target_ref)
                if caption_block is not None and caption_block.caption_of is None:
                    caption_block.caption_of = block_id_from_ref(ref)


# ----------------------------------------------------------------------
# encode
# ----------------------------------------------------------------------
def encode_page(page_ir: PageIR, working: dict[str, Any]) -> dict[str, Any]:
    """Re-serialize the raw working document into a clean DoclingDocument.

    ``page_ir`` must be the current view of ``working`` (verified by
    re-decoding). Nodes are emitted in body-then-furniture DFS order and
    re-indexed per container; every ref is rewritten through the resulting
    refmap. Everything the codec does not own (``pages``, ``origin``, custom
    fields, untouched node payloads) passes through unchanged.
    """
    store = NodeStore(working)
    witness = decode_page(store)
    if witness != page_ir:
        raise StalePageIRError(
            "PageIR does not match the working document; re-decode before encoding"
        )

    emission: list[str] = []
    _dfs(store, "#/body", emission)
    _dfs(store, "#/furniture", emission)
    if len(emission) != len(store.nodes):
        raise CodecError("internal: node emission missed nodes (unreachable tree)")

    counters: dict[str, int] = {}
    refmap: dict[str, str] = {}
    for ref in emission:
        container = store.container_of(ref)
        if container is None:
            raise CodecError(f"node {ref!r} is not in any known container")
        idx = counters.get(container, 0)
        counters[container] = idx + 1
        refmap[ref] = node_ref(container, idx)

    out: dict[str, Any] = {
        key: copy.deepcopy(value)
        for key, value in working.items()
        if key not in ITEM_CONTAINERS and key not in ("body", "furniture")
    }
    for container in ITEM_CONTAINERS:
        nodes_out: list[dict[str, Any]] = []
        for ref in emission:
            if store.container_of(ref) != container:
                continue
            node = copy.deepcopy(store.node(ref))
            rewrite_refs_in(node, refmap)
            nodes_out.append(node)
        out[container] = nodes_out
    body_root = copy.deepcopy(working["body"])
    rewrite_refs_in(body_root, refmap)
    out["body"] = body_root
    if "furniture" in working:
        furniture_root = copy.deepcopy(working["furniture"])
        rewrite_refs_in(furniture_root, refmap)
        out["furniture"] = furniture_root
    return out


def _dfs(store: NodeStore, ref: str, out: list[str]) -> None:
    for child in store.children(ref):
        out.append(child)
        _dfs(store, child, out)
