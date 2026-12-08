"""Compile the human reference tree into a gold ``PageIR``.

The staged-verification archive stores the human-confirmed semantic target
per page as a *reference tree* (``data/annotations/r8/reference/pNNN.json``)::

    {"id": "root", "type": "page", "children": [
       {"id": "root.0", "type": "body", "children": [
          {"type": "title", "text": "Hot Beverages",
           "source_refs": [{"parser_item_id": "p79::#/texts/0",
                            "docling_label": "section_header", ...}]},
          {"type": "section_header", "text": "Coffee", "children": [
             {"type": "picture", "source_refs": [{"parser_item_id":
                                                  "p79::#/pictures/4"}, ...],
              "children": [{"type": "text", "text": "Milk in milk jug",
                            "source_refs": [p79::#/texts/20, p79::#/texts/21]},
                           {"type": "marker", ...}, {"type": "caption", ...}]},
             {"type": "list", "children": [{"type": "list_item", ...}]}]},
          ...]},
       {"id": "root.1", "type": "furniture", "children": [...]}]}

The compiler deterministically maps reference nodes onto reader-visible
``PageIR`` blocks (documented mapping, no guessing):

- ``title`` / ``section_header``  → heading blocks (level 1 / 2 unless the
  reference carries an explicit integer ``level``);
- ``text``                        → paragraph block;
- ``list`` (+ nested ``list``)    → one list block; ``list_item`` children
  flatten into it, nested lists deepen ``item.level`` by one per nesting;
  ``ordered`` / ``marker`` are restored from the backing source Docling
  nodes (codec semantics: ``enumerated`` / ``marker`` fields), falling back
  to ``False`` / ``None`` when the item cannot be resolved;
- ``picture`` / ``chart``         → image block (URI/mimetype resolved from
  the backing source ``#/pictures/N`` node when present);
- ``caption``                     → paragraph block with ``caption_of``
  pointing at the enclosing picture/chart/table block;
- ``table``                       → table block (grid copied from the source
  ``#/tables/N`` payload via the codec's own decoder);
- ``marker`` inside a picture/chart → picture-internal numbering annotation:
  *not* a reader-visible block, counted and reported in the compile notes;
- furniture ``page_header`` / ``page_footer`` / ``page_number`` → furniture
  blocks (``sub_role`` from the reference type);
- furniture ``list`` / ``text``   → one furniture block per backing source
  item, in reference order (``sub_role`` from the source node label), since
  the PageIR furniture view is flat.

Provenance is resolved from the frozen source document by ``parser_item_id``
(one :class:`ProvEntry` per resolved source item that carries ``prov``).
Texty blocks (title/section_header/text/caption) bind provenance to the
source item whose ``text`` equals the block text (first match), falling back
to the node's first ``source_ref`` — merged texts therefore anchor at their
first fragment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from refolio.core.docling_codec import decode_page
from refolio.core.page_ir import (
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
    TablePayload,
)
from refolio.eval.errors import ArchiveImportError

_TEXTY_TYPES = ("title", "section_header", "text", "caption")
_HEADING_TYPES = {"title": 1, "section_header": 2}
_CONTAINER_PREFIX = {"texts": "t", "tables": "tb", "pictures": "p", "groups": "g"}


@dataclass
class GoldCompileNotes:
    """Deterministic compile metadata (goes into the case notes)."""

    omitted_markers: int = 0
    unresolved_source_refs: int = 0
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        parts = []
        if self.omitted_markers:
            parts.append(f"{self.omitted_markers} picture-internal marker(s) omitted")
        if self.unresolved_source_refs:
            parts.append(f"{self.unresolved_source_refs} unresolved source ref(s)")
        parts.extend(self.warnings)
        return "; ".join(parts) if parts else "clean"


def _strip_snapshot_prefix(parser_item_id: str) -> str:
    """``p79::#/texts/20`` -> ``#/texts/20`` (the snapshot prefix is page-
    scoped and carries no addressing information)."""
    if "::" in parser_item_id:
        return parser_item_id.split("::", 1)[1]
    return parser_item_id


def _parse_node_ref(ref: str) -> tuple[str, int]:
    """``#/texts/20`` -> ``("texts", 20)``; raises on malformed refs."""
    if not ref.startswith("#/"):
        raise ArchiveImportError(f"malformed source ref {ref!r}")
    parts = ref[2:].split("/")
    if len(parts) != 2 or not parts[1].isdigit():
        raise ArchiveImportError(f"malformed source ref {ref!r}")
    return parts[0], int(parts[1])


class _SourceIndex:
    """Lookup over the frozen source document by node ref."""

    def __init__(self, source_doc: dict[str, Any]) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}
        for container in ("texts", "tables", "pictures", "groups"):
            for node in source_doc.get(container) or []:
                if isinstance(node, dict) and isinstance(node.get("self_ref"), str):
                    self.nodes[node["self_ref"]] = node
        self.page_no: int = 1
        pages = source_doc.get("pages")
        if isinstance(pages, dict) and pages:
            try:
                self.page_no = int(next(iter(pages.keys())))
            except (ValueError, StopIteration):
                self.page_no = 1

    def node(self, parser_item_id: str) -> dict[str, Any] | None:
        return self.nodes.get(_strip_snapshot_prefix(parser_item_id))


class _GoldBuilder:
    """Emit gold blocks from a reference tree (deterministic ids)."""

    def __init__(self, source_doc: dict[str, Any]) -> None:
        self.source = _SourceIndex(source_doc)
        self.blocks: list[IRBlock] = []
        self._body_order = 0
        self._furniture_order = 0
        self._id_counts: dict[str, int] = {}
        self.notes = GoldCompileNotes()
        # table payloads copied from the codec's own decode of the source
        self._source_tables: dict[str, TablePayload] = {}
        self._source_pictures: dict[str, ImagePayload] = {}
        source_ir = decode_page(source_doc)
        for block in source_ir.blocks:
            anchor = block.raw_anchor.self_ref if block.raw_anchor else None
            if anchor is None:
                continue
            if block.kind == "table" and isinstance(block.payload, TablePayload):
                self._source_tables[anchor] = block.payload
            elif block.kind == "image" and isinstance(block.payload, ImagePayload):
                self._source_pictures[anchor] = block.payload

    # -- helpers -------------------------------------------------------
    def _allocate_id(self, ref: str | None) -> str:
        base = "x0"
        if ref:
            try:
                container, key = _parse_node_ref(_strip_snapshot_prefix(ref))
                base = f"{_CONTAINER_PREFIX.get(container, container[:2])}{key}"
            except ArchiveImportError:
                base = "x0"
        count = self._id_counts.get(base, 0)
        self._id_counts[base] = count + 1
        return base if count == 0 else f"{base}#{count}"

    def _provenance(self, ref_items: list[dict[str, Any]]) -> list[ProvEntry]:
        entries: list[ProvEntry] = []
        for item in ref_items:
            node = item.get("node")
            if node is None:
                continue
            prov = node.get("prov") or []
            for entry in prov:
                if not isinstance(entry, dict):
                    continue
                bbox_raw = entry.get("bbox") or {}
                if not isinstance(bbox_raw, dict):
                    continue
                entries.append(
                    ProvEntry(
                        bbox=BBox(
                            l=float(bbox_raw.get("l", 0.0)),
                            t=float(bbox_raw.get("t", 0.0)),
                            r=float(bbox_raw.get("r", 0.0)),
                            b=float(bbox_raw.get("b", 0.0)),
                        ),
                        coord_origin=bbox_raw.get("coord_origin"),
                        page_no=int(entry.get("page_no", self.source.page_no)),
                        charspan=entry.get("charspan"),
                        source_refs=[node.get("self_ref", "")],
                    )
                )
        return entries

    def _resolved_items(self, source_refs: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        """Resolve ``source_refs`` entries into ``{"ref", "node"}`` pairs."""
        resolved: list[dict[str, Any]] = []
        for item in source_refs or []:
            if not isinstance(item, dict):
                continue
            ref = item.get("parser_item_id")
            if not isinstance(ref, str):
                continue
            node = self.source.node(ref)
            if node is None:
                self.notes.unresolved_source_refs += 1
                continue
            resolved.append({"ref": _strip_snapshot_prefix(ref), "node": node})
        return resolved

    def _anchor(self, resolved: list[dict[str, Any]]) -> RawAnchor | None:
        if not resolved:
            return None
        return RawAnchor(self_ref=resolved[0]["ref"], snapshot_id="source", parent_ref=None)

    def _texty_refs(
        self, node: dict[str, Any], resolved: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Provenance refs of a texty node: the item whose source ``text``
        equals the block text, else the first resolved ref."""
        text = node.get("text")
        if isinstance(text, str) and text:
            for item in resolved:
                if item["node"].get("text") == text:
                    return [item]
        return resolved[:1]

    def _emit(self, block: IRBlock, *, furniture: bool) -> IRBlock:
        self.blocks.append(block)
        if furniture:
            block.furniture_order = self._furniture_order
            self._furniture_order += 1
        else:
            block.order = self._body_order
            self._body_order += 1
        return block

    # -- emission ------------------------------------------------------
    def _emit_texty(
        self, node: dict[str, Any], *, parent_block_id: str | None, furniture: bool
    ) -> None:
        node_type = node.get("type")
        text = node.get("text") or ""
        resolved = self._resolved_items(node.get("source_refs"))
        if node_type == "caption" and parent_block_id is None:
            self.notes.warnings.append("caption without an owning block")
        payload: HeadingPayload | ParagraphPayload
        if node_type in _HEADING_TYPES:
            level = node.get("level")
            default_level = _HEADING_TYPES[node_type]
            level_int = int(level) if isinstance(level, int) and level >= 1 else default_level
            payload = HeadingPayload(text=str(text), level=level_int)
        else:
            payload = ParagraphPayload(text=str(text))
        block = IRBlock(
            id=self._allocate_id(resolved[0]["ref"] if resolved else None),
            kind="heading" if node_type in _HEADING_TYPES else "paragraph",
            payload=payload,
            caption_of=parent_block_id,
            provenance=self._provenance(self._texty_refs(node, resolved)),
            raw_anchor=self._anchor(resolved),
        )
        self._emit(block, furniture=furniture)

    def _source_item_flags(self, resolved: list[dict[str, Any]]) -> tuple[bool, str | None]:
        """Restore ``(ordered, marker)`` from the backing source Docling node
        (same semantics as the codec's ``_list_item``). Unresolvable items
        fall back to ``(False, None)`` instead of guessing."""
        if not resolved:
            return False, None
        node = resolved[0]["node"]
        ordered = node.get("enumerated") is True
        marker = node.get("marker")
        return ordered, (marker if isinstance(marker, str) else None)

    def _emit_list(self, node: dict[str, Any], *, furniture: bool, level: int) -> None:
        items: list[ListItem] = []
        refs: list[str] = []
        children = [c for c in node.get("children") or [] if isinstance(c, dict)]
        if furniture and not children and node.get("source_refs"):
            # Furniture lists carry their items as source_refs on the list
            # node itself (no list_item children): one furniture block per
            # backing source item, in reference order.
            for item in self._resolved_items(node.get("source_refs")):
                self._emit(
                    IRBlock(
                        id=self._allocate_id(item["ref"]),
                        kind="furniture",
                        payload=FurniturePayload(
                            text=str(item["node"].get("text") or ""),
                            sub_role=str(item["node"].get("label") or "text"),
                        ),
                        provenance=self._provenance([item]),
                        raw_anchor=self._anchor([item]),
                    ),
                    furniture=True,
                )
            return
        for child in children:
            child_type = child.get("type")
            if child_type == "list_item":
                child_refs = self._resolved_items(child.get("source_refs"))
                if child_refs:
                    refs.append(child_refs[0]["ref"])
                    if furniture:
                        # The PageIR furniture view is flat: every furniture
                        # list item becomes its own furniture block.
                        self._emit(
                            IRBlock(
                                id=self._allocate_id(child_refs[0]["ref"]),
                                kind="furniture",
                                payload=FurniturePayload(
                                    text=str(child.get("text") or ""),
                                    sub_role=str(child_refs[0]["node"].get("label") or "text"),
                                ),
                                provenance=self._provenance(child_refs[:1]),
                                raw_anchor=self._anchor(child_refs[:1]),
                            ),
                            furniture=True,
                        )
                        continue
                    ordered, marker = self._source_item_flags(child_refs)
                    items.append(
                        ListItem(
                            text=str(child.get("text") or ""),
                            level=level,
                            marker=marker,
                            ordered=ordered,
                            item_ref=child_refs[0]["ref"],
                        )
                    )
                elif not furniture:
                    items.append(
                        ListItem(
                            text=str(child.get("text") or ""),
                            level=level,
                            marker=None,
                            ordered=False,
                            item_ref=None,
                        )
                    )
            elif child_type == "list":
                # nested list: same block, deeper items
                for nested in child.get("children") or []:
                    if nested.get("type") == "list_item":
                        nested_refs = self._resolved_items(nested.get("source_refs"))
                        if nested_refs:
                            refs.append(nested_refs[0]["ref"])
                        ordered, marker = self._source_item_flags(nested_refs)
                        items.append(
                            ListItem(
                                text=str(nested.get("text") or ""),
                                level=level + 1,
                                marker=marker,
                                ordered=ordered,
                                item_ref=nested_refs[0]["ref"] if nested_refs else None,
                            )
                        )
        if furniture:
            return
        first_ref = refs[0] if refs else None
        block = IRBlock(
            id=self._allocate_id(first_ref),
            kind="list",
            payload=ListPayload(
                items=items,
                # block-level ordered flag follows the first item (the codec
                # derives it the same way from the shared pendingList).
                ordered=items[0].ordered if items else False,
                item_refs=refs,
                group_anchored=False,
            ),
            provenance=self._provenance(
                [{"node": self.source.nodes[r]} for r in refs if r in self.source.nodes]
            ),
            raw_anchor=RawAnchor(self_ref=first_ref, snapshot_id="source", parent_ref=None)
            if first_ref
            else None,
        )
        self._emit(block, furniture=False)

    def _emit_visual(self, node: dict[str, Any], *, is_chart: bool) -> None:
        resolved = self._resolved_items(node.get("source_refs"))
        primary = next(
            (r for r in resolved if r["ref"].startswith("#/pictures/")),
            resolved[0] if resolved else None,
        )
        image_payload = ImagePayload()
        if primary is not None:
            cached = self._source_pictures.get(primary["ref"])
            if cached is not None:
                image_payload = cached.model_copy(deep=True)
        block = IRBlock(
            id=self._allocate_id(primary["ref"] if primary else None),
            kind="image",
            payload=image_payload,
            provenance=self._provenance([primary] if primary else []),
            raw_anchor=self._anchor([primary] if primary else []),
        )
        self._emit(block, furniture=False)
        # children: text -> paragraphs, caption -> caption paragraph bound to
        # this image block, marker -> picture-internal annotation (omitted).
        for child in node.get("children") or []:
            child_type = child.get("type")
            if child_type in _TEXTY_TYPES:
                self._emit_texty(child, parent_block_id=block.id, furniture=False)
            elif child_type == "marker":
                self.notes.omitted_markers += 1
            elif child_type in ("picture", "chart", "table"):
                self.notes.warnings.append(f"nested {child_type} inside a visual node")

    def _emit_table(self, node: dict[str, Any]) -> None:
        resolved = self._resolved_items(node.get("source_refs"))
        primary = next(
            (r for r in resolved if r["ref"].startswith("#/tables/")),
            resolved[0] if resolved else None,
        )
        payload = TablePayload(rows=0, cols=0)
        if primary is not None:
            cached = self._source_tables.get(primary["ref"])
            if cached is not None:
                payload = cached.model_copy(deep=True)
            else:
                self.notes.warnings.append(
                    f"table payload not found in source for {primary['ref']}"
                )
        block = IRBlock(
            id=self._allocate_id(primary["ref"] if primary else None),
            kind="table",
            payload=payload,
            provenance=self._provenance([primary] if primary else []),
            raw_anchor=self._anchor([primary] if primary else []),
        )
        self._emit(block, furniture=False)
        for child in node.get("children") or []:
            if child.get("type") in _TEXTY_TYPES:
                self._emit_texty(child, parent_block_id=block.id, furniture=False)

    def _emit_furniture_node(self, node: dict[str, Any]) -> None:
        node_type = node.get("type")
        if node_type == "list":
            self._emit_list(node, furniture=True, level=0)
            return
        if node_type in ("text", "page_header", "page_footer", "page_number"):
            resolved = self._resolved_items(node.get("source_refs"))
            sub_role = node_type
            if node_type == "text" and resolved:
                sub_role = str(resolved[0]["node"].get("label") or "text")
            text = str(node.get("text") or "")
            if node_type == "text":
                text = str(resolved[0]["node"].get("text") or "") if resolved else text
            block = IRBlock(
                id=self._allocate_id(resolved[0]["ref"] if resolved else None),
                kind="furniture",
                payload=FurniturePayload(text=text, sub_role=sub_role),
                provenance=self._provenance(resolved[:1]),
                raw_anchor=self._anchor(resolved[:1]),
            )
            self._emit(block, furniture=True)
            return
        if node_type in ("picture", "chart", "table", "marker", "caption"):
            self.notes.warnings.append(
                f"unexpected {node_type} node in the furniture tree (skipped)"
            )

    # -- walk ----------------------------------------------------------
    def walk(self, reference_tree: dict[str, Any]) -> None:
        if reference_tree.get("type") != "page":
            raise ArchiveImportError(
                f"reference root must be a 'page' node, got {reference_tree.get('type')!r}"
            )
        body_seen = False
        furniture_seen = False
        for container in reference_tree.get("children") or []:
            container_type = container.get("type")
            if container_type == "body":
                body_seen = True
                for child in container.get("children") or []:
                    self._walk_body(child)
            elif container_type == "furniture":
                furniture_seen = True
                for child in container.get("children") or []:
                    self._emit_furniture_node(child)
            elif container_type in ("list",):
                self.notes.warnings.append(f"unexpected top-level {container_type} container")
        if not body_seen:
            raise ArchiveImportError("reference tree has no body container")
        del furniture_seen

    def _walk_body(self, node: dict[str, Any]) -> None:
        node_type = node.get("type")
        if node_type in _HEADING_TYPES:
            self._emit_texty(node, parent_block_id=None, furniture=False)
            # Headings are containers in the reference model: their content
            # (pictures / lists / texts) follows as reader-visible blocks.
            for child in node.get("children") or []:
                self._walk_body(child)
        elif node_type == "text":
            self._emit_texty(node, parent_block_id=None, furniture=False)
            for child in node.get("children") or []:
                self._walk_body(child)
        elif node_type in ("picture", "chart"):
            self._emit_visual(node, is_chart=node_type == "chart")
        elif node_type == "table":
            self._emit_table(node)
        elif node_type == "list":
            self._emit_list(node, furniture=False, level=0)
        elif node_type == "caption":
            self.notes.warnings.append("body-level caption without an owning block")
            self._emit_texty(node, parent_block_id=None, furniture=False)
        elif node_type == "marker":
            self.notes.omitted_markers += 1
        else:
            self.notes.warnings.append(f"unknown body node type {node_type!r} (skipped)")


def compile_gold_page_ir(reference_tree: dict[str, Any], source_doc: dict[str, Any]) -> PageIR:
    """Compile one reference tree + its frozen source document into gold.

    Raises :class:`ArchiveImportError` on structural mismatches; compile
    annotations (omitted markers, unresolved refs) surface via
    :func:`compile_gold_page_ir_with_notes`.
    """
    page_ir, _notes = compile_gold_page_ir_with_notes(reference_tree, source_doc)
    return page_ir


def compile_gold_page_ir_with_notes(
    reference_tree: dict[str, Any], source_doc: dict[str, Any]
) -> tuple[PageIR, GoldCompileNotes]:
    """Compile with the deterministic compile notes (importer uses this)."""
    builder = _GoldBuilder(source_doc)
    builder.walk(reference_tree)
    page_no: int | None = builder.source.page_no
    return PageIR(page_no=page_no, blocks=builder.blocks), builder.notes


__all__ = [
    "GoldCompileNotes",
    "compile_gold_page_ir",
    "compile_gold_page_ir_with_notes",
]
