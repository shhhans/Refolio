"""Python mirror of Readeva's ``server/docling.js`` ``normalizeDoclingDocument``.

This is the consumption contract under test: whatever Refolio encodes must
produce exactly these reader-visible blocks when run through the same
normalization logic Readeva uses in production. Kept deliberately faithful
to the JavaScript (same label sets, same list merging, same fallbacks).
"""

from __future__ import annotations

import re
from typing import Any

PARAGRAPH_LABELS = {
    "paragraph",
    "text",
    "caption",
    "footnote",
    "code",
    "formula",
    "key_value_item",
    "form_item",
    "checkbox_selected",
    "checkbox_unselected",
    "section_header_content",
}

SKIP_LABELS = {"page_header", "page_footer", "page_number"}


def normalize_bbox(prov: Any, fallback_page_no: int) -> dict[str, Any] | None:
    first = prov[0] if isinstance(prov, list) and prov else None
    bbox = first.get("bbox") if isinstance(first, dict) else None
    if not isinstance(bbox, dict) or not bbox:
        return None
    origin = bbox.get("coord_origin")
    return {
        "l": bbox.get("l"),
        "t": bbox.get("t"),
        "r": bbox.get("r"),
        "b": bbox.get("b"),
        "coordOrigin": origin if isinstance(origin, str) else None,
        "pageNo": fallback_page_no,
    }


def _cell_text(cell: Any, table_cells: list[Any]) -> str:
    if not isinstance(cell, dict):
        return ""
    ref = cell.get("$ref")
    if isinstance(ref, str):
        match = re.search(r"table_cells/(\d+)$", ref)
        if not match:
            return ""
        index = int(match.group(1))
        if not 0 <= index < len(table_cells):
            return ""
        cell = table_cells[index]
    text = cell.get("text")
    return text if isinstance(text, str) else ""


def normalize_table(item: dict[str, Any], page_no: int) -> dict[str, Any]:
    data = item.get("data") or {}
    table_cells = data.get("table_cells") or []
    grid = data.get("grid") if isinstance(data.get("grid"), list) else []
    rows: list[list[str]] = []
    for row in grid:
        if isinstance(row, list):
            rows.append([_cell_text(cell, table_cells) for cell in row])
    if not rows and table_cells:
        for cell in table_cells:
            if not isinstance(cell, dict):
                continue
            r = cell.get("start_row_offset_idx") or 0
            while len(rows) <= r:
                rows.append([])
            c = cell.get("start_col_offset_idx") or 0
            rows[r][c] = _cell_text(cell, table_cells)
        for i in range(len(rows)):
            while len(rows[i]) < 1:
                rows[i].append("")
    first_row_cells = grid[0] if grid and isinstance(grid[0], list) else []
    column_header = (
        len(first_row_cells) > 0
        and all(
            isinstance(c, dict)
            and "$ref" not in c
            and c.get("column_header") is True
            for c in first_row_cells
        )
    )
    return {
        "kind": "table",
        "rows": rows,
        "columnHeader": column_header,
        "bbox": normalize_bbox(item.get("prov"), page_no),
    }


def normalize_image(item: dict[str, Any], page_no: int) -> dict[str, Any]:
    image = item.get("image") or {}
    uri_value: Any = image.get("uri") if isinstance(image, dict) else None
    raw_uri = uri_value if isinstance(uri_value, str) else ""
    legal = raw_uri.startswith("data:") or re.match(r"^https?://", raw_uri, re.IGNORECASE)
    uri = raw_uri if legal else ""
    block: dict[str, Any] = {
        "kind": "image",
        "bbox": normalize_bbox(item.get("prov"), page_no),
    }
    if uri:
        block["image"] = {"uri": uri, "mimeType": image.get("mimetype") if isinstance(image, dict) else None}
    return block


def normalize_docling_document(doc: dict[str, Any], page_no: int = 1) -> dict[str, Any]:
    """Faithful port of Readeva's normalizeDoclingDocument(doc, {pageNo})."""
    if not isinstance(doc, dict):
        raise ValueError("docling result has no document body")
    raw_texts = doc.get("texts")
    texts: list[Any] = raw_texts if isinstance(raw_texts, list) else []
    raw_tables = doc.get("tables")
    tables: list[Any] = raw_tables if isinstance(raw_tables, list) else []
    raw_pictures = doc.get("pictures")
    pictures: list[Any] = raw_pictures if isinstance(raw_pictures, list) else []
    raw_groups = doc.get("groups")
    groups: list[Any] = raw_groups if isinstance(raw_groups, list) else []

    def by_ref(ref: Any) -> dict[str, Any] | None:
        if not isinstance(ref, str) or not ref.startswith("#/"):
            return None
        path = ref[2:].split("/")
        kind, index_raw = path[0], path[1] if len(path) > 1 else ""
        try:
            index = int(index_raw)
        except ValueError:
            return None
        container = {"texts": texts, "tables": tables, "pictures": pictures, "groups": groups}.get(kind)
        if container is None or not 0 <= index < len(container):
            return None
        item = container[index]
        return item if isinstance(item, dict) else None

    def to_text_block(item: dict[str, Any]) -> dict[str, Any]:
        text = item.get("text") if isinstance(item.get("text"), str) else ""
        label = item.get("label")
        bbox = normalize_bbox(item.get("prov"), page_no)
        if label == "title":
            return {"kind": "heading", "level": 1, "text": text, "bbox": bbox}
        if label == "section_header":
            return {"kind": "heading", "level": 2, "text": text, "bbox": bbox}
        return {"kind": "paragraph", "text": text, "bbox": bbox}

    blocks: list[dict[str, Any]] = []
    pending_list: dict[str, Any] | None = None

    def flush_list() -> None:
        nonlocal pending_list
        if pending_list is not None:
            blocks.append(pending_list)
            pending_list = None

    def push_list_item(item: dict[str, Any]) -> None:
        nonlocal pending_list
        ordered = item.get("enumerated") is True
        if pending_list is None or pending_list.get("ordered") != ordered:
            flush_list()
            pending_list = {"kind": "list", "ordered": ordered, "items": [], "bbox": None}
        if pending_list.get("bbox") is None:
            pending_list["bbox"] = normalize_bbox(item.get("prov"), page_no)
        text = item.get("text")
        pending_list["items"].append(text if isinstance(text, str) else "")

    def walk_children(children: Any) -> None:
        if children is None:
            return
        for child in children:
            item = by_ref(child.get("$ref")) if isinstance(child, dict) and child.get("$ref") else child
            if not isinstance(item, dict):
                continue
            if item.get("content_layer") == "furniture":
                continue
            label = item.get("label")
            if label in SKIP_LABELS:
                continue
            if label == "list_item":
                push_list_item(item)
                continue
            if label in ("list", "section", "group"):
                walk_children(item.get("children"))
                continue
            flush_list()
            if label == "table":
                blocks.append(normalize_table(item, page_no))
            elif label == "picture":
                blocks.append(normalize_image(item, page_no))
            elif label in PARAGRAPH_LABELS or isinstance(item.get("text"), str):
                blocks.append(to_text_block(item))

    body_children = (doc.get("body") or {}).get("children") if isinstance(doc.get("body"), dict) else None
    if isinstance(body_children, list) and body_children:
        walk_children(body_children)
    else:
        for item in [*texts, *tables, *pictures]:
            if not isinstance(item, dict):
                continue
            if item.get("content_layer") == "furniture" or item.get("label") in SKIP_LABELS:
                continue
            if item.get("label") == "list_item":
                push_list_item(item)
            elif item.get("label") == "table":
                flush_list()
                blocks.append(normalize_table(item, page_no))
            elif item.get("label") == "picture":
                flush_list()
                blocks.append(normalize_image(item, page_no))
            else:
                flush_list()
                blocks.append(to_text_block(item))
    flush_list()

    out_blocks = []
    for index, block in enumerate(blocks):
        entry = {"id": f"b{index}", "order": index, **block}
        entry["bbox"] = entry.get("bbox")
        out_blocks.append(entry)
    import hashlib
    import json as _json

    parse_id = hashlib.sha256(_json.dumps(out_blocks).encode("utf-8")).hexdigest()
    return {"blocks": out_blocks, "parseId": parse_id}
