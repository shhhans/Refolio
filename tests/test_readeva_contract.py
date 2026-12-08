"""Readeva ``server/docling.js`` consumption-contract alignment tests.

The Python port in ``tests/readeva_consumer.py`` mirrors the production
normalizer; Refolio's encoded output must flow through it cleanly.
"""

from __future__ import annotations

from typing import Any

from refolio.core.docling_codec import decode_page, encode_page
from refolio.core.patches import Patch
from refolio.core.transaction import apply_patches
from tests.readeva_consumer import normalize_docling_document


def _consumer_blocks(doc: dict[str, Any]) -> list[dict[str, Any]]:
    return normalize_docling_document(doc, page_no=1)["blocks"]


def test_identity_output_is_consumable(minimal_doc: dict[str, Any]) -> None:
    ir = decode_page(minimal_doc)
    output = encode_page(ir, minimal_doc)
    blocks = _consumer_blocks(output)
    kinds = [b["kind"] for b in blocks]
    # furniture (page_header/page_footer) must be skipped by the consumer
    assert kinds == [
        "heading",  # t0 title -> level 1
        "heading",  # t1 section_header -> level 2
        "list",  # g0 group items merged
        "paragraph",  # t4
        "table",  # tb0
        "image",  # p0
        "paragraph",  # t6 (inside transparent group)
    ]
    assert blocks[0] == {
        "id": "b0",
        "order": 0,
        "kind": "heading",
        "level": 1,
        "text": "Quarterly Operations Review",
        "bbox": {
            "l": 72.0,
            "t": 720.0,
            "r": 300.0,
            "b": 700.0,
            "coordOrigin": "BOTTOMLEFT",
            "pageNo": 1,
        },
    }
    lst = blocks[2]
    assert lst["ordered"] is False
    assert lst["items"] == ["Throughput up 12%", "Defect rate stable"]
    assert lst["bbox"] is not None  # first item's bbox

    table = blocks[4]
    assert table["rows"] == [
        ["Region", "Output"],
        ["EMEA", "42%"],
    ]
    # Readeva's header detection is inline-cell-only; the fixture uses $ref
    # cells, so the faithful consumer must see columnHeader=False here.
    assert table["columnHeader"] is False

    image = blocks[5]
    assert image["image"]["uri"] == "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="
    assert image["image"]["mimeType"] == "image/png"


def test_encoded_patch_output_is_consumable(minimal_doc: dict[str, Any]) -> None:
    """Reorder + furniture move + role change: consumer follows the new structure."""
    result = apply_patches(
        minimal_doc,
        [
            Patch(
                id="p1",
                op="reorder",
                payload={
                    "order": ["g0", "t0", "t1", "t4", "tb0", "p0"],
                },
            ),
            Patch(
                id="p2",
                op="set_furniture",
                target_ids=["t4"],
                payload={"furniture": True, "sub_role": "page_footer"},
            ),
            Patch(
                id="p3",
                op="change_role",
                target_ids=["t6"],
                payload={"role": "heading", "level": 3},
            ),
        ],
    )
    assert result.accepted, [c.message for c in result.conflicts]
    assert result.output_doc is not None
    blocks = _consumer_blocks(result.output_doc)
    kinds = [b["kind"] for b in blocks]
    assert kinds == [
        "list",
        "heading",
        "heading",
        "table",
        "image",
        "heading",  # t6 became a section_header (level 3 -> Readeva renders level 2)
    ]
    assert blocks[5]["text"] == "Nested inside a plain group"
    # the moved block no longer appears as body content
    assert all(
        b.get("text") != "Operations stabilized across all regions this quarter." for b in blocks
    )


def test_furniture_labels_are_skipped_by_consumer(minimal_doc: dict[str, Any]) -> None:
    """Page furniture lives in its own tree and never leaks into body blocks."""
    ir = decode_page(minimal_doc)
    output = encode_page(ir, minimal_doc)
    texts = output["texts"]
    header = next(t for t in texts if t["label"] == "page_header")
    assert header["content_layer"] == "furniture"
    blocks = _consumer_blocks(output)
    assert all(b.get("text") != "Monthly Digest" for b in blocks)
    assert all(b.get("text") != "Page 1" for b in blocks)


def test_furniture_tree_stays_separate_from_body(minimal_doc: dict[str, Any]) -> None:
    ir = decode_page(minimal_doc)
    output = encode_page(ir, minimal_doc)
    body_refs = {c["$ref"] for c in output["body"]["children"]}
    furniture_refs = {c["$ref"] for c in output["furniture"]["children"]}
    assert "#/texts/7" in furniture_refs and "#/texts/7" not in body_refs
    assert "#/texts/8" in furniture_refs and "#/texts/8" not in body_refs
    # all body children resolve
    all_refs = {f"#/{container}/{i}" for container in ("texts", "tables", "pictures", "groups") for i in range(len(output[container]))}
    assert body_refs <= all_refs
    assert furniture_refs <= all_refs


def test_inline_grid_cells_also_consumable() -> None:
    """A table whose grid carries inline cells (docling variant) round-trips."""
    from tests.conftest import load_minimal_doc

    doc = load_minimal_doc()
    table = doc["tables"][0]
    cells = table["data"]["table_cells"]
    grid = []
    for row in table["data"]["grid"]:
        grid_row = []
        for wrapper in row:
            idx = int(wrapper["$ref"].rsplit("/", 1)[1])
            cell = dict(cells[idx])
            grid_row.append(cell)
        grid.append(grid_row)
    table["data"]["grid"] = grid
    ir = decode_page(doc)
    output = encode_page(ir, doc)
    assert output == doc
    blocks = _consumer_blocks(output)
    table_block = next(b for b in blocks if b["kind"] == "table")
    assert table_block["rows"] == [["Region", "Output"], ["EMEA", "42%"]]
    # inline cells activate Readeva's header detection
    assert table_block["columnHeader"] is True
