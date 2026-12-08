"""Round-trip codec tests: DoclingDocument <-> PageIR."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from refolio.core.docling_codec import decode_page, encode_page
from refolio.core.errors import (
    DoclingDecodeError,
    MissingPageInfoError,
    MultiPageDocumentError,
    StalePageIRError,
    UnsupportedDocumentError,
)


def test_decode_block_sequence(minimal_doc: dict[str, Any]) -> None:
    ir = decode_page(minimal_doc)
    assert ir.page_no == 1
    summary = [
        (b.id, b.kind, b.order, b.furniture_order, b.caption_of)
        for b in ir.blocks
    ]
    assert summary == [
        ("t0", "heading", 0, None, None),
        ("t1", "heading", 1, None, None),
        ("g0", "list", 2, None, None),
        ("t4", "paragraph", 3, None, None),
        ("tb0", "table", 4, None, None),
        ("p0", "image", 5, None, None),
        ("t5", "paragraph", 6, None, "p0"),  # nested caption of the picture
        ("t6", "paragraph", 7, None, None),  # inside transparent group g1
        ("t7", "furniture", None, 0, None),
        ("t8", "furniture", None, 1, None),
    ]


def test_decode_payloads(minimal_doc: dict[str, Any]) -> None:
    ir = decode_page(minimal_doc)
    by_id = {b.id: b for b in ir.blocks}

    heading = by_id["t0"]
    assert heading.payload.text == "Quarterly Operations Review"
    assert heading.payload.level == 1

    section = by_id["t1"]
    assert section.payload.level == 2

    lst = by_id["g0"]
    assert lst.payload.group_anchored is True
    assert [item.text for item in lst.payload.items] == [
        "Throughput up 12%",
        "Defect rate stable",
    ]
    assert lst.payload.ordered is False
    assert lst.payload.item_refs == ["#/texts/2", "#/texts/3"]

    table = by_id["tb0"]
    assert (table.payload.rows, table.payload.cols) == (2, 2)
    assert table.payload.column_header is True
    assert {(c.row, c.col, c.text) for c in table.payload.cells} == {
        (0, 0, "Region"),
        (0, 1, "Output"),
        (1, 0, "EMEA"),
        (1, 1, "42%"),
    }

    image = by_id["p0"]
    assert image.payload.image_uri == "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="
    assert image.payload.mime_type == "image/png"

    furniture = by_id["t7"]
    assert furniture.payload.sub_role == "page_header"
    assert furniture.payload.text == "Monthly Digest"


def test_decode_provenance_keeps_bbox_and_origin(minimal_doc: dict[str, Any]) -> None:
    ir = decode_page(minimal_doc)
    by_id = {b.id: b for b in ir.blocks}
    prov = by_id["t0"].provenance[0]
    assert (prov.bbox.l, prov.bbox.t, prov.bbox.r, prov.bbox.b) == (72.0, 720.0, 300.0, 700.0)
    assert prov.coord_origin == "BOTTOMLEFT"
    assert prov.page_no == 1
    assert prov.source_refs == ["#/texts/0"]
    # a table cell with a different coord_origin keeps it as-is
    cell_prov = by_id["tb0"].provenance[0]
    assert cell_prov.coord_origin == "BOTTOMLEFT"
    assert by_id["t6"].group_id == "#/groups/1"


def test_roundtrip_identity_untouched(minimal_doc: dict[str, Any]) -> None:
    """decode -> encode with zero patches must reproduce the source exactly."""
    ir = decode_page(minimal_doc)
    output = encode_page(ir, minimal_doc)
    assert output == minimal_doc
    # and decoding the output again yields the same IR
    assert decode_page(output) == ir


def test_roundtrip_keeps_custom_fields_and_image_uri(minimal_doc: dict[str, Any]) -> None:
    # a patch that only touches one block: everything else must pass through
    from refolio.core.patches import Patch
    from refolio.core.transaction import apply_patches

    result = apply_patches(
        minimal_doc,
        [Patch(id="p1", op="change_role", target_ids=["t6"], payload={"role": "caption"})],
    )
    assert result.accepted
    assert result.output_doc is not None
    out = result.output_doc

    untouched = {k: v for k, v in out["texts"][4].items() if k != "self_ref"}
    source_t4 = {k: v for k, v in minimal_doc["texts"][4].items() if k != "self_ref"}
    assert untouched == source_t4  # custom_note survives verbatim
    assert out["pictures"][0]["image"]["uri"] == "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="
    assert out["pictures"][0]["image"]["mimetype"] == "image/png"
    # the changed block got its new role
    assert out["texts"][6]["label"] == "caption"


def test_encode_rejects_stale_ir(minimal_doc: dict[str, Any]) -> None:
    ir = decode_page(minimal_doc)
    mutated = copy.deepcopy(minimal_doc)
    mutated["texts"][0]["text"] = "tampered"
    with pytest.raises(StalePageIRError):
        encode_page(ir, mutated)


def test_decode_rejects_multi_page(minimal_doc: dict[str, Any]) -> None:
    doc = copy.deepcopy(minimal_doc)
    doc["pages"]["2"] = {"size": {"width": 612.0, "height": 792.0}, "page_no": 2}
    with pytest.raises(MultiPageDocumentError):
        decode_page(doc)


def test_decode_rejects_missing_pages(minimal_doc: dict[str, Any]) -> None:
    doc = copy.deepcopy(minimal_doc)
    del doc["pages"]
    with pytest.raises(MissingPageInfoError):
        decode_page(doc)


def test_decode_rejects_unknown_container(minimal_doc: dict[str, Any]) -> None:
    doc = copy.deepcopy(minimal_doc)
    doc["key_value_items"] = [{"self_ref": "#/key_value_items/0"}]
    with pytest.raises(UnsupportedDocumentError):
        decode_page(doc)


def test_decode_rejects_dangling_ref(minimal_doc: dict[str, Any]) -> None:
    doc = copy.deepcopy(minimal_doc)
    doc["body"]["children"].append({"$ref": "#/texts/99"})
    with pytest.raises(DoclingDecodeError):
        decode_page(doc)


def test_decode_rejects_cycle(minimal_doc: dict[str, Any]) -> None:
    doc = copy.deepcopy(minimal_doc)
    doc["texts"][4]["children"] = [{"$ref": "#/texts/0"}]
    doc["texts"][0]["parent"] = {"$ref": "#/texts/4"}
    with pytest.raises(DoclingDecodeError):
        decode_page(doc)


def test_decode_rejects_wrong_container_self_ref(minimal_doc: dict[str, Any]) -> None:
    doc = copy.deepcopy(minimal_doc)
    doc["texts"][0]["self_ref"] = "#/pictures/0"
    with pytest.raises(DoclingDecodeError):
        decode_page(doc)


def test_decode_rejects_orphan_node(minimal_doc: dict[str, Any]) -> None:
    doc = copy.deepcopy(minimal_doc)
    orphan = copy.deepcopy(doc["texts"][0])
    orphan["self_ref"] = "#/texts/9"
    orphan["parent"] = {"$ref": "#/texts/0"}  # not linked from texts/0's children
    doc["texts"].append(orphan)
    with pytest.raises(UnsupportedDocumentError):
        decode_page(doc)
