"""R2 review regression tests: PageIR block model == Readeva consumption model.

Alignment is asserted at *content* level: per block, kind + text (or ordered
flag + item texts for lists) must match ``normalize_docling_document``
exactly, in order. The five R2 boundary scenarios each get a dedicated
regression test with a zero-loss roundtrip check:

1. adjacent same-``enumerated`` list groups -> ONE block
2. loose ``list_item`` adjacent to a same-``enumerated`` list group -> ONE block
3. body-tree furniture between two same-``enumerated`` list items -> ONE block
4. visible non-``list_item`` children inside a ``list`` group -> flushed and emitted
5. visible ``label="text"`` node inside a ``groups`` container -> emitted
"""

from __future__ import annotations

from typing import Any

from refolio.core.docling_codec import decode_page, encode_page
from refolio.core.patches import Patch
from refolio.core.transaction import apply_patches
from tests.conftest import (
    load_edge_cases_doc,
    load_mixed_lists_doc,
)
from tests.readeva_consumer import normalize_docling_document


def _node(doc: dict[str, Any], ref: str) -> dict[str, Any]:
    kind, idx = ref.strip("#/").split("/")
    return doc[kind][int(idx)]


def _consumer(doc: dict[str, Any]) -> list[dict[str, Any]]:
    return normalize_docling_document(doc, page_no=1)["blocks"]


# ----------------------------------------------------------------------
# content-level descriptors (IR <-> consumer)
# ----------------------------------------------------------------------
def _table_rows_from_payload(payload: Any) -> list[list[str]]:
    grid: list[list[str]] = [
        [""] * payload.cols for _ in range(payload.rows)
    ]
    for cell in payload.cells:
        grid[cell.row][cell.col] = cell.text
    return grid


def _ir_descriptor(block: Any) -> tuple[Any, ...]:
    payload = block.payload
    if block.kind == "list":
        return (
            "list",
            payload.ordered,
            tuple(item.text for item in payload.items),
        )
    if block.kind == "table":
        return ("table", tuple(tuple(row) for row in _table_rows_from_payload(payload)))
    if block.kind == "image":
        return ("image", payload.image_uri)
    if block.kind == "furniture":
        return ("furniture", payload.sub_role, payload.text)
    return (block.kind, payload.text)


def _ir_signature(ir: Any) -> list[tuple[Any, ...]]:
    return [_ir_descriptor(block) for block in ir.body_blocks()]


def _consumer_descriptor(block: dict[str, Any]) -> tuple[Any, ...]:
    kind = block["kind"]
    if kind == "list":
        return ("list", block["ordered"], tuple(block["items"]))
    if kind == "table":
        return ("table", tuple(tuple(row) for row in block["rows"]))
    if kind == "image":
        image = block.get("image") or {}
        return ("image", image.get("uri"))
    return (kind, block.get("text"))


def _consumer_signature(blocks: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    return [_consumer_descriptor(block) for block in blocks]


def assert_ir_matches_consumer(doc: dict[str, Any]) -> None:
    """The PageIR body sequence must equal what Readeva renders, exactly."""
    ir = decode_page(doc)
    assert _ir_signature(ir) == _consumer_signature(_consumer(doc))


# ----------------------------------------------------------------------
# mixed enumerated (R2) — still valid under the shared pendingList
# ----------------------------------------------------------------------
def test_mixed_enumerated_group_splits_into_two_blocks() -> None:
    doc = load_mixed_lists_doc()
    ir = decode_page(doc)
    g0 = ir.block("g0")
    g0_seg2 = ir.block("g0#1")
    assert g0 is not None and g0_seg2 is not None
    assert g0.payload.group_anchored is True
    assert [item.text for item in g0.payload.items] == ["Group bullet one", "Group bullet two"]
    assert g0.payload.ordered is False
    assert g0_seg2.payload.group_anchored is True
    assert [item.text for item in g0_seg2.payload.items] == [
        "Group numbered one",
        "Group numbered two",
    ]
    assert g0_seg2.payload.ordered is True
    assert g0.raw_anchor is not None and g0_seg2.raw_anchor is not None
    assert g0.raw_anchor.self_ref == "#/groups/0" == g0_seg2.raw_anchor.self_ref


def test_mixed_enumerated_body_run_splits_into_three_blocks() -> None:
    doc = load_mixed_lists_doc()
    ir = decode_page(doc)
    signatures = [
        (b.id, b.payload.ordered, [i.text for i in b.payload.items])
        for b in ir.body_blocks()
        if b.kind == "list" and not b.payload.group_anchored
    ]
    assert signatures == [
        ("t5", False, ["Loose bullet"]),
        ("t6", True, ["Loose numbered"]),
        ("t7", False, ["Loose bullet again"]),
    ]


def test_mixed_fixture_roundtrip_identity() -> None:
    doc = load_mixed_lists_doc()
    ir = decode_page(doc)
    output = encode_page(ir, doc)
    assert output == doc
    assert decode_page(output) == ir


def test_reorder_with_split_group_segments_dedupes_anchor() -> None:
    """Segments sharing one group anchor must not duplicate the ref."""
    doc = load_mixed_lists_doc()
    result = apply_patches(
        doc,
        [
            Patch(
                id="p1",
                op="reorder",
                payload={
                    "order": ["g0#1", "g0", "t0", "t5", "t6", "t7", "t8", "p0", "t10"]
                },
            )
        ],
    )
    assert result.accepted, [c.message for c in result.conflicts]
    assert result.output_doc is not None
    body_refs = [c["$ref"] for c in result.output_doc["body"]["children"]]
    assert body_refs[0] == "#/groups/0"
    assert body_refs.count("#/groups/0") == 1
    assert decode_page(result.output_doc).block("g0#1") is not None


# ----------------------------------------------------------------------
# nested captions vs body captions (R2)
# ----------------------------------------------------------------------
def test_nested_caption_passthrough_and_body_caption_binding() -> None:
    doc = load_mixed_lists_doc()
    ir = decode_page(doc)
    assert ir.block("t9") is None
    t10 = ir.block("t10")
    assert t10 is not None
    assert t10.kind == "paragraph"
    assert t10.caption_of == "p0"
    output = encode_page(ir, doc)
    assert output == doc
    assert _node(output, "#/texts/9")["text"] == "Nested invisible caption"
    assert _node(output, "#/pictures/0")["captions"] == [{"$ref": "#/texts/10"}]


def test_bound_caption_consumer_visibility() -> None:
    doc = load_mixed_lists_doc()
    blocks = _consumer(doc)
    captions = [b for b in blocks if b.get("text") == "Visible bound caption"]
    assert len(captions) == 1
    assert captions[0]["kind"] == "paragraph"
    assert all(b.get("text") != "Nested invisible caption" for b in blocks)


# ----------------------------------------------------------------------
# R2 scenarios 1-5 (edge_cases fixture)
# ----------------------------------------------------------------------
def test_edge_fixture_ir_matches_consumer_and_roundtrips() -> None:
    doc = load_edge_cases_doc()
    assert_ir_matches_consumer(doc)
    ir = decode_page(doc)
    output = encode_page(ir, doc)
    assert output == doc
    assert decode_page(output) == ir


def test_scenario1_adjacent_same_enumerated_groups_merge_into_one_block() -> None:
    doc = load_edge_cases_doc()
    ir = decode_page(doc)
    list_blocks = [b for b in ir.body_blocks() if b.kind == "list"]
    merged = next(
        b
        for b in list_blocks
        if [i.text for i in b.payload.items]
        == ["Adjacent a1", "Adjacent a2", "Adjacent b1", "Adjacent b2"]
    )
    # single block spans both groups: anchored at the first carrier group,
    # item_refs cover all four items
    assert merged.payload.group_anchored is False
    assert merged.raw_anchor is not None
    assert merged.raw_anchor.self_ref == "#/groups/0"
    assert merged.payload.item_refs == [
        "#/texts/1",
        "#/texts/2",
        "#/texts/3",
        "#/texts/4",
    ]
    assert merged.provenance[0].source_refs == ["#/texts/1"]
    assert_ir_matches_consumer(doc)


def test_scenario2_loose_item_plus_group_merge_into_one_block() -> None:
    doc = load_edge_cases_doc()
    ir = decode_page(doc)
    merged = next(
        b
        for b in ir.body_blocks()
        if b.kind == "list"
        and [i.text for i in b.payload.items]
        == ["Loose before group", "Group item 1", "Group item 2"]
    )
    assert merged.payload.group_anchored is False
    assert merged.raw_anchor is not None
    assert merged.raw_anchor.self_ref == "#/texts/6"  # first carrier: the loose item
    assert merged.payload.item_refs == ["#/texts/6", "#/texts/7", "#/texts/8"]
    assert_ir_matches_consumer(doc)


def test_scenario3_furniture_between_items_does_not_split() -> None:
    doc = load_edge_cases_doc()
    ir = decode_page(doc)
    # the two loose items around the in-body furniture form ONE list block
    merged = next(
        b
        for b in ir.body_blocks()
        if b.kind == "list"
        and [i.text for i in b.payload.items] == ["Before furniture", "After furniture"]
    )
    assert merged.payload.ordered is False
    assert merged.raw_anchor is not None
    assert merged.raw_anchor.self_ref == "#/texts/10"
    # the in-body furniture node (texts/11) is recorded as a furniture block
    # (body furniture first: furn#0, ahead of the furniture-tree header) and
    # did NOT flush the pending list
    t11 = ir.block("t11")
    assert t11 is not None
    assert t11.kind == "furniture"
    assert t11.furniture_order == 0
    assert t11.payload.sub_role == "page_footer"
    assert_ir_matches_consumer(doc)


def test_scenario4_visible_children_inside_list_group_are_emitted() -> None:
    doc = load_edge_cases_doc()
    ir = decode_page(doc)
    texts = [b.payload.text for b in ir.body_blocks() if b.kind == "paragraph"]
    assert "Paragraph inside list group" in texts
    images = [b for b in ir.body_blocks() if b.kind == "image"]
    assert any(b.payload.image_uri == "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg==" for b in images)
    # the group's list items land in two separate blocks (flushed by the
    # visible children between them), both anchored at the group
    seg1 = ir.block("g3")
    seg2 = ir.block("g3#1")
    assert seg1 is not None and seg2 is not None
    assert [i.text for i in seg1.payload.items] == ["Group item before text"]
    assert [i.text for i in seg2.payload.items] == ["Group item after picture"]
    assert seg1.payload.group_anchored is True and seg2.payload.group_anchored is True
    assert_ir_matches_consumer(doc)


def test_scenario5_text_node_inside_groups_container_is_emitted() -> None:
    doc = load_edge_cases_doc()
    ir = decode_page(doc)
    t17 = ir.block("t17")
    assert t17 is not None
    assert t17.kind == "paragraph"
    assert t17.payload.text == "Text inside plain group"
    assert t17.group_id == "#/groups/4"
    assert_ir_matches_consumer(doc)


# ----------------------------------------------------------------------
# op behaviour on cross-container merged blocks
# ----------------------------------------------------------------------
def test_reorder_moves_merged_block_via_group_carriers() -> None:
    """A cross-container merged block reorders via its body-root carriers."""
    doc = load_edge_cases_doc()
    # top-level body slots: [t0, g0, g1, t14, t15, g4, t18, t19, t20, t21,
    # t22, g5, g6, t29]; t20 (in-body furniture) and g6 are not reorderable.
    result = apply_patches(
        doc,
        [
            Patch(
                id="p1",
                op="reorder",
                payload={
                    "order": [
                        "g0",  # merged scenario-1 block (carriers g0+g1)
                        "t0",
                        "t5",
                        "t6",  # merged scenario-2 block (carriers t6+g4)
                        "t9",
                        "t10",  # scenario-3 block (carriers t10+t12)
                        "t13",
                        "g3",
                        "g3#1",
                        "t18",
                    ]
                },
            )
        ],
    )
    assert result.accepted, [c.message for c in result.conflicts]
    out = result.output_doc
    assert out is not None
    # both groups moved to the front with the merged block; the in-body
    # furniture (t20) and the plain group (g6) kept their original slots
    body_refs = [c["$ref"] for c in out["body"]["children"]]
    assert body_refs[0].startswith("#/groups/")
    assert body_refs[1].startswith("#/groups/")
    furniture_slot = next(
        i for i, ref in enumerate(body_refs) if _node(out, ref).get("label") == "page_footer"
    )
    assert furniture_slot == 8  # original slot preserved
    # and the reordered doc still matches the consumer exactly
    assert_ir_matches_consumer(out)


def test_update_list_hierarchy_on_cross_container_merged_block() -> None:
    doc = load_edge_cases_doc()
    result = apply_patches(
        doc,
        [
            Patch(
                id="p1",
                op="update_list_hierarchy",
                target_ids=["g0"],
                payload={"levels": [0, 1, 1, 0]},
            )
        ],
    )
    assert result.accepted, [c.message for c in result.conflicts]
    out = result.output_doc
    assert out is not None
    # levels written across BOTH groups' items
    assert _node(out, "#/texts/1")["level"] == 0
    assert _node(out, "#/texts/2")["level"] == 1
    assert _node(out, "#/texts/3")["level"] == 1
    assert _node(out, "#/texts/4")["level"] == 0
    ir = decode_page(out)
    merged = ir.block("g0")
    assert merged is not None
    assert [item.level for item in merged.payload.items] == [0, 1, 1, 0]


def test_minimal_fixture_ir_matches_consumer(minimal_doc: dict[str, Any]) -> None:
    assert_ir_matches_consumer(minimal_doc)
