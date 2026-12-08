"""R1 review regression tests: PageIR block model == Readeva consumption model.

Covers the two Spec B3 contract divergences:
- mixed ``enumerated`` list segments split exactly like Readeva's
  ``pushListItem`` (adjacent same-``ordered`` items merge; a flag change
  starts a new block);
- nodes nested inside picture/table subtrees are never promoted to
  reader-visible blocks (Readeva's ``walkChildren`` never descends there),
  while body-resident captions bind via ``captions`` arrays.
"""

from __future__ import annotations

from typing import Any

from refolio.core.docling_codec import decode_page, encode_page
from refolio.core.patches import Patch
from refolio.core.transaction import apply_patches
from tests.conftest import load_mixed_lists_doc
from tests.readeva_consumer import normalize_docling_document


def _node(doc: dict[str, Any], ref: str) -> dict[str, Any]:
    kind, idx = ref.strip("#/").split("/")
    return doc[kind][int(idx)]


def _consumer(doc: dict[str, Any]) -> list[dict[str, Any]]:
    return normalize_docling_document(doc, page_no=1)["blocks"]


def _ir_body_signature(ir: Any) -> list[tuple[str, bool | None]]:
    out: list[tuple[str, bool | None]] = []
    for block in ir.body_blocks():
        ordered = block.payload.ordered if block.kind == "list" else None
        out.append((block.kind, ordered))
    return out


def _consumer_signature(blocks: list[dict[str, Any]]) -> list[tuple[str, bool | None]]:
    out: list[tuple[str, bool | None]] = []
    for block in blocks:
        if block["kind"] == "list":
            out.append(("list", block["ordered"]))
        else:
            out.append((block["kind"], None))
    return out


# ----------------------------------------------------------------------
# mixed enumerated segments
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
    assert [item.text for item in g0_seg2.payload.items] == ["Group numbered one", "Group numbered two"]
    assert g0_seg2.payload.ordered is True
    # both segments share the group anchor and its provenance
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


def test_ir_block_sequence_matches_readeva_consumer_mixed() -> None:
    """The PageIR body sequence must equal what Readeva renders, exactly."""
    doc = load_mixed_lists_doc()
    ir = decode_page(doc)
    assert _ir_body_signature(ir) == _consumer_signature(_consumer(doc))


def test_ir_block_sequence_matches_readeva_consumer_minimal(
    minimal_doc: dict[str, Any],
) -> None:
    ir = decode_page(minimal_doc)
    assert _ir_body_signature(ir) == _consumer_signature(_consumer(minimal_doc))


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
    # group node placed at the first segment's slot; items move with it
    assert body_refs[0] == "#/groups/0"
    assert body_refs.count("#/groups/0") == 1
    assert decode_page(result.output_doc).block("g0#1") is not None


# ----------------------------------------------------------------------
# nested captions vs body captions
# ----------------------------------------------------------------------
def test_nested_caption_passthrough_and_body_caption_binding() -> None:
    doc = load_mixed_lists_doc()
    ir = decode_page(doc)
    # nested caption inside the picture subtree: not a block
    assert ir.block("t9") is None
    # body-resident caption bound via captions array: block + caption_of
    t10 = ir.block("t10")
    assert t10 is not None
    assert t10.kind == "paragraph"
    assert t10.caption_of == "p0"
    # roundtrip keeps both verbatim
    output = encode_page(ir, doc)
    assert output == doc
    assert _node(output, "#/texts/9")["text"] == "Nested invisible caption"
    assert _node(output, "#/pictures/0")["captions"] == [{"$ref": "#/texts/10"}]


def test_bound_caption_consumer_visibility() -> None:
    """Readeva renders the body caption as a paragraph (caption label)."""
    doc = load_mixed_lists_doc()
    blocks = _consumer(doc)
    captions = [b for b in blocks if b.get("text") == "Visible bound caption"]
    assert len(captions) == 1
    assert captions[0]["kind"] == "paragraph"
    # and never renders the nested one
    assert all(b.get("text") != "Nested invisible caption" for b in blocks)
