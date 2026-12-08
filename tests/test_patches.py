"""Semantic patch operations + atomic transaction tests.

Every op is tested for its raw effect, its IR effect, and (where relevant)
Readeva consumer visibility. The transaction is tested for atomicity,
conflict recording, best-effort mode, and unconditional source immutability.
"""

from __future__ import annotations

import copy
from typing import Any

from refolio.core.docling_codec import decode_page, encode_page
from refolio.core.errors import BatchRejectedError  # noqa: F401  (importability check)
from refolio.core.patches import Patch
from refolio.core.transaction import apply_patches
from tests.readeva_consumer import normalize_docling_document


def _apply_ok(source: dict[str, Any], patches: list[Patch]) -> dict[str, Any]:
    result = apply_patches(source, patches)
    assert result.accepted, [c.message for c in result.conflicts]
    assert result.output_doc is not None
    return result.output_doc


def _node(doc: dict[str, Any], ref: str) -> dict[str, Any]:
    kind, idx = ref.strip("#/").split("/")
    return doc[kind][int(idx)]


# ----------------------------------------------------------------------
# change_role
# ----------------------------------------------------------------------
def test_change_role_paragraph_to_heading(minimal_doc: dict[str, Any]) -> None:
    out = _apply_ok(
        minimal_doc,
        [Patch(id="p1", op="change_role", target_ids=["t4"], payload={"role": "heading", "level": 3})],
    )
    node = _node(out, "#/texts/4")
    assert node["label"] == "section_header"
    assert node["level"] == 3
    assert node["text"] == "Operations stabilized across all regions this quarter."
    ir = decode_page(out)
    assert ir.block("t4").kind == "heading"
    assert ir.block("t4").payload.level == 3


def test_change_role_heading_level_1_becomes_title(minimal_doc: dict[str, Any]) -> None:
    out = _apply_ok(
        minimal_doc,
        [Patch(id="p1", op="change_role", target_ids=["t1"], payload={"role": "heading", "level": 1})],
    )
    node = _node(out, "#/texts/1")
    assert node["label"] == "title"
    assert "level" not in node


def test_change_role_to_caption(minimal_doc: dict[str, Any]) -> None:
    out = _apply_ok(
        minimal_doc,
        [Patch(id="p1", op="change_role", target_ids=["t4"], payload={"role": "caption"})],
    )
    assert _node(out, "#/texts/4")["label"] == "caption"


def test_change_role_rejects_table_and_unknown_role(minimal_doc: dict[str, Any]) -> None:
    result = apply_patches(
        minimal_doc,
        [Patch(id="p1", op="change_role", target_ids=["tb0"], payload={"role": "heading", "level": 1})],
    )
    assert not result.accepted
    assert "expected one of" in result.conflicts[0].message

    result = apply_patches(
        minimal_doc,
        [Patch(id="p1", op="change_role", target_ids=["t4"], payload={"role": "banner"})],
    )
    assert not result.accepted
    assert "unknown role" in result.conflicts[0].message


def test_change_role_allows_bound_caption(minimal_doc: dict[str, Any]) -> None:
    """Body-resident captions bound via captions arrays may change role."""
    doc = copy.deepcopy(minimal_doc)
    # move the nested caption out of the picture into the body and bind it
    doc["pictures"][0]["children"] = []
    doc["texts"][5]["parent"] = {"$ref": "#/body"}
    doc["body"]["children"].append({"$ref": "#/texts/5"})
    doc["pictures"][0]["captions"] = [{"$ref": "#/texts/5"}]

    out = _apply_ok(
        doc,
        [Patch(id="p1", op="change_role", target_ids=["t5"], payload={"role": "paragraph"})],
    )
    caption_ref = next(
        t["self_ref"] for t in out["texts"] if t["text"] == "Figure 1: capacity chart"
    )
    assert _node(out, caption_ref)["label"] == "text"
    # the caption binding stays intact (node identity preserved)
    assert _node(out, "#/pictures/0")["captions"] == [{"$ref": caption_ref}]


# ----------------------------------------------------------------------
# set_furniture
# ----------------------------------------------------------------------
def test_set_furniture_moves_block_into_furniture_tree(minimal_doc: dict[str, Any]) -> None:
    out = _apply_ok(
        minimal_doc,
        [Patch(id="p1", op="set_furniture", target_ids=["t4"], payload={"furniture": True, "sub_role": "page_footer"})],
    )
    node = next(t for t in out["texts"] if t["text"] == "Operations stabilized across all regions this quarter.")
    assert node["content_layer"] == "furniture"
    assert node["label"] == "page_footer"
    assert node["parent"] == {"$ref": "#/furniture"}
    furniture_children = [c["$ref"] for c in out["furniture"]["children"]]
    assert node["self_ref"] in furniture_children
    body_children = [c["$ref"] for c in out["body"]["children"]]
    assert node["self_ref"] not in body_children
    ir = decode_page(out)
    moved = next(b for b in ir.blocks if b.raw_anchor and b.raw_anchor.self_ref == node["self_ref"])
    assert moved.kind == "furniture"
    assert moved.payload.sub_role == "page_footer"
    # provenance survived the move
    assert moved.provenance[0].source_refs == [node["self_ref"]]


def test_set_furniture_back_to_body(minimal_doc: dict[str, Any]) -> None:
    out = _apply_ok(
        minimal_doc,
        [
            Patch(id="p1", op="set_furniture", target_ids=["t7"], payload={"furniture": False}),
        ],
    )
    node = _node(out, "#/texts/7")
    assert node["content_layer"] == "body"
    assert node["label"] == "text"
    assert node["parent"] == {"$ref": "#/body"}
    ir = decode_page(out)
    t7 = ir.block("t7")
    assert t7.kind == "paragraph"
    assert t7.order is not None


def test_set_furniture_requires_sub_role(minimal_doc: dict[str, Any]) -> None:
    result = apply_patches(
        minimal_doc,
        [Patch(id="p1", op="set_furniture", target_ids=["t4"], payload={"furniture": True})],
    )
    assert not result.accepted
    assert "sub_role" in result.conflicts[0].message


# ----------------------------------------------------------------------
# reorder
# ----------------------------------------------------------------------
def test_reorder_permutes_reading_order(minimal_doc: dict[str, Any]) -> None:
    out = _apply_ok(
        minimal_doc,
        [
            Patch(
                id="p1",
                op="reorder",
                payload={"order": ["tb0", "t0", "g0", "t1", "t4", "p0"]},
            )
        ],
    )
    body_refs = [c["$ref"] for c in out["body"]["children"]]
    assert body_refs[0] == "#/tables/0"
    assert body_refs[1] == "#/texts/0"
    ir = decode_page(out)
    assert ir.block("tb0").order == 0
    assert ir.block("t0").order == 1
    consumer = normalize_docling_document(out, page_no=1)["blocks"]
    assert consumer[0]["kind"] == "table"


def test_reorder_rejects_non_permutation(minimal_doc: dict[str, Any]) -> None:
    result = apply_patches(
        minimal_doc,
        [Patch(id="p1", op="reorder", payload={"order": ["t0", "t1"]})],
    )
    assert not result.accepted
    assert "permutation" in result.conflicts[0].message


def test_reorder_rejects_nested_and_furniture_blocks(minimal_doc: dict[str, Any]) -> None:
    # t6 lives inside transparent group g1; t7 is furniture
    result = apply_patches(
        minimal_doc,
        [
            Patch(
                id="p1",
                op="reorder",
                payload={"order": ["t6", "t0", "t1", "g0", "t4", "p0"]},
            )
        ],
    )
    assert not result.accepted


def test_merge_blocks_with_children_conflicts_cleanly(minimal_doc: dict[str, Any]) -> None:
    """Regression (R1 Standards #1): merging a block that still has children
    must produce a structured conflict — never an escaping
    DoclingDecodeError — in both batch modes.
    """
    doc = copy.deepcopy(minimal_doc)
    # give t1 a child (move t6 under it, out of g1) so the merge must refuse
    doc["groups"][1]["children"] = []
    doc["texts"][6]["parent"] = {"$ref": "#/texts/1"}
    doc["texts"][1]["children"] = [{"$ref": "#/texts/6"}]

    patches = [Patch(id="p1", op="merge_blocks", target_ids=["t0", "t1"])]

    # all-or-nothing: structured rejection, no exception
    result = apply_patches(doc, patches)
    assert not result.accepted
    assert result.output_doc is None
    assert len(result.conflicts) == 1
    assert result.conflicts[0].patch_id == "p1"
    assert "still has children" in result.conflicts[0].message

    # best-effort: the patch is recorded as rejected, later patches still run,
    # and the output carries no merge mutation
    result = apply_patches(
        doc,
        [
            *patches,
            Patch(id="p2", op="change_role", target_ids=["t4"], payload={"role": "caption"}),
        ],
        mode="best-effort",
    )
    assert result.accepted
    assert [p.patch_id for p in result.rejected_patches] == ["p1"]
    assert "still has children" in (result.rejected_patches[0].reason or "")
    assert [p.patch_id for p in result.applied_patches] == ["p2"]
    assert result.output_doc is not None
    # t1 untouched (validate-before-mutate + rollback): text and children intact
    assert _node(result.output_doc, "#/texts/1")["text"] == "Highlights"
    out_t1_children = _node(result.output_doc, "#/texts/1")["children"]
    assert len(out_t1_children) == 1
    child_ref = out_t1_children[0]["$ref"]
    assert _node(result.output_doc, child_ref)["text"] == "Nested inside a plain group"


def test_reorganize_table_invalid_header_row_never_pollutes(minimal_doc: dict[str, Any]) -> None:
    """Regression (R1 Spec B1): a reorganize_table with a late-invalid
    ``column_header_row`` must not leave the reordered grid behind.
    """
    patches = [
        Patch(
            id="p1",
            op="reorganize_table",
            target_ids=["tb0"],
            payload={"row_order": [1, 0], "column_header_row": 5},
        )
    ]
    # best-effort: conflict recorded, output table identical to the source
    result = apply_patches(minimal_doc, patches, mode="best-effort")
    assert result.accepted
    assert [p.patch_id for p in result.rejected_patches] == ["p1"]
    assert result.conflicts[0].kind == "invalid_payload"
    assert "column_header_row" in result.conflicts[0].message
    assert result.output_doc is not None
    assert _node(result.output_doc, "#/tables/0")["data"]["grid"] == _node(
        minimal_doc, "#/tables/0"
    )["data"]["grid"]
    assert _node(result.output_doc, "#/tables/0")["data"]["table_cells"] == _node(
        minimal_doc, "#/tables/0"
    )["data"]["table_cells"]

    # all-or-nothing: clean structured rejection (no StalePageIRError)
    result = apply_patches(minimal_doc, patches)
    assert not result.accepted
    assert result.output_doc is None
    assert result.conflicts[0].patch_id == "p1"
    assert result.conflicts[0].op == "reorganize_table"


def test_single_rejected_patch_returns_complete_audit_record(
    minimal_doc: dict[str, Any],
) -> None:
    """Regression (R1 Spec B1): a lone failing patch must yield a full
    AuditRecord through run_repair — never an uncaught StalePageIRError.
    """
    from refolio.core.run_config import RunConfig, StrategySpec
    from refolio.service.pipeline import run_repair
    from refolio.strategy.base import StrategyContext

    class _InvalidReorganizeStrategy:
        name = "invalid-reorganize"

        def propose_patches(self, context: StrategyContext) -> list[Patch]:
            target = next(b.id for b in context.page_ir.blocks if b.kind == "table")
            assert target is not None
            return [
                Patch(
                    id="bad1",
                    op="reorganize_table",
                    target_ids=[target],
                    payload={"row_order": [1, 0], "column_header_row": 99},
                )
            ]

    config = RunConfig(strategy=StrategySpec(name="invalid-reorganize"))
    result = run_repair(
        minimal_doc, strategy=_InvalidReorganizeStrategy(), config=config
    )
    assert result.accepted is False
    assert result.output_doc is None
    audit = result.audit
    assert audit.accepted is False
    assert len(audit.conflicts) == 1
    assert audit.conflicts[0].patch_id == "bad1"
    assert audit.conflicts[0].op == "reorganize_table"
    assert "column_header_row" in audit.conflicts[0].message
    assert audit.config_hash == config.config_hash()
    assert len(audit.input_hash) == 64
    assert audit.output_hash == audit.input_hash  # rejected batch: source is the output
    assert audit.invariant_report is not None

    # best-effort variant: same patch skipped, identity output, conflict recorded
    result = run_repair(
        minimal_doc,
        strategy=_InvalidReorganizeStrategy(),
        config=config,
        mode="best-effort",
    )
    assert result.accepted is True
    assert result.output_doc == minimal_doc
    assert [c.patch_id for c in result.audit.conflicts] == ["bad1"]
    assert [p.patch_id for p in result.audit.rejected_patches] == ["bad1"]


def test_failed_best_effort_patch_does_not_poison_later_patches(
    minimal_doc: dict[str, Any],
) -> None:
    """After an isolated failure the working tree is clean: a later valid
    patch still encodes (no stale-IR/dirty-cache effects).
    """
    result = apply_patches(
        minimal_doc,
        [
            Patch(
                id="p1",
                op="reorganize_table",
                target_ids=["tb0"],
                payload={"row_order": [1, 0], "column_header_row": 42},
            ),
            Patch(id="p2", op="change_role", target_ids=["t4"], payload={"role": "caption"}),
        ],
        mode="best-effort",
    )
    assert result.accepted
    assert result.output_doc is not None
    out = result.output_doc
    # failed patch: grid untouched
    assert _node(out, "#/tables/0")["data"]["grid"] == _node(minimal_doc, "#/tables/0")[
        "data"
    ]["grid"]
    # later patch applied
    assert _node(out, "#/texts/4")["label"] == "caption"


def test_reorder_is_slot_preserving_for_transparent_groups(minimal_doc: dict[str, Any]) -> None:
    """A transparent group container mid-body keeps its original slot.

    Regression (R1 Standards #2 / Spec B2): the old implementation appended
    non-reorderable body children (like the transparent group ``g1``) to the
    end of the body, silently moving the group and its subtree to the end of
    the reading order.
    """
    doc = copy.deepcopy(minimal_doc)
    # move g1 from the last body slot to index 1 (between t0 and t1)
    doc["body"]["children"] = [
        {"$ref": "#/texts/0"},
        {"$ref": "#/groups/1"},
        {"$ref": "#/texts/1"},
        {"$ref": "#/groups/0"},
        {"$ref": "#/texts/4"},
        {"$ref": "#/tables/0"},
        {"$ref": "#/pictures/0"},
    ]
    result = apply_patches(
        doc,
        [
            Patch(
                id="p1",
                op="reorder",
                payload={"order": ["tb0", "t0", "g0", "t1", "t4", "p0"]},
            )
        ],
    )
    assert result.accepted, [c.message for c in result.conflicts]
    assert result.output_doc is not None
    out = result.output_doc
    body_refs = [c["$ref"] for c in out["body"]["children"]]
    # slot 1 still holds the transparent group container (original slot);
    # its subtree (t6) stays right there in reading order. Output refs are
    # re-indexed, so assert by resolved content rather than old ref names.
    container = _node(out, body_refs[1])
    assert container["self_ref"].startswith("#/groups/")
    group_child_ref = container["children"][0]["$ref"]
    assert _node(out, group_child_ref)["text"] == "Nested inside a plain group"
    ir = decode_page(out)
    t6_block = next(
        b for b in ir.blocks if b.raw_anchor and b.raw_anchor.self_ref == group_child_ref
    )
    assert t6_block.order == 1
    assert ir.block("tb0").order == 0
    # full reading sequence: table, group-subtree paragraph, then the
    # reorderable blocks in the requested order
    kinds = [b.kind for b in ir.body_blocks()]
    assert kinds == ["table", "paragraph", "heading", "list", "heading", "paragraph", "image"]


# ----------------------------------------------------------------------
# split_block
# ----------------------------------------------------------------------
def test_split_block_replaces_one_block_with_parts(minimal_doc: dict[str, Any]) -> None:
    out = _apply_ok(
        minimal_doc,
        [
            Patch(
                id="p1",
                op="split_block",
                target_ids=["t4"],
                payload={
                    "parts": [
                        {"text": "Operations stabilized across all regions this quarter."},
                        {"text": "(adjusted wording, non-verbatim allowed by design)"},
                    ]
                },
            )
        ],
    )
    refs = [c["$ref"] for c in out["body"]["children"]]
    assert len(refs) == 8  # one more body child than before (7 -> 8)
    first = _node(out, refs[3])
    second = _node(out, refs[4])
    assert first["text"] == "Operations stabilized across all regions this quarter."
    assert second["text"] == "(adjusted wording, non-verbatim allowed by design)"
    assert first["prov"] == _node(minimal_doc, "#/texts/4")["prov"]  # first part keeps geometry
    assert second["prov"] == []  # no invented geometry
    assert "orig" in first and "orig" not in second
    assert second["label"] == "text"
    ir = decode_page(out)

    def block_text(block: Any) -> str | None:
        return getattr(block.payload, "text", None)

    # the original t4 is gone: instead there are two adjacent text blocks at the
    # old reading position
    split_blocks = [b for b in ir.body_blocks() if block_text(b) in (first["text"], second["text"])]
    assert len(split_blocks) == 2
    assert [b.order for b in split_blocks] == [3, 4]


def test_split_block_rejects_single_part(minimal_doc: dict[str, Any]) -> None:
    result = apply_patches(
        minimal_doc,
        [Patch(id="p1", op="split_block", target_ids=["t4"], payload={"parts": [{"text": "only"}]})],
    )
    assert not result.accepted


# ----------------------------------------------------------------------
# merge_blocks
# ----------------------------------------------------------------------
def test_merge_blocks_joins_adjacent_paragraphs(minimal_doc: dict[str, Any]) -> None:
    # t0 (title) and t1 (section_header) are adjacent at the body root
    out = _apply_ok(
        minimal_doc,
        [Patch(id="p1", op="merge_blocks", target_ids=["t0", "t1"])],
    )
    assert "#/texts/1" not in [c["$ref"] for c in out["body"]["children"]]
    merged = _node(out, "#/texts/0")
    assert merged["text"] == "Quarterly Operations Review\n\nHighlights"
    assert merged["prov"] == _node(minimal_doc, "#/texts/0")["prov"]  # first block's geometry
    assert merged["label"] == "title"  # role of the surviving block
    ir = decode_page(out)
    # the second block no longer exists: nothing carries the old section text alone
    assert not any(
        getattr(b.payload, "text", None) == "Highlights" for b in ir.blocks
    )


def test_merge_blocks_explicit_text_payload(minimal_doc: dict[str, Any]) -> None:
    out = _apply_ok(
        minimal_doc,
        [Patch(id="p1", op="merge_blocks", target_ids=["t0", "t1"], payload={"text": "combined"})],
    )
    assert _node(out, "#/texts/0")["text"] == "combined"


def test_merge_blocks_rejects_non_contiguous(minimal_doc: dict[str, Any]) -> None:
    # t1 and t4 are not adjacent (g0 sits between them)
    result = apply_patches(
        minimal_doc,
        [Patch(id="p1", op="merge_blocks", target_ids=["t1", "t4"])],
    )
    assert not result.accepted
    assert "contiguous" in result.conflicts[0].message


def test_merge_blocks_rejects_table(minimal_doc: dict[str, Any]) -> None:
    result = apply_patches(
        minimal_doc,
        [Patch(id="p1", op="merge_blocks", target_ids=["tb0", "p0"])],
    )
    assert not result.accepted


# ----------------------------------------------------------------------
# update_list_hierarchy
# ----------------------------------------------------------------------
def test_update_list_hierarchy_writes_levels(minimal_doc: dict[str, Any]) -> None:
    out = _apply_ok(
        minimal_doc,
        [Patch(id="p1", op="update_list_hierarchy", target_ids=["g0"], payload={"levels": [0, 1]})],
    )
    assert _node(out, "#/texts/2")["level"] == 0
    assert _node(out, "#/texts/3")["level"] == 1
    ir = decode_page(out)
    items = ir.block("g0").payload.items
    assert [item.level for item in items] == [0, 1]


def test_update_list_hierarchy_rejects_wrong_length(minimal_doc: dict[str, Any]) -> None:
    result = apply_patches(
        minimal_doc,
        [Patch(id="p1", op="update_list_hierarchy", target_ids=["g0"], payload={"levels": [0]})],
    )
    assert not result.accepted
    assert "one integer per item" in result.conflicts[0].message


# ----------------------------------------------------------------------
# reorganize_table
# ----------------------------------------------------------------------
def test_reorganize_table_swaps_rows_and_header(minimal_doc: dict[str, Any]) -> None:
    out = _apply_ok(
        minimal_doc,
        [
            Patch(
                id="p1",
                op="reorganize_table",
                target_ids=["tb0"],
                payload={"row_order": [1, 0], "column_header_row": 1},
            )
        ],
    )
    data = _node(out, "#/tables/0")["data"]
    grid = data["grid"]
    assert grid[0][0]["$ref"] == "#/tables/0/data/table_cells/2"
    assert grid[1][0]["$ref"] == "#/tables/0/data/table_cells/0"
    cells = data["table_cells"]
    # cell that landed in row 1 carries the header flag, offsets updated
    assert cells[2]["start_row_offset_idx"] == 0
    assert cells[0]["start_row_offset_idx"] == 1
    assert cells[0]["column_header"] is True
    assert cells[2]["column_header"] is False
    ir = decode_page(out)
    payload = ir.block("tb0").payload
    assert {(c.row, c.text) for c in payload.cells} == {
        (0, "EMEA"),
        (0, "42%"),
        (1, "Region"),
        (1, "Output"),
    }
    # first grid row now carries the data rows: not a header row anymore
    assert payload.column_header is False
    consumer = normalize_docling_document(out, page_no=1)["blocks"]
    table_block = next(b for b in consumer if b["kind"] == "table")
    assert table_block["rows"] == [["EMEA", "42%"], ["Region", "Output"]]


def test_reorganize_table_rejects_bad_row_order(minimal_doc: dict[str, Any]) -> None:
    result = apply_patches(
        minimal_doc,
        [
            Patch(
                id="p1",
                op="reorganize_table",
                target_ids=["tb0"],
                payload={"row_order": [0, 0]},
            )
        ],
    )
    assert not result.accepted
    assert "permutation" in result.conflicts[0].message


# ----------------------------------------------------------------------
# bind / unbind caption
# ----------------------------------------------------------------------
def test_nested_caption_is_passthrough_not_block(minimal_doc: dict[str, Any]) -> None:
    """Captions nested inside picture subtrees are never IR blocks.

    Readeva's ``walkChildren`` does not descend into picture/table nodes, so
    the IR must not promote them to reader-visible blocks; they pass through
    encoding untouched. Targeting them by id is an unknown-block conflict.
    """
    ir = decode_page(minimal_doc)
    assert ir.block("t5") is None  # nested caption: passthrough, not a block

    result = apply_patches(
        minimal_doc,
        [Patch(id="p1", op="bind_caption", target_ids=["tb0"], payload={"caption_id": "t5"})],
    )
    assert not result.accepted
    assert "unknown block id" in result.conflicts[0].message

    # the nested node itself passes through untouched on encode
    output = encode_page(ir, minimal_doc)
    assert output == minimal_doc


def test_bind_caption_via_captions_array(minimal_doc: dict[str, Any]) -> None:
    """A body-level caption (not a tree child) binds via the captions array."""
    doc = copy.deepcopy(minimal_doc)
    # detach t5 from the picture and hang it off the body directly
    doc["pictures"][0]["children"] = []
    doc["texts"][5]["parent"] = {"$ref": "#/body"}
    doc["body"]["children"].append({"$ref": "#/texts/5"})

    result = apply_patches(
        doc,
        [Patch(id="p1", op="bind_caption", target_ids=["p0"], payload={"caption_id": "t5"})],
    )
    assert result.accepted, [c.message for c in result.conflicts]
    out = result.output_doc
    assert out is not None
    caption_ref = next(t["self_ref"] for t in out["texts"] if t["text"] == "Figure 1: capacity chart")
    picture = _node(out, "#/pictures/0")
    assert picture["captions"] == [{"$ref": caption_ref}]
    ir = decode_page(out)
    bound = next(b for b in ir.blocks if b.raw_anchor and b.raw_anchor.self_ref == caption_ref)
    assert bound.caption_of == "p0"

    # unbind removes the array entry again
    bound_id = bound.id
    result = apply_patches(
        out,
        [Patch(id="p2", op="unbind_caption", target_ids=["p0"], payload={"caption_id": bound_id})],
    )
    assert result.accepted
    out2 = result.output_doc
    assert out2 is not None
    assert _node(out2, "#/pictures/0")["captions"] == []
    ir2 = decode_page(out2)
    assert ir2.block(bound_id).caption_of is None


# ----------------------------------------------------------------------
# transaction semantics
# ----------------------------------------------------------------------
def test_source_document_is_never_mutated(minimal_doc: dict[str, Any]) -> None:
    source = copy.deepcopy(minimal_doc)
    patches = [
        Patch(id="p1", op="change_role", target_ids=["t4"], payload={"role": "heading", "level": 2}),
        Patch(id="p2", op="reorder", payload={"order": ["t4", "t0", "t1", "g0", "tb0", "p0"]}),
        Patch(
            id="p3",
            op="split_block",
            target_ids=["t0"],
            payload={"parts": [{"text": "a"}, {"text": "b"}]},
        ),
    ]
    result = apply_patches(source, patches)
    assert result.accepted
    assert source == minimal_doc  # byte-identical to the pristine fixture


def test_all_or_nothing_rejects_whole_batch_on_conflict(minimal_doc: dict[str, Any]) -> None:
    patches = [
        Patch(id="p1", op="change_role", target_ids=["t4"], payload={"role": "caption"}),
        Patch(id="p2", op="change_role", target_ids=["does-not-exist"], payload={"role": "caption"}),
    ]
    result = apply_patches(minimal_doc, patches)
    assert not result.accepted
    assert result.output_doc is None
    assert len(result.conflicts) == 1
    conflict = result.conflicts[0]
    assert conflict.patch_id == "p2"
    assert conflict.index == 1
    assert conflict.kind == "invalid_target"
    # the valid first patch must NOT have leaked into the source view
    assert decode_page(minimal_doc).block("t4").payload.kind == "paragraph"


def test_best_effort_skips_and_records_rejections(minimal_doc: dict[str, Any]) -> None:
    patches = [
        Patch(id="p1", op="change_role", target_ids=["t4"], payload={"role": "caption"}),
        Patch(id="p2", op="change_role", target_ids=["does-not-exist"], payload={"role": "caption"}),
        Patch(id="p3", op="change_role", target_ids=["t6"], payload={"role": "footnote"}),
    ]
    result = apply_patches(minimal_doc, patches, mode="best-effort")
    assert result.accepted
    assert result.output_doc is not None
    assert [p.patch_id for p in result.applied_patches] == ["p1", "p3"]
    assert [p.patch_id for p in result.rejected_patches] == ["p2"]
    assert result.rejected_patches[0].reason is not None
    assert result.conflicts[0].patch_id == "p2"
    out = result.output_doc
    assert _node(out, "#/texts/4")["label"] == "caption"
    assert _node(out, "#/texts/6")["label"] == "footnote"


def test_unknown_op_is_rejected_with_reason(minimal_doc: dict[str, Any]) -> None:
    # bypass the Literal validation by building the model then tampering
    patch = Patch(id="p1", op="change_role", target_ids=["t4"], payload={"role": "caption"})
    tampered = patch.model_copy(update={"op": "vandalize"})
    result = apply_patches(minimal_doc, [tampered])
    assert not result.accepted
    assert "unknown op" in result.conflicts[0].message


def test_removed_nodes_are_accounted(minimal_doc: dict[str, Any]) -> None:
    result = apply_patches(
        minimal_doc,
        [Patch(id="p1", op="merge_blocks", target_ids=["t0", "t1"])],
    )
    assert result.accepted
    removed_refs = [r.ref for r in result.removed_nodes]
    assert "#/texts/1" in removed_refs
    assert result.removed_nodes[0].prov_entries
