"""``rule_baseline`` unit tests: furniture recognition + geometric reading order.

Every scenario is a synthetic document with explicit bboxes; expectations
cover the coordinate-origin conversion (BOTTOMLEFT vs TOPLEFT), the
conservative no-harm guards and the configurable params surface.
"""

from __future__ import annotations

from refolio.core.docling_codec import decode_page
from refolio.core.patches import Patch
from refolio.core.transaction import apply_patches
from tests.strategy_fixtures import build_document, make_node, run_rule_baseline

HEADER = "Weekly Digest Header"
FOOTER_NO = "12"
CONTENT = "Ordinary body content paragraph with real sentences."
CONTENT_2 = "Second ordinary body content paragraph with more sentences."


def _bottomleft_doc() -> dict:
    """BOTTOMLEFT page: missed page-number footer + existing header furniture.

    Layout (page 540x780, y = -t): header furniture line, a missed short
    footer number at the very bottom, four content paragraphs in between.
    """
    return build_document(
        [
            make_node("#/texts/0", CONTENT, bbox=(60.0, 720.0, 480.0, 700.0)),
            make_node("#/texts/1", CONTENT_2, bbox=(60.0, 690.0, 480.0, 670.0)),
            make_node("#/texts/2", CONTENT, bbox=(60.0, 660.0, 480.0, 640.0)),
            make_node("#/texts/3", CONTENT_2, bbox=(60.0, 630.0, 480.0, 610.0)),
            # missed pure page-number line, separated from content by whitespace
            make_node("#/texts/4", FOOTER_NO, bbox=(260.0, 60.0, 280.0, 48.0)),
        ],
        furniture_nodes=[
            make_node(
                "#/texts/5",
                HEADER,
                label="page_header",
                parent="#/furniture",
                content_layer="furniture",
                bbox=(60.0, 768.0, 200.0, 756.0),
            ),
        ],
    )


def _topleft_doc() -> dict:
    """The same visual layout expressed in TOPLEFT coordinates (y = t)."""
    return build_document(
        [
            make_node(
                "#/texts/0",
                CONTENT,
                bbox=(60.0, 60.0, 480.0, 80.0),
                coord_origin="TOPLEFT",
            ),
            make_node(
                "#/texts/1",
                CONTENT_2,
                bbox=(60.0, 90.0, 480.0, 110.0),
                coord_origin="TOPLEFT",
            ),
            make_node(
                "#/texts/2",
                CONTENT,
                bbox=(60.0, 120.0, 480.0, 140.0),
                coord_origin="TOPLEFT",
            ),
            make_node(
                "#/texts/3",
                CONTENT_2,
                bbox=(60.0, 150.0, 480.0, 170.0),
                coord_origin="TOPLEFT",
            ),
            make_node(
                "#/texts/4",
                FOOTER_NO,
                bbox=(260.0, 732.0, 280.0, 744.0),
                coord_origin="TOPLEFT",
            ),
        ],
        furniture_nodes=[
            make_node(
                "#/texts/5",
                HEADER,
                label="page_header",
                parent="#/furniture",
                content_layer="furniture",
                bbox=(60.0, 12.0, 200.0, 24.0),
                coord_origin="TOPLEFT",
            ),
        ],
    )


# ----------------------------------------------------------------------
# furniture recognition
# ----------------------------------------------------------------------
def test_page_number_footer_is_proposed_bottomleft() -> None:
    patches = run_rule_baseline(_bottomleft_doc())
    furniture = [p for p in patches if p.op == "set_furniture"]
    assert [p.target_ids for p in furniture] == [["t4"]]
    assert furniture[0].payload == {"furniture": True, "sub_role": "page_number"}


def test_bottomleft_and_topleft_produce_identical_decisions() -> None:
    bottomleft = run_rule_baseline(_bottomleft_doc())
    topleft = run_rule_baseline(_topleft_doc())
    assert [(p.op, p.target_ids, p.payload) for p in bottomleft] == [
        (p.op, p.target_ids, p.payload) for p in topleft
    ]


def test_proposed_furniture_patch_applies_cleanly() -> None:
    doc = _bottomleft_doc()
    patches = run_rule_baseline(doc)
    result = apply_patches(doc, patches)
    assert result.accepted, result.conflicts
    assert result.output_doc is not None
    out_ir = decode_page(result.output_doc)
    # the transaction re-indexes containers: find the furniture block by text
    footer_blocks = [
        b for b in out_ir.furniture_blocks() if b.payload.text == FOOTER_NO
    ]
    assert len(footer_blocks) == 1
    assert footer_blocks[0].payload.sub_role == "page_number"


def test_clean_page_with_correct_furniture_gets_zero_patches() -> None:
    """Content flow untouched, header/footer already furniture: zero proposals."""
    doc = _bottomleft_doc()
    # make the page-number line already furniture -> nothing left to repair
    doc["texts"][4]["content_layer"] = "furniture"
    doc["texts"][4]["label"] = "page_number"
    doc["texts"][4]["parent"] = {"$ref": "#/furniture"}
    doc["furniture"]["children"].append({"$ref": "#/texts/4"})
    doc["body"]["children"] = [c for c in doc["body"]["children"] if c["$ref"] != "#/texts/4"]
    patches = run_rule_baseline(doc)
    assert patches == []

def test_in_flow_short_line_is_never_furniture() -> None:
    """A short paragraph that merely starts the page (no separation) stays body."""
    doc = build_document(
        [
            make_node("#/texts/0", "Lead-in line", bbox=(60.0, 720.0, 300.0, 710.0)),
            make_node("#/texts/1", CONTENT, bbox=(60.0, 706.0, 480.0, 690.0)),
            make_node("#/texts/2", CONTENT_2, bbox=(60.0, 680.0, 480.0, 660.0)),
            make_node("#/texts/3", CONTENT, bbox=(60.0, 650.0, 480.0, 630.0)),
        ]
    )
    assert run_rule_baseline(doc) == []


def test_separated_lone_line_without_signals_stays_body() -> None:
    """Even a separated short line proposes nothing without a corroboration signal."""
    doc = build_document(
        [
            make_node("#/texts/0", "Annual Report", bbox=(60.0, 720.0, 300.0, 710.0)),
            # large whitespace gap before the content flow starts
            make_node("#/texts/1", CONTENT, bbox=(60.0, 600.0, 480.0, 580.0)),
            make_node("#/texts/2", CONTENT_2, bbox=(60.0, 570.0, 480.0, 550.0)),
            make_node("#/texts/3", CONTENT, bbox=(60.0, 540.0, 480.0, 520.0)),
        ]
    )
    assert run_rule_baseline(doc) == []


def test_missed_header_line_inherits_existing_furniture_role() -> None:
    """A second short header line below an existing furniture header joins it."""
    doc = _bottomleft_doc()
    doc["body"]["children"].insert(
        0,
        {"$ref": "#/texts/6"},
    )
    doc["texts"].append(
        make_node("#/texts/6", "Vol. 2024 Edition", bbox=(60.0, 752.0, 240.0, 742.0))
    )
    patches = run_rule_baseline(doc)
    furniture = [p for p in patches if p.op == "set_furniture"]
    by_target = {p.target_ids[0]: p for p in furniture}
    assert by_target["t6"].payload["sub_role"] == "page_header"
    assert by_target["t4"].payload["sub_role"] == "page_number"


def test_heading_blocks_are_never_furniture_candidates() -> None:
    """A short, separated *heading* at the top of the page stays a heading."""
    doc = build_document(
        [
            make_node(
                "#/texts/0",
                FOOTER_NO,
                label="title",
                level=1,
                bbox=(60.0, 720.0, 300.0, 705.0),
            ),
            make_node("#/texts/1", CONTENT, bbox=(60.0, 600.0, 480.0, 580.0)),
            make_node("#/texts/2", CONTENT_2, bbox=(60.0, 570.0, 480.0, 550.0)),
        ]
    )
    patches = run_rule_baseline(doc)
    assert all(p.op != "set_furniture" for p in patches)


def test_long_band_text_is_not_furniture() -> None:
    doc = build_document(
        [
            make_node("#/texts/0", "x" * 200, bbox=(60.0, 720.0, 480.0, 700.0)),
            make_node("#/texts/1", CONTENT, bbox=(60.0, 690.0, 480.0, 670.0)),
            make_node("#/texts/2", CONTENT_2, bbox=(60.0, 660.0, 480.0, 640.0)),
            make_node("#/texts/3", FOOTER_NO, bbox=(260.0, 60.0, 280.0, 48.0)),
        ]
    )
    patches = run_rule_baseline(doc)
    assert all(p.target_ids != ["t0"] for p in patches if p.op == "set_furniture")


def test_mixed_coordinate_origins_disable_proposals() -> None:
    doc = _bottomleft_doc()
    # a properly-oriented TOPLEFT bbox on one block -> mixed origins
    doc["texts"][0]["prov"][0]["bbox"] = {
        "l": 60.0,
        "t": 60.0,
        "r": 480.0,
        "b": 80.0,
        "coord_origin": "TOPLEFT",
    }
    patches = run_rule_baseline(doc)
    assert patches == []


def test_furniture_params_disable_or_widen_detection() -> None:
    doc = _bottomleft_doc()
    assert run_rule_baseline(doc, {"furniture_enabled": False}) == []
    # a band of zero still keeps the regex-corroborated page number? No:
    # band 0.0 excludes everything from candidate collection
    assert run_rule_baseline(doc, {"furniture_band": 0.0}) == []


# ----------------------------------------------------------------------
# reading order
# ----------------------------------------------------------------------
def _single_column_doc(order: list[str], texts: dict[str, str]) -> dict:
    """Five stacked single-column blocks; ``order`` fixes the body sequence.

    Content rows live in the upper half of the physical page; the "12"
    key sits at the real physical page bottom (footer band) when used.
    """
    t_values = {"A": 720.0, "B": 680.0, "C": 640.0, "D": 600.0, "E": 560.0, "12": 60.0}
    nodes = []
    for i, key in enumerate(order):
        nodes.append(
            make_node(f"#/texts/{i}", texts[key], bbox=(60.0, t_values[key], 480.0, t_values[key] - 10.0))
        )
    return build_document(nodes)


def test_single_column_clear_inversion_is_repaired() -> None:
    doc = _single_column_doc(["A", "C", "B", "D", "E"], {k: f"block {k}" for k in "ABCDE"})
    patches = run_rule_baseline(doc)
    reorders = [p for p in patches if p.op == "reorder"]
    assert len(reorders) == 1
    assert reorders[0].payload["order"] == ["t0", "t2", "t1", "t3", "t4"]


def test_single_column_correct_order_is_untouched() -> None:
    doc = _single_column_doc(["A", "B", "C", "D", "E"], {k: f"block {k}" for k in "ABCDE"})
    assert run_rule_baseline(doc) == []


def test_single_column_small_gap_inversion_is_ignored() -> None:
    """Inversions below the minimum vertical gap never trigger a reorder."""
    doc = build_document(
        [
            make_node("#/texts/0", "block A", bbox=(60.0, 720.0, 480.0, 710.0)),
            make_node("#/texts/1", "block C", bbox=(60.0, 675.0, 480.0, 665.0)),
            make_node("#/texts/2", "block B", bbox=(60.0, 670.0, 480.0, 660.0)),
            make_node("#/texts/3", "block D", bbox=(60.0, 600.0, 480.0, 590.0)),
        ]
    )
    assert run_rule_baseline(doc) == []


def test_reorder_min_blocks_guard() -> None:
    doc = build_document(
        [
            make_node("#/texts/0", "A", bbox=(60.0, 720.0, 480.0, 710.0)),
            make_node("#/texts/1", "C", bbox=(60.0, 640.0, 480.0, 630.0)),
            make_node("#/texts/2", "B", bbox=(60.0, 680.0, 480.0, 670.0)),
        ]
    )
    assert run_rule_baseline(doc) == []
    # lowering the threshold lets the same page be repaired
    patches = run_rule_baseline(doc, {"reorder_min_blocks": 3})
    assert [p.op for p in patches] == ["reorder"]


def _multi_column_doc() -> dict:
    """Spanning title + two columns; body reads row-interleaved (wrong)."""
    title = make_node("#/texts/0", "Quarterly Report Title", bbox=(40.0, 750.0, 500.0, 740.0))
    left = [
        make_node("#/texts/1", "left row 1", bbox=(40.0, 700.0, 230.0, 690.0)),
        make_node("#/texts/3", "left row 2", bbox=(40.0, 650.0, 230.0, 640.0)),
        make_node("#/texts/5", "left row 3", bbox=(40.0, 600.0, 230.0, 590.0)),
    ]
    right = [
        make_node("#/texts/2", "right row 1", bbox=(290.0, 700.0, 500.0, 690.0)),
        make_node("#/texts/4", "right row 2", bbox=(290.0, 650.0, 500.0, 640.0)),
        make_node("#/texts/6", "right row 3", bbox=(290.0, 600.0, 500.0, 590.0)),
    ]
    return build_document([title, *left[:1], *right[:1], *left[1:2], *right[1:2], *left[2:], *right[2:]])


def test_multi_column_rowwise_order_is_repaired_column_major() -> None:
    doc = _multi_column_doc()
    patches = run_rule_baseline(doc)
    reorders = [p for p in patches if p.op == "reorder"]
    assert len(reorders) == 1
    assert reorders[0].payload["order"] == ["t0", "t1", "t3", "t5", "t2", "t4", "t6"]


def test_multi_column_reorder_applies_and_keeps_title_first() -> None:
    doc = _multi_column_doc()
    patches = run_rule_baseline(doc)
    result = apply_patches(doc, patches)
    assert result.accepted, result.conflicts
    assert result.output_doc is not None
    out_ir = decode_page(result.output_doc)
    texts = [b.payload.text for b in out_ir.body_blocks()]
    assert texts[0] == "Quarterly Report Title"
    assert texts[1:4] == ["left row 1", "left row 2", "left row 3"]
    assert texts[4:7] == ["right row 1", "right row 2", "right row 3"]


def test_single_column_inverted_order_applies_cleanly() -> None:
    doc = _single_column_doc(["A", "C", "B", "D", "E"], {k: f"block {k}" for k in "ABCDE"})
    patches = [p for p in run_rule_baseline(doc) if p.op == "reorder"]
    result = apply_patches(doc, patches)
    assert result.accepted, result.conflicts
    assert result.output_doc is not None
    out_ir = decode_page(result.output_doc)
    # the transaction re-indexes node refs: verify the repaired reading order
    assert [b.payload.text for b in out_ir.body_blocks()] == [
        "block A",
        "block B",
        "block C",
        "block D",
        "block E",
    ]


# ----------------------------------------------------------------------
# furniture + reorder reconciliation
# ----------------------------------------------------------------------
def test_furniture_bound_block_leaves_the_reorder_permutation() -> None:
    """Footer '12' sits at the bottom of an inverted page: furniture first,
    then a reorder whose permutation excludes the furniture-bound block."""
    doc = _single_column_doc(["A", "C", "B", "D", "12"], {"A": "block A", "B": "block B", "C": "block C", "D": "block D", "12": FOOTER_NO})
    patches = run_rule_baseline(doc)
    ops = [p.op for p in patches]
    assert ops == ["set_furniture", "reorder"]
    reorder = patches[1]
    assert "t4" not in reorder.payload["order"]
    assert sorted(reorder.payload["order"]) == ["t0", "t1", "t2", "t3"]
    result = apply_patches(doc, patches)
    assert result.accepted, result.conflicts


def test_strategy_notes_record_empty_decision() -> None:
    from refolio.core.audit import ModelTelemetry
    from refolio.core.run_config import RunConfig, StrategySpec
    from refolio.strategy.base import StrategyContext
    from refolio.strategy.rule_baseline import RuleBaselineStrategy

    doc = _single_column_doc(["A", "B", "C", "D", "E"], {k: f"block {k}" for k in "ABCDE"})
    telemetry = ModelTelemetry()
    context = StrategyContext(
        page_ir=decode_page(doc),
        run_config=RunConfig(strategy=StrategySpec(name="rule_baseline", params={})),
        telemetry=telemetry,
    )
    assert list(RuleBaselineStrategy().propose_patches(context)) == []
    assert any("no clear geometric signal" in note for note in telemetry.strategy_notes)


def test_rule_baseline_makes_zero_model_requests() -> None:
    from refolio.core.audit import ModelTelemetry
    from refolio.core.run_config import RunConfig, StrategySpec
    from refolio.strategy.base import StrategyContext
    from refolio.strategy.rule_baseline import RuleBaselineStrategy

    telemetry = ModelTelemetry()
    context = StrategyContext(
        page_ir=decode_page(_bottomleft_doc()),
        run_config=RunConfig(strategy=StrategySpec(name="rule_baseline", params={})),
        telemetry=telemetry,
    )
    patches = list(RuleBaselineStrategy().propose_patches(context))
    assert patches
    assert telemetry.model_requests == 0
    assert telemetry.total_tokens == 0


def test_reorder_patch_targets_match_payload() -> None:
    doc = _multi_column_doc()
    patches = run_rule_baseline(doc)
    reorder = next(p for p in patches if isinstance(p, Patch) and p.op == "reorder")
    assert reorder.target_ids == reorder.payload["order"]
