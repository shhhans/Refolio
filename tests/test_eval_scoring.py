"""Tests for the five-dimension quality scorer and hard gates."""

from __future__ import annotations

from pathlib import Path

import pytest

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
    TableCell,
    TablePayload,
)
from refolio.eval.scoring import (
    DEFAULT_DIMENSION_WEIGHTS,
    _boundary_f1,
    aggregate_quality,
    aggregate_weights,
    block_structure_score,
    body_furniture_f1,
    clean_page_no_harm,
    reading_order_score,
    score_page,
    table_structure_score,
)


def _prov() -> list[ProvEntry]:
    return [
        ProvEntry(bbox=BBox(l=0.0, t=0.0, r=10.0, b=10.0), page_no=1, source_refs=["#/texts/0"])
    ]


def _heading(text: str, level: int = 1, block_id: str | None = None) -> IRBlock:
    return IRBlock(
        id=block_id or f"h-{text}",
        kind="heading",
        payload=HeadingPayload(text=text, level=level),
        provenance=_prov(),
    )


def _para(text: str, block_id: str | None = None) -> IRBlock:
    return IRBlock(
        id=block_id or f"p-{text}",
        kind="paragraph",
        payload=ParagraphPayload(text=text),
        provenance=_prov(),
    )


def _furniture(text: str, sub_role: str = "page_footer", block_id: str | None = None) -> IRBlock:
    return IRBlock(
        id=block_id or f"f-{text}",
        kind="furniture",
        payload=FurniturePayload(text=text, sub_role=sub_role),
        provenance=_prov(),
    )


def _list(texts: list[str], *, ordered: bool = False, block_id: str | None = None) -> IRBlock:
    return IRBlock(
        id=block_id or f"l-{texts}",
        kind="list",
        payload=ListPayload(
            items=[ListItem(text=t) for t in texts],
            ordered=ordered,
        ),
        provenance=_prov(),
    )


def _table(
    cells: list[tuple[int, int, str]],
    rows: int,
    cols: int,
    block_id: str | None = None,
) -> IRBlock:
    return IRBlock(
        id=block_id or "tb",
        kind="table",
        payload=TablePayload(
            rows=rows,
            cols=cols,
            cells=[TableCell(text=text, row=r, col=c) for r, c, text in cells],
        ),
        provenance=_prov(),
    )


def _page(*blocks: IRBlock) -> PageIR:
    return PageIR(page_no=1, blocks=list(blocks))


# ----------------------------------------------------------------------
# body_furniture_f1
# ----------------------------------------------------------------------
def test_body_furniture_f1_perfect_match() -> None:
    gold = _page(_heading("Title"), _para("Body text"), _furniture("Page 1"))
    cand = _page(_heading("Title"), _para("Body text"), _furniture("Page 1"))
    assert body_furniture_f1(gold, cand) == 1.0


def test_body_furniture_f1_layer_confusion() -> None:
    """A block in the wrong layer counts as FN + FP (not a match)."""
    gold = _page(_furniture("Page 1"))
    cand = _page(_para("Page 1"))
    # "Page 1" exists in both but as body in the candidate: TP=0, FN=1, FP=1
    assert body_furniture_f1(gold, cand) == 0.0


def test_body_furniture_f1_empty_pages() -> None:
    assert body_furniture_f1(_page(), _page()) == 1.0
    assert body_furniture_f1(_page(_para("x")), _page()) == 0.0
    assert body_furniture_f1(_page(), _page(_para("x"))) == 0.0


def test_body_furniture_f1_duplicate_blocks_use_multisets() -> None:
    gold = _page(_para("same"), _para("same"), _para("same"))
    cand = _page(_para("same"), _para("same"))
    # TP=2, FN=1, FP=0 -> precision 1.0, recall 2/3 -> F1 = 0.8
    f1 = body_furniture_f1(gold, cand)
    assert f1 == pytest.approx(0.8, abs=1e-6)


# ----------------------------------------------------------------------
# reading_order_score
# ----------------------------------------------------------------------
def test_reading_order_perfect_and_empty() -> None:
    gold = _page(_para("a"), _para("b"), _para("c"))
    assert reading_order_score(gold, _page(_para("a"), _para("b"), _para("c"))) == 1.0
    assert reading_order_score(_page(), _page()) == 1.0
    assert reading_order_score(_page(_para("a")), _page()) == 0.0
    assert reading_order_score(_page(), _page(_para("a"))) == 0.0


def test_reading_order_single_block() -> None:
    gold = _page(_para("only"))
    assert reading_order_score(gold, _page(_para("only"))) == 1.0


def test_reading_order_reversed() -> None:
    gold = _page(_para("a"), _para("b"), _para("c"))
    cand = _page(_para("c"), _para("b"), _para("a"))
    # LCS of reversed 3-sequence = 1 -> 2*1/6
    assert reading_order_score(gold, cand) == pytest.approx(2 / 6, abs=1e-6)


def test_reading_order_furniture_ignored() -> None:
    """Reading order is a body-only concern; furniture order changes nothing."""
    gold = _page(_para("a"), _para("b"), _furniture("f1"))
    cand = _page(_furniture("f2"), _para("a"), _para("b"), _furniture("f1"))
    assert reading_order_score(gold, cand) == 1.0


# ----------------------------------------------------------------------
# block_structure_score
# ----------------------------------------------------------------------
def test_block_structure_split_merge_penalty() -> None:
    """A merged candidate block breaks boundary alignment."""
    gold = _page(_para("hello world"), _para("second part"))
    cand = _page(_para("hello world second part"))
    assert block_structure_score(gold, cand) < 1.0


def test_block_structure_role_error_penalized() -> None:
    gold = _page(_heading("Section"))
    cand = _page(_para("Section"))
    score = block_structure_score(gold, cand)
    # boundary F1 = 1.0 (same content), role accuracy = 0
    assert score < 1.0


def test_block_structure_list_fidelity_levels() -> None:
    gold = _page(
        IRBlock(
            id="l1",
            kind="list",
            payload=ListPayload(
                items=[
                    ListItem(text="item one", level=0),
                    ListItem(text="nested item", level=1),
                ]
            ),
        )
    )
    cand = _page(
        IRBlock(
            id="l1",
            kind="list",
            payload=ListPayload(
                items=[
                    ListItem(text="item one", level=0),
                    ListItem(text="nested item", level=1),
                ]
            ),
        )
    )
    assert block_structure_score(gold, cand) == 1.0


def test_block_structure_wrong_list_level_penalized() -> None:
    gold = _page(
        IRBlock(
            id="l1",
            kind="list",
            payload=ListPayload(items=[ListItem(text="nested item", level=1)]),
        )
    )
    cand = _page(
        IRBlock(
            id="l1",
            kind="list",
            payload=ListPayload(items=[ListItem(text="nested item", level=0)]),
        )
    )
    score = block_structure_score(gold, cand)
    assert score < 1.0


def test_block_structure_caption_binding() -> None:
    gold_image = IRBlock(
        id="img1", kind="image", payload=ImagePayload(image_uri="figures/one.png")
    )
    gold_caption = IRBlock(
        id="cap1",
        kind="paragraph",
        payload=ParagraphPayload(text="Figure 1"),
        caption_of="img1",
    )
    gold = _page(gold_image, gold_caption)
    cand_image = IRBlock(
        id="img1", kind="image", payload=ImagePayload(image_uri="figures/one.png")
    )
    cand_caption = IRBlock(
        id="cap1",
        kind="paragraph",
        payload=ParagraphPayload(text="Figure 1"),
        caption_of="img1",
    )
    assert block_structure_score(gold, _page(cand_image, cand_caption)) == 1.0
    # caption bound to the wrong target (distinct URI -> distinct signature)
    other_image = IRBlock(
        id="img2", kind="image", payload=ImagePayload(image_uri="figures/two.png")
    )
    cand_wrong = IRBlock(
        id="cap1",
        kind="paragraph",
        payload=ParagraphPayload(text="Figure 1"),
        caption_of="img2",
    )
    assert block_structure_score(gold, _page(cand_image, other_image, cand_wrong)) < 1.0


def test_block_structure_hallucinated_captions() -> None:
    """Gold without captions + candidate with captions scores 0, not None."""
    gold = _page(_para("plain text"))
    cand = _page(
        _para("plain text"),
        IRBlock(
            id="cap",
            kind="paragraph",
            payload=ParagraphPayload(text="invented"),
            caption_of="p-plain text",
        ),
    )
    assert block_structure_score(gold, cand) < 1.0


# ----------------------------------------------------------------------
# table_structure_score
# ----------------------------------------------------------------------
def test_table_structure_none_when_no_tables() -> None:
    gold = _page(_para("text only"))
    cand = _page(_para("text only"))
    assert table_structure_score(gold, cand) is None


def test_table_structure_perfect_match() -> None:
    cells = [(0, 0, "Region"), (0, 1, "Output"), (1, 0, "EMEA"), (1, 1, "42%")]
    gold = _page(_table(cells, 2, 2))
    cand = _page(_table(cells, 2, 2))
    assert table_structure_score(gold, cand) == 1.0


def test_table_structure_flattened_grid_scores_low() -> None:
    """A 2x2 grid flattened to 1x4 destroys the grid shape: far below 1.0."""
    cells = [(0, 0, "Region"), (0, 1, "Output"), (1, 0, "EMEA"), (1, 1, "42%")]
    gold = _page(_table(cells, 2, 2))
    flattened = [(0, 0, "Region"), (0, 1, "Output"), (0, 2, "EMEA"), (0, 3, "42%")]
    cand = _page(_table(flattened, 1, 4))
    score = table_structure_score(gold, cand)
    assert score is not None
    assert score < 0.6


def test_table_structure_cell_positions_not_just_multiset() -> None:
    """Identical cell-text multiset at different positions: well below 1.0."""
    gold_cells = [(0, 0, "Region"), (0, 1, "Output"), (1, 0, "EMEA"), (1, 1, "42%")]
    gold = _page(_table(gold_cells, 2, 2))
    moved = [(0, 0, "42%"), (0, 1, "EMEA"), (1, 0, "Output"), (1, 1, "Region")]
    cand = _page(_table(moved, 2, 2))
    score = table_structure_score(gold, cand)
    assert score is not None
    assert score < 0.8


def test_table_structure_single_swap_scores_lower() -> None:
    gold_cells = [(0, 0, "Region"), (0, 1, "Output"), (1, 0, "EMEA"), (1, 1, "42%")]
    gold = _page(_table(gold_cells, 2, 2))
    swapped = [(0, 0, "Region"), (0, 1, "EMEA"), (1, 0, "Output"), (1, 1, "42%")]
    cand = _page(_table(swapped, 2, 2))
    score = table_structure_score(gold, cand)
    assert score is not None
    assert score < 1.0


def test_table_structure_span_change_lowers_score() -> None:
    gold_cells = [(0, 0, "Region"), (0, 1, "Output"), (1, 0, "EMEA"), (1, 1, "42%")]
    gold = _page(_table(gold_cells, 2, 2))
    spanned = [
        TableCell(text="Region", row=0, col=0, row_span=2),
        TableCell(text="Output", row=0, col=1),
        TableCell(text="EMEA", row=1, col=0),
        TableCell(text="42%", row=1, col=1),
    ]
    cand = _page(
        IRBlock(
            id="tb",
            kind="table",
            payload=TablePayload(rows=2, cols=2, cells=spanned),
        )
    )
    score = table_structure_score(gold, cand)
    assert score is not None
    assert score < 1.0


def test_table_structure_hallucinated_table() -> None:
    """Gold has no table but the candidate invents one: explicit 0, not None."""
    gold = _page(_para("text only"))
    cand = _page(_para("text only"), _table([(0, 0, "invented")], 1, 1))
    score = table_structure_score(gold, cand)
    assert score == 0.0


def test_table_structure_missing_table() -> None:
    """Gold has a table the candidate dropped: explicit 0, not None."""
    gold = _page(_table([(0, 0, "Region")], 1, 1))
    cand = _page(_para("text only"))
    score = table_structure_score(gold, cand)
    assert score == 0.0


def test_table_structure_partial_cell_match() -> None:
    gold = _page(_table([(0, 0, "Region"), (0, 1, "Output")], 1, 2))
    cand = _page(_table([(0, 0, "Region"), (0, 1, "Revenue")], 1, 2))
    score = table_structure_score(gold, cand)
    assert score is not None
    assert 0.0 < score < 1.0


def test_table_structure_two_tables_one_missing() -> None:
    """Two gold tables, one candidate table: the missing one scores 0."""
    t1 = _table([(0, 0, "A")], 1, 1, block_id="t1")
    t2 = _table([(0, 0, "B")], 1, 1, block_id="t2")
    gold = _page(t1, t2)
    cand = _page(_table([(0, 0, "A")], 1, 1, block_id="t1"))
    score = table_structure_score(gold, cand)
    assert score is not None
    assert score == pytest.approx(0.5, abs=1e-9)


# ----------------------------------------------------------------------
# clean_page_no_harm
# ----------------------------------------------------------------------
def test_clean_page_no_harm_perfect() -> None:
    gold = _page(_heading("T"), _para("B"), _furniture("Page 1"))
    assert (
        clean_page_no_harm(
            gold, _page(_heading("T"), _para("B"), _furniture("Page 1")), is_clean_page=True
        )
        == 1.0
    )


def test_clean_page_no_harm_none_for_defect_pages() -> None:
    gold = _page(_para("x"))
    assert clean_page_no_harm(gold, _page(_para("x")), is_clean_page=False) is None


def test_clean_page_no_harm_any_modification_is_zero() -> None:
    """Strict zero-harm: changing a single word on a clean page scores 0.0."""
    gold = _page(_heading("T"), _para("Operations stabilized"), _furniture("Page 1"))
    cand = _page(_heading("T"), _para("Operations stabilised"), _furniture("Page 1"))
    assert clean_page_no_harm(gold, cand, is_clean_page=True) == 0.0


def test_clean_page_no_harm_block_removal_is_zero() -> None:
    gold = _page(_heading("T"), _para("B"))
    cand = _page(_heading("T"))
    assert clean_page_no_harm(gold, cand, is_clean_page=True) == 0.0


def test_clean_page_no_harm_reorder_is_zero() -> None:
    gold = _page(_para("first"), _para("second"))
    cand = _page(_para("second"), _para("first"))
    assert clean_page_no_harm(gold, cand, is_clean_page=True) == 0.0


def test_clean_page_no_harm_ignores_non_reader_visible_metadata() -> None:
    """The reader-visible projection excludes ids/provenance/order indices:
    differing metadata with identical content is not zero-harm damage."""
    gold = _page(_para("same text"))
    cand_block = IRBlock(
        id="different-id",
        kind="paragraph",
        payload=ParagraphPayload(text="same text"),
        provenance=_prov(),
    )
    assert clean_page_no_harm(gold, _page(cand_block), is_clean_page=True) == 1.0


# ----------------------------------------------------------------------
# aggregate + hard gate
# ----------------------------------------------------------------------
def test_aggregate_quality_renormalizes() -> None:
    # table and clean dimensions are None: remaining weights renormalize
    values = {
        "body_furniture_f1": 1.0,
        "reading_order_score": 1.0,
        "block_structure_score": 1.0,
        "table_structure_score": None,
        "clean_page_no_harm": None,
    }
    assert aggregate_quality(values) == 1.0
    weights = aggregate_weights(values)
    assert weights["body_furniture_f1"] == pytest.approx(0.25 / 0.75, abs=1e-9)
    assert abs(sum(weights.values()) - 1.0) < 1e-9


def test_aggregate_quality_zero_when_all_fail() -> None:
    values: dict[str, float | None] = dict.fromkeys(DEFAULT_DIMENSION_WEIGHTS, 0.0)
    assert aggregate_quality(values) == 0.0


def test_score_page_hard_gate_invariants() -> None:
    gold = _page(_para("x"))
    score = score_page(
        case_id="c",
        gold=gold,
        candidate=_page(_para("x")),
        invariants_passed=False,
        invariant_failures=["lost geometry bbox(l=1)"],
        leakage_passed=True,
        is_clean_page=False,
    )
    assert not score.hard_gate_passed
    assert score.quality_score == 0.0
    assert "lost geometry bbox(l=1)" in score.hard_gate_failures
    # dimensions are still computed for diagnostics
    assert score.body_furniture_f1 == 1.0


def test_score_page_hard_gate_leakage_fails_everything() -> None:
    gold = _page(_para("x"))
    score = score_page(
        case_id="c",
        gold=gold,
        candidate=_page(_para("x")),
        invariants_passed=True,
        invariant_failures=[],
        leakage_passed=False,
        is_clean_page=True,
    )
    assert not score.hard_gate_passed
    assert score.quality_score == 0.0
    assert score.clean_page_no_harm == 1.0  # diagnostic only


def test_score_page_perfect_noop_roundtrip() -> None:
    gold = _page(_heading("T", 1), _para("B"), _furniture("Page 1"))
    score = score_page(
        case_id="c",
        gold=gold,
        candidate=_page(_heading("T", 1), _para("B"), _furniture("Page 1")),
        invariants_passed=True,
        invariant_failures=[],
        leakage_passed=True,
        is_clean_page=False,
    )
    assert score.hard_gate_passed
    assert score.quality_score == 1.0
    assert score.clean_page_no_harm is None


def test_score_page_missing_candidate_scores_zero() -> None:
    gold = _page(_para("body"), _furniture("Page 1"))
    score = score_page(
        case_id="c",
        gold=gold,
        candidate=None,
        invariants_passed=False,
        invariant_failures=["transaction rejected"],
        leakage_passed=True,
        is_clean_page=False,
    )
    assert score.quality_score == 0.0
    assert score.body_furniture_f1 == 0.0


def test_score_page_structure_diff_summary() -> None:
    gold = _page(_para("a"), _para("b"), _furniture("Page 1"))
    cand = _page(_para("a"), _furniture("Page 1"))
    score = score_page(
        case_id="c",
        gold=gold,
        candidate=cand,
        invariants_passed=True,
        invariant_failures=[],
        leakage_passed=True,
        is_clean_page=False,
    )
    assert "body missing=1" in score.structure_diff
    assert "order LCS" in score.structure_diff


def test_table_structure_none_renormalized_in_page_score() -> None:
    """A table-free page keeps full quality with renormalized weights."""
    gold = _page(_para("x"))
    score = score_page(
        case_id="c",
        gold=gold,
        candidate=_page(_para("x")),
        invariants_passed=True,
        invariant_failures=[],
        leakage_passed=True,
        is_clean_page=False,
    )
    assert score.table_structure_score is None
    assert score.quality_score == 1.0

# ----------------------------------------------------------------------
# _boundary_f1: true split/merge boundary alignment (issue #5 hardening)
# ----------------------------------------------------------------------
def test_boundary_f1_identical_segmentation_scores_one() -> None:
    """Same blocks, same cuts -> perfect boundary alignment."""
    gold = _page(_para("hello world"), _para("second part"), _para("third part"))
    cand = _page(_para("hello world"), _para("second part"), _para("third part"))
    assert _boundary_f1(gold, cand) == 1.0


def test_boundary_f1_single_block_identical_scores_one() -> None:
    """A single body block has no internal boundary: 0/0 must score 1.0."""
    gold = _page(_para("one single block of prose"))
    cand = _page(_para("one single block of prose"))
    assert _boundary_f1(gold, cand) == 1.0


def test_boundary_f1_no_body_text_scores_one() -> None:
    """Image-only (or empty) pages carry no text boundaries on either side."""
    image = IRBlock(id="img", kind="image", payload=ImagePayload())
    assert _boundary_f1(_page(image), _page(image)) == 1.0
    assert _boundary_f1(_page(), _page()) == 1.0


def test_boundary_f1_lone_block_wrongly_split_scores_zero() -> None:
    """Splitting the only gold block in two makes every boundary unmatched."""
    gold = _page(_para("hello world"))
    cand = _page(_para("hello"), _para("world"))
    assert _boundary_f1(gold, cand) == 0.0


def test_boundary_f1_two_blocks_wrongly_merged_scores_zero() -> None:
    """Merging the only two gold blocks erases the gold boundary."""
    gold = _page(_para("hello"), _para("world"))
    cand = _page(_para("hello world"))
    assert _boundary_f1(gold, cand) == 0.0


def test_boundary_f1_split_matches_surviving_cut() -> None:
    """A whitespace-boundary split preserves the unified word stream, so the
    untouched gold cut is matched (TP) and only the invented cut counts FP."""
    gold = _page(_para("hello world"), _para("second part"))
    cand = _page(_para("hello"), _para("world"), _para("second part"))
    # word stream [hello, world, second, part]: gold cut {2}, cand cuts {1, 2}
    assert _boundary_f1(gold, cand) == pytest.approx(2 / 3, abs=1e-6)


def test_boundary_f1_distinct_from_body_furniture_on_pure_split() -> None:
    """Split every body block at word boundaries: the content multiset
    collapses to 0 while the boundary signal keeps partial credit for the
    surviving gold cuts -> the two signals are clearly distinct."""
    gold = _page(_para("hello world"), _para("second part"), _para("third part"))
    cand = _page(
        _para("hello"),
        _para("world"),
        _para("second"),
        _para("part"),
        _para("third"),
        _para("part"),
    )
    boundary = _boundary_f1(gold, cand)
    furniture = body_furniture_f1(gold, cand)
    assert furniture == 0.0  # no candidate signature matches a gold signature
    # word stream [hello,world,second,part,third,part]: G={2,4}, C={1..5}
    # -> TP=2, FP=3, FN=0 -> F1 = 4/7
    assert boundary == pytest.approx(4 / 7, abs=1e-6)
    assert boundary > furniture


def test_boundary_f1_distinct_from_body_furniture_on_pure_merge() -> None:
    """Merge adjacent block pairs: boundary keeps the untouched cuts while
    the content multiset again collapses."""
    gold = _page(_para("hello"), _para("world"), _para("second"), _para("part"))
    cand = _page(_para("hello world"), _para("second part"))
    boundary = _boundary_f1(gold, cand)
    furniture = body_furniture_f1(gold, cand)
    assert furniture == 0.0
    # word stream [hello,world,second,part]: G={1,2,3}, C={2} -> F1 = 0.5
    assert boundary == pytest.approx(0.5, abs=1e-6)
    assert boundary > furniture


def test_boundary_f1_missing_body_flips_signal_ordering() -> None:
    """Dropping a whole body block leaves the content multiset mostly
    intact (high body_furniture_f1) while boundary alignment drops -- the
    opposite pattern of a pure split/merge, so the two defect classes are
    distinguishable from the (boundary, furniture) signal pair alone."""
    gold = _page(_para("alpha"), _para("bravo"), _para("charlie"))
    missing = _page(_para("alpha"), _para("charlie"))
    boundary_missing = _boundary_f1(gold, missing)
    furniture_missing = body_furniture_f1(gold, missing)
    # word stream gold [alpha,bravo,charlie] G={1,2}; cand [alpha,charlie]
    # C={1} -> TP=1, FN=1 -> F1 = 2/3
    assert boundary_missing == pytest.approx(2 / 3, abs=1e-6)
    assert furniture_missing == pytest.approx(0.8, abs=1e-6)
    assert boundary_missing < furniture_missing
    # ...whereas a pure split pushes body_furniture_f1 to 0 with partial
    # boundary credit: the ordering is exactly reversed
    split_gold = _page(_para("hello world"), _para("second part"), _para("third part"))
    split_cand = _page(
        _para("hello"),
        _para("world"),
        _para("second"),
        _para("part"),
        _para("third"),
        _para("part"),
    )
    assert _boundary_f1(split_gold, split_cand) > body_furniture_f1(split_gold, split_cand)


def test_boundary_f1_multiword_blocks_split_at_spaces() -> None:
    """Splitting multi-word blocks keeps cut positions comparable through
    the unified word stream."""
    gold = _page(_para("alpha bravo"), _para("charlie delta"))
    cand = _page(_para("alpha"), _para("bravo"), _para("charlie"), _para("delta"))
    # word stream [alpha,bravo,charlie,delta]: gold cut {2}, cand cuts {1,2,3}
    assert _boundary_f1(gold, cand) == pytest.approx(0.5, abs=1e-6)


def test_boundary_f1_fixture_split_fragments_signal_split(tmp_path: Path) -> None:
    """On the synthetic defect fixture the NoOp candidate (split fragments)
    produces materially different boundary vs furniture signals (the old
    implementation returned the same number for both)."""
    from refolio.core.docling_codec import decode_page
    from refolio.eval.dataset import load_dataset
    from tests.eval_fixtures import make_eval_dataset

    root = make_eval_dataset(tmp_path)
    dataset = load_dataset(root)
    gold = dataset.cases[0].load_gold_page_ir()
    candidate_ir = decode_page(dataset.cases[0].load_source_document())
    boundary = _boundary_f1(gold, candidate_ir)
    furniture = body_furniture_f1(gold, candidate_ir)
    assert abs(boundary - furniture) > 0.1


# ----------------------------------------------------------------------
# score_page: leakage failure details must reach hard_gate_failures
# ----------------------------------------------------------------------
def test_score_page_leakage_hits_listed_in_hard_gate_failures() -> None:
    """Issue #5 #1: per-hit leakage details (file:line + fragment) must be
    carried into per-page hard_gate_failures, not swallowed by a generic line."""
    score = score_page(
        case_id="c",
        gold=_page(_para("gold text")),
        candidate=_page(_para("gold text")),
        invariants_passed=True,
        invariant_failures=[],
        leakage_passed=False,
        leakage_failures=[
            "leakage hit in src/refolio/strategy/cheat.py:12 (case p079): Revision 11 pending",
        ],
        is_clean_page=False,
    )
    assert not score.hard_gate_passed
    assert score.quality_score == 0.0
    assert score.hard_gate_failures == [
        "leakage hit in src/refolio/strategy/cheat.py:12 (case p079): Revision 11 pending"
    ]


def test_score_page_leakage_failure_without_details_falls_back() -> None:
    score = score_page(
        case_id="c",
        gold=_page(_para("gold text")),
        candidate=_page(_para("gold text")),
        invariants_passed=True,
        invariant_failures=[],
        leakage_passed=False,
        is_clean_page=False,
    )
    assert score.hard_gate_failures == ["anti-leakage self-check failed"]


def test_score_page_invariant_and_leakage_failures_both_listed() -> None:
    score = score_page(
        case_id="c",
        gold=_page(_para("gold text")),
        candidate=None,
        invariants_passed=False,
        invariant_failures=["transaction rejected"],
        leakage_passed=False,
        leakage_failures=["leakage hit in x.py:3 (case c): some fragment here"],
        is_clean_page=False,
    )
    assert score.hard_gate_failures == [
        "transaction rejected",
        "leakage hit in x.py:3 (case c): some fragment here",
    ]
