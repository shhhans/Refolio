"""Five-dimension quality scoring of one candidate page against gold.

All dimensions are computed purely from the reader-visible ``PageIR`` views —
never from the Docling tree internals, patch logs or model telemetry.

Hard gates (failure ⇒ ``quality_score = 0.0``, ``hard_gate_passed = False``):

1. the candidate passed ``core.invariants`` (structural legality +
   geometry/resource fidelity; deliberately **no** character-level text
   conservation gate) — enforced by the atomic transaction;
2. the global anti-leakage self-check passed (a global failure fails every
   page, see :mod:`refolio.eval.leakage`).

Quality dimensions (each in ``[0, 1]``; ``None`` = not applicable):

- ``body_furniture_f1``    body-vs-furniture classification F1 over
                           content-signature multisets.
- ``reading_order_score``  reading-order agreement of aligned body blocks:
                           ``2*LCS / (|gold| + |cand|)`` on content
                           signatures (0 blocks on both sides => 1.0).
- ``block_structure_score``weighted mix of boundary F1 (block split/merge
                           alignment), role accuracy (heading/paragraph/
                           list/table/image), list fidelity (items, levels,
                           ordered flags, markers) and caption binding.
- ``table_structure_score``only for pages with tables; ``None`` when gold
                           and candidate both have none. Combines grid-shape
                           ``(rows, cols)`` agreement, cell geometry
                           ``(row, col, row_span, col_span)`` and
                           position-aligned cell text. Missing/hallucinated
                           tables score 0, never ``None``.
- ``clean_page_no_harm``   for ``is_clean_page`` cases only: candidate must
                           leave the page untouched (1.0 = reader-visible
                           view fully identical to gold; 0.0 on any
                           modification); otherwise ``None`` and the
                           dimension drops out of the aggregate.

The aggregate ``quality_score`` is the weighted mean over applicable
dimensions with **renormalized** weights (default weights documented in
:data:`DEFAULT_DIMENSION_WEIGHTS`). All scorers are deterministic and total:
no exceptions, no division by zero on empty pages.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from refolio.core.page_ir import (
    FurniturePayload,
    HeadingPayload,
    ImagePayload,
    IRBlock,
    ListItem,
    ListPayload,
    PageIR,
    ParagraphPayload,
    TablePayload,
)

#: Default quality weights; non-applicable dimensions are dropped and the
#: remaining weights are renormalized to sum to 1.
DEFAULT_DIMENSION_WEIGHTS: dict[str, float] = {
    "body_furniture_f1": 0.25,
    "reading_order_score": 0.20,
    "block_structure_score": 0.30,
    "table_structure_score": 0.15,
    "clean_page_no_harm": 0.10,
}

#: Sub-weights of the block-structure composite.
BLOCK_STRUCTURE_WEIGHTS: dict[str, float] = {
    "boundary_f1": 0.35,
    "role_accuracy": 0.30,
    "list_fidelity": 0.20,
    "caption_fidelity": 0.15,
}

DimensionName = Literal[
    "body_furniture_f1",
    "reading_order_score",
    "block_structure_score",
    "table_structure_score",
    "clean_page_no_harm",
]
DIMENSION_NAMES: tuple[DimensionName, ...] = (
    "body_furniture_f1",
    "reading_order_score",
    "block_structure_score",
    "table_structure_score",
    "clean_page_no_harm",
)


class DimensionScore(BaseModel):
    """One dimension of one page (``None`` value = not applicable)."""

    model_config = ConfigDict(extra="forbid")

    name: DimensionName
    value: float | None = None
    #: Renormalized weight actually used in the page aggregate.
    weight_applied: float | None = None
    detail: str = ""


class PageScore(BaseModel):
    """Full judge verdict for one case."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    is_clean_page: bool = False
    hard_gate_passed: bool
    hard_gate_failures: list[str] = Field(default_factory=list)
    body_furniture_f1: float | None = None
    reading_order_score: float | None = None
    block_structure_score: float | None = None
    table_structure_score: float | None = None
    clean_page_no_harm: float | None = None
    quality_score: float = 0.0
    #: Short deterministic structural diff summary for per-page diagnostics.
    structure_diff: str = ""
    latency_ms: float = 0.0
    total_tokens: int = 0
    model_requests: int = 0

    def dimensions(self) -> list[DimensionScore]:
        """Dimension scores with their applied (renormalized) weights."""
        applied = aggregate_weights({name: getattr(self, name) for name in DIMENSION_NAMES})
        return [
            DimensionScore(
                name=name,
                value=getattr(self, name),
                weight_applied=applied.get(name),
            )
            for name in DIMENSION_NAMES
        ]


# ----------------------------------------------------------------------
# primitives
# ----------------------------------------------------------------------
def _norm(text: str) -> str:
    return " ".join(text.split())


def _f1(tp: int, fp: int, fn: int) -> float:
    """Harmonic mean of precision and recall; both-empty => perfect 1.0."""
    if tp + fp == 0 and tp + fn == 0:
        return 1.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def content_signature(block: IRBlock) -> str:
    """Kind-agnostic content signature used for block alignment.

    Text blocks match by normalized text, lists by their joined item texts,
    tables by row-major cell texts, images by their URI. Kind differences
    (heading vs paragraph) do *not* affect the signature: boundary/role
    quality is measured separately.
    """
    payload = block.payload
    if isinstance(payload, (HeadingPayload, ParagraphPayload, FurniturePayload)):
        return f"T:{_norm(payload.text)}"
    if isinstance(payload, ListPayload):
        return "L:" + "|".join(_norm(item.text) for item in payload.items)
    if isinstance(payload, TablePayload):
        return "TB:" + "|".join(_norm(cell.text) for cell in payload.cells)
    if isinstance(payload, ImagePayload):
        return f"I:{payload.image_uri or ''}"
    return "X:"  # pragma: no cover - exhaustive over the payload union


def _counter(values: Iterable[Any]) -> Counter[Any]:
    """Multiset over any hashable items (strings, position tuples, ...)."""
    return Counter(values)


def _multiset_f1(gold: Counter[Any], cand: Counter[Any]) -> float:
    """Precision/recall F1 between two multisets of hashable keys.

    Shared preprocessing for every multiset-comparison component
    (boundary F1, table geometry and position-aligned cell text).
    """
    keys = set(gold) | set(cand)
    tp = sum(min(gold[k], cand[k]) for k in keys)
    fn = sum(max(0, gold[k] - cand[k]) for k in keys)
    fp = sum(max(0, cand[k] - gold[k]) for k in keys)
    return _f1(tp, fp, fn)


def _lcs_length(a: list[str], b: list[str]) -> int:
    """Classic DP longest-common-subsequence length."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        curr = [0] * (len(b) + 1)
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            if ai == b[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = curr[j - 1] if curr[j - 1] >= prev[j] else prev[j]
        prev = curr
    return prev[len(b)]


def aggregate_weights(values: dict[str, float | None]) -> dict[str, float]:
    """Renormalized weights over the applicable (non-``None``) dimensions."""
    total = sum(
        DEFAULT_DIMENSION_WEIGHTS[name] for name, value in values.items() if value is not None
    )
    return {
        name: (DEFAULT_DIMENSION_WEIGHTS[name] / total if total else 0.0)
        for name, value in values.items()
        if value is not None
    }


def aggregate_quality(values: dict[str, float | None]) -> float:
    """Weighted mean over applicable dimensions with renormalized weights."""
    numerator = 0.0
    denominator = 0.0
    for name, value in values.items():
        if value is None:
            continue
        weight = DEFAULT_DIMENSION_WEIGHTS.get(name, 0.0)
        numerator += weight * value
        denominator += weight
    return numerator / denominator if denominator else 0.0


# ----------------------------------------------------------------------
# dimensions
# ----------------------------------------------------------------------
def body_furniture_f1(gold: PageIR, candidate: PageIR) -> float:
    """Micro-F1 of the body-vs-furniture classification.

    Aligned by content signature multisets: a block present in the wrong
    layer counts as both a false negative (gold layer) and a false positive
    (candidate layer).
    """
    gold_keys: Counter[tuple[str, str]] = Counter()
    cand_keys: Counter[tuple[str, str]] = Counter()
    for block in gold.blocks:
        gold_keys["furn" if block.is_furniture else "body", content_signature(block)] += 1
    for block in candidate.blocks:
        cand_keys["furn" if block.is_furniture else "body", content_signature(block)] += 1
    return _multiset_f1(gold_keys, cand_keys)


def reading_order_score(gold: PageIR, candidate: PageIR) -> float:
    """Reading-order agreement of body blocks: ``2*LCS / (n_gold + n_cand)``."""
    gold_seq = [content_signature(b) for b in gold.body_blocks()]
    cand_seq = [content_signature(b) for b in candidate.body_blocks()]
    if not gold_seq and not cand_seq:
        return 1.0
    if not gold_seq or not cand_seq:
        return 0.0
    lcs = _lcs_length(gold_seq, cand_seq)
    return 2.0 * lcs / (len(gold_seq) + len(cand_seq))


def _block_stream_words(block: IRBlock) -> list[str]:
    """Whitespace tokens of one block's reader-visible text.

    Text blocks contribute their normalized text words, lists their item
    texts and tables their row-major cell texts; image blocks carry no text
    and contribute nothing.
    """
    payload = block.payload
    if isinstance(payload, (HeadingPayload, ParagraphPayload, FurniturePayload)):
        return _norm(payload.text).split()
    if isinstance(payload, ListPayload):
        words: list[str] = []
        for item in payload.items:
            words.extend(_norm(item.text).split())
        return words
    if isinstance(payload, TablePayload):
        words = []
        for cell in payload.cells:
            words.extend(_norm(cell.text).split())
        return words
    return []  # image payloads carry no reader-visible text


def _body_word_boundaries(page: PageIR) -> set[int]:
    """Word indices where body blocks 2..n start in the unified word stream.

    All text-bearing body blocks in reading order contribute their tokens to
    one unified word stream; a *boundary* is the stream index where a
    non-first block begins. Whitespace-boundary block splits and merges
    preserve this stream exactly, so boundary positions stay directly
    comparable while only the segmentation changes.
    """
    boundaries: set[int] = set()
    position = 0
    first = True
    for block in page.body_blocks():
        words = _block_stream_words(block)
        if first and words:
            first = False
        elif words:
            boundaries.add(position)
        position += len(words)
    return boundaries


def _boundary_f1(gold: PageIR, candidate: PageIR) -> float:
    """True split/merge boundary alignment over body blocks (kind-agnostic).

    Both pages are projected onto one unified, order-normalized *word
    stream* (text-bearing body blocks in reading order, tokens joined by
    whitespace boundaries). A boundary is the stream word index where a
    non-first block starts; the score is the F1 over the gold vs candidate
    boundary sets, matched at ABSOLUTE word offsets in each stream. This
    measures ONLY where the text flow is cut or joined:

    - a split/merge at whitespace boundaries (the realistic parser-defect
      case) preserves the token stream exactly, so the surviving gold cuts
      match precisely and each invented (or lost) cut costs
      precision/recall — a lone block wrongly split, or two blocks wrongly
      merged, score 0.0;
    - when content itself changes (missing/extra/rewritten text) the two
      streams differ and offsets shift: boundary matches then become
      approximate (offsets can coincide by chance) — content damage is
      measured by :func:`body_furniture_f1` / :func:`reading_order_score`,
      so this dimension stays complementary to the content-multiset signal
      instead of duplicating it;
    - mislayered blocks (body ↔ furniture) leave the boundary signal
      untouched while the furniture signal collapses, keeping the two
      defect classes clearly distinguishable.

    Edge cases: no text-bearing body blocks on either side (image-only or
    empty pages) and identical single-block segmentation have no boundaries
    on both sides and score a perfect 1.0 (no 0/0 division).
    """
    gold_bounds = _body_word_boundaries(gold)
    cand_bounds = _body_word_boundaries(candidate)
    if not gold_bounds and not cand_bounds:
        return 1.0
    tp = len(gold_bounds & cand_bounds)
    fp = len(cand_bounds - gold_bounds)
    fn = len(gold_bounds - cand_bounds)
    return _f1(tp, fp, fn)


def _role_accuracy(gold: PageIR, candidate: PageIR) -> float | None:
    """P(kind matches | content-aligned body blocks); None when no body blocks."""
    gold_by_sig: dict[str, Counter[str]] = {}
    for block in gold.body_blocks():
        gold_by_sig.setdefault(content_signature(block), Counter())[block.kind] += 1
    cand_by_sig: dict[str, Counter[str]] = {}
    for block in candidate.body_blocks():
        cand_by_sig.setdefault(content_signature(block), Counter())[block.kind] += 1
    signatures = set(gold_by_sig) | set(cand_by_sig)
    pairs = 0
    correct = 0
    for signature in signatures:
        g = gold_by_sig.get(signature, Counter())
        c = cand_by_sig.get(signature, Counter())
        gold_total, cand_total = sum(g.values()), sum(c.values())
        pairs += min(gold_total, cand_total)
        correct += sum(min(g[kind], c[kind]) for kind in set(g) | set(c))
    if pairs == 0:
        return None
    return correct / pairs


def _list_items(block: IRBlock) -> list[ListItem]:
    payload = block.payload
    return list(payload.items) if isinstance(payload, ListPayload) else []


def _list_fidelity(gold: PageIR, candidate: PageIR) -> float | None:
    """List-item fidelity (text/level/ordered/marker) for gold-carrying pages.

    ``None`` when gold has no list blocks (role/boundary already penalize
    invented lists). Gold lists unmatched to any candidate list score 0.
    """
    gold_lists = [b for b in gold.body_blocks() if b.kind == "list"]
    if not gold_lists:
        return None
    cand_lists = [b for b in candidate.body_blocks() if b.kind == "list"]
    used: set[int] = set()
    scores: list[float] = []
    for gold_block in gold_lists:
        gold_items = _list_items(gold_block)
        best_index: int | None = None
        best_score = -1.0
        for index, cand_block in enumerate(cand_lists):
            if index in used:
                continue
            cand_texts = _counter(_norm(i.text) for i in _list_items(cand_block))
            gold_texts = _counter(_norm(i.text) for i in gold_items)
            overlap = sum(min(cand_texts[t], c) for t, c in gold_texts.items())
            total = max(len(gold_items), len(cand_texts), 1)
            candidate_score = overlap / total
            if candidate_score > best_score:
                best_score = candidate_score
                best_index = index
        if best_index is None or best_score <= 0.0:
            scores.append(0.0)
            continue
        used.add(best_index)
        cand_by_text: dict[str, list[ListItem]] = {}
        for item in _list_items(cand_lists[best_index]):
            cand_by_text.setdefault(_norm(item.text), []).append(item)
        item_scores: list[float] = []
        for item in gold_items:
            matches = cand_by_text.get(_norm(item.text), [])
            text_hit = 0.5 if matches else 0.0
            level_hit = 0.0
            ordered_hit = 0.0
            marker_hit = 0.1 if item.marker is None else 0.0
            for match in matches:
                level_hit = max(level_hit, 0.2 if match.level == item.level else 0.0)
                ordered_hit = max(ordered_hit, 0.2 if match.ordered == item.ordered else 0.0)
                if item.marker is not None and match.marker == item.marker:
                    marker_hit = 0.1
            item_scores.append(text_hit + level_hit + ordered_hit + marker_hit)
        scores.append(sum(item_scores) / len(item_scores) if item_scores else 0.0)
    return sum(scores) / len(scores) if scores else None


def _caption_fidelity(gold: PageIR, candidate: PageIR) -> float | None:
    """Caption-binding fidelity: caption blocks must bind the same target.

    ``None`` when neither side has caption bindings; 0.0 when gold has none
    but the candidate invented captions.
    """
    gold_captions = [b for b in gold.blocks if b.caption_of is not None]
    cand_captions = [b for b in candidate.blocks if b.caption_of is not None]
    if not gold_captions and not cand_captions:
        return None
    if not gold_captions:
        return 0.0

    def target_signature(page: PageIR, caption: IRBlock) -> str | None:
        target = page.block(caption.caption_of or "")
        return content_signature(target) if target is not None else None

    gold_target = {content_signature(b): target_signature(gold, b) for b in gold_captions}
    cand_by_sig: dict[str, list[IRBlock]] = {}
    for block in cand_captions:
        cand_by_sig.setdefault(content_signature(block), []).append(block)
    correct = 0
    for signature, expected_target in gold_target.items():
        for match in cand_by_sig.get(signature, []):
            if target_signature(candidate, match) == expected_target:
                correct += 1
                break
    return correct / len(gold_captions)


def block_structure_score(gold: PageIR, candidate: PageIR) -> float:
    """Composite of boundary F1, role accuracy, list and caption fidelity."""
    boundary = _boundary_f1(gold, candidate)
    role = _role_accuracy(gold, candidate)
    list_fidelity = _list_fidelity(gold, candidate)
    caption = _caption_fidelity(gold, candidate)
    components: dict[str, float] = {"boundary_f1": boundary}
    if role is not None:
        components["role_accuracy"] = role
    if list_fidelity is not None:
        components["list_fidelity"] = list_fidelity
    if caption is not None:
        components["caption_fidelity"] = caption
    total_weight = sum(BLOCK_STRUCTURE_WEIGHTS[k] for k in components)
    return sum(BLOCK_STRUCTURE_WEIGHTS[k] * v for k, v in components.items()) / total_weight


#: Sub-weights of the per-table grid score: grid dimensions, cell geometry
#: (position + spans) and position-aligned cell text.
TABLE_SCORE_WEIGHTS: dict[str, float] = {
    "dims": 0.25,
    "geometry": 0.35,
    "position_text": 0.40,
}


def _table_payload(block: IRBlock) -> TablePayload | None:
    payload = block.payload
    return payload if isinstance(payload, TablePayload) else None


def _dims_score(gold: TablePayload, cand: TablePayload) -> float:
    """Fractional grid-shape agreement: rows x cols, each axis smoothed."""
    row_ratio = (
        min(gold.rows, cand.rows) / max(gold.rows, cand.rows) if max(gold.rows, cand.rows) else 1.0
    )
    col_ratio = (
        min(gold.cols, cand.cols) / max(gold.cols, cand.cols) if max(gold.cols, cand.cols) else 1.0
    )
    return row_ratio * col_ratio


def _table_geometry_keys(payload: TablePayload) -> Counter[tuple[int, int, int, int]]:
    """Multiset of cell geometry keys ``(row, col, row_span, col_span)``."""
    return Counter((cell.row, cell.col, cell.row_span, cell.col_span) for cell in payload.cells)


def _table_text_keys(payload: TablePayload) -> Counter[tuple[int, int, str]]:
    """Multiset of position-aligned cell text keys ``(row, col, text)``."""
    return Counter((cell.row, cell.col, _norm(cell.text)) for cell in payload.cells)


def _table_pair_score(gold_block: IRBlock, cand_block: IRBlock) -> float:
    """Similarity of one gold/candidate table pair in ``[0, 1]``.

    Combines three deterministic components (weights documented in
    :data:`TABLE_SCORE_WEIGHTS`):

    - ``dims``          fractional ``(rows, cols)`` agreement — a 2x2 grid
      flattened to 1x4 loses most of its shape score;
    - ``geometry``      multiset F1 over ``(row, col, row_span, col_span)``
      keys — swapped or re-spanned cells lose their positions;
    - ``position_text`` multiset F1 over ``(row, col, text)`` keys — cell
      contents must sit at the same grid position.
    """
    gold_payload = _table_payload(gold_block)
    cand_payload = _table_payload(cand_block)
    if gold_payload is None or cand_payload is None:
        return 0.0
    components = {
        "dims": _dims_score(gold_payload, cand_payload),
        "geometry": _multiset_f1(
            _table_geometry_keys(gold_payload), _table_geometry_keys(cand_payload)
        ),
        "position_text": _multiset_f1(
            _table_text_keys(gold_payload), _table_text_keys(cand_payload)
        ),
    }
    return sum(TABLE_SCORE_WEIGHTS[k] * v for k, v in components.items())


def table_structure_score(gold: PageIR, candidate: PageIR) -> float | None:
    """Table grid-structure/content match; ``None`` when no page has a table.

    Score = sum(best pair score of each gold table) / max(#gold, #candidate):
    missing or hallucinated tables score 0 (never ``None``); identical grids
    score 1. Grid shape ``(rows, cols)``, cell geometry ``(row, col,
    row_span, col_span)`` and position-aligned cell text all contribute.
    """
    gold_tables = [b for b in gold.body_blocks() if b.kind == "table"]
    cand_tables = [b for b in candidate.body_blocks() if b.kind == "table"]
    if not gold_tables and not cand_tables:
        return None

    total = 0.0
    used: set[int] = set()
    for gold_block in gold_tables:
        best = 0.0
        best_index: int | None = None
        for index, cand_block in enumerate(cand_tables):
            if index in used:
                continue
            score = _table_pair_score(gold_block, cand_block)
            if score > best:
                best = score
                best_index = index
        if best_index is not None:
            used.add(best_index)
        total += best
    return total / max(len(gold_tables), len(cand_tables))


def _reader_visible_view(page: PageIR) -> list[tuple[str, dict[str, Any], str | None]]:
    """Reader-visible projection of a PageIR, in block order.

    One tuple per block: ``(kind, payload, caption_of)``. Metadata a repair
    strategy must not be able to game (block ids, reading-order indices,
    provenance, raw anchors) is excluded — the projection captures exactly
    what a reader sees: content, structure and tables.
    """
    return [
        (block.kind, block.payload.model_dump(mode="json"), block.caption_of)
        for block in page.blocks
    ]


def clean_page_no_harm(gold: PageIR, candidate: PageIR, *, is_clean_page: bool) -> float | None:
    """Strict zero-harm check for clean pages; ``None`` for defect pages.

    Clean pages must be left untouched: 1.0 when the candidate's
    reader-visible view (content, structure, tables) is fully identical to
    gold, 0.0 on *any* modification — partial damage never earns partial
    credit on a page that should not have been edited at all.
    """
    if not is_clean_page:
        return None
    if _reader_visible_view(gold) == _reader_visible_view(candidate):
        return 1.0
    return 0.0


def structure_diff_summary(gold: PageIR, candidate: PageIR) -> str:
    """Short deterministic diff line for per-page diagnostics."""
    gold_body = _counter(content_signature(b) for b in gold.body_blocks())
    cand_body = _counter(content_signature(b) for b in candidate.body_blocks())
    gold_furn = _counter(content_signature(b) for b in gold.furniture_blocks())
    cand_furn = _counter(content_signature(b) for b in candidate.furniture_blocks())
    signatures_body = set(gold_body) | set(cand_body)
    signatures_furn = set(gold_furn) | set(cand_furn)
    missing = sum(max(0, gold_body[s] - cand_body[s]) for s in signatures_body)
    extra = sum(max(0, cand_body[s] - gold_body[s]) for s in signatures_body)
    furn_missing = sum(max(0, gold_furn[s] - cand_furn[s]) for s in signatures_furn)
    furn_extra = sum(max(0, cand_furn[s] - gold_furn[s]) for s in signatures_furn)
    gold_seq = [content_signature(b) for b in gold.body_blocks()]
    cand_seq = [content_signature(b) for b in candidate.body_blocks()]
    lcs = _lcs_length(gold_seq, cand_seq)
    return (
        f"body missing={missing} extra={extra}; furniture missing={furn_missing} "
        f"extra={furn_extra}; order LCS {lcs}/{max(len(gold_seq), len(cand_seq))}"
    )


def score_page(
    *,
    case_id: str,
    gold: PageIR,
    candidate: PageIR | None,
    invariants_passed: bool,
    invariant_failures: list[str],
    leakage_passed: bool,
    is_clean_page: bool,
    leakage_failures: list[str] | None = None,
    latency_ms: float = 0.0,
    total_tokens: int = 0,
    model_requests: int = 0,
) -> PageScore:
    """Judge one page: hard gates first, then the five quality dimensions.

    ``candidate=None`` (transaction rejected, no output) is scored against an
    empty candidate PageIR so every dimension stays total and deterministic.

    ``leakage_failures`` carries the per-hit anti-leakage detail lines (file,
    line, case and fragment) built by the runner; when the leakage gate
    fails they are merged into ``hard_gate_failures`` verbatim so a failing
    run always shows exactly which literal was found where — never a bare,
    undiagnosable "anti-leakage self-check failed" line.
    """
    failures: list[str] = []
    if not invariants_passed:
        failures.extend(invariant_failures or ["core.invariants check failed"])
    if not leakage_passed:
        failures.extend(leakage_failures or ["anti-leakage self-check failed"])
    effective_candidate = candidate if candidate is not None else PageIR()

    hard_gate_passed = not failures
    dims: dict[str, float | None] = {
        "body_furniture_f1": body_furniture_f1(gold, effective_candidate),
        "reading_order_score": reading_order_score(gold, effective_candidate),
        "block_structure_score": block_structure_score(gold, effective_candidate),
        "table_structure_score": table_structure_score(gold, effective_candidate),
        "clean_page_no_harm": clean_page_no_harm(
            gold, effective_candidate, is_clean_page=is_clean_page
        ),
    }
    quality = aggregate_quality(dims)
    if not hard_gate_passed:
        quality = 0.0
    return PageScore(
        case_id=case_id,
        is_clean_page=is_clean_page,
        hard_gate_passed=hard_gate_passed,
        hard_gate_failures=failures,
        body_furniture_f1=dims["body_furniture_f1"],
        reading_order_score=dims["reading_order_score"],
        block_structure_score=dims["block_structure_score"],
        table_structure_score=dims["table_structure_score"],
        clean_page_no_harm=dims["clean_page_no_harm"],
        quality_score=quality,
        structure_diff=structure_diff_summary(gold, effective_candidate),
        latency_ms=latency_ms,
        total_tokens=total_tokens,
        model_requests=model_requests,
    )
