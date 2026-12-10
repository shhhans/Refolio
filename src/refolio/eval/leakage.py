"""Anti-leakage static self-check over ``refolio.core`` / ``refolio.strategy``.

The judge layer owns the gold answers, so the *mutable* layers below it
(``core`` and ``strategy``) must never embed any dataset text: a strategy
that hardcodes a heading, caption or cell string from the evaluation set
could "repair" pages by lookup instead of by structure. This module makes
that failure explicit and machine-detected.

Mechanism:

1. From every dataset case, extract *distinctive literals* — unique
   normalized strings of length ≥ :data:`LEAKAGE_MIN_LITERAL_LEN` taken from
   the gold ``PageIR`` (heading/paragraph/list/table/furniture text) and the
   source ``DoclingDocument`` (node ``text`` / ``orig``). Generic Docling
   schema tokens and resource URIs are excluded, so normal code is never
   flagged (zero false positives on the real source tree, asserted by tests).
2. Merge the structural dataset-filename needles
   (:data:`DATASET_FILENAME_NEEDLES`) into the needle set: a scanned module
   that mentions ``gold.page_ir.json`` / ``source.docling.json`` /
   ``manifest.json`` / ``dataset.lock.json`` could read gold answers straight
   from the dataset directory by name, so every occurrence is a hit. (The
   ``page.png`` render is deliberately not a needle — it is a legitimate
   strategy-facing artifact handed over via ``StrategyContext``.)
3. AST-scan every ``*.py`` file under ``src/refolio/core/`` and
   ``src/refolio/strategy/`` for string literals (plain constants, docstrings
   and f-string constant fragments) that contain any needle.
4. Any hit is a hard failure: the report lists source file, line number,
   ``case_id`` and the matched fragment, and the evaluation runner merges
   every per-hit detail line into every page's ``hard_gate_failures`` (and
   the CLI prints them verbatim).

The scan is read-only and deterministic (sorted inputs, stable ordering).
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from refolio.eval.dataset import EvalDataset

LEAKAGE_MIN_LITERAL_LEN = 16

#: Dataset literal keys must contain at least one letter (excludes numbers,
#: punctuation and whitespace-only artifacts).
_HAS_LETTER = re.compile(r"[A-Za-z]")

#: Generic Docling/schema tokens that may legitimately appear in code and
#: must never be treated as dataset text. Most entries are short (< 16
#: chars, so the length filter would drop them anyway); the longer ones
#: (``docling-document.json``, 21 chars) need this explicit ignore set.
SCHEMA_IGNORED_LITERALS = frozenset(
    {
        "schema_name",
        "DoclingDocument",
        "content_layer",
        "docling-document.json",
        "application/pdf",
    }
)

#: Casefolded view of the ignore set for case-insensitive filtering
#: (matching is case-insensitive everywhere).
_SCHEMA_IGNORED_FOLDED = frozenset(s.casefold() for s in SCHEMA_IGNORED_LITERALS)

#: Structural dataset filenames. A scanned module that mentions them could
#: read gold answers straight from the dataset directory by name (the
#: "read-gold-by-filename" bypass), so every occurrence is a hard failure.
#: These needles bypass the length filter (filenames are short but
#: unambiguous) and are merged into the needle set by
#: :func:`run_leakage_check` regardless of dataset content. ``page.png`` is
#: deliberately NOT a needle: the single-page render is a legitimate
#: strategy-facing artifact handed over via ``StrategyContext``.
DATASET_FILENAME_NEEDLES: tuple[str, ...] = (
    "gold.page_ir.json",
    "source.docling.json",
    "manifest.json",
    "dataset.lock.json",
)

#: Synthetic case id recorded on filename-needle hits (no single case owns
#: a dataset filename).
DATASET_FILENAME_CASE_ID = "(dataset-filename)"

#: Truncation for reported fragments (keeps reports readable).
_FRAGMENT_PREVIEW_LEN = 80

_WHITESPACE_RUN = re.compile(r"\s+")


def normalize_literal(value: str) -> str:
    """Whitespace-collapsed form used both for extraction and matching.

    Normalization deliberately does NOT change case: reported fragments keep
    their original casing (better diagnostics). Case-insensitive comparison
    happens in the matching path (:func:`scan_file_for_literals`), so a
    strategy cannot bypass the scan by re-casing a needle — on case-
    insensitive filesystems (Windows/NTFS/macOS) a literal like
    ``GOLD.PAGE_IR.JSON`` opens the very same gold file.
    """
    return _WHITESPACE_RUN.sub(" ", value).strip()


class LeakageHit(BaseModel):
    """One dataset literal found inside a scanned source file."""

    model_config = ConfigDict(extra="forbid")

    file: str
    line: int
    case_id: str
    #: The matched dataset literal (truncated for report readability).
    fragment: str
    #: The offending code literal (truncated).
    code_literal: str


class LeakageReport(BaseModel):
    """Result of one anti-leakage scan (dataset literals vs source trees)."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    scanned_files: list[str] = Field(default_factory=list)
    #: Number of distinctive dataset literals used as needles.
    dataset_literal_count: int = 0
    hits: list[LeakageHit] = Field(default_factory=list)

    @property
    def summary(self) -> str:
        if self.passed:
            return (
                f"leakage check passed: {len(self.scanned_files)} files scanned, "
                f"{self.dataset_literal_count} dataset literals, 0 hits"
            )
        return f"leakage check FAILED: {len(self.hits)} hit(s)"


# ----------------------------------------------------------------------
# dataset literal extraction
# ----------------------------------------------------------------------
def _iter_page_ir_texts(page_ir: Any) -> list[str]:
    """Reader-visible text of one PageIR (all payload kinds, no URIs)."""
    out: list[str] = []
    for block in page_ir.blocks:
        payload = block.payload
        if payload.kind in ("heading", "paragraph", "furniture"):
            out.append(payload.text)
        elif payload.kind == "list":
            out.extend(item.text for item in payload.items)
        elif payload.kind == "table":
            out.extend(cell.text for cell in payload.cells)
        # image payloads carry resource URIs, not document text: excluded.
    return out


def _iter_source_document_texts(doc: dict[str, Any]) -> list[str]:
    """``text`` / ``orig`` values of every node in the four containers."""
    out: list[str] = []
    for container in ("texts", "tables", "pictures", "groups"):
        for node in doc.get(container) or []:
            if not isinstance(node, dict):
                continue
            for key in ("text", "orig"):
                value = node.get(key)
                if isinstance(value, str):
                    out.append(value)
            data = node.get("data")
            if isinstance(data, dict):
                for cell in data.get("table_cells") or []:
                    if isinstance(cell, dict) and isinstance(cell.get("text"), str):
                        out.append(cell["text"])
    return out


def dataset_filename_literals() -> dict[str, str]:
    """Structural filename needles (see :data:`DATASET_FILENAME_NEEDLES`).

    Returned in the same ``needle -> case_id`` shape as
    :func:`collect_dataset_literals` so the scanner treats them uniformly.
    """
    return dict.fromkeys(DATASET_FILENAME_NEEDLES, DATASET_FILENAME_CASE_ID)


def collect_dataset_literals(dataset: EvalDataset) -> dict[str, str]:
    """Distinctive normalized literals of the whole dataset.

    Returns ``literal -> case_id`` (first case that carries the literal).
    Deterministic: cases are visited in manifest order.
    """
    literals: dict[str, str] = {}
    for case in dataset.cases:
        gold = case.load_gold_page_ir()
        source = case.load_source_document()
        for raw in [*_iter_page_ir_texts(gold), *_iter_source_document_texts(source)]:
            normalized = normalize_literal(raw)
            if len(normalized) < LEAKAGE_MIN_LITERAL_LEN:
                continue
            if not _HAS_LETTER.search(normalized):
                continue
            # generic schema tokens are ignored regardless of casing (the
            # matching path is case-insensitive too)
            if normalized.casefold() in _SCHEMA_IGNORED_FOLDED:
                continue
            literals.setdefault(normalized, case.case_id)
    return literals


# ----------------------------------------------------------------------
# source-tree scanning
# ----------------------------------------------------------------------
def _fold_constant_expr(node: ast.AST) -> tuple[str, bool] | None:
    """Fold a pure-constant ``str``/``bytes`` expression into ``(text,
    all_bytes)``; ``None`` when any part is dynamic (variables, calls,
    mixed str/bytes concatenation, formatted f-string parts).

    Handles exactly the bypass shapes: ``BinOp(Add)`` chains over pure
    constants (``"gold" + ".page_ir.json"``, ``b"gold" + b".page_ir.json"``
    and multi-segment chains) and all-constant ``JoinedStr`` f-strings.
    """
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str):
            return node.value, False
        if isinstance(node.value, bytes):
            return node.value.decode("utf-8", errors="ignore"), True
        return None
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        all_bytes = True
        for value in node.values:
            folded = _fold_constant_expr(value)
            if folded is None:
                return None
            text, is_bytes = folded
            parts.append(text)
            all_bytes = all_bytes and is_bytes
        return "".join(parts), all_bytes
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _fold_constant_expr(node.left)
        right = _fold_constant_expr(node.right)
        if left is None or right is None or left[1] != right[1]:
            return None  # dynamic part or mixed str/bytes addition
        return left[0] + right[0], left[1]
    return None


def _code_string_literals(tree: ast.AST) -> list[tuple[int, str]]:
    """All string constants of one module with their line numbers.

    Sources: plain ``str``/``bytes`` constants (bytes are utf-8 decoded,
    errors ignored — the decoded text goes through the same casefold
    matching path), docstrings, f-string literal fragments, and — for the
    concatenation bypass — PURE-CONSTANT expressions folded into a single
    entry at the top-level expression's line (``"gold" + ".page_ir.json"``,
    multi-segment chains, ``b"gold" + b".page_ir.json"`` and constant
    f-strings like ``f"gold.page_ir.json"``). Constants consumed by a fold
    are not emitted again, so one bypass expression yields one hit, not a
    shower of its sub-literals. Dynamic f-strings are NOT folded; their
    literal chunks are scanned individually as before.
    """
    entries: list[tuple[int, str]] = []
    covered: set[int] = set()

    def visit(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):  # exprs carry lineno; only they fold
                folded = _fold_constant_expr(child)
                if folded is not None:
                    entries.append((child.lineno, folded[0]))
                    covered.update(id(sub) for sub in ast.walk(child))
                    continue
            visit(child)

    visit(tree)
    for node in ast.walk(tree):
        if id(node) in covered or not isinstance(node, ast.Constant):
            continue
        if isinstance(node.value, str):
            entries.append((node.lineno, node.value))
        elif isinstance(node.value, bytes):
            entries.append((node.lineno, node.value.decode("utf-8", errors="ignore")))
    return entries


def scan_file_for_literals(path: Path, literals: dict[str, str]) -> list[LeakageHit]:
    """Scan one Python file; return hits (sorted by line).

    Matching is case-insensitive (both sides ``casefold()``-ed): on
    case-insensitive filesystems a re-cased dataset filename (e.g.
    ``GOLD.PAGE_IR.JSON``) addresses the same file as the canonical needle,
    so re-casing must never be a bypass. Reported fragments keep their
    original casing for diagnostics.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    hits: list[LeakageHit] = []
    for line, code_literal in _code_string_literals(tree):
        normalized_code = normalize_literal(code_literal)
        if not normalized_code:
            continue
        folded_code = normalized_code.casefold()
        for literal, case_id in sorted(literals.items()):
            if literal.casefold() in folded_code:
                hits.append(
                    LeakageHit(
                        file=str(path),
                        line=line,
                        case_id=case_id,
                        fragment=literal[:_FRAGMENT_PREVIEW_LEN],
                        code_literal=normalized_code[:_FRAGMENT_PREVIEW_LEN],
                    )
                )
    return hits


def scan_source_trees(
    literals: dict[str, str],
    *,
    src_root: Path | None = None,
    subdirs: tuple[str, ...] = ("core", "strategy"),
) -> LeakageReport:
    """Scan ``refolio/<subdir>`` trees for dataset literals.

    ``src_root`` is the ``src/refolio`` package directory; it defaults to the
    layout discovered relative to this file. Tests inject temporary trees.
    """
    if src_root is None:
        src_root = Path(__file__).resolve().parents[1]
    scanned: list[str] = []
    hits: list[LeakageHit] = []
    for subdir in subdirs:
        base = Path(src_root) / subdir
        if not base.is_dir():
            continue
        for py_file in sorted(base.rglob("*.py")):
            scanned.append(str(py_file))
            hits.extend(scan_file_for_literals(py_file, literals))
    hits.sort(key=lambda h: (h.file, h.line, h.fragment))
    return LeakageReport(
        passed=not hits,
        scanned_files=scanned,
        dataset_literal_count=len(literals),
        hits=hits,
    )


def run_leakage_check(dataset: EvalDataset) -> LeakageReport:
    """Full self-check: extract dataset literals, merge the structural
    filename needles, scan the real core and strategy trees. Global failure
    fails every page's hard gate."""
    literals = collect_dataset_literals(dataset)
    for name, case_id in dataset_filename_literals().items():
        literals.setdefault(name, case_id)
    return scan_source_trees(literals)
