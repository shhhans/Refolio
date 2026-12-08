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
2. AST-scan every ``*.py`` file under ``src/refolio/core/`` and
   ``src/refolio/strategy/`` for string literals (plain constants, docstrings
   and f-string constant fragments) that contain any dataset literal.
3. Any hit is a hard failure: the report lists source file, line number,
   ``case_id`` and the matched fragment, and the evaluation runner marks
   every page's hard gate as failed.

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

#: Truncation for reported fragments (keeps reports readable).
_FRAGMENT_PREVIEW_LEN = 80

_WHITESPACE_RUN = re.compile(r"\s+")


def normalize_literal(value: str) -> str:
    """Whitespace-collapsed form used both for extraction and matching."""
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
            if normalized in SCHEMA_IGNORED_LITERALS:
                continue
            literals.setdefault(normalized, case.case_id)
    return literals


# ----------------------------------------------------------------------
# source-tree scanning
# ----------------------------------------------------------------------
def _code_string_literals(tree: ast.AST) -> list[tuple[int, str]]:
    """All string constants of one module: plain literals, docstrings and
    f-string constant fragments, each with its line number. ``ast.walk``
    reaches constants inside ``JoinedStr`` nodes, so f-string fragments are
    covered without special-casing."""
    return [
        (node.lineno, node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]


def scan_file_for_literals(path: Path, literals: dict[str, str]) -> list[LeakageHit]:
    """Scan one Python file; return hits (sorted by line)."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    hits: list[LeakageHit] = []
    for line, code_literal in _code_string_literals(tree):
        normalized_code = normalize_literal(code_literal)
        if not normalized_code:
            continue
        for literal, case_id in sorted(literals.items()):
            if literal in normalized_code:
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
    """Full self-check: extract dataset literals, scan the real core and
    strategy trees. Global failure fails every page's hard gate."""
    literals = collect_dataset_literals(dataset)
    return scan_source_trees(literals)
