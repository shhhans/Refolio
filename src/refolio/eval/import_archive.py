"""Staged-verification archive importer: bootstrap dataset cleaning.

Read-only inspection contract (the archive is never mutated):

- Sources: ``tests/fixtures/document_repair_sources/<parser>/page-NNNN/
  docling/raw/docling-document.json`` — the 8 frozen raw DoclingDocuments.
- Gold: ``data/annotations/r8/reference/pNNN.json`` — the human-confirmed
  reference semantic trees, compiled to gold PageIRs by
  :mod:`refolio.eval.gold_compile`.

Cleaning rules:

- Legacy process-assertion fields (``vlm_calls``, ``operations_allowed``,
  ``visual enrichment`` fields outside the slice #2 scope) are stripped from
  the top level and from every node; every strip is counted in the summary.
- The frozen source documents stay byte-faithful apart from those strips
  (they decode cleanly under the slice #1 codec; empty ``key_value_items`` /
  ``form_items`` containers are legal and kept).
- No real page renders exist in the archive (``has_page_image: false``);
  the importer copies a ``page.png`` when the archive provides one next to
  the source document, so Dev/Holdout imports stay future-proof.
- The 8 staged pages are all defect pages (human reference differs from the
  parser output), so the bootstrap manifest honestly records
  ``clean_pages: 0``. Clean pages enter via ``--clean-source`` (their gold
  PageIR is produced by encoding the source document itself).

Everything is written to the requested output directory (outside Git).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from refolio.core.docling_codec import decode_page
from refolio.core.errors import RefolioError
from refolio.eval.dataset import (
    DATASET_MANIFEST_VERSION,
    DatasetSplit,
    EvalCaseSpec,
    write_dataset,
)
from refolio.eval.errors import ArchiveImportError
from refolio.eval.gold_compile import (
    compile_gold_page_ir_with_notes,
)

#: Legacy process-assertion / out-of-scope enrichment keys stripped on import.
LEGACY_STRIP_KEYS: tuple[str, ...] = (
    "vlm_calls",
    "operations_allowed",
    "visual_enrichment",
    "visual_enrichments",
    "enrichment",
    "enrichments",
)

#: Where the frozen source documents live inside the archive.
SOURCE_GLOB = "tests/fixtures/document_repair_sources/*/page-*/docling/raw/docling-document.json"
#: Human reference trees (gold).
REFERENCE_SUBDIR = Path("data/annotations/r8/reference")

_PAGE_RE = re.compile(r"page-(\d+)")


@dataclass
class ImportSummary:
    """Deterministic outcome of one archive import."""

    output_dir: str = ""
    split: DatasetSplit = "bootstrap"
    imported_cases: list[str] = field(default_factory=list)
    clean_pages: int = 0
    stripped_legacy_fields: int = 0
    issues: list[str] = field(default_factory=list)

    def render(self) -> str:
        lines = [
            f"dataset written to {self.output_dir} (split={self.split}, "
            f"manifest version {DATASET_MANIFEST_VERSION})",
            f"cases: {len(self.imported_cases)} imported, clean_pages={self.clean_pages}",
            f"case ids: {', '.join(self.imported_cases) if self.imported_cases else '(none)'}",
            f"legacy fields stripped: {self.stripped_legacy_fields}",
        ]
        if self.issues:
            lines.append("boundary findings:")
            lines.extend(f"  - {issue}" for issue in self.issues)
        return "\n".join(lines)


def _strip_legacy_fields(value: Any) -> tuple[Any, int]:
    """Recursively strip legacy keys; returns (clean value, strip count)."""
    if isinstance(value, dict):
        stripped = 0
        out: dict[str, Any] = {}
        for key, item in value.items():
            if key in LEGACY_STRIP_KEYS:
                stripped += 1
                continue
            clean, count = _strip_legacy_fields(item)
            out[key] = clean
            stripped += count
        return out, stripped
    if isinstance(value, list):
        total = 0
        out_list: list[Any] = []
        for item in value:
            clean, count = _strip_legacy_fields(item)
            out_list.append(clean)
            total += count
        return out_list, total
    return value, 0


def _find_reference(archive_dir: Path, page_no: int) -> Path | None:
    reference_path = archive_dir / REFERENCE_SUBDIR / f"p{page_no:03d}.json"
    return reference_path if reference_path.is_file() else None


def _find_page_image(source_path: Path) -> Path | None:
    """Optional single-page render next to the source document."""
    for candidate in (
        source_path.parent / "page.png",
        source_path.parent.parent / "page.png",
        source_path.parent.parent.parent / "page.png",
    ):
        if candidate.is_file():
            return candidate
    return None


def _count_preliminary_subjects(reference_tree: dict[str, Any]) -> int:
    count = 0

    def walk(node: dict[str, Any]) -> None:
        nonlocal count
        if node.get("review_status") == "preliminary":
            count += 1
        for child in node.get("children") or []:
            if isinstance(child, dict):
                walk(child)

    walk(reference_tree)
    return count


def import_archive(
    archive_dir: str | Path,
    out_dir: str | Path,
    *,
    split: DatasetSplit = "bootstrap",
    clean_sources: list[str | Path] | None = None,
) -> ImportSummary:
    """Import the staged-verification archive as a bootstrap dataset.

    The archive is only read. All artifacts land in ``out_dir`` (which must
    stay outside Git — e.g. ``$TEMP/refolio-bootstrap-eval``).
    """
    archive_dir = Path(archive_dir)
    if not archive_dir.is_dir():
        raise ArchiveImportError(f"archive directory {archive_dir} does not exist")

    summary = ImportSummary(output_dir=str(Path(out_dir)), split=split)
    cases: list[tuple[EvalCaseSpec, dict[str, Any], Any]] = []
    page_images: dict[str, bytes] = {}
    used_case_ids: set[str] = set()

    source_paths = sorted(archive_dir.glob(SOURCE_GLOB))
    if not source_paths:
        raise ArchiveImportError(
            f"no frozen source documents found under {archive_dir} (glob {SOURCE_GLOB!r})"
        )

    for source_path in source_paths:
        match = _PAGE_RE.search(source_path.as_posix())
        if match is None:
            summary.issues.append(f"cannot derive a page number from {source_path}")
            continue
        page_no = int(match.group(1))
        case_id = f"p{page_no:03d}"
        if case_id in used_case_ids:
            summary.issues.append(f"duplicate page {page_no} in the archive (skipped)")
            continue

        reference_path = _find_reference(archive_dir, page_no)
        if reference_path is None:
            summary.issues.append(
                f"page {page_no}: no human reference tree at {REFERENCE_SUBDIR}"
                f"/p{page_no:03d}.json (skipped)"
            )
            continue

        try:
            with open(source_path, encoding="utf-8") as fh:
                raw_source: dict[str, Any] = json.load(fh)
            with open(reference_path, encoding="utf-8") as fh:
                reference_tree: dict[str, Any] = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            summary.issues.append(f"page {page_no}: cannot read archive inputs: {exc}")
            continue

        clean_source, stripped = _strip_legacy_fields(raw_source)
        summary.stripped_legacy_fields += stripped

        try:
            decode_page(clean_source)
        except RefolioError as exc:
            summary.issues.append(f"page {page_no}: source does not decode: {exc}")
            continue

        try:
            gold_ir, notes = compile_gold_page_ir_with_notes(reference_tree, clean_source)
        except ArchiveImportError as exc:
            summary.issues.append(f"page {page_no}: reference compile failed: {exc}")
            continue

        preliminary = _count_preliminary_subjects(reference_tree)
        notes_bits = [f"human reference r8 ({preliminary} preliminary subject(s))"]
        if notes.summary() != "clean":
            notes_bits.append(notes.summary())
        spec = EvalCaseSpec(
            case_id=case_id,
            is_clean_page=False,
            source_sha256="",
            notes="; ".join(notes_bits),
            has_page_image=False,
            origin=f"staged-verification r8 page {page_no}",
        )
        cases.append((spec, clean_source, gold_ir))
        used_case_ids.add(case_id)
        summary.imported_cases.append(case_id)
        image = _find_page_image(source_path)
        if image is not None:
            page_images[case_id] = image.read_bytes()

    # optional clean-page import (gold = the source document's own PageIR)
    for clean_path in clean_sources or []:
        clean_path = Path(clean_path)
        try:
            with open(clean_path, encoding="utf-8") as fh:
                clean_doc: dict[str, Any] = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            summary.issues.append(f"clean source {clean_path}: cannot read: {exc}")
            continue
        clean_doc, stripped = _strip_legacy_fields(clean_doc)
        summary.stripped_legacy_fields += stripped
        try:
            gold_ir = decode_page(clean_doc)
        except RefolioError as exc:
            summary.issues.append(f"clean source {clean_path}: does not decode: {exc}")
            continue
        case_id = f"clean-{clean_path.stem}"
        if case_id in used_case_ids:
            summary.issues.append(f"clean source {clean_path}: duplicate case_id (skipped)")
            continue
        spec = EvalCaseSpec(
            case_id=case_id,
            is_clean_page=True,
            source_sha256="",
            notes="clean page imported via --clean-source (gold = source PageIR)",
            has_page_image=False,
            origin=f"clean-source {clean_path.name}",
        )
        cases.append((spec, clean_doc, gold_ir))
        used_case_ids.add(case_id)
        summary.imported_cases.append(case_id)

    if not cases:
        raise ArchiveImportError(
            "no importable cases found; see issues: " + "; ".join(summary.issues[:3])
        )

    write_dataset(out_dir, split=split, cases=cases, page_images=page_images)
    summary.clean_pages = sum(1 for spec, _doc, _gold in cases if spec.is_clean_page)
    if not any(_find_page_image(p) for p in archive_dir.glob(SOURCE_GLOB)):
        summary.issues.append("archive contains no single-page renders; page.png was not imported")
    return summary


def inspect_archive(archive_dir: str | Path) -> dict[str, Any]:
    """Read-only archive census used by tests and CLI diagnostics."""
    archive_dir = Path(archive_dir)
    source_paths = sorted(archive_dir.glob(SOURCE_GLOB))
    pages: list[dict[str, Any]] = []
    for source_path in source_paths:
        match = _PAGE_RE.search(source_path.as_posix())
        page_no = int(match.group(1)) if match else -1
        reference = _find_reference(archive_dir, page_no)
        pages.append(
            {
                "page_no": page_no,
                "source": str(source_path.relative_to(archive_dir)),
                "reference": str(reference.relative_to(archive_dir)) if reference else None,
                "has_page_image": _find_page_image(source_path) is not None,
            }
        )
    return {
        "archive_dir": str(archive_dir),
        "sources": len(source_paths),
        "pages": pages,
    }


__all__ = [
    "LEGACY_STRIP_KEYS",
    "ImportSummary",
    "import_archive",
    "inspect_archive",
]
