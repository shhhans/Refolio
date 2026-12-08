"""Tests for the staged-verification archive importer (synthetic r8 style).

The synthetic archive mirrors the real one's layout exactly:
``tests/fixtures/document_repair_sources/<parser>/page-NNNN/docling/raw/
docling-document.json`` plus ``data/annotations/r8/reference/pNNN.json`` —
with zero dependencies on the real ``D:/Archive`` path.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from refolio.eval.dataset import load_dataset
from refolio.eval.errors import ArchiveImportError
from refolio.eval.import_archive import (
    LEGACY_STRIP_KEYS,
    import_archive,
    inspect_archive,
)
from tests.eval_fixtures import make_archive, make_source_document


def test_inspect_archive(tmp_path: Path) -> None:
    archive = make_archive(tmp_path)
    census = inspect_archive(archive)
    assert census["sources"] == 1
    assert census["pages"][0]["page_no"] == 1
    assert census["pages"][0]["reference"] == str(
        (archive / "data/annotations/r8/reference/p001.json").relative_to(archive)
    )
    assert census["pages"][0]["has_page_image"] is False


def test_import_archive_produces_valid_dataset(tmp_path: Path) -> None:
    archive = make_archive(tmp_path)
    out = tmp_path / "out"
    summary = import_archive(archive, out)
    assert summary.imported_cases == ["p001"]
    assert summary.clean_pages == 0
    assert summary.split == "bootstrap"
    dataset = load_dataset(out)
    assert dataset.manifest.total_cases == 1
    case = dataset.case("p001")
    assert case is not None
    assert case.spec.is_clean_page is False
    assert case.spec.source_sha256
    # manifest honestly records the defect-only bootstrap
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["clean_pages"] == 0
    assert manifest["total_cases"] == 1


def test_imported_source_matches_archive_after_legacy_strip(tmp_path: Path) -> None:
    archive = make_archive(tmp_path, legacy=True)
    out = tmp_path / "out"
    summary = import_archive(archive, out)
    assert summary.stripped_legacy_fields == 3  # vlm_calls + operations_allowed + visual_enrichment
    dataset = load_dataset(out)
    case = dataset.case("p001")
    assert case is not None
    source = case.load_source_document()
    for key in ("vlm_calls", "operations_allowed", "visual_enrichment"):
        assert key not in source
        assert key not in LEGACY_STRIP_KEYS or key not in source
    # the rest of the document is intact
    original = make_source_document()
    for key in original:
        if key in ("vlm_calls", "operations_allowed", "visual_enrichment"):
            continue
        assert key in source


def test_gold_page_ir_reflects_reference_structure(tmp_path: Path) -> None:
    archive = make_archive(tmp_path)
    out = tmp_path / "out"
    import_archive(archive, out)
    dataset = load_dataset(out)
    case = dataset.case("p001")
    assert case is not None
    gold = case.load_gold_page_ir()
    kinds = [b.kind for b in gold.blocks]
    # title, section heading, image, merged paragraph, list, furniture
    assert kinds[0] == "heading"
    assert kinds.count("heading") == 2
    assert kinds.count("image") == 1
    assert kinds.count("list") == 1
    assert kinds.count("furniture") == 2
    # the split parser texts are merged in gold
    paragraphs = [b for b in gold.blocks if b.kind == "paragraph"]
    assert any("Orange juice with ice cubes" in b.payload.text for b in paragraphs)
    # list ordered/marker flags are restored from the source Docling nodes
    from refolio.core.page_ir import ListPayload

    lists = [b for b in gold.blocks if b.kind == "list"]
    assert len(lists) == 1
    list_payload = lists[0].payload
    assert isinstance(list_payload, ListPayload)
    assert list_payload.ordered is True
    assert [item.marker for item in list_payload.items] == ["1.", "2."]
    assert all(item.ordered for item in list_payload.items)
    # picture-internal markers are omitted from the reader-visible view
    assert case.spec.notes
    assert "marker" in case.spec.notes


def test_import_clean_source(tmp_path: Path) -> None:
    archive = make_archive(tmp_path)
    clean_doc = make_source_document()
    clean_path = tmp_path / "clean-page.json"
    clean_path.write_text(json.dumps(clean_doc), encoding="utf-8")
    out = tmp_path / "out"
    summary = import_archive(archive, out, clean_sources=[clean_path])
    assert summary.clean_pages == 1
    assert set(summary.imported_cases) == {"p001", "clean-clean-page"}
    dataset = load_dataset(out)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["clean_pages"] == 1
    clean_case = dataset.case("clean-clean-page")
    assert clean_case is not None
    assert clean_case.spec.is_clean_page is True
    # gold == the source document's own PageIR encoding
    gold = clean_case.load_gold_page_ir()
    from refolio.core.docling_codec import decode_page

    assert gold == decode_page(clean_doc)


def test_import_missing_reference_is_reported(tmp_path: Path) -> None:
    """A missing reference tree is a loud failure naming the page."""
    archive = make_archive(tmp_path)
    (archive / "data/annotations/r8/reference/p001.json").unlink()
    with pytest.raises(ArchiveImportError, match="no human reference"):
        import_archive(archive, tmp_path / "out")


def test_import_partial_reference_loss(tmp_path: Path) -> None:
    """With at least one valid page, missing references are recorded issues."""
    archive = make_archive(tmp_path, pages=(1, 2))
    (archive / "data/annotations/r8/reference/p002.json").unlink()
    out = tmp_path / "out"
    summary = import_archive(archive, out)
    assert summary.imported_cases == ["p001"]
    assert any("page 2: no human reference" in issue for issue in summary.issues)


def test_import_all_failures_raise(tmp_path: Path) -> None:
    archive = make_archive(tmp_path)
    (archive / "data/annotations/r8/reference/p001.json").unlink()
    with pytest.raises(ArchiveImportError, match="no importable cases"):
        import_archive(archive, tmp_path / "out")


def test_import_missing_archive(tmp_path: Path) -> None:
    with pytest.raises(ArchiveImportError, match="does not exist"):
        import_archive(tmp_path / "nope", tmp_path / "out")


def test_import_no_sources(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(ArchiveImportError, match="no frozen source documents"):
        import_archive(tmp_path / "empty", tmp_path / "out")


def test_import_split_tag(tmp_path: Path) -> None:
    archive = make_archive(tmp_path)
    out = tmp_path / "out"
    import_archive(archive, out, split="dev")
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["split"] == "dev"


def test_import_page_image_copied(tmp_path: Path) -> None:
    archive = make_archive(tmp_path)
    render = (
        archive
        / "tests/fixtures/document_repair_sources"
        / "11111111-2222-3333-4444-555555555555"
        / "page-0001"
        / "docling"
        / "page.png"
    )
    render.parent.mkdir(parents=True, exist_ok=True)
    render.write_bytes(b"fake-png")
    out = tmp_path / "out"
    summary = import_archive(archive, out)
    dataset = load_dataset(out)
    case = dataset.case("p001")
    assert case is not None
    assert case.spec.has_page_image is True
    assert case.page_image_path is not None
    assert case.page_image_path.read_bytes() == b"fake-png"
    assert summary.issues == []


def test_import_multi_page(tmp_path: Path) -> None:
    archive = make_archive(tmp_path, pages=(1, 2, 3))
    out = tmp_path / "out"
    summary = import_archive(archive, out)
    assert summary.imported_cases == ["p001", "p002", "p003"]
    dataset = load_dataset(out)
    assert dataset.manifest.total_cases == 3
