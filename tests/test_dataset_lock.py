"""Tests for dataset freezing (SHA-256 lock), verification and add-case.

The lock makes a Dev/Holdout set tamper-evident: ``refolio eval freeze``
writes ``dataset.lock.json`` (per-file SHA-256 + stats + ``lock_sha256``),
``refolio eval verify-dataset`` fails closed on any missing/modified/
unexpected file, and ``refolio eval add-case`` refuses to touch a frozen
dataset.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from refolio.core.docling_codec import decode_page
from refolio.eval.dataset import load_dataset
from refolio.eval.dataset_edit import add_case
from refolio.eval.dataset_lock import (
    DATASET_LOCK_NAME,
    DatasetLock,
    freeze_dataset,
    load_dataset_lock,
    verify_dataset_lock,
)
from refolio.eval.errors import DatasetError
from tests.eval_fixtures import make_eval_dataset, make_source_document


def _make_dataset(tmp_path: Path, *, split: str = "bootstrap") -> Path:
    root = make_eval_dataset(tmp_path, case_id="case-1")
    if split != "bootstrap":
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        manifest["split"] = split
        (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        dataset = load_dataset(root)
        assert dataset.split == split
    return root


# ----------------------------------------------------------------------
# freeze
# ----------------------------------------------------------------------
def test_freeze_writes_lock_with_hashes_and_stats(tmp_path: Path) -> None:
    import hashlib

    root = _make_dataset(tmp_path)
    lock = freeze_dataset(root)
    assert (root / DATASET_LOCK_NAME).is_file()
    assert isinstance(lock, DatasetLock)
    assert lock.split == "bootstrap"
    assert lock.page_count == 1
    assert lock.doc_count == 1
    assert lock.clean_pages == 0
    assert "manifest.json" in lock.file_hashes
    assert "cases/case-1/source.docling.json" in lock.file_hashes
    assert "cases/case-1/gold.page_ir.json" in lock.file_hashes
    assert "cases/case-1/page.png" not in lock.file_hashes
    # hashes are real SHA-256 of the bytes on disk
    manifest_bytes = (root / "manifest.json").read_bytes()
    assert lock.file_hashes["manifest.json"] == hashlib.sha256(manifest_bytes).hexdigest()
    source_bytes = (root / "cases" / "case-1" / "source.docling.json").read_bytes()
    assert (
        lock.file_hashes["cases/case-1/source.docling.json"]
        == hashlib.sha256(source_bytes).hexdigest()
    )
    # lock_sha256 covers the canonical lock content (self-integrity)
    on_disk = json.loads((root / DATASET_LOCK_NAME).read_text(encoding="utf-8"))
    assert on_disk["lock_sha256"] == lock.lock_sha256


def test_freeze_is_idempotent_in_content(tmp_path: Path) -> None:
    root = _make_dataset(tmp_path)
    lock = freeze_dataset(root)
    on_disk = json.loads((root / DATASET_LOCK_NAME).read_text(encoding="utf-8"))
    assert on_disk == lock.model_dump(mode="json")


def test_freeze_refuses_already_frozen(tmp_path: Path) -> None:
    root = _make_dataset(tmp_path)
    freeze_dataset(root)
    with pytest.raises(DatasetError, match="already frozen"):
        freeze_dataset(root)


def test_freeze_counts_documents_via_doc_id(tmp_path: Path) -> None:
    root = _make_dataset(tmp_path)
    source_path = tmp_path / "src.json"
    source_path.write_text(json.dumps(make_source_document()), encoding="utf-8")
    gold_ir = decode_page(make_source_document())
    gold_path = tmp_path / "gold.json"
    gold_path.write_text(json.dumps(gold_ir.model_dump(mode="json")), encoding="utf-8")
    add_case(root, case_id="case-2", source_path=source_path, gold_path=gold_path, doc_id="doc-A")
    add_case(root, case_id="case-3", source_path=source_path, gold_path=gold_path, doc_id="doc-B")
    lock = freeze_dataset(root)
    assert lock.page_count == 3
    assert lock.doc_count == 3  # case-1 (default doc) + doc-A + doc-B


def test_freeze_missing_gold_fails_closed(tmp_path: Path) -> None:
    root = _make_dataset(tmp_path)
    (root / "cases" / "case-1" / "gold.page_ir.json").unlink()
    with pytest.raises(DatasetError):
        freeze_dataset(root)


# ----------------------------------------------------------------------
# verify
# ----------------------------------------------------------------------
def test_verify_frozen_dataset_passes(tmp_path: Path) -> None:
    root = _make_dataset(tmp_path)
    freeze_dataset(root)
    lock = verify_dataset_lock(root)
    assert isinstance(lock, DatasetLock)
    assert lock.page_count == 1


def test_verify_without_lock_fails_closed(tmp_path: Path) -> None:
    root = _make_dataset(tmp_path)
    with pytest.raises(DatasetError, match=r"no dataset\.lock\.json"):
        verify_dataset_lock(root)


def test_verify_detects_tampered_case_file(tmp_path: Path) -> None:
    root = _make_dataset(tmp_path)
    freeze_dataset(root)
    gold_path = root / "cases" / "case-1" / "gold.page_ir.json"
    payload = json.loads(gold_path.read_text(encoding="utf-8"))
    payload["blocks"][0]["payload"]["text"] = "tampered gold text"
    gold_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(DatasetError, match="hash mismatch"):
        verify_dataset_lock(root)


def test_verify_detects_tampered_manifest(tmp_path: Path) -> None:
    root = _make_dataset(tmp_path)
    freeze_dataset(root)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["clean_pages"] = 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(DatasetError, match=r"manifest.json"):
        verify_dataset_lock(root)


def test_verify_detects_missing_locked_file(tmp_path: Path) -> None:
    root = _make_dataset(tmp_path)
    freeze_dataset(root)
    (root / "cases" / "case-1" / "source.docling.json").unlink()
    with pytest.raises(DatasetError, match="missing"):
        verify_dataset_lock(root)


def test_verify_detects_unexpected_extra_file(tmp_path: Path) -> None:
    root = _make_dataset(tmp_path)
    freeze_dataset(root)
    (root / "cases" / "case-1" / "smuggled.json").write_text("{}", encoding="utf-8")
    with pytest.raises(DatasetError, match="unexpected file"):
        verify_dataset_lock(root)


def test_verify_detects_tampered_lock_itself(tmp_path: Path) -> None:
    root = _make_dataset(tmp_path)
    freeze_dataset(root)
    lock_path = root / DATASET_LOCK_NAME
    payload = json.loads(lock_path.read_text(encoding="utf-8"))
    payload["clean_pages"] = 5  # stats tampered without recomputing lock_sha256
    lock_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(DatasetError, match=r"lock_sha256 does not match"):
        verify_dataset_lock(root)


def test_load_dataset_lock_rejects_corrupt_lock(tmp_path: Path) -> None:
    root = _make_dataset(tmp_path)
    (root / DATASET_LOCK_NAME).write_text("{not json", encoding="utf-8")
    with pytest.raises(DatasetError):
        load_dataset_lock(root)


# ----------------------------------------------------------------------
# add-case
# ----------------------------------------------------------------------
def test_add_case_initializes_manifest_in_fresh_dir(tmp_path: Path) -> None:
    root = tmp_path / "fresh"
    source_path = tmp_path / "src.json"
    source_path.write_text(json.dumps(make_source_document()), encoding="utf-8")
    gold_ir = decode_page(make_source_document())
    gold_path = tmp_path / "gold.json"
    gold_path.write_text(json.dumps(gold_ir.model_dump(mode="json")), encoding="utf-8")
    summary = add_case(
        root,
        case_id="c1",
        source_path=source_path,
        gold_path=gold_path,
        split="dev",
        doc_id="doc-1",
    )
    assert summary.case_id == "c1"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["split"] == "dev"
    assert manifest["total_cases"] == 1
    assert manifest["cases"][0]["case_id"] == "c1"
    assert manifest["cases"][0]["doc_id"] == "doc-1"
    dataset = load_dataset(root)
    assert dataset.split == "dev"
    assert dataset.cases[0].spec.doc_id == "doc-1"


def test_add_case_defaults_split_to_dev(tmp_path: Path) -> None:
    root = tmp_path / "fresh"
    source_path = tmp_path / "src.json"
    source_path.write_text(json.dumps(make_source_document()), encoding="utf-8")
    gold_ir = decode_page(make_source_document())
    gold_path = tmp_path / "gold.json"
    gold_path.write_text(json.dumps(gold_ir.model_dump(mode="json")), encoding="utf-8")
    add_case(root, case_id="c1", source_path=source_path, gold_path=gold_path)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["split"] == "dev"


def test_add_case_rejects_split_conflict(tmp_path: Path) -> None:
    root = _make_dataset(tmp_path, split="dev")
    source_path = tmp_path / "src.json"
    source_path.write_text(json.dumps(make_source_document()), encoding="utf-8")
    gold_ir = decode_page(make_source_document())
    gold_path = tmp_path / "gold.json"
    gold_path.write_text(json.dumps(gold_ir.model_dump(mode="json")), encoding="utf-8")
    with pytest.raises(DatasetError, match="split"):
        add_case(root, case_id="c9", source_path=source_path, gold_path=gold_path, split="holdout")


def test_add_case_rejects_duplicate_case_id(tmp_path: Path) -> None:
    root = _make_dataset(tmp_path)
    source_path = tmp_path / "src.json"
    source_path.write_text(json.dumps(make_source_document()), encoding="utf-8")
    gold_ir = decode_page(make_source_document())
    gold_path = tmp_path / "gold.json"
    gold_path.write_text(json.dumps(gold_ir.model_dump(mode="json")), encoding="utf-8")
    with pytest.raises(DatasetError, match="duplicate"):
        add_case(root, case_id="case-1", source_path=source_path, gold_path=gold_path)


def test_add_case_rejects_invalid_source(tmp_path: Path) -> None:
    root = tmp_path / "fresh"
    source_path = tmp_path / "src.json"
    source_path.write_text('{"schema_name": "nope"}', encoding="utf-8")
    gold_path = tmp_path / "gold.json"
    gold_path.write_text('{"page_no": 1, "blocks": []}', encoding="utf-8")
    with pytest.raises(DatasetError, match="DoclingDocument"):
        add_case(root, case_id="c1", source_path=source_path, gold_path=gold_path)


def test_add_case_rejects_invalid_gold(tmp_path: Path) -> None:
    root = tmp_path / "fresh"
    source_path = tmp_path / "src.json"
    source_path.write_text(json.dumps(make_source_document()), encoding="utf-8")
    gold_path = tmp_path / "gold.json"
    gold_path.write_text('{"blocks": "not-a-pageir"}', encoding="utf-8")
    with pytest.raises(DatasetError, match="PageIR"):
        add_case(root, case_id="c1", source_path=source_path, gold_path=gold_path)


def test_add_case_rejects_frozen_dataset(tmp_path: Path) -> None:
    root = _make_dataset(tmp_path)
    freeze_dataset(root)
    source_path = tmp_path / "src.json"
    source_path.write_text(json.dumps(make_source_document()), encoding="utf-8")
    gold_ir = decode_page(make_source_document())
    gold_path = tmp_path / "gold.json"
    gold_path.write_text(json.dumps(gold_ir.model_dump(mode="json")), encoding="utf-8")
    with pytest.raises(DatasetError, match="frozen"):
        add_case(root, case_id="c2", source_path=source_path, gold_path=gold_path)


def test_add_case_copies_page_image_and_updates_counts(tmp_path: Path) -> None:
    root = _make_dataset(tmp_path)
    source_path = tmp_path / "src.json"
    source_path.write_text(json.dumps(make_source_document()), encoding="utf-8")
    gold_ir = decode_page(make_source_document())
    gold_path = tmp_path / "gold.json"
    gold_path.write_text(json.dumps(gold_ir.model_dump(mode="json")), encoding="utf-8")
    image_path = tmp_path / "render.png"
    image_path.write_bytes(b"\x89PNG-fake-render")
    add_case(
        root,
        case_id="c2",
        source_path=source_path,
        gold_path=gold_path,
        page_image_path=image_path,
        is_clean_page=True,
    )
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["total_cases"] == 2
    assert manifest["clean_pages"] == 1
    assert (root / "cases" / "c2" / "page.png").read_bytes() == b"\x89PNG-fake-render"
    dataset = load_dataset(root)
    assert dataset.cases[1].spec.has_page_image is True
    # a locked dataset built AFTER the additions verifies cleanly
    freeze_dataset(root)
    verify_dataset_lock(root)


def test_add_case_rejects_unsafe_case_id(tmp_path: Path) -> None:
    root = tmp_path / "fresh"
    source_path = tmp_path / "src.json"
    source_path.write_text(json.dumps(make_source_document()), encoding="utf-8")
    gold_ir = decode_page(make_source_document())
    gold_path = tmp_path / "gold.json"
    gold_path.write_text(json.dumps(gold_ir.model_dump(mode="json")), encoding="utf-8")
    with pytest.raises(DatasetError, match="case_id"):
        add_case(root, case_id="../escape", source_path=source_path, gold_path=gold_path)


# ----------------------------------------------------------------------
# eval run auto-verifies a locked dataset
# ----------------------------------------------------------------------
def test_eval_run_auto_verifies_lock(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from refolio.service.cli import main

    root = _make_dataset(tmp_path)
    freeze_dataset(root)
    gold_path = root / "cases" / "case-1" / "gold.page_ir.json"
    payload = json.loads(gold_path.read_text(encoding="utf-8"))
    payload["blocks"][0]["payload"]["text"] = "tampered"
    gold_path.write_text(json.dumps(payload), encoding="utf-8")
    code = main(["eval", "run", "--dataset-dir", str(root)])
    assert code == 1
    assert "hash mismatch" in capsys.readouterr().err


def test_add_case_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from refolio.service.cli import main

    root = tmp_path / "fresh"
    source_path = tmp_path / "src.json"
    source_path.write_text(json.dumps(make_source_document()), encoding="utf-8")
    gold_ir = decode_page(make_source_document())
    gold_path = tmp_path / "gold.json"
    gold_path.write_text(json.dumps(gold_ir.model_dump(mode="json")), encoding="utf-8")
    code = main(
        [
            "eval",
            "add-case",
            "--dataset-dir",
            str(root),
            "--case-id",
            "c1",
            "--source",
            str(source_path),
            "--gold",
            str(gold_path),
            "--split",
            "dev",
            "--doc-id",
            "doc-1",
        ]
    )
    assert code == 0
    assert "c1" in capsys.readouterr().out
    # freeze via CLI, then verify via CLI
    assert main(["eval", "freeze", "--dataset-dir", str(root)]) == 0
    capsys.readouterr()
    assert main(["eval", "verify-dataset", "--dataset-dir", str(root)]) == 0
    assert "verified" in capsys.readouterr().out
    # frozen: add-case must now fail
    assert main(
        [
            "eval",
            "add-case",
            "--dataset-dir",
            str(root),
            "--case-id",
            "c2",
            "--source",
            str(source_path),
            "--gold",
            str(gold_path),
        ]
    ) == 1
    assert "frozen" in capsys.readouterr().err


def test_freeze_cli_and_verify_cli_tamper(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from refolio.service.cli import main

    root = _make_dataset(tmp_path)
    assert main(["eval", "freeze", "--dataset-dir", str(root)]) == 0
    out = capsys.readouterr().out
    assert "dataset.lock.json" in out
    (root / "cases" / "case-1" / "extra.png").write_bytes(b"x")
    assert main(["eval", "verify-dataset", "--dataset-dir", str(root)]) == 1
    assert "unexpected file" in capsys.readouterr().err
