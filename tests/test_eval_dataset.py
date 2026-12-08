"""Tests for the external dataset specification and loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from refolio.eval.dataset import (
    DATASET_MANIFEST_VERSION,
    load_dataset,
    write_dataset,
)
from refolio.eval.errors import DatasetError
from tests.eval_fixtures import make_eval_dataset, make_source_document


def test_write_and_load_roundtrip(tmp_path: Path) -> None:
    root = make_eval_dataset(tmp_path, case_id="case-1")
    dataset = load_dataset(root)
    assert dataset.split == "bootstrap"
    assert dataset.manifest.version == DATASET_MANIFEST_VERSION
    assert dataset.manifest.total_cases == 1
    assert dataset.manifest.clean_pages == 0
    case = dataset.case("case-1")
    assert case is not None
    assert case.source_path.is_file()
    assert case.gold_path.is_file()
    assert case.page_image_path is None
    # loaders return fresh, valid objects
    source = case.load_source_document()
    assert source["schema_name"] == "DoclingDocument"
    gold = case.load_gold_page_ir()
    assert gold.page_no == 1
    assert any(b.kind == "heading" for b in gold.blocks)


def test_load_missing_dir(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="does not exist"):
        load_dataset(tmp_path / "nope")


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ({"version": "9"}, "unsupported manifest version"),
        ({"split": "staging"}, "must be one of"),
        ({"total_cases": 5}, "total_cases"),
        ({"clean_pages": 1}, "clean_pages"),
    ],
)
def test_manifest_validation(tmp_path: Path, mutation: dict[str, Any], message: str) -> None:
    root = make_eval_dataset(tmp_path)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(mutation)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(DatasetError, match=message):
        load_dataset(root)


def test_missing_case_directory(tmp_path: Path) -> None:
    root = make_eval_dataset(tmp_path)
    import shutil

    shutil.rmtree(root / "cases" / "case-1")
    with pytest.raises(DatasetError, match="missing directory"):
        load_dataset(root)


def test_missing_gold_file(tmp_path: Path) -> None:
    root = make_eval_dataset(tmp_path)
    (root / "cases" / "case-1" / "gold.page_ir.json").unlink()
    with pytest.raises(DatasetError, match=r"missing gold\.page_ir\.json"):
        load_dataset(root)


def test_source_hash_mismatch(tmp_path: Path) -> None:
    root = make_eval_dataset(tmp_path)
    source_path = root / "cases" / "case-1" / "source.docling.json"
    doc = json.loads(source_path.read_text(encoding="utf-8"))
    doc["name"] = "tampered"
    source_path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(DatasetError, match=r"source_sha256 mismatch"):
        load_dataset(root)


def test_invalid_gold_page_ir_detected_at_judge_load(tmp_path: Path) -> None:
    """Gold content is never validated (or read) at dataset-load time — the
    invalid payload surfaces only when the judge loads it after freeze."""
    root = make_eval_dataset(tmp_path)
    gold_path = root / "cases" / "case-1" / "gold.page_ir.json"
    gold_path.write_text('{"blocks": [{"id": "b1", "kind": "bogus"}]}', encoding="utf-8")
    # loading the dataset does NOT read gold: it succeeds
    dataset = load_dataset(root)
    case = dataset.case("case-1")
    assert case is not None
    # the judge's gold load raises with an explicit, case-scoped message
    with pytest.raises(DatasetError, match=r"gold is not a valid PageIR"):
        case.load_gold_page_ir()


def test_duplicate_case_ids(tmp_path: Path) -> None:
    root = make_eval_dataset(tmp_path)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["cases"].append(manifest["cases"][0])
    manifest["total_cases"] = 2
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(DatasetError, match="duplicate case_id"):
        load_dataset(root)


def test_has_page_image_flag_mismatch(tmp_path: Path) -> None:
    root = make_eval_dataset(tmp_path)
    (root / "cases" / "case-1" / "page.png").write_bytes(b"png")
    with pytest.raises(DatasetError, match="has_page_image"):
        load_dataset(root)


def test_write_dataset_records_image(tmp_path: Path) -> None:
    source = make_source_document()
    from refolio.core.docling_codec import decode_page
    from refolio.eval.dataset import EvalCaseSpec

    root = write_dataset(
        tmp_path / "ds",
        split="dev",
        cases=[
            (
                EvalCaseSpec(case_id="c-img", source_sha256=""),
                source,
                decode_page(source),
            )
        ],
        page_images={"c-img": b"fake-png-bytes"},
    )
    dataset = load_dataset(root)
    assert dataset.split == "dev"
    case = dataset.case("c-img")
    assert case is not None
    assert case.spec.has_page_image is True
    assert case.page_image_path is not None
    assert case.page_image_path.read_bytes() == b"fake-png-bytes"


def test_case_loads_are_fresh_objects(tmp_path: Path) -> None:
    root = make_eval_dataset(tmp_path)
    dataset = load_dataset(root)
    case = dataset.case("case-1")
    assert case is not None
    first = case.load_source_document()
    first["texts"][0]["text"] = "mutated"
    second = case.load_source_document()
    assert second["texts"][0]["text"] != "mutated"


def test_manifest_clean_pages_agreement(tmp_path: Path) -> None:
    """clean_pages must match the number of is_clean_page entries."""
    root = make_eval_dataset(tmp_path, is_clean_page=True)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["clean_pages"] == 1
    assert manifest["cases"][0]["is_clean_page"] is True
    dataset = load_dataset(root)
    assert dataset.manifest.clean_pages == 1
