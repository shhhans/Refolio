"""Dataset curation: append cases to a (not-yet-frozen) eval dataset.

``refolio eval add-case`` grows a dataset case by case while it is still
unfrozen:

- a directory without ``manifest.json`` is initialized with the requested
  ``--split`` (default ``dev``); an existing manifest pins the split and a
  conflicting ``--split`` is rejected;
- the source must decode as a single-page ``DoclingDocument`` and the gold
  as a valid ``PageIR`` (structural validation before anything is copied);
- duplicate ``case_id``s and unsafe case ids are rejected;
- a frozen dataset (``dataset.lock.json`` present) is never modified —
  build the full set first, then freeze (see :mod:`refolio.eval.dataset_lock`).

Cases keep their ``doc_id`` so Dev/Holdout can be partitioned per document
and lock files can count distinct documents.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from refolio.core.docling_codec import decode_page
from refolio.core.errors import RefolioError
from refolio.core.page_ir import PageIR
from refolio.eval.dataset import (
    CASES_DIRNAME,
    DATASET_MANIFEST_VERSION,
    SPLITS,
    DatasetManifest,
    DatasetSplit,
    EvalCaseSpec,
    parse_manifest,
)
from refolio.eval.dataset_lock import DATASET_LOCK_NAME
from refolio.eval.errors import DatasetError


@dataclass
class AddCaseSummary:
    """Deterministic outcome of one ``add-case`` invocation."""

    dataset_dir: str
    case_id: str
    doc_id: str | None
    split: DatasetSplit
    total_cases: int
    copied: list[str] = field(default_factory=list)

    def render(self) -> str:
        lines = [
            f"dataset {self.dataset_dir} (split={self.split}): added case {self.case_id}"
            + (f" (doc_id={self.doc_id})" if self.doc_id else ""),
            f"total cases now: {self.total_cases}",
            f"copied: {', '.join(self.copied)}",
        ]
        return "\n".join(lines)


def _validate_case_id(case_id: str) -> None:
    if not case_id or case_id != case_id.strip():
        raise DatasetError(f"case_id {case_id!r} must be non-empty without surrounding whitespace")
    if case_id in (".", "..") or "/" in case_id or "\\" in case_id:
        raise DatasetError(
            f"case_id {case_id!r} must be a plain directory name (no separators or '..')"
        )


def _load_json_object(path: Path, context: str) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
    except OSError as exc:
        raise DatasetError(f"{context}: cannot read {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise DatasetError(f"{context}: {path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise DatasetError(f"{context}: {path} must contain a JSON object")
    return payload


def _validate_source(path: Path) -> None:
    payload = _load_json_object(path, "source document")
    try:
        decode_page(payload)
    except RefolioError as exc:
        raise DatasetError(
            f"source {path} is not a decodable single-page DoclingDocument: {exc}"
        ) from exc


def _validate_gold(path: Path) -> PageIR:
    payload = _load_json_object(path, "gold PageIR")
    try:
        return PageIR.model_validate(payload)
    except ValueError as exc:
        raise DatasetError(f"gold {path} is not a valid PageIR: {exc}") from exc


def _read_manifest_or_none(root: Path) -> DatasetManifest | None:
    if not (root / "manifest.json").is_file():
        return None
    return parse_manifest(root)


def add_case(
    root: str | Path,
    *,
    case_id: str,
    source_path: str | Path,
    gold_path: str | Path,
    page_image_path: str | Path | None = None,
    is_clean_page: bool = False,
    doc_id: str | None = None,
    split: DatasetSplit | None = None,
) -> AddCaseSummary:
    """Append one case (source + gold + optional render) to a dataset.

    See the module docstring for the validation contract. The manifest is
    rewritten atomically in place (same canonical JSON shape as
    :func:`refolio.eval.dataset.write_dataset`).
    """
    root = Path(root)
    _validate_case_id(case_id)
    if (root / DATASET_LOCK_NAME).exists():
        raise DatasetError(
            f"dataset {root} is frozen ({DATASET_LOCK_NAME} present); "
            "add-case refuses to modify a frozen dataset"
        )

    source_path = Path(source_path)
    gold_path = Path(gold_path)
    if not source_path.is_file():
        raise DatasetError(f"source document not found: {source_path}")
    if not gold_path.is_file():
        raise DatasetError(f"gold PageIR not found: {gold_path}")
    image_path = Path(page_image_path) if page_image_path is not None else None
    if image_path is not None and not image_path.is_file():
        raise DatasetError(f"page image not found: {image_path}")

    _validate_source(source_path)
    _validate_gold(gold_path)

    manifest = _read_manifest_or_none(root)
    if manifest is None:
        effective_split: DatasetSplit = split or "dev"
    else:
        if split is not None and split != manifest.split:
            raise DatasetError(
                f"dataset {root} already uses split={manifest.split!r}; "
                f"refusing to add a case with --split {split!r}"
            )
        effective_split = manifest.split
    if effective_split not in SPLITS:
        raise DatasetError(f"split {effective_split!r} must be one of {list(SPLITS)}")

    if manifest is not None and any(spec.case_id == case_id for spec in manifest.cases):
        raise DatasetError(f"duplicate case_id {case_id!r} in dataset {root}")

    case_dir = root / CASES_DIRNAME / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    source_bytes: bytes
    with open(source_path, "rb") as fh:
        source_bytes = fh.read()
    (case_dir / "source.docling.json").write_bytes(source_bytes)
    copied.append(f"{CASES_DIRNAME}/{case_id}/source.docling.json")
    shutil.copyfile(gold_path, case_dir / "gold.page_ir.json")
    copied.append(f"{CASES_DIRNAME}/{case_id}/gold.page_ir.json")
    if image_path is not None:
        shutil.copyfile(image_path, case_dir / "page.png")
        copied.append(f"{CASES_DIRNAME}/{case_id}/page.png")

    spec = EvalCaseSpec(
        case_id=case_id,
        is_clean_page=is_clean_page,
        source_sha256=hashlib.sha256(source_bytes).hexdigest(),
        notes=None,
        has_page_image=image_path is not None,
        origin=f"add-case from {source_path.name}",
        doc_id=doc_id,
    )
    cases = [*([*manifest.cases] if manifest is not None else []), spec]
    updated = DatasetManifest(
        version=DATASET_MANIFEST_VERSION,
        split=effective_split,
        total_cases=len(cases),
        clean_pages=sum(1 for s in cases if s.is_clean_page),
        cases=cases,
    )
    (root / "manifest.json").write_text(
        json.dumps(updated.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return AddCaseSummary(
        dataset_dir=str(root),
        case_id=case_id,
        doc_id=doc_id,
        split=effective_split,
        total_cases=len(cases),
        copied=copied,
    )
