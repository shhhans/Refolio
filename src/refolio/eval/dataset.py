"""External evaluation-dataset specification and loader.

Layout (outside Git, passed via ``--dataset-dir``)::

    manifest.json
    cases/<case_id>/source.docling.json   frozen raw DoclingDocument input
    cases/<case_id>/gold.page_ir.json     target-standard PageIR
    cases/<case_id>/page.png              optional single-page render

``manifest.json``::

    {
      "version": "1",
      "split": "bootstrap" | "dev" | "holdout",
      "total_cases": int,
      "clean_pages": int,
      "cases": [
        {"case_id": ..., "is_clean_page": bool, "source_sha256": ...,
         "notes": ..., "has_page_image": bool, "origin": ...}
      ]
    }

Integrity contract enforced by :func:`load_dataset`:

- every manifest entry has a case directory containing a source document and
  a gold ``PageIR`` file (existence only — the file is **not** opened);
- ``source_sha256`` matches the bytes of ``source.docling.json`` on disk;
- ``total_cases`` / ``clean_pages`` agree with the entries.

Gold I/O contract (anti-cheating boundary, asserted by unit tests):
``load_dataset`` never reads ``gold.page_ir.json`` content — neither does
manifest handling nor source validation. Gold bytes are read exclusively by
the judge layer (:meth:`EvalCase.load_gold_page_ir`), and only *after* the
runner has frozen every candidate; see :mod:`refolio.eval.runner` for the
full sequencing.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from refolio.core.docling_codec import decode_page
from refolio.core.errors import RefolioError
from refolio.core.page_ir import PageIR
from refolio.eval.errors import DatasetError

DATASET_MANIFEST_VERSION = "1"

DatasetSplit = Literal["bootstrap", "dev", "holdout"]
SPLITS: tuple[DatasetSplit, ...] = ("bootstrap", "dev", "holdout")

MANIFEST_NAME = "manifest.json"
CASES_DIRNAME = "cases"
SOURCE_FILENAME = "source.docling.json"
GOLD_FILENAME = "gold.page_ir.json"
PAGE_IMAGE_FILENAME = "page.png"


class EvalCaseSpec(BaseModel):
    """One manifest entry (dataset-level metadata of a case)."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    is_clean_page: bool = False
    source_sha256: str
    notes: str | None = None
    has_page_image: bool = False
    origin: str | None = None
    #: Owning document id (Dev/Holdout split hygiene: pages of one document
    #: stay on the same side of the split; lock files count distinct docs).
    #: ``None`` means the case is its own document (lock: ``case_id``).
    doc_id: str | None = None


class DatasetManifest(BaseModel):
    """Validated ``manifest.json`` payload."""

    model_config = ConfigDict(extra="forbid")

    version: str
    split: DatasetSplit
    total_cases: int
    clean_pages: int
    cases: list[EvalCaseSpec] = Field(default_factory=list)


class EvalCase:
    """One materialized evaluation case (paths + deferred loaders).

    ``load_source_document`` / ``load_gold_page_ir`` re-read from disk on
    every call so no caller can accidentally hold shared mutable state.
    """

    def __init__(self, spec: EvalCaseSpec, case_dir: Path) -> None:
        self.spec = spec
        self.case_dir = case_dir

    @property
    def case_id(self) -> str:
        return self.spec.case_id

    @property
    def source_path(self) -> Path:
        return self.case_dir / SOURCE_FILENAME

    @property
    def gold_path(self) -> Path:
        return self.case_dir / GOLD_FILENAME

    @property
    def page_image_path(self) -> Path | None:
        path = self.case_dir / PAGE_IMAGE_FILENAME
        return path if path.is_file() else None

    def load_source_document(self) -> dict[str, Any]:
        """Read the frozen input DoclingDocument (never the gold)."""
        payload = _load_json_object(self.source_path, f"case {self.case_id} source")
        try:
            decode_page(payload)
        except RefolioError as exc:
            raise DatasetError(
                f"case {self.case_id}: source is not a decodable DoclingDocument: {exc}"
            ) from exc
        return payload

    def load_gold_page_ir(self) -> PageIR:
        """Read the target-standard PageIR (judge layer only, after freeze)."""
        payload = _read_json(self.gold_path, f"case {self.case_id} gold")
        try:
            return PageIR.model_validate(payload)
        except ValueError as exc:
            raise DatasetError(f"case {self.case_id}: gold is not a valid PageIR: {exc}") from exc

    def sha256_matches(self) -> bool:
        digest = hashlib.sha256(self.source_path.read_bytes()).hexdigest()
        return digest == self.spec.source_sha256


class EvalDataset:
    """A validated dataset root: manifest plus materialized cases."""

    def __init__(self, root: Path, manifest: DatasetManifest, cases: list[EvalCase]) -> None:
        self.root = root
        self.manifest = manifest
        self.cases = cases

    @property
    def split(self) -> DatasetSplit:
        return self.manifest.split

    def case(self, case_id: str) -> EvalCase | None:
        for case in self.cases:
            if case.case_id == case_id:
                return case
        return None


def _read_json(path: Path, context: str) -> Any:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except OSError as exc:
        raise DatasetError(f"{context}: cannot read {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise DatasetError(f"{context}: {path} is not valid JSON: {exc}") from exc


def _load_json_object(path: Path, context: str) -> dict[str, Any]:
    payload = _read_json(path, context)
    if not isinstance(payload, dict):
        raise DatasetError(f"{context}: {path} must contain a JSON object")
    return payload


def _parse_manifest(root: Path) -> DatasetManifest:
    manifest_path = root / MANIFEST_NAME
    payload = _read_json(manifest_path, "dataset manifest")
    if not isinstance(payload, dict):
        raise DatasetError("dataset manifest must be a JSON object")
    version = payload.get("version")
    if version != DATASET_MANIFEST_VERSION:
        raise DatasetError(
            f"unsupported manifest version {version!r}; expected {DATASET_MANIFEST_VERSION!r}"
        )
    split = payload.get("split")
    if split not in SPLITS:
        raise DatasetError(f"manifest split {split!r} must be one of {list(SPLITS)}")
    try:
        return DatasetManifest.model_validate(payload)
    except ValueError as exc:
        raise DatasetError(f"invalid dataset manifest: {exc}") from exc


def parse_manifest(root: str | Path) -> DatasetManifest:
    """Read and validate ``manifest.json`` without loading case payloads."""
    return _parse_manifest(Path(root))


def load_dataset(root: str | Path) -> EvalDataset:
    """Load and fully validate a dataset directory.

    Raises :class:`DatasetError` when the manifest is malformed, a case is
    missing/invalid, a hash does not match, or the aggregate counts disagree.
    """
    root = Path(root)
    if not root.is_dir():
        raise DatasetError(f"dataset directory {root} does not exist")
    manifest = _parse_manifest(root)
    if manifest.total_cases != len(manifest.cases):
        raise DatasetError(
            f"manifest total_cases {manifest.total_cases} != {len(manifest.cases)} entries"
        )
    if manifest.clean_pages != sum(1 for c in manifest.cases if c.is_clean_page):
        raise DatasetError(
            f"manifest clean_pages {manifest.clean_pages} != number of is_clean_page entries"
        )

    cases_dir = root / CASES_DIRNAME
    cases: list[EvalCase] = []
    seen: set[str] = set()
    for spec in manifest.cases:
        if spec.case_id in seen:
            raise DatasetError(f"duplicate case_id {spec.case_id!r} in manifest")
        seen.add(spec.case_id)
        case_dir = cases_dir / spec.case_id
        if not case_dir.is_dir():
            raise DatasetError(f"case {spec.case_id}: missing directory {case_dir}")
        case = EvalCase(spec, case_dir)
        if not case.source_path.is_file():
            raise DatasetError(f"case {spec.case_id}: missing {SOURCE_FILENAME}")
        if not case.gold_path.is_file():
            raise DatasetError(f"case {spec.case_id}: missing {GOLD_FILENAME}")
        if (case.page_image_path is not None) != spec.has_page_image:
            raise DatasetError(
                f"case {spec.case_id}: has_page_image={spec.has_page_image} "
                f"does not match disk ({case.page_image_path is not None})"
            )
        if not case.sha256_matches():
            raise DatasetError(
                f"case {spec.case_id}: source_sha256 mismatch — "
                f"{SOURCE_FILENAME} does not match the manifest hash"
            )
        # Structural validation of the *source* only: it must decode as a
        # single-page DoclingDocument. Gold content is deliberately NOT read
        # here — the judge loads gold strictly after candidates are frozen
        # (anti-cheating boundary, asserted by test_eval_anticheat).
        try:
            case.load_source_document()
        except DatasetError:
            raise
        cases.append(case)
    return EvalDataset(root=root, manifest=manifest, cases=cases)


def write_dataset(
    root: str | Path,
    *,
    split: DatasetSplit,
    cases: list[tuple[EvalCaseSpec, dict[str, Any], PageIR]],
    page_images: dict[str, bytes] | None = None,
) -> Path:
    """Materialize a dataset directory (used by the archive importer).

    Writes ``manifest.json`` plus ``cases/<case_id>/`` payloads, computing
    ``source_sha256`` / ``has_page_image`` from what is actually written.
    """
    root = Path(root)
    cases_dir = root / CASES_DIRNAME
    cases_dir.mkdir(parents=True, exist_ok=True)
    page_images = page_images or {}

    specs: list[EvalCaseSpec] = []
    for spec, source_doc, gold_ir in cases:
        case_dir = cases_dir / spec.case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        source_bytes = (json.dumps(source_doc, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        (case_dir / SOURCE_FILENAME).write_bytes(source_bytes)
        gold_payload = gold_ir.model_dump(mode="json")
        (case_dir / GOLD_FILENAME).write_text(
            json.dumps(gold_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        image = page_images.get(spec.case_id)
        if image is not None:
            (case_dir / PAGE_IMAGE_FILENAME).write_bytes(image)
        specs.append(
            spec.model_copy(
                update={
                    "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
                    "has_page_image": image is not None,
                }
            )
        )
    manifest = DatasetManifest(
        version=DATASET_MANIFEST_VERSION,
        split=split,
        total_cases=len(specs),
        clean_pages=sum(1 for s in specs if s.is_clean_page),
        cases=specs,
    )
    (root / MANIFEST_NAME).write_text(
        json.dumps(manifest.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return root
