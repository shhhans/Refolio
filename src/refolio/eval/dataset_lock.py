"""Dataset freezing and tamper-evident verification (``dataset.lock.json``).

A frozen dataset is a Dev/Holdout set whose bytes are pinned by SHA-256:

- ``refolio eval freeze`` computes the SHA-256 of ``manifest.json`` and of
  every sample's ``source.docling.json`` / ``gold.page_ir.json`` (plus the
  optional ``page.png``), records ``split`` / ``doc_count`` / ``page_count``
  / ``clean_pages`` / ``file_hashes``, and writes ``dataset.lock.json`` with
  a ``lock_sha256`` computed over the canonical (sorted-key) lock content —
  so the lock file itself is tamper-evident.
- ``refolio eval verify-dataset`` fails closed on any missing or modified
  locked file, on any unexpected file under ``cases/``, or on a lock file
  whose stored ``lock_sha256`` no longer matches its own content.

Locks never leave the dataset directory and never enter Git (datasets live
outside the repository by contract).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from refolio.eval.dataset import (
    CASES_DIRNAME,
    GOLD_FILENAME,
    MANIFEST_NAME,
    PAGE_IMAGE_FILENAME,
    SOURCE_FILENAME,
    DatasetSplit,
    load_dataset,
    parse_manifest,
)
from refolio.eval.errors import DatasetError

DATASET_LOCK_NAME = "dataset.lock.json"
DATASET_LOCK_VERSION = "1"

#: Files every case directory must contain (relative to the case dir).
REQUIRED_CASE_FILES: tuple[str, ...] = (SOURCE_FILENAME, GOLD_FILENAME)
#: The single optional per-case file the lock additionally covers.
OPTIONAL_CASE_FILES: tuple[str, ...] = (PAGE_IMAGE_FILENAME,)


class DatasetLock(BaseModel):
    """Validated ``dataset.lock.json`` payload."""

    model_config = ConfigDict(extra="forbid")

    version: str = DATASET_LOCK_VERSION
    split: DatasetSplit
    doc_count: int
    page_count: int
    clean_pages: int
    #: POSIX-relative path (from the dataset root) -> SHA-256 of the bytes.
    file_hashes: dict[str, str]
    #: SHA-256 over the canonical JSON of every field above (self-integrity).
    lock_sha256: str

    def content_payload(self) -> dict[str, object]:
        """Lock content WITHOUT ``lock_sha256`` (the hashed surface)."""
        return {
            "version": self.version,
            "split": self.split,
            "doc_count": self.doc_count,
            "page_count": self.page_count,
            "clean_pages": self.clean_pages,
            "file_hashes": self.file_hashes,
        }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _lock_content_sha256(payload: dict[str, object]) -> str:
    """Deterministic SHA-256 over the canonical (sorted-key, compact) JSON."""
    from refolio.core.hashing import canonical_json

    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _write_lock(root: Path, lock: DatasetLock) -> None:
    payload = lock.model_dump(mode="json")
    (root / DATASET_LOCK_NAME).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def freeze_dataset(root: str | Path) -> DatasetLock:
    """Freeze a dataset directory: write ``dataset.lock.json``.

    Fails closed when the dataset does not validate (missing required files,
    hash mismatches), when the layout contains unexpected files, or when the
    dataset is already frozen (re-freezing would silently re-bless tampered
    bytes; delete the lock explicitly to re-freeze).
    """
    root = Path(root)
    dataset = load_dataset(root)
    lock_path = root / DATASET_LOCK_NAME
    if lock_path.exists():
        raise DatasetError(
            f"dataset {root} is already frozen ({DATASET_LOCK_NAME} exists); "
            "delete the lock file explicitly to re-freeze"
        )

    manifest = parse_manifest(root)
    file_hashes: dict[str, str] = {MANIFEST_NAME: _sha256_file(root / MANIFEST_NAME)}
    expected_known: set[str] = set()
    for case in dataset.cases:
        for filename in REQUIRED_CASE_FILES:
            rel = f"{CASES_DIRNAME}/{case.case_id}/{filename}"
            file_hashes[rel] = _sha256_file(case.case_dir / filename)
            expected_known.add(rel)
        image = case.page_image_path
        if image is not None:
            rel = f"{CASES_DIRNAME}/{case.case_id}/{PAGE_IMAGE_FILENAME}"
            file_hashes[rel] = _sha256_file(image)
            expected_known.add(rel)

    # manifest/directory consistency: nothing beyond the canonical layout
    actual_files = {
        p.relative_to(root).as_posix() for p in (root / CASES_DIRNAME).rglob("*") if p.is_file()
    }
    unexpected = sorted(actual_files - expected_known)
    if unexpected:
        raise DatasetError(
            "dataset layout has files outside the canonical case layout "
            f"(refusing to freeze): {', '.join(unexpected)}"
        )

    doc_ids = {spec.doc_id or spec.case_id for spec in manifest.cases}
    lock = DatasetLock(
        version=DATASET_LOCK_VERSION,
        split=dataset.split,
        doc_count=len(doc_ids),
        page_count=len(dataset.cases),
        clean_pages=manifest.clean_pages,
        file_hashes=dict(sorted(file_hashes.items())),
        lock_sha256="",
    )
    lock = lock.model_copy(update={"lock_sha256": _lock_content_sha256(lock.content_payload())})
    _write_lock(root, lock)
    return lock


def load_dataset_lock(root: str | Path) -> DatasetLock:
    """Parse and self-verify ``dataset.lock.json`` (its own integrity)."""
    root = Path(root)
    lock_path = root / DATASET_LOCK_NAME
    if not lock_path.is_file():
        raise DatasetError(f"no dataset.lock.json in {root}: dataset is not frozen")
    try:
        payload = json.loads(lock_path.read_text(encoding="utf-8"))
        lock = DatasetLock.model_validate(payload)
    except (json.JSONDecodeError, ValueError) as exc:
        raise DatasetError(f"{lock_path} is not a valid dataset lock: {exc}") from exc
    if lock.lock_sha256 != _lock_content_sha256(lock.content_payload()):
        raise DatasetError(
            f"{lock_path} has been tampered with: stored lock_sha256 does not match "
            "the lock content itself"
        )
    return lock


def verify_dataset_lock(root: str | Path) -> DatasetLock:
    """Fail-closed verification of a frozen dataset.

    Raises :class:`DatasetError` (with every difference enumerated) when the
    lock is missing/corrupt/tampered, the manifest changed, any locked file
    is missing or modified, or any unexpected file appears under ``cases/``.
    Returns the verified lock.
    """
    root = Path(root)
    lock = load_dataset_lock(root)

    differences: list[str] = []

    manifest_path = root / MANIFEST_NAME
    recorded_manifest = lock.file_hashes.get(MANIFEST_NAME)
    if recorded_manifest is None or not manifest_path.is_file():
        differences.append(f"{MANIFEST_NAME}: locked entry missing or file deleted")
    elif _sha256_file(manifest_path) != recorded_manifest:
        differences.append(f"{MANIFEST_NAME}: hash mismatch (manifest changed after freeze)")

    expected_known: set[str] = set()
    for rel, digest in sorted(lock.file_hashes.items()):
        if rel == MANIFEST_NAME:
            continue
        expected_known.add(rel)
        path = root / rel
        if not path.is_file():
            differences.append(f"{rel}: missing (deleted after freeze)")
        elif _sha256_file(path) != digest:
            differences.append(f"{rel}: hash mismatch (modified after freeze)")

    cases_dir = root / CASES_DIRNAME
    if cases_dir.is_dir():
        actual_files = {p.relative_to(root).as_posix() for p in cases_dir.rglob("*") if p.is_file()}
        for rel in sorted(actual_files - expected_known):
            differences.append(f"{rel}: unexpected file (not covered by the lock)")

    if differences:
        listing = "\n".join(f"  - {d}" for d in differences)
        raise DatasetError(
            f"dataset lock verification FAILED for {root} ({len(differences)} difference(s)):\n"
            f"{listing}"
        )
    return lock
