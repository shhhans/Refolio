"""Typed error hierarchy for Refolio.

All errors carry actionable messages; structural errors are explicit so the
single-page / four-container boundary of slice #1 is never silently crossed.
"""

from __future__ import annotations

from typing import Any


class RefolioError(Exception):
    """Base class for all Refolio errors."""


class DoclingDecodeError(RefolioError):
    """The input is not a decodable single-page DoclingDocument."""


class UnsupportedDocumentError(DoclingDecodeError):
    """The document uses features outside the slice #1 boundary."""


class MultiPageDocumentError(UnsupportedDocumentError):
    """The document contains more than one page (single-page boundary)."""


class MissingPageInfoError(UnsupportedDocumentError):
    """The document has no page information (single-page boundary)."""


class CodecError(RefolioError):
    """PageIR / DoclingDocument encoding or consistency failure."""


class StalePageIRError(CodecError):
    """A PageIR no longer matches the raw document it is claimed to view."""


class PatchConflictError(RefolioError):
    """A patch cannot be applied to the current working state."""

    def __init__(
        self,
        reason: str,
        *,
        patch_id: str | None = None,
        patch_index: int | None = None,
        op: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(reason)
        self.reason = reason
        self.patch_id = patch_id
        self.patch_index = patch_index
        self.op = op
        self.detail = detail or {}


class BatchRejectedError(RefolioError):
    """The whole patch batch was rejected atomically (source untouched)."""

    def __init__(self, message: str, conflicts: list[PatchConflictError]) -> None:
        super().__init__(message)
        self.conflicts = conflicts


class InvariantFailureError(RefolioError):
    """A hard invariant failed; the output document must not be used."""
