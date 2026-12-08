"""Typed errors of the read-only judge layer (``refolio.eval``).

The judge layer never raises through ``refolio.core``; every eval-specific
failure is a subclass of :class:`EvalError` (itself a :class:
``refolio.core.errors.RefolioError`` so the service layer can catch the
common base).
"""

from __future__ import annotations

from refolio.core.errors import RefolioError


class EvalError(RefolioError):
    """Base class for all evaluation-layer failures."""


class DatasetError(EvalError):
    """A dataset directory is missing, malformed or fails validation."""


class EvalRunError(EvalError):
    """An evaluation run cannot be started (unknown strategy, bad config)."""


class ArchiveImportError(EvalError):
    """The staged-verification archive cannot be imported."""
