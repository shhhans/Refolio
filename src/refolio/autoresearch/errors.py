"""Typed errors of the autoresearch loop infrastructure.

Every failure is a subclass of :class:`refolio.core.errors.RefolioError` so
the service layer's generic ``RefolioError`` handling maps them to exit
code 1 (the loop's "error" exit code).
"""

from __future__ import annotations

from refolio.core.errors import RefolioError


class AutoresearchError(RefolioError):
    """Base class for all autoresearch-loop failures."""


class SurfaceGuardError(AutoresearchError):
    """The surface guard cannot run (git failure, unknown base_ref)."""


class LedgerError(AutoresearchError):
    """The experiment ledger is missing, corrupt or malformed."""


class ExperimentError(AutoresearchError):
    """An experiment command cannot run (bad config, holdout misuse, ...)."""
