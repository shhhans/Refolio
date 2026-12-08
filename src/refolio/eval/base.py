"""Evaluation domain model and scorer interface (skeleton only).

These placeholders pin the shape of the judge layer without implementing a
real benchmark: an :class:`EvalCase` pairs an input document with the
expected semantic outcome, a :class:`Scorer` turns a run's audit + output
into an :class:`EvalResult`. Implementations arrive in later slices.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from refolio.core.audit import AuditRecord


class EvalCase(BaseModel):
    """One evaluation input: a document plus the expectation to check."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    #: Raw DoclingDocument JSON (single page).
    input_doc: dict[str, Any]
    #: Expected outcome, semantics defined by concrete scorers later on.
    expectation: dict[str, Any] = Field(default_factory=dict)


class EvalResult(BaseModel):
    """Outcome of scoring one case (skeleton shape, filled by scorers)."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    passed: bool
    score: float | None = None
    details: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class Scorer(Protocol):
    """A read-only judge: score a run against a case without mutating it."""

    name: str

    def score(
        self,
        case: EvalCase,
        *,
        output_doc: dict[str, Any] | None,
        audit: AuditRecord,
    ) -> EvalResult: ...
