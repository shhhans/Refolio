"""Read-only judge layer (evaluation harness).

Slice #1 only establishes the skeleton: the evaluation domain model and the
scorer interface. Real evaluation sets and scoring implementations are
deliberately out of scope.

Dependency direction: ``refolio.eval`` may import ``refolio.core``; nothing
inside ``refolio.core`` or ``refolio.strategy`` may import ``refolio.eval``.
"""

from refolio.eval.base import EvalCase, EvalResult, Scorer

__all__ = ["EvalCase", "EvalResult", "Scorer"]
