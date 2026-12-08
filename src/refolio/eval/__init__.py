"""Read-only judge layer (evaluation harness).

Slice #2 delivers the working judge layer: external dataset specification
(:mod:`refolio.eval.dataset`), anti-leakage static self-check
(:mod:`refolio.eval.leakage`), the anti-cheating evaluation runner
(:mod:`refolio.eval.runner`), the five-dimension quality scorer
(:mod:`refolio.eval.scoring`), report aggregation + budget decisions
(:mod:`refolio.eval.report`) and the staged-verification archive importer
(:mod:`refolio.eval.import_archive`).

Dependency direction: ``refolio.eval`` may import ``refolio.core`` and
``refolio.strategy``; nothing inside ``refolio.core`` or ``refolio.strategy``
may import ``refolio.eval`` (one-way boundary, enforced by test).
"""

from refolio.eval.base import EvalCase, EvalResult, Scorer
from refolio.eval.dataset import (
    DatasetManifest,
    DatasetSplit,
    EvalCaseSpec,
    EvalDataset,
    load_dataset,
    write_dataset,
)
from refolio.eval.errors import ArchiveImportError, DatasetError, EvalError, EvalRunError
from refolio.eval.leakage import LeakageHit, LeakageReport, run_leakage_check
from refolio.eval.report import BudgetConstraint, EvalReport, RunComparison, compare_runs
from refolio.eval.runner import EvalRunTrace, run_evaluation
from refolio.eval.scoring import PageScore, score_page

__all__ = [
    "ArchiveImportError",
    "BudgetConstraint",
    "DatasetError",
    "DatasetManifest",
    "DatasetSplit",
    "EvalCase",
    "EvalCaseSpec",
    "EvalDataset",
    "EvalError",
    "EvalReport",
    "EvalResult",
    "EvalRunError",
    "EvalRunTrace",
    "LeakageHit",
    "LeakageReport",
    "PageScore",
    "RunComparison",
    "Scorer",
    "compare_runs",
    "load_dataset",
    "run_evaluation",
    "run_leakage_check",
    "score_page",
    "write_dataset",
]
