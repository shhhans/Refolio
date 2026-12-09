"""Read-only judge layer (evaluation harness).

Slice #2 delivers the working judge layer: external dataset specification
(:mod:`refolio.eval.dataset`), anti-leakage static self-check
(:mod:`refolio.eval.leakage`), the anti-cheating evaluation runner
(:mod:`refolio.eval.runner`), the five-dimension quality scorer
(:mod:`refolio.eval.scoring`), report aggregation + budget decisions
(:mod:`refolio.eval.report`) and the staged-verification archive importer
(:mod:`refolio.eval.import_archive`).

The slice #1 skeleton types in :mod:`refolio.eval.base` (``EvalCase`` /
``EvalResult`` / ``Scorer``) are intentionally NOT re-exported here: the
materialized :class:`refolio.eval.dataset.EvalCase` is the one true eval
case type and must never be shadowed by the deprecated placeholder.

Dependency direction: ``refolio.eval`` may import ``refolio.core`` and
``refolio.strategy``; nothing inside ``refolio.core`` or ``refolio.strategy``
may import ``refolio.eval`` (one-way boundary, enforced by test).
"""

from refolio.eval.dataset import (
    DatasetManifest,
    DatasetSplit,
    EvalCase,
    EvalCaseSpec,
    EvalDataset,
    load_dataset,
    parse_manifest,
    write_dataset,
)
from refolio.eval.dataset_edit import AddCaseSummary, add_case
from refolio.eval.dataset_lock import DatasetLock, freeze_dataset, verify_dataset_lock
from refolio.eval.errors import ArchiveImportError, DatasetError, EvalError, EvalRunError
from refolio.eval.leakage import (
    DATASET_FILENAME_NEEDLES,
    LeakageHit,
    LeakageReport,
    run_leakage_check,
)
from refolio.eval.report import (
    BudgetConstraint,
    EvalReport,
    EvalReportTimings,
    RunComparison,
    build_report,
    compare_runs,
    decide_candidate,
)
from refolio.eval.runner import EvalRunTrace, run_evaluation
from refolio.eval.scoring import PageScore, score_page

__all__ = [
    "DATASET_FILENAME_NEEDLES",
    "AddCaseSummary",
    "ArchiveImportError",
    "BudgetConstraint",
    "DatasetError",
    "DatasetLock",
    "DatasetManifest",
    "DatasetSplit",
    "EvalCase",
    "EvalCaseSpec",
    "EvalDataset",
    "EvalError",
    "EvalReport",
    "EvalReportTimings",
    "EvalRunError",
    "EvalRunTrace",
    "LeakageHit",
    "LeakageReport",
    "PageScore",
    "RunComparison",
    "add_case",
    "build_report",
    "compare_runs",
    "decide_candidate",
    "freeze_dataset",
    "load_dataset",
    "parse_manifest",
    "run_evaluation",
    "run_leakage_check",
    "score_page",
    "verify_dataset_lock",
    "write_dataset",
]
