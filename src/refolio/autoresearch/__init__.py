"""Read-only experiment infrastructure over the frozen judge.

``refolio.autoresearch`` turns the eval judge into a machine-controllable
experiment loop: a Surface Guard that pins every change to the strategy
layer, an append-only ``results.tsv`` ledger, and single-command gated
experiments (``init`` / ``eval`` / ``verify-holdout``). It only ever READS
the layers below it (``core`` / ``strategy`` / ``eval``) — the one-way
dependency boundary is asserted by ``tests/test_layer_boundary.py`` and the
guard itself makes violating the experiment contract mechanically
impossible to miss.

See ``autoresearch/program.md`` at the repository root for the human/agent
shared contract this package enforces.
"""

from refolio.autoresearch.errors import (
    AutoresearchError,
    ExperimentError,
    LedgerError,
    SurfaceGuardError,
)
from refolio.autoresearch.ledger import (
    LEDGER_COLUMNS,
    LEDGER_HEADER,
    LedgerRow,
    append_row,
    best_keep_quality,
    init_ledger,
    next_exp_id,
    read_ledger,
)
from refolio.autoresearch.loop import (
    AutoresearchOutcome,
    init_baseline,
    run_experiment,
    verify_holdout,
)
from refolio.autoresearch.surface_guard import (
    DEFAULT_ALLOWED_GLOBS,
    SurfaceGuardResult,
    check_surface,
    path_allowed,
    resolve_head_commit,
)

__all__ = [
    "DEFAULT_ALLOWED_GLOBS",
    "LEDGER_COLUMNS",
    "LEDGER_HEADER",
    "AutoresearchError",
    "AutoresearchOutcome",
    "ExperimentError",
    "LedgerError",
    "LedgerRow",
    "SurfaceGuardError",
    "SurfaceGuardResult",
    "append_row",
    "best_keep_quality",
    "check_surface",
    "init_baseline",
    "init_ledger",
    "next_exp_id",
    "path_allowed",
    "read_ledger",
    "resolve_head_commit",
    "run_experiment",
    "verify_holdout",
]
