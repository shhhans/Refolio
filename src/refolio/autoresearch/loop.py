"""The autoresearch loop state machine: init / eval / verify-holdout.

Karpathy-style disciplined experiment loop over the frozen judge:

- ``init_baseline``  — run the baseline strategy on a Dev/Bootstrap split,
                       create the ledger, write the ``exp-000`` baseline row
                       (``keep`` when the hard gate is 100%, else an explicit
                       non-zero-exit failure record);
- ``run_experiment`` — the single-command gate: optional Surface Guard
                       (``--base-ref``) first, then one read-only judge run,
                       then the deterministic decision (Hard Gate 100% +
                       :class:`BudgetConstraint` + ``delta_vs_best >=
                       min_delta`` against the ledger's best ``keep`` row);
                       append one ledger row and return exit code
                       ``0`` = keep / ``2`` = revert;
- ``verify_holdout`` — read-only generalization check on a FROZEN holdout
                       split (lock file mandatory): runs the judge, records
                       ``holdout_pass`` / ``holdout_fail`` in a separate
                       holdout ledger. Regular ``eval`` refuses the holdout
                       split outright, so holdout data can never steer the
                       Dev iteration loop.

Error paths (unknown strategy, holdout misuse, lock failures, missing or
corrupt ledger) raise :class:`ExperimentError` / :class:`LedgerError` /
:class:`DatasetError` — the CLI maps any ``RefolioError`` to exit code 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from refolio.autoresearch.errors import ExperimentError
from refolio.autoresearch.ledger import (
    DECISION_HOLDOUT_FAIL,
    DECISION_HOLDOUT_PASS,
    DECISION_KEEP,
    DECISION_REVERT,
    LedgerRow,
    append_row,
    best_keep_quality,
    init_ledger,
    next_exp_id,
    read_ledger,
)
from refolio.autoresearch.surface_guard import check_surface, resolve_head_commit
from refolio.core.run_config import ModelPricing, RunConfig, StrategySpec
from refolio.eval.dataset import EvalDataset, load_dataset
from refolio.eval.dataset_lock import DATASET_LOCK_NAME, verify_dataset_lock
from refolio.eval.errors import EvalRunError
from refolio.eval.report import BudgetConstraint, EvalReport, decide_candidate
from refolio.eval.runner import resolve_strategy, run_evaluation

#: Exit codes (scriptable contract of the autoresearch CLI).
EXIT_KEEP = 0
EXIT_REVERT = 2
#: (exit code 1 = error, produced by the CLI's RefolioError handler.)

BASELINE_EXP_ID = "exp-000"


@dataclass
class AutoresearchOutcome:
    """Everything one loop invocation produced (report + verdict + row)."""

    command: str
    exit_code: int
    decision: str
    reasons: list[str] = field(default_factory=list)
    ledger_path: Path | None = None
    row: LedgerRow | None = None
    report: EvalReport | None = None

    def render(self) -> list[str]:
        """Terminal summary lines (ASCII only)."""
        lines = [
            f"autoresearch {self.command}: decision={self.decision} (exit {self.exit_code})",
        ]
        lines.extend(f"reason: {reason}" for reason in self.reasons)
        if self.row is not None and self.ledger_path is not None:
            lines.append(f"ledger: appended {self.row.exp_id} to {self.ledger_path}")
        if self.report is not None:
            lines.extend(self.report.summary_lines())
        return lines


def _prepare_dataset(
    dataset_dir: str | Path,
    *,
    require_lock: bool = False,
    require_split: str | None = None,
) -> EvalDataset:
    """Load + validate the dataset; verify its lock when one is present.

    ``require_split`` pins the manifest split (checked BEFORE the lock
    requirement so a wrong-split dataset reports the split problem first);
    ``require_lock=True`` fail-closes on a missing ``dataset.lock.json``.
    """
    root = Path(dataset_dir)
    dataset = load_dataset(root)
    if require_split is not None and dataset.split != require_split:
        raise ExperimentError(
            f"dataset {dataset_dir} must have split={require_split!r}; "
            f"manifest records split={dataset.split!r}"
        )
    lock_present = (root / DATASET_LOCK_NAME).is_file()
    if require_lock and not lock_present:
        raise ExperimentError(
            f"dataset {root} is not frozen (no {DATASET_LOCK_NAME}): a holdout "
            "verification requires a frozen dataset"
        )
    if lock_present:
        verify_dataset_lock(root)
    return dataset


def _run_judge(dataset: EvalDataset, strategy: str, pricing: ModelPricing | None) -> EvalReport:
    """One read-only judge run (the only eval the loop ever performs)."""
    config = RunConfig(
        strategy=StrategySpec(name=strategy, params={}), model_pricing=pricing
    )
    report, _trace = run_evaluation(dataset, strategy_name=strategy, config=config)
    return report


def _resolved_strategy(strategy: str) -> None:
    try:
        resolve_strategy(strategy)
    except EvalRunError as exc:
        raise ExperimentError(str(exc)) from exc


def _row_from_report(
    *,
    exp_id: str,
    commit: str,
    strategy: str,
    split: str,
    decision: str,
    report: EvalReport,
    delta_vs_best: float,
    reason: str,
) -> LedgerRow:
    return LedgerRow(
        exp_id=exp_id,
        commit=commit,
        strategy=strategy,
        split=split,
        decision=decision,
        quality_score=report.quality_score,
        delta_vs_best=delta_vs_best,
        hard_gate_pass_rate=report.hard_gate_pass_rate,
        mean_latency_ms=report.timings.mean_latency_ms,
        total_tokens=report.total_tokens,
        est_cost_usd=report.est_cost_usd,
        total_model_requests=report.total_model_requests,
        reason=reason,
    )


def init_baseline(
    dataset_dir: str | Path,
    *,
    strategy: str,
    ledger_path: str | Path,
    pricing: ModelPricing | None = None,
    repo_dir: str | Path | None = None,
) -> AutoresearchOutcome:
    """Run the baseline strategy and initialize the experiment ledger."""
    _resolved_strategy(strategy)
    dataset = _prepare_dataset(dataset_dir, require_lock=False)
    if dataset.split == "holdout":
        raise ExperimentError(
            "autoresearch init refuses split=holdout datasets (holdout is only "
            "verified read-only via `autoresearch verify-holdout`)"
        )
    ledger = Path(ledger_path)
    if ledger.exists():
        raise ExperimentError(
            f"ledger {ledger} already exists; refusing to overwrite an initialized experiment"
        )
    report = _run_judge(dataset, strategy, pricing)
    gate_pass = report.hard_gate_pass_rate == 1.0
    decision = DECISION_KEEP if gate_pass else DECISION_REVERT
    reason = (
        "baseline established (hard gate 100%)"
        if gate_pass
        else f"baseline hard gate FAILED (pass rate {report.hard_gate_pass_rate:.4f})"
    )
    row = _row_from_report(
        exp_id=BASELINE_EXP_ID,
        commit=resolve_head_commit(repo_dir or Path.cwd()),
        strategy=strategy,
        split=dataset.split,
        decision=decision,
        report=report,
        delta_vs_best=0.0,
        reason=reason,
    )
    init_ledger(ledger)
    append_row(ledger, row)
    return AutoresearchOutcome(
        command="init",
        exit_code=EXIT_KEEP if gate_pass else EXIT_REVERT,
        decision=decision,
        reasons=[reason],
        ledger_path=ledger,
        row=row,
        report=report,
    )


def run_experiment(
    dataset_dir: str | Path,
    *,
    strategy: str,
    ledger_path: str | Path,
    budget: BudgetConstraint,
    base_ref: str | None = None,
    repo_dir: str | Path | None = None,
    pricing: ModelPricing | None = None,
) -> AutoresearchOutcome:
    """One gated experiment: guard -> judge -> deterministic keep/revert."""
    _resolved_strategy(strategy)
    dataset = _prepare_dataset(dataset_dir, require_lock=False)
    if dataset.split == "holdout":
        raise ExperimentError(
            "autoresearch eval refuses split=holdout datasets (holdout is only "
            "verified read-only via `autoresearch verify-holdout`)"
        )
    ledger = Path(ledger_path)
    rows = read_ledger(ledger)
    # ledger hygiene: a Dev ledger must never contain holdout rows (mixing
    # the two breaks the holdout discipline the loop is built to enforce)
    holdout_rows = [r.exp_id for r in rows if r.split == "holdout"]
    if holdout_rows:
        raise ExperimentError(
            f"ledger {ledger} already contains holdout-split rows ({', '.join(holdout_rows)}); "
            "Dev eval and holdout verification must use separate ledgers"
        )
    base_quality = best_keep_quality(rows)

    # ---- surface guard first: violations are judged before any eval runs --
    # the loop's own ledger file is passed as the ONLY exemption candidate:
    # the guard still requires it to be an untracked, non-protected .tsv
    # inside the repo (see surface_guard.ledger_exemption_rel)
    if base_ref is not None:
        guard = check_surface(repo_dir or Path.cwd(), base_ref, exempt_ledger=ledger)
        if not guard.allowed:
            row = LedgerRow(
                exp_id=next_exp_id(rows),
                commit=resolve_head_commit(repo_dir or Path.cwd()),
                strategy=strategy,
                split=dataset.split,
                decision=DECISION_REVERT,
                quality_score=0.0,
                delta_vs_best=0.0,
                hard_gate_pass_rate=0.0,
                mean_latency_ms=0.0,
                total_tokens=0,
                # zero consumption: the cost is exactly 0.0, never an
                # ambiguous empty cell (which is reserved for real token
                # consumption without configured pricing)
                est_cost_usd=0.0,
                total_model_requests=0,
                reason=guard.reason,
            )
            append_row(ledger, row)
            return AutoresearchOutcome(
                command="eval",
                exit_code=EXIT_REVERT,
                decision=DECISION_REVERT,
                reasons=[guard.reason],
                ledger_path=ledger,
                row=row,
                report=None,
            )

    report = _run_judge(dataset, strategy, pricing)
    best_keep = next((r for r in reversed(rows) if r.decision == DECISION_KEEP), None)
    comparison = decide_candidate(
        report,
        budget=budget,
        baseline_quality=base_quality,
        baseline_hard_gate_rate=best_keep.hard_gate_pass_rate if best_keep else 1.0,
        baseline_mean_latency_ms=best_keep.mean_latency_ms if best_keep else 0.0,
        baseline_est_cost_usd=best_keep.est_cost_usd if best_keep else None,
    )
    row = _row_from_report(
        exp_id=next_exp_id(rows),
        commit=resolve_head_commit(repo_dir or Path.cwd()),
        strategy=strategy,
        split=dataset.split,
        decision=comparison.decision,
        report=report,
        delta_vs_best=comparison.quality_delta,
        reason="; ".join(comparison.reasons),
    )
    append_row(ledger, row)
    return AutoresearchOutcome(
        command="eval",
        exit_code=EXIT_KEEP if comparison.decision == DECISION_KEEP else EXIT_REVERT,
        decision=comparison.decision,
        reasons=comparison.reasons,
        ledger_path=ledger,
        row=row,
        report=report,
    )


def verify_holdout(
    dataset_dir: str | Path,
    *,
    strategy: str,
    ledger_path: str | Path,
    pricing: ModelPricing | None = None,
    repo_dir: str | Path | None = None,
) -> AutoresearchOutcome:
    """Read-only generalization check on a frozen holdout split."""
    _resolved_strategy(strategy)
    # single enforcement point: split pinned to holdout (checked first) and
    # the dataset lock required + verified (no duplicated lock logic)
    dataset = _prepare_dataset(dataset_dir, require_lock=True, require_split="holdout")
    report = _run_judge(dataset, strategy, pricing)
    gate_pass = report.hard_gate_pass_rate == 1.0
    decision = DECISION_HOLDOUT_PASS if gate_pass else DECISION_HOLDOUT_FAIL
    reason = (
        "frozen holdout verified (hard gate 100%)"
        if gate_pass
        else f"holdout hard gate FAILED (pass rate {report.hard_gate_pass_rate:.4f})"
    )
    ledger = Path(ledger_path)
    rows: list[LedgerRow] = []
    if ledger.is_file():
        rows = read_ledger(ledger)
        # ledger hygiene: a holdout ledger must never contain non-holdout
        # rows (fail-closed against accidentally passing the Dev ledger)
        dev_rows = [r.exp_id for r in rows if r.split != "holdout"]
        if dev_rows:
            raise ExperimentError(
                f"ledger {ledger} already contains non-holdout-split rows "
                f"({', '.join(dev_rows)}); Dev eval and holdout verification must "
                "use separate ledgers"
            )
    else:
        init_ledger(ledger)
    row = _row_from_report(
        exp_id=next_exp_id(rows),
        commit=resolve_head_commit(repo_dir or Path.cwd()),
        strategy=strategy,
        split=dataset.split,
        decision=decision,
        report=report,
        delta_vs_best=0.0,
        reason=reason,
    )
    append_row(ledger, row)
    return AutoresearchOutcome(
        command="verify-holdout",
        exit_code=EXIT_KEEP if gate_pass else EXIT_REVERT,
        decision=decision,
        reasons=[reason],
        ledger_path=ledger,
        row=row,
        report=report,
    )
