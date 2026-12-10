"""Evaluation runner: the anti-cheating execution sequence.

The run is strictly two-phased (the anti-leakage timing contract — asserted
by dedicated unit tests):

**Phase A — candidates only (zero gold I/O):**

1. ``load_source``      read ``source.docling.json`` only (never gold);
2. ``strategy_start``   the strategy receives a :class:`StrategyContext`
                        built purely from the decoded source — it contains
                        no gold field and no gold path, so leaking is
                        structurally impossible through the context;
3. ``candidate_frozen`` the candidate output document is deep-copied and
                        hashed immediately after the transaction returns.

**Phase B — judging (gold reads happen only here):**

4. ``load_gold``        recorded *before* the read action, then
                        ``gold.page_ir.json`` is loaded;
5. the global anti-leakage static self-check runs
   (:mod:`refolio.eval.leakage` — it may read gold, all candidates are
   already frozen);
6. ``scored``           the five-dimension judge runs against the frozen
                        candidate.

Across the whole ``run_evaluation`` chain no ``gold.page_ir.json`` byte is
read before every strategy execution has finished and every candidate is
frozen. The runner records every step in :attr:`EvalRunTrace.events` so the
ordering is auditable from the report itself.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any

from refolio.core.audit import AuditRecord, ModelTelemetry
from refolio.core.docling_codec import decode_page
from refolio.core.hashing import sha256_of_json
from refolio.core.page_ir import PageIR
from refolio.core.run_config import ModelPricing, RunConfig, StrategySpec
from refolio.core.transaction import TransactionResult, apply_patches
from refolio.eval.dataset import EvalCase, EvalDataset
from refolio.eval.errors import EvalRunError
from refolio.eval.leakage import LeakageReport, run_leakage_check
from refolio.eval.report import EvalReport, build_report
from refolio.eval.scoring import PageScore, score_page
from refolio.strategy.base import RepairStrategy, StrategyContext
from refolio.strategy.registry import UnknownStrategyError, create_strategy


def resolve_strategy(name: str) -> RepairStrategy:
    """Instantiate a registered strategy by name (via the strategy registry).

    Raises :class:`EvalRunError` for unknown strategy names, listing every
    registered strategy.
    """
    try:
        return create_strategy(name)
    except UnknownStrategyError as exc:
        raise EvalRunError(str(exc)) from exc


@dataclass
class EvalRunTrace:
    """Ordered execution trace of one run (audit trail of the sequencing)."""

    events: list[str] = field(default_factory=list)

    def add(self, event: str) -> None:
        self.events.append(event)

    def gold_reads_after_freeze(self, case_id: str) -> bool:
        """True when every ``load_gold`` event for ``case_id`` follows the
        ``candidate_frozen`` event (anti-cheating sequencing held)."""
        frozen_at: int | None = None
        for index, event in enumerate(self.events):
            if event == f"{case_id}:candidate_frozen":
                frozen_at = index
            if event == f"{case_id}:load_gold" and frozen_at is None:
                return False
        return True


@dataclass
class FrozenCandidate:
    """Phase-A output of one case: the frozen candidate and its audit."""

    case_id: str
    candidate_ir: PageIR | None
    audit: AuditRecord
    latency_ms: float
    telemetry: ModelTelemetry


def run_strategy_on_case(
    case: EvalCase,
    *,
    strategy: RepairStrategy,
    config: RunConfig,
    trace: EvalRunTrace,
) -> FrozenCandidate:
    """Phase A: run the strategy over one case and freeze its candidate.

    Reads ``source.docling.json`` only — no gold I/O may happen here.
    """
    case_id = case.case_id
    trace.add(f"{case_id}:load_source")
    source_doc = case.load_source_document()

    trace.add(f"{case_id}:strategy_start")
    page_ir = decode_page(source_doc)
    telemetry = ModelTelemetry()
    context = StrategyContext(
        page_ir=page_ir,
        run_config=config,
        telemetry=telemetry,
        page_image_path=case.page_image_path,
    )

    started = time.perf_counter()
    patches = list(strategy.propose_patches(context))
    tx = apply_patches(source_doc, patches, mode="all-or-nothing", options=config.invariants)
    latency_ms = (time.perf_counter() - started) * 1000.0

    candidate_ir: PageIR | None = None
    if tx.accepted and tx.output_doc is not None:
        # Freeze the candidate immediately: deep copy + decode before any
        # gold read can possibly happen (the audit carries the frozen hash).
        candidate_doc = copy.deepcopy(tx.output_doc)
        candidate_ir = decode_page(candidate_doc)
    audit = _build_audit(
        case_id=case_id,
        source_doc=source_doc,
        tx=tx,
        config=config,
        telemetry=telemetry,
    )
    trace.add(f"{case_id}:candidate_frozen")
    return FrozenCandidate(
        case_id=case_id,
        candidate_ir=candidate_ir,
        audit=audit,
        latency_ms=latency_ms,
        telemetry=telemetry,
    )


def score_case(
    case: EvalCase,
    *,
    frozen: FrozenCandidate,
    leakage_passed: bool,
    leakage_failures: list[str],
    trace: EvalRunTrace,
) -> PageScore:
    """Phase B: load gold (only now) and judge the frozen candidate."""
    case_id = case.case_id
    # record the event *before* the read action so the trace always shows
    # the gold load even if the read itself fails.
    trace.add(f"{case_id}:load_gold")
    gold = case.load_gold_page_ir()

    accepted = frozen.candidate_ir is not None
    failures = list(_gate_failures_from_audit(accepted, frozen.audit))
    score = score_page(
        case_id=case_id,
        gold=gold,
        candidate=frozen.candidate_ir,
        invariants_passed=accepted and frozen.audit.invariant_report.passed,
        invariant_failures=failures,
        leakage_passed=leakage_passed,
        leakage_failures=leakage_failures,
        is_clean_page=case.spec.is_clean_page,
        latency_ms=frozen.latency_ms,
        total_tokens=frozen.audit.telemetry.total_tokens,
        model_requests=frozen.audit.telemetry.model_requests,
    )
    trace.add(f"{case_id}:scored")
    return score


def _gate_failures_from_audit(accepted: bool, audit: AuditRecord) -> list[str]:
    """Invariant-side hard-gate failure reasons from a frozen audit record.

    Anti-leakage failures are *not* merged here: they flow through the
    dedicated ``leakage_failures`` channel so every per-hit detail (file,
    line, fragment) survives into each page's ``hard_gate_failures``.
    """
    failures: list[str] = []
    if not accepted:
        failures.extend(
            f"patch transaction rejected the batch: {c.message}" for c in audit.conflicts
        )
    elif not audit.invariant_report.passed:
        failures.extend(audit.invariant_report.violations)
    return failures


def run_case(
    case: EvalCase,
    *,
    strategy: RepairStrategy,
    config: RunConfig,
    leakage_passed: bool,
    leakage_failures: list[str],
    trace: EvalRunTrace,
) -> tuple[PageScore, ModelTelemetry]:
    """Run one case end-to-end (phase A + phase B) in manifest order.

    Convenience wrapper over :func:`run_strategy_on_case` +
    :func:`score_case`; ``run_evaluation`` uses the two phases explicitly so
    that no gold byte is read before *all* candidates are frozen.
    """
    frozen = run_strategy_on_case(case, strategy=strategy, config=config, trace=trace)
    score = score_case(
        case,
        frozen=frozen,
        leakage_passed=leakage_passed,
        leakage_failures=leakage_failures,
        trace=trace,
    )
    return score, frozen.telemetry


def run_evaluation(
    dataset: EvalDataset,
    *,
    strategy_name: str = "noop",
    strategy: RepairStrategy | None = None,
    config: RunConfig | None = None,
    strategy_params: dict[str, Any] | None = None,
    model_pricing: ModelPricing | None = None,
) -> tuple[EvalReport, EvalRunTrace]:
    """Run a strategy over a whole dataset and judge every page.

    Strictly two-phased: phase A runs the strategy over every case and
    freezes all candidates (zero gold I/O); phase B then runs the global
    anti-leakage self-check and judges each page against its gold.

    ``strategy_params`` seeds ``RunConfig.strategy.params`` and
    ``model_pricing`` seeds ``RunConfig.model_pricing`` when no explicit
    ``config`` is provided (the CLI's ``--strategy-param`` / pricing
    surface). Returns the aggregated :class:`EvalReport` plus the execution
    trace (used by tests to assert the anti-cheating ordering).
    """
    if strategy is None:
        strategy = resolve_strategy(strategy_name)
    strategy_label = strategy.name
    effective_config = config or RunConfig(
        strategy=StrategySpec(name=strategy_label, params=dict(strategy_params or {})),
        model_pricing=model_pricing,
    )

    trace = EvalRunTrace()

    # ---- phase A: candidates only (no gold I/O at all) ----------------
    frozen_cases: list[FrozenCandidate] = []
    total_input_tokens = 0
    total_output_tokens = 0
    for case in dataset.cases:
        frozen = run_strategy_on_case(case, strategy=strategy, config=effective_config, trace=trace)
        frozen_cases.append(frozen)
        total_input_tokens += frozen.telemetry.input_tokens
        total_output_tokens += frozen.telemetry.output_tokens

    # ---- phase B: gold loads, leakage check, judging -------------------
    trace.add("leakage:scan_start")
    leakage: LeakageReport = run_leakage_check(dataset)
    trace.add("leakage:scan_end")

    # every hit, untruncated: file, line and fragment summary per entry,
    # identical to report.leakage_check.hits.
    leakage_failures = [
        f"leakage hit in {h.file}:{h.line} (case {h.case_id}): {h.fragment}" for h in leakage.hits
    ]

    per_page: list[PageScore] = []
    for case, frozen in zip(dataset.cases, frozen_cases, strict=True):
        score = score_case(
            case,
            frozen=frozen,
            leakage_passed=leakage.passed,
            leakage_failures=leakage_failures,
            trace=trace,
        )
        per_page.append(score)

    report = build_report(
        dataset_dir=str(dataset.root),
        split=dataset.split,
        strategy=strategy_label,
        clean_pages=dataset.manifest.clean_pages,
        per_page=per_page,
        leakage_check=leakage,
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
        run_config_hash=effective_config.config_hash(),
        pricing=effective_config.model_pricing,
    )
    return report, trace


def _build_audit(
    *,
    case_id: str,
    source_doc: dict[str, Any],
    tx: TransactionResult,
    config: RunConfig,
    telemetry: ModelTelemetry,
) -> AuditRecord:
    """Serializable audit record for one eval case (reuses core hashing)."""
    effective_output = tx.output_doc if (tx.accepted and tx.output_doc is not None) else source_doc
    return AuditRecord(
        run_id=case_id,
        config_version=config.config_version,
        config_hash=config.config_hash(),
        input_hash=sha256_of_json(source_doc),
        output_hash=sha256_of_json(effective_output),
        accepted=tx.accepted,
        applied_patches=tx.applied_patches,
        rejected_patches=tx.rejected_patches,
        conflicts=tx.conflicts,
        invariant_report=tx.invariant_report,
        telemetry=telemetry,
        prompt_version=telemetry.prompt_version,
    )
