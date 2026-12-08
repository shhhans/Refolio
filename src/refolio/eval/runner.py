"""Evaluation runner: the anti-cheating execution sequence.

Per case, the runner enforces this strict ordering (the anti-leakage timing
contract — asserted by dedicated unit tests):

1. ``load_source``      read ``source.docling.json`` only (never gold);
2. ``strategy_start``   the strategy receives a :class:`StrategyContext`
                        built purely from the decoded source — it contains
                        no gold field and no gold path, so leaking is
                        structurally impossible through the context;
3. ``candidate_frozen`` the candidate output document is deep-copied and
                        hashed immediately after the transaction returns;
4. ``load_gold``        only now does the judge read ``gold.page_ir.json``;
5. ``scored``           the five-dimension judge runs against the frozen
                        candidate.

Because the runner owns the only gold reads, and steps 2-3 complete before
step 4, a strategy can never observe gold content during its execution
window. The runner records every step in :attr:`EvalRunTrace.events` so the
ordering is auditable from the report itself.

The runner also performs the global anti-leakage static self-check
(:mod:`refolio.eval.leakage`); a global failure fails every page's hard gate.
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
from refolio.core.run_config import RunConfig, StrategySpec
from refolio.core.transaction import TransactionResult, apply_patches
from refolio.eval.dataset import EvalCase, EvalDataset
from refolio.eval.leakage import LeakageReport, run_leakage_check
from refolio.eval.report import EvalReport, build_report
from refolio.eval.scoring import PageScore, score_page
from refolio.strategy.base import RepairStrategy, StrategyContext
from refolio.strategy.noop import NoOpStrategy

#: Registry of built-in strategies (slice #2: the NoOp baseline only).
#: Real repair strategies register here in later slices; the registry never
#: touches gold data — strategies are constructed lazily per run.
STRATEGY_REGISTRY: dict[str, type] = {"noop": NoOpStrategy}


def resolve_strategy(name: str) -> RepairStrategy:
    """Instantiate a registered strategy by name."""
    factory = STRATEGY_REGISTRY.get(name)
    if factory is None:
        raise KeyError(f"unknown strategy {name!r}; registered: {sorted(STRATEGY_REGISTRY)}")
    strategy: RepairStrategy = factory()
    return strategy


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


def run_case(
    case: EvalCase,
    *,
    strategy: RepairStrategy,
    config: RunConfig,
    leakage_passed: bool,
    leakage_failures: list[str],
    trace: EvalRunTrace,
) -> tuple[PageScore, ModelTelemetry]:
    """Execute one case under the anti-cheating sequence and judge it."""
    case_id = case.case_id
    trace.add(f"{case_id}:load_source")
    source_doc = case.load_source_document()

    trace.add(f"{case_id}:strategy_start")
    page_ir = decode_page(source_doc)
    telemetry = ModelTelemetry()
    context = StrategyContext(page_ir=page_ir, run_config=config, telemetry=telemetry)

    started = time.perf_counter()
    patches = list(strategy.propose_patches(context))
    tx = apply_patches(source_doc, patches, mode="all-or-nothing", options=config.invariants)
    latency_ms = (time.perf_counter() - started) * 1000.0

    candidate_doc: dict[str, Any] | None = None
    candidate_ir: PageIR | None = None
    if tx.accepted and tx.output_doc is not None:
        # Freeze the candidate immediately: deep copy + hash before any gold
        # read happens (the audit record carries the frozen output hash).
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
    gold = case.load_gold_page_ir()
    trace.add(f"{case_id}:load_gold")

    failures = list(_gate_failures(tx, leakage_passed, leakage_failures))
    score = score_page(
        case_id=case_id,
        gold=gold,
        candidate=candidate_ir,
        invariants_passed=tx.accepted and tx.invariant_report.passed,
        invariant_failures=failures,
        leakage_passed=leakage_passed,
        is_clean_page=case.spec.is_clean_page,
        latency_ms=latency_ms,
        total_tokens=audit.telemetry.total_tokens,
        model_requests=audit.telemetry.model_requests,
    )
    trace.add(f"{case_id}:scored")
    return score, telemetry


def _gate_failures(
    tx: TransactionResult, leakage_passed: bool, leakage_failures: list[str]
) -> list[str]:
    """Hard-gate failure reasons for one case (invariants + leakage)."""
    failures: list[str] = []
    if not tx.accepted:
        failures.extend(f"patch transaction rejected the batch: {c.message}" for c in tx.conflicts)
    elif not tx.invariant_report.passed:
        failures.extend(tx.invariant_report.violations)
    if not leakage_passed:
        failures.extend(leakage_failures)
    return failures


def run_evaluation(
    dataset: EvalDataset,
    *,
    strategy_name: str = "noop",
    strategy: RepairStrategy | None = None,
    config: RunConfig | None = None,
) -> tuple[EvalReport, EvalRunTrace]:
    """Run a strategy over a whole dataset and judge every page.

    Returns the aggregated :class:`EvalReport` plus the execution trace
    (used by tests to assert the anti-cheating ordering).
    """
    if strategy is None:
        strategy = resolve_strategy(strategy_name)
    strategy_label = strategy.name
    effective_config = config or RunConfig(strategy=StrategySpec(name=strategy_label, params={}))

    trace = EvalRunTrace()
    trace.add("leakage:scan_start")
    leakage: LeakageReport = run_leakage_check(dataset)
    trace.add("leakage:scan_end")

    leakage_failures = [
        f"leakage hit in {h.file}:{h.line} (case {h.case_id}): {h.fragment}"
        for h in leakage.hits[:5]
    ]
    if len(leakage.hits) > 5:
        leakage_failures.append(f"... and {len(leakage.hits) - 5} more leakage hits")

    per_page: list[PageScore] = []
    total_input_tokens = 0
    total_output_tokens = 0
    for case in dataset.cases:
        score, telemetry = run_case(
            case,
            strategy=strategy,
            config=effective_config,
            leakage_passed=leakage.passed,
            leakage_failures=leakage_failures,
            trace=trace,
        )
        per_page.append(score)
        total_input_tokens += telemetry.input_tokens
        total_output_tokens += telemetry.output_tokens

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
    )
