"""Run-repair orchestration: decode → strategy → atomic transaction → audit.

This is the service-level glue between the injected strategy and the core
transaction; the core itself stays strategy-free.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from refolio.core.audit import AuditRecord, ModelTelemetry
from refolio.core.docling_codec import decode_page
from refolio.core.hashing import sha256_of_json
from refolio.core.run_config import RunConfig
from refolio.core.transaction import ApplyMode, TransactionResult, apply_patches
from refolio.strategy.base import RepairStrategy, StrategyContext
from refolio.strategy.registry import create_strategy


@dataclass(frozen=True)
class RepairRunResult:
    """Everything one repair run produced."""

    accepted: bool
    output_doc: dict[str, Any] | None
    audit: AuditRecord
    transaction: TransactionResult


def run_repair(
    source_doc: dict[str, Any],
    *,
    strategy: RepairStrategy | None = None,
    strategy_name: str | None = None,
    config: RunConfig,
    run_id: str | None = None,
    mode: ApplyMode = "all-or-nothing",
    page_image_path: str | Path | None = None,
) -> RepairRunResult:
    """Run one strategy over ``source_doc`` under ``config``.

    The strategy is either injected directly or loaded by name from the
    strategy registry (``strategy_name``; the same names the eval CLI
    accepts). ``page_image_path`` optionally points at the single-page
    render so strategies can take the multimodal (VLM) path. The strategy
    sees only the PageIR view; its patches are applied by the atomic core
    transaction and validated by the hard invariants. The audit record
    carries input/output hashes, applied/rejected patches, the invariant
    report, the effective prompt version and the telemetry the strategy
    accumulated.
    """
    if strategy is None:
        if strategy_name is None:
            raise ValueError("run_repair requires a strategy or a registered strategy_name")
        strategy = create_strategy(strategy_name)
    telemetry = ModelTelemetry()
    page_ir = decode_page(source_doc)
    context = StrategyContext(
        page_ir=page_ir,
        run_config=config,
        telemetry=telemetry,
        page_image_path=Path(page_image_path) if page_image_path is not None else None,
    )
    patches = list(strategy.propose_patches(context))
    tx = apply_patches(source_doc, patches, mode=mode, options=config.invariants)

    effective_output = tx.output_doc if tx.accepted else source_doc
    audit = AuditRecord(
        run_id=run_id or uuid.uuid4().hex,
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
    return RepairRunResult(
        accepted=tx.accepted,
        output_doc=tx.output_doc,
        audit=audit,
        transaction=tx,
    )
