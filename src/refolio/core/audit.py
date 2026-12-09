"""AuditRecord: full telemetry for one repair run.

Every run records its identity, hashes of the exact input and output, the
patches applied and rejected (with reasons), the hard-invariant report, and
real model-call telemetry (zero for the NoOp strategy, but the accumulator
model is complete and serializable from day one).
"""

from __future__ import annotations

import uuid
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from refolio.core.invariants import InvariantReport

PatchStatus = Literal["applied", "rejected"]

ConflictKind = Literal["invalid_target", "invalid_payload", "state_conflict", "invariant"]


class ModelTelemetry(BaseModel):
    """Accumulated model-call telemetry for a run.

    ``strategy_notes`` is the strategies' writable audit channel: conflict
    resolutions, degraded parses and other strategy-level decisions are
    appended here and flow verbatim into the run's ``AuditRecord`` (the
    audit record embeds the telemetry accumulator). Notes never contain
    credentials — strategies must only record ids, reasons and counts.

    ``prompt_version`` records the *effective* prompt version the strategy
    resolved for this run (copied into ``AuditRecord.prompt_version`` by the
    runner) so any audit can be traced back to the exact prompt that ran.
    """

    model_config = ConfigDict(extra="forbid")

    model_requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    strategy_notes: list[str] = Field(default_factory=list)
    prompt_version: str | None = None

    def record_request(
        self,
        *,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float,
        total_tokens: int | None = None,
    ) -> None:
        """Fold one model call into the accumulator.

        ``total_tokens`` preserves the provider-reported usage total verbatim
        (reasoning tokens and provider billing deltas can make it differ from
        ``input + output``); it only falls back to ``input + output`` when the
        provider did not report a total.
        """
        if input_tokens < 0 or output_tokens < 0 or latency_ms < 0:
            raise ValueError("telemetry values must be non-negative")
        if total_tokens is not None and total_tokens < 0:
            raise ValueError("telemetry values must be non-negative")
        self.model_requests += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.total_tokens += (
            total_tokens if total_tokens is not None else input_tokens + output_tokens
        )
        self.latency_ms += latency_ms

    def add(self, other: ModelTelemetry) -> None:
        """Merge another telemetry accumulator into this one."""
        self.model_requests += other.model_requests
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.total_tokens += other.total_tokens
        self.latency_ms += other.latency_ms
        self.strategy_notes.extend(other.strategy_notes)
        if self.prompt_version is None and other.prompt_version is not None:
            self.prompt_version = other.prompt_version


class PatchOutcome(BaseModel):
    """Result of trying to apply one patch of the batch."""

    model_config = ConfigDict(extra="forbid")

    patch_id: str
    op: str
    index: int
    target_ids: list[str] = Field(default_factory=list)
    status: PatchStatus
    reason: str | None = None


class Conflict(BaseModel):
    """Structured conflict/rejection detail for one patch."""

    model_config = ConfigDict(extra="forbid")

    patch_id: str
    index: int
    op: str
    kind: ConflictKind
    message: str


class AuditRecord(BaseModel):
    """Complete, serializable audit trail of one run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    config_version: str
    config_hash: str
    input_hash: str
    output_hash: str
    accepted: bool
    applied_patches: list[PatchOutcome] = Field(default_factory=list)
    rejected_patches: list[PatchOutcome] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)
    invariant_report: InvariantReport
    telemetry: ModelTelemetry = Field(default_factory=ModelTelemetry)
    #: Effective prompt version of the run (from the strategies' telemetry
    #: channel); ``None`` when no prompt-driven strategy ran.
    prompt_version: str | None = None
