"""EvalReport aggregation and the autoresearch budget decision function.

The report is the first-class observation surface of one evaluation run:
quality aggregates, hard-gate rate, per-dimension means, latency/token/
request totals, cost estimate, the leakage verdict and full per-page
diagnostics. It contains no timestamps or run ids, so two runs of the same
inputs produce deep-equal reports (determinism requirement).

:func:`compare_runs` turns two reports plus a :class:`BudgetConstraint`
into a structured keep/revert decision for the ``autoresearch`` loop.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from refolio.eval.leakage import LeakageReport
from refolio.eval.scoring import PageScore

#: Cost model placeholders (USD per 1M tokens). The NoOp baseline performs
#: no model calls, so the estimate is always 0.0 today; real strategies fill
#: these from the strategy's model metadata in a later slice.
COST_USD_PER_1M_INPUT_TOKENS = 0.0
COST_USD_PER_1M_OUTPUT_TOKENS = 0.0


class EvalReport(BaseModel):
    """Aggregated result of one evaluation run (serializable, deterministic)."""

    model_config = ConfigDict(extra="forbid")

    dataset_dir: str
    split: str
    strategy: str
    run_config_hash: str | None = None
    total_cases: int
    clean_pages: int = 0
    per_page: list[PageScore] = Field(default_factory=list)
    quality_score: float = 0.0
    hard_gate_pass_rate: float = 0.0
    #: Per-dimension means over pages where the dimension applies (None when
    #: it applies nowhere, e.g. a table-free dataset).
    body_furniture_f1: float | None = None
    reading_order_score: float | None = None
    block_structure_score: float | None = None
    table_structure_score: float | None = None
    clean_page_no_harm: float | None = None
    mean_latency_ms: float = 0.0
    total_tokens: int = 0
    est_cost_usd: float = 0.0
    total_model_requests: int = 0
    leakage_check: LeakageReport

    def summary_lines(self) -> list[str]:
        """ASCII summary table rows for terminal output."""
        lines = [
            f"dataset: {self.dataset_dir} (split={self.split}, cases={self.total_cases}, "
            f"clean_pages={self.clean_pages})",
            f"strategy: {self.strategy}",
            f"quality_score: {self.quality_score:.4f}  hard_gate_pass_rate: "
            f"{self.hard_gate_pass_rate:.4f}",
            f"body_furniture_f1: {_fmt(self.body_furniture_f1)}  "
            f"reading_order: {_fmt(self.reading_order_score)}  "
            f"block_structure: {_fmt(self.block_structure_score)}",
            f"table_structure: {_fmt(self.table_structure_score)}  "
            f"clean_page_no_harm: {_fmt(self.clean_page_no_harm)}",
            f"mean_latency_ms: {self.mean_latency_ms:.2f}  total_tokens: {self.total_tokens}  "
            f"est_cost_usd: {self.est_cost_usd:.6f}  model_requests: {self.total_model_requests}",
            self.leakage_check.summary,
        ]
        return lines


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def build_report(
    *,
    dataset_dir: str,
    split: str,
    strategy: str,
    clean_pages: int,
    per_page: list[PageScore],
    leakage_check: LeakageReport,
    total_input_tokens: int,
    total_output_tokens: int,
    run_config_hash: str | None = None,
) -> EvalReport:
    """Fold per-page scores into the aggregated :class:`EvalReport`."""

    def dim_mean(name: str) -> float | None:
        values = [getattr(p, name) for p in per_page if getattr(p, name) is not None]
        typed = [v for v in values if isinstance(v, (int, float))]
        return _mean([float(v) for v in typed])

    total_tokens = total_input_tokens + total_output_tokens
    est_cost = (
        total_input_tokens * COST_USD_PER_1M_INPUT_TOKENS
        + total_output_tokens * COST_USD_PER_1M_OUTPUT_TOKENS
    ) / 1_000_000.0
    return EvalReport(
        dataset_dir=dataset_dir,
        split=split,
        strategy=strategy,
        run_config_hash=run_config_hash,
        total_cases=len(per_page),
        clean_pages=clean_pages,
        per_page=per_page,
        quality_score=_mean([p.quality_score for p in per_page]) or 0.0,
        hard_gate_pass_rate=(
            sum(1 for p in per_page if p.hard_gate_passed) / len(per_page) if per_page else 0.0
        ),
        body_furniture_f1=dim_mean("body_furniture_f1"),
        reading_order_score=dim_mean("reading_order_score"),
        block_structure_score=dim_mean("block_structure_score"),
        table_structure_score=dim_mean("table_structure_score"),
        clean_page_no_harm=dim_mean("clean_page_no_harm"),
        mean_latency_ms=_mean([p.latency_ms for p in per_page]) or 0.0,
        total_tokens=total_tokens,
        est_cost_usd=est_cost,
        total_model_requests=sum(p.model_requests for p in per_page),
        leakage_check=leakage_check,
    )


class BudgetConstraint(BaseModel):
    """Deterministic budget/gate policy for the autoresearch loop."""

    model_config = ConfigDict(extra="forbid")

    #: Candidate run must stay under this mean latency (milliseconds).
    max_mean_latency_ms: float | None = None
    #: Candidate run must stay under this estimated cost (USD).
    max_cost_usd: float | None = None
    #: Every page of the candidate must pass the hard gate.
    require_hard_gate_pass: bool = True
    #: Candidate quality must improve over the baseline by at least this.
    min_quality_gain: float = 0.0


class RunComparison(BaseModel):
    """Structured decision returned by :func:`compare_runs`."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["keep", "revert"]
    reasons: list[str] = Field(default_factory=list)
    baseline_quality: float
    candidate_quality: float
    quality_delta: float
    hard_gate_rate_delta: float
    latency_delta_ms: float
    cost_delta_usd: float


def compare_runs(
    baseline: EvalReport, candidate: EvalReport, budget: BudgetConstraint
) -> RunComparison:
    """Deterministically decide keep vs revert of a candidate run.

    Checks (each failure appends a reason and forces ``revert``):

    1. ``require_hard_gate_pass``: candidate hard-gate rate must be 1.0;
    2. quality gain must reach ``min_quality_gain``;
    3. mean latency within ``max_mean_latency_ms`` (when set);
    4. estimated cost within ``max_cost_usd`` (when set).
    """
    reasons: list[str] = []
    if budget.require_hard_gate_pass and candidate.hard_gate_pass_rate < 1.0:
        reasons.append(
            f"candidate hard-gate pass rate {candidate.hard_gate_pass_rate:.4f} < 1.0 "
            f"(require_hard_gate_pass)"
        )
    quality_delta = candidate.quality_score - baseline.quality_score
    if quality_delta < budget.min_quality_gain:
        reasons.append(
            f"quality gain {quality_delta:.4f} < min_quality_gain {budget.min_quality_gain:.4f}"
        )
    if budget.max_mean_latency_ms is not None and (
        candidate.mean_latency_ms > budget.max_mean_latency_ms
    ):
        reasons.append(
            f"mean latency {candidate.mean_latency_ms:.2f}ms > "
            f"max_mean_latency_ms {budget.max_mean_latency_ms:.2f}ms"
        )
    if budget.max_cost_usd is not None and candidate.est_cost_usd > budget.max_cost_usd:
        reasons.append(
            f"est cost {candidate.est_cost_usd:.6f} USD > max_cost_usd "
            f"{budget.max_cost_usd:.6f} USD"
        )
    decision: Literal["keep", "revert"] = "revert" if reasons else "keep"
    if not reasons:
        reasons.append("all budget constraints satisfied")
    return RunComparison(
        decision=decision,
        reasons=reasons,
        baseline_quality=baseline.quality_score,
        candidate_quality=candidate.quality_score,
        quality_delta=quality_delta,
        hard_gate_rate_delta=candidate.hard_gate_pass_rate - baseline.hard_gate_pass_rate,
        latency_delta_ms=candidate.mean_latency_ms - baseline.mean_latency_ms,
        cost_delta_usd=candidate.est_cost_usd - baseline.est_cost_usd,
    )
