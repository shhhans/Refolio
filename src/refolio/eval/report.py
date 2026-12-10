"""EvalReport aggregation and the autoresearch budget decision function.

The report is the first-class observation surface of one evaluation run:
quality aggregates, hard-gate rate, per-dimension means, token/request
totals, cost estimate, the leakage verdict and full per-page diagnostics.
It contains no timestamps or run ids.

Determinism contract: the *deterministic comparable surface* — everything
except wall-clock timing — is strictly reproducible: two runs over the same
inputs with the same strategy/config produce deep-equal
:meth:`EvalReport.deterministic_view` dicts (asserted by tests). Wall-clock
latency lives in an isolated, clearly separated timing surface
(:class:`EvalReportTimings` plus per-page ``latency_ms``) and is excluded
from that view, so benchmark comparisons never mix timing noise into
quality decisions.

Cost pricing is fail-closed (:class:`refolio.core.run_config.ModelPricing`):

- ``total_tokens == 0`` (e.g. NoOp / RuleBaseline) → cost is exactly ``0.0``;
- real token consumption with a configured unit-price table → the estimate
  is computed and ``pricing_configured=True``;
- real token consumption WITHOUT pricing → ``pricing_configured=False`` and
  ``est_cost_usd=None`` — never a misleading ``0.0``.

:func:`compare_runs` (report-vs-report) and :func:`decide_candidate`
(candidate-vs-ledger-scalars, the autoresearch entry point) turn a report
plus a :class:`BudgetConstraint` into a structured keep/revert decision.
When ``max_cost_usd`` is armed but the candidate consumed tokens without a
pricing table, the budget check fails closed.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from refolio.core.run_config import ModelPricing
from refolio.eval.leakage import LeakageReport
from refolio.eval.scoring import PageScore


class EvalReportTimings(BaseModel):
    """Wall-clock timing surface of one run (NOT part of the deterministic
    comparable surface — see :meth:`EvalReport.deterministic_view`)."""

    model_config = ConfigDict(extra="forbid")

    mean_latency_ms: float = 0.0


class EvalReport(BaseModel):
    """Aggregated result of one evaluation run (serializable).

    ``timings`` (and per-page ``latency_ms``) carry the wall-clock surface;
    every other field is deterministic. Use :meth:`deterministic_view` for
    run-to-run deep-equality comparisons.
    """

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
    #: Wall-clock timing surface (excluded from deterministic_view()).
    timings: EvalReportTimings = Field(default_factory=EvalReportTimings)
    total_tokens: int = 0
    #: True when the reported cost is fully determined (no consumption, or a
    #: complete unit-price table was configured for the run).
    pricing_configured: bool = False
    #: ``None`` = real token consumption but no usable pricing (fail-closed);
    #: ``0.0`` = no consumption; otherwise the priced estimate in USD.
    est_cost_usd: float | None = None
    total_model_requests: int = 0
    leakage_check: LeakageReport

    @property
    def mean_latency_ms(self) -> float:
        """Mean wall-clock latency (timing surface, not deterministic)."""
        return self.timings.mean_latency_ms

    def deterministic_view(self) -> dict[str, Any]:
        """The deterministic comparable surface as a plain dict.

        Identical to :meth:`pydantic.BaseModel.model_dump` except that the
        whole wall-clock timing surface is stripped: the ``timings`` block
        and every per-page ``latency_ms`` entry are removed. Two runs of the
        same inputs (same dataset, strategy and config) produce deep-equal
        views regardless of machine speed — the serialization an
        autoresearch loop may compare or archive.
        """
        payload = self.model_dump(mode="json", exclude={"timings"})
        payload["per_page"] = [
            {key: value for key, value in page.items() if key != "latency_ms"}
            for page in payload["per_page"]
        ]
        return payload

    def summary_lines(self) -> list[str]:
        """ASCII summary table rows for terminal output."""
        cost = (
            "n/a (pricing not configured)"
            if self.est_cost_usd is None
            else f"{self.est_cost_usd:.6f}"
        )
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
            f"mean_latency_ms: {self.timings.mean_latency_ms:.2f}  "
            f"total_tokens: {self.total_tokens}  est_cost_usd: {cost}  "
            f"model_requests: {self.total_model_requests}",
            self.leakage_check.summary,
        ]
        return lines


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _estimate_cost(
    *,
    total_input_tokens: int,
    total_output_tokens: int,
    pricing: ModelPricing | None,
) -> tuple[float | None, bool]:
    """Fail-closed cost estimate: ``(est_cost_usd, pricing_configured)``.

    - no consumption → ``(0.0, True)`` (zero cost is exact, not an estimate);
    - consumption + complete price table → priced estimate;
    - consumption + missing/partial pricing → ``(None, False)``.
    """
    total_tokens = total_input_tokens + total_output_tokens
    if total_tokens == 0:
        return 0.0, True
    if pricing is not None and pricing.is_configured:
        assert pricing.prompt_usd_per_1m is not None
        assert pricing.completion_usd_per_1m is not None
        estimate = (
            total_input_tokens * pricing.prompt_usd_per_1m
            + total_output_tokens * pricing.completion_usd_per_1m
        ) / 1_000_000.0
        return estimate, True
    return None, False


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
    pricing: ModelPricing | None = None,
) -> EvalReport:
    """Fold per-page scores into the aggregated :class:`EvalReport`."""

    def dim_mean(name: str) -> float | None:
        values = [getattr(p, name) for p in per_page if getattr(p, name) is not None]
        typed = [v for v in values if isinstance(v, (int, float))]
        return _mean([float(v) for v in typed])

    est_cost, pricing_configured = _estimate_cost(
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
        pricing=pricing,
    )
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
        timings=EvalReportTimings(mean_latency_ms=_mean([p.latency_ms for p in per_page]) or 0.0),
        total_tokens=total_input_tokens + total_output_tokens,
        pricing_configured=pricing_configured,
        est_cost_usd=est_cost,
        total_model_requests=sum(p.model_requests for p in per_page),
        leakage_check=leakage_check,
    )


class BudgetConstraint(BaseModel):
    """Deterministic budget/gate policy for the autoresearch loop."""

    model_config = ConfigDict(extra="forbid")

    #: Candidate run must stay under this mean latency (milliseconds).
    max_mean_latency_ms: float | None = None
    #: Candidate run must stay under this estimated cost (USD). When the
    #: candidate consumed real tokens but carries no pricing, the check
    #: fails closed (see :func:`decide_candidate`).
    max_cost_usd: float | None = None
    #: Candidate run must stay under this total token consumption.
    max_total_tokens: int | None = None
    #: Candidate run must stay under this total model-request count.
    max_model_requests: int | None = None
    #: Every page of the candidate must pass the hard gate.
    require_hard_gate_pass: bool = True
    #: Candidate quality must improve over the baseline by at least this.
    min_quality_gain: float = 0.0


class RunComparison(BaseModel):
    """Structured decision returned by the budget decision functions."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["keep", "revert"]
    reasons: list[str] = Field(default_factory=list)
    baseline_quality: float
    candidate_quality: float
    quality_delta: float
    hard_gate_rate_delta: float
    latency_delta_ms: float
    #: ``None`` when either side lacks a determined cost (unpriced tokens).
    cost_delta_usd: float | None = None


#: Quality comparisons are quantized to the ledger's recorded precision, so
#: a re-run of the same strategy produces an EXACT zero delta against the
#: rounded ledger baseline instead of a float-noise ``-4e-7`` that would
#: spuriously flip a keep to a revert.
QUALITY_DECIMALS = 6


def decide_candidate(
    candidate: EvalReport,
    *,
    budget: BudgetConstraint,
    baseline_quality: float,
    baseline_hard_gate_rate: float = 1.0,
    baseline_mean_latency_ms: float = 0.0,
    baseline_est_cost_usd: float | None = None,
) -> RunComparison:
    """Deterministically decide keep vs revert for one candidate run.

    Baseline scalars come either from a full baseline report (see
    :func:`compare_runs`) or from the autoresearch ledger's best ``keep``
    row. Checks (each failure appends a reason and forces ``revert``):

    1. ``require_hard_gate_pass``: candidate hard-gate rate must be 1.0;
    2. quality gain must reach ``min_quality_gain``;
    3. mean latency within ``max_mean_latency_ms`` (when set);
    4. estimated cost within ``max_cost_usd`` (when set) — fail-closed:
       real token consumption with missing pricing fails the budget with an
       explicit "model pricing is not configured" reason instead of passing
       on an unknown cost;
    5. total tokens within ``max_total_tokens`` (when set);
    6. total model requests within ``max_model_requests`` (when set).
    """
    reasons: list[str] = []
    if budget.require_hard_gate_pass and candidate.hard_gate_pass_rate < 1.0:
        reasons.append(
            f"candidate hard-gate pass rate {candidate.hard_gate_pass_rate:.4f} < 1.0 "
            f"(require_hard_gate_pass)"
        )
    quality_delta = round(candidate.quality_score, QUALITY_DECIMALS) - round(
        baseline_quality, QUALITY_DECIMALS
    )
    if quality_delta < budget.min_quality_gain:
        reasons.append(
            f"quality gain {quality_delta:.4f} < min_quality_gain {budget.min_quality_gain:.4f}"
        )
    if budget.max_mean_latency_ms is not None and (
        candidate.timings.mean_latency_ms > budget.max_mean_latency_ms
    ):
        reasons.append(
            f"mean latency {candidate.timings.mean_latency_ms:.2f}ms > "
            f"max_mean_latency_ms {budget.max_mean_latency_ms:.2f}ms"
        )
    if budget.max_cost_usd is not None:
        if candidate.est_cost_usd is None:
            if candidate.total_tokens > 0:
                reasons.append(
                    f"fail-closed: candidate consumed {candidate.total_tokens} tokens but "
                    f"model pricing is not configured (est_cost_usd unknown); cannot verify "
                    f"max_cost_usd {budget.max_cost_usd:.6f} USD"
                )
        elif candidate.est_cost_usd > budget.max_cost_usd:
            reasons.append(
                f"est cost {candidate.est_cost_usd:.6f} USD > max_cost_usd "
                f"{budget.max_cost_usd:.6f} USD"
            )
    if budget.max_total_tokens is not None and candidate.total_tokens > budget.max_total_tokens:
        reasons.append(
            f"total tokens {candidate.total_tokens} > max_total_tokens "
            f"{budget.max_total_tokens}"
        )
    if budget.max_model_requests is not None and (
        candidate.total_model_requests > budget.max_model_requests
    ):
        reasons.append(
            f"total model requests {candidate.total_model_requests} > "
            f"max_model_requests {budget.max_model_requests}"
        )
    decision: Literal["keep", "revert"] = "revert" if reasons else "keep"
    if not reasons:
        reasons.append("all budget constraints satisfied")
    cost_delta = (
        None
        if candidate.est_cost_usd is None or baseline_est_cost_usd is None
        else candidate.est_cost_usd - baseline_est_cost_usd
    )
    return RunComparison(
        decision=decision,
        reasons=reasons,
        baseline_quality=baseline_quality,
        candidate_quality=candidate.quality_score,
        quality_delta=quality_delta,
        hard_gate_rate_delta=candidate.hard_gate_pass_rate - baseline_hard_gate_rate,
        latency_delta_ms=candidate.timings.mean_latency_ms - baseline_mean_latency_ms,
        cost_delta_usd=cost_delta,
    )


def compare_runs(
    baseline: EvalReport, candidate: EvalReport, budget: BudgetConstraint
) -> RunComparison:
    """Report-vs-report convenience wrapper over :func:`decide_candidate`."""
    return decide_candidate(
        candidate,
        budget=budget,
        baseline_quality=baseline.quality_score,
        baseline_hard_gate_rate=baseline.hard_gate_pass_rate,
        baseline_mean_latency_ms=baseline.timings.mean_latency_ms,
        baseline_est_cost_usd=baseline.est_cost_usd,
    )
