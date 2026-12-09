"""Tests for EvalReport aggregation and the budget decision function."""

from __future__ import annotations

from pathlib import Path

import pytest

from refolio.eval.dataset import load_dataset
from refolio.eval.errors import EvalRunError
from refolio.eval.leakage import LeakageReport
from refolio.eval.report import (
    BudgetConstraint,
    EvalReport,
    RunComparison,
    build_report,
    compare_runs,
)
from refolio.eval.runner import run_evaluation
from refolio.eval.scoring import PageScore
from tests.eval_fixtures import make_eval_dataset


def _page(case_id: str, quality: float, *, gate: bool = True, tokens: int = 0) -> PageScore:
    return PageScore(
        case_id=case_id,
        hard_gate_passed=gate,
        hard_gate_failures=[] if gate else ["core.invariants check failed"],
        quality_score=quality,
        body_furniture_f1=quality,
        reading_order_score=quality,
        block_structure_score=quality,
        total_tokens=tokens,
    )


def _report(
    per_page: list[PageScore],
    *,
    strategy: str = "noop",
    leakage_passed: bool = True,
    split: str = "bootstrap",
) -> EvalReport:
    return build_report(
        dataset_dir="ds",
        split=split,
        strategy=strategy,
        clean_pages=0,
        per_page=per_page,
        leakage_check=LeakageReport(
            passed=leakage_passed, scanned_files=["a.py"], dataset_literal_count=3
        ),
        total_input_tokens=sum(p.total_tokens for p in per_page),
        total_output_tokens=0,
    )


# ----------------------------------------------------------------------
# aggregation
# ----------------------------------------------------------------------
def test_build_report_aggregates() -> None:
    report = _report([_page("a", 1.0), _page("b", 0.5), _page("c", 0.0)])
    assert report.total_cases == 3
    assert report.quality_score == pytest.approx(0.5)
    assert report.hard_gate_pass_rate == 1.0
    assert report.body_furniture_f1 == pytest.approx(0.5)
    assert report.mean_latency_ms == 0.0
    assert report.total_tokens == 0
    assert report.est_cost_usd == 0.0
    assert report.total_model_requests == 0


def test_build_report_hard_gate_rate() -> None:
    report = _report([_page("a", 1.0), _page("b", 0.9, gate=False)])
    assert report.hard_gate_pass_rate == pytest.approx(0.5)


def test_build_report_dim_mean_skips_none_pages() -> None:
    table_page = PageScore(
        case_id="t",
        hard_gate_passed=True,
        quality_score=1.0,
        table_structure_score=1.0,
    )
    plain_page = PageScore(
        case_id="p",
        hard_gate_passed=True,
        quality_score=1.0,
        table_structure_score=None,
    )
    report = _report([table_page, plain_page])
    # mean over the single non-None page only
    assert report.table_structure_score == 1.0


def test_build_report_dim_mean_none_when_all_none() -> None:
    report = _report([_page("a", 1.0)])
    assert report.clean_page_no_harm is None


def test_report_is_deterministic() -> None:
    per_page = [_page("a", 0.7), _page("b", 0.4)]
    first = _report(per_page)
    second = _report(list(per_page))
    assert first.model_dump() == second.model_dump()


def test_report_summary_lines_ascii() -> None:
    report = _report([_page("a", 1.0)])
    lines = report.summary_lines()
    assert all(line.isascii() for line in lines)
    assert any("quality_score" in line for line in lines)


# ----------------------------------------------------------------------
# compare_runs
# ----------------------------------------------------------------------
def test_compare_runs_keep_on_improvement() -> None:
    baseline = _report([_page("a", 0.5)])
    candidate = _report([_page("a", 0.8)])
    result = compare_runs(baseline, candidate, BudgetConstraint())
    assert isinstance(result, RunComparison)
    assert result.decision == "keep"
    assert result.quality_delta == pytest.approx(0.3)
    assert result.hard_gate_rate_delta == pytest.approx(0.0)
    assert result.reasons == ["all budget constraints satisfied"]


def test_compare_runs_revert_on_regression() -> None:
    """Strictly worse quality reverts even with min_quality_gain=0."""
    baseline = _report([_page("a", 0.5)])
    candidate = _report([_page("a", 0.4)])
    result = compare_runs(baseline, candidate, BudgetConstraint())
    assert result.decision == "revert"
    assert any("min_quality_gain" in r for r in result.reasons)


def test_compare_runs_zero_gain_keeps_when_floor_is_zero() -> None:
    """delta == 0 with min_quality_gain=0.0 is not a regression: keep."""
    baseline = _report([_page("a", 0.5)])
    candidate = _report([_page("a", 0.5)])
    result = compare_runs(baseline, candidate, BudgetConstraint())
    assert result.decision == "keep"


def test_compare_runs_min_quality_gain_threshold() -> None:
    baseline = _report([_page("a", 0.5)])
    candidate = _report([_page("a", 0.6)])
    result = compare_runs(baseline, candidate, BudgetConstraint(min_quality_gain=0.2))
    assert result.decision == "revert"
    assert result.quality_delta == pytest.approx(0.1)


def test_compare_runs_revert_on_hard_gate_failure() -> None:
    baseline = _report([_page("a", 0.5, gate=False)])
    candidate = _report([_page("a", 0.9, gate=False)])
    result = compare_runs(baseline, candidate, BudgetConstraint())
    assert result.decision == "revert"
    assert any("hard-gate pass rate" in r for r in result.reasons)


def test_compare_runs_require_hard_gate_pass_false() -> None:
    baseline = _report([_page("a", 0.5, gate=False)])
    candidate = _report([_page("a", 0.9, gate=False)])
    result = compare_runs(baseline, candidate, BudgetConstraint(require_hard_gate_pass=False))
    assert result.decision == "keep"


def test_compare_runs_latency_budget() -> None:
    fast = PageScore(case_id="a", hard_gate_passed=True, quality_score=0.9, latency_ms=100.0)
    slow = PageScore(case_id="a", hard_gate_passed=True, quality_score=0.9, latency_ms=200.0)
    baseline = _report([fast])
    candidate = _report([slow])
    result = compare_runs(baseline, candidate, BudgetConstraint(max_mean_latency_ms=150.0))
    assert result.decision == "revert"
    assert any("max_mean_latency_ms" in r for r in result.reasons)
    ok = compare_runs(baseline, candidate, BudgetConstraint(max_mean_latency_ms=250.0))
    assert ok.decision == "keep"


def test_compare_runs_cost_budget() -> None:
    cheap = PageScore(case_id="a", hard_gate_passed=True, quality_score=0.9, total_tokens=0)
    costly = PageScore(case_id="a", hard_gate_passed=True, quality_score=0.9, total_tokens=0)
    baseline = _report([cheap])
    candidate = _report([costly])
    # token-based cost is 0.0 until pricing is configured: budget holds
    result = compare_runs(baseline, candidate, BudgetConstraint(max_cost_usd=0.0))
    assert result.decision == "keep"


def test_compare_runs_collects_all_reasons() -> None:
    baseline = _report([_page("a", 0.9)])
    candidate = _report(
        [PageScore(case_id="a", hard_gate_passed=False, quality_score=0.1, latency_ms=500.0)]
    )
    result = compare_runs(
        baseline,
        candidate,
        BudgetConstraint(max_mean_latency_ms=1.0, max_cost_usd=0.0),
    )
    assert result.decision == "revert"
    assert len(result.reasons) == 3  # gate + quality + latency (cost is 0)


# ----------------------------------------------------------------------
# runner integration (aggregates flow from a real run)
# ----------------------------------------------------------------------
def test_run_evaluation_report_from_dataset(tmp_path: Path) -> None:
    root = make_eval_dataset(tmp_path)
    dataset = load_dataset(root)
    report, trace = run_evaluation(dataset, strategy_name="noop")
    assert report.total_cases == 1
    assert report.strategy == "noop"
    assert report.hard_gate_pass_rate == 1.0
    assert report.leakage_check.passed
    assert report.run_config_hash
    assert 0.0 < report.quality_score < 1.0  # defect page: source != gold
    assert trace.gold_reads_after_freeze("case-1")
    per_page = report.per_page[0]
    assert per_page.case_id == "case-1"
    assert per_page.model_requests == 0
    assert per_page.total_tokens == 0
    assert per_page.structure_diff


def test_run_evaluation_clean_page_zero_harm(tmp_path: Path) -> None:
    root = make_eval_dataset(tmp_path, case_id="clean-1", is_clean_page=True)
    dataset = load_dataset(root)
    report, _trace = run_evaluation(dataset, strategy_name="noop")
    assert report.quality_score == 1.0
    assert report.clean_page_no_harm == 1.0
    assert report.per_page[0].structure_diff.startswith("body missing=0")


def test_run_evaluation_unknown_strategy(tmp_path: Path) -> None:
    root = make_eval_dataset(tmp_path)
    dataset = load_dataset(root)
    with pytest.raises(EvalRunError, match="unknown strategy"):
        run_evaluation(dataset, strategy_name="llm-magic")


# ----------------------------------------------------------------------
# deterministic_view (issue #5 #4: timing surface vs comparable surface)
# ----------------------------------------------------------------------
def test_deterministic_view_excludes_timing_surface() -> None:
    report = _report([_page("a", 0.7), _page("b", 0.4)])
    view = report.deterministic_view()
    assert "timings" not in view
    assert all("latency_ms" not in page for page in view["per_page"])
    # everything else is unchanged
    full = report.model_dump(mode="json", exclude={"timings"})
    assert view["quality_score"] == full["quality_score"]
    assert view["strategy"] == full["strategy"]
    assert len(view["per_page"]) == len(full["per_page"])


def test_deterministic_view_deep_equal_despite_latency_noise() -> None:
    """Two runs over identical inputs differ ONLY in the timing surface."""
    first = build_report(
        dataset_dir="ds",
        split="dev",
        strategy="noop",
        clean_pages=0,
        per_page=[_page("a", 0.7, ), _page("b", 0.4)],
        leakage_check=LeakageReport(passed=True, scanned_files=["a.py"]),
        total_input_tokens=0,
        total_output_tokens=0,
    )
    slow_second = _page("a", 0.7)
    slow_second.latency_ms = 999.0
    slow_b = _page("b", 0.4)
    slow_b.latency_ms = 12.5
    second = build_report(
        dataset_dir="ds",
        split="dev",
        strategy="noop",
        clean_pages=0,
        per_page=[slow_second, slow_b],
        leakage_check=LeakageReport(passed=True, scanned_files=["a.py"]),
        total_input_tokens=0,
        total_output_tokens=0,
    )
    assert first.deterministic_view() == second.deterministic_view()
    # ...while the full serializations do differ on the timing surface
    assert first.model_dump() != second.model_dump()


def test_deterministic_view_deep_equal_across_two_real_runs(tmp_path: Path) -> None:
    root = make_eval_dataset(tmp_path)
    dataset = load_dataset(root)
    report_one, _t1 = run_evaluation(dataset, strategy_name="noop")
    report_two, _t2 = run_evaluation(dataset, strategy_name="noop")
    assert report_one.deterministic_view() == report_two.deterministic_view()
    # the deterministic view survives a JSON round-trip unchanged
    import json

    revived = json.loads(json.dumps(report_one.deterministic_view()))
    assert revived == report_two.deterministic_view()


def test_mean_latency_property_reads_timings() -> None:
    report = _report([_page("a", 1.0)])
    assert report.mean_latency_ms == 0.0
    report.timings.mean_latency_ms = 12.5
    assert report.mean_latency_ms == 12.5
    # the property is not serialized (no duplicated field)
    assert "mean_latency_ms" not in report.model_dump()


# ----------------------------------------------------------------------
# cost pricing (issue #5 #4: fail-closed pricing semantics)
# ----------------------------------------------------------------------
def test_pricing_zero_tokens_costs_exactly_zero() -> None:
    report = _report([_page("a", 1.0)])
    assert report.total_tokens == 0
    assert report.est_cost_usd == 0.0
    assert report.pricing_configured is True


def test_pricing_priced_run_computes_estimate() -> None:
    from refolio.core.run_config import ModelPricing

    pricing = ModelPricing(prompt_usd_per_1m=1.0, completion_usd_per_1m=2.0)
    report = build_report(
        dataset_dir="ds",
        split="dev",
        strategy="llm_baseline",
        clean_pages=0,
        per_page=[_page("a", 0.9, tokens=1_000_000)],
        leakage_check=LeakageReport(passed=True),
        total_input_tokens=1_000_000,
        total_output_tokens=500_000,
        pricing=pricing,
    )
    assert report.total_tokens == 1_500_000
    assert report.est_cost_usd == pytest.approx(1.0 + 1.0)  # 1M*1.0 + 0.5M*2.0 / 1e6
    assert report.pricing_configured is True


def test_pricing_unpriced_tokens_give_none_never_zero() -> None:
    report = build_report(
        dataset_dir="ds",
        split="dev",
        strategy="llm_baseline",
        clean_pages=0,
        per_page=[_page("a", 0.9, tokens=42_000)],
        leakage_check=LeakageReport(passed=True),
        total_input_tokens=42_000,
        total_output_tokens=0,
    )
    assert report.pricing_configured is False
    assert report.est_cost_usd is None
    assert any("pricing not configured" in line for line in report.summary_lines())


def test_pricing_partial_table_is_not_configured() -> None:
    from refolio.core.run_config import ModelPricing

    partial = ModelPricing(prompt_usd_per_1m=1.0)
    report = build_report(
        dataset_dir="ds",
        split="dev",
        strategy="llm_baseline",
        clean_pages=0,
        per_page=[_page("a", 0.9, tokens=10)],
        leakage_check=LeakageReport(passed=True),
        total_input_tokens=10,
        total_output_tokens=0,
        pricing=partial,
    )
    assert report.pricing_configured is False
    assert report.est_cost_usd is None


def test_compare_runs_fail_closed_on_unpriced_tokens() -> None:
    """max_cost_usd + real consumption + missing pricing => revert with an
    explicit pricing-not-configured reason (never a silent pass)."""
    from refolio.core.run_config import ModelPricing

    baseline = _report([_page("a", 0.5)])
    candidate = build_report(
        dataset_dir="ds",
        split="dev",
        strategy="llm_baseline",
        clean_pages=0,
        per_page=[_page("a", 0.9, tokens=8_000)],
        leakage_check=LeakageReport(passed=True),
        total_input_tokens=8_000,
        total_output_tokens=0,
    )
    result = compare_runs(baseline, candidate, BudgetConstraint(max_cost_usd=0.01))
    assert result.decision == "revert"
    assert result.cost_delta_usd is None
    assert any("pricing is not configured" in r for r in result.reasons)
    # with a pricing table the same budget is enforceable normally
    priced = build_report(
        dataset_dir="ds",
        split="dev",
        strategy="llm_baseline",
        clean_pages=0,
        per_page=[_page("a", 0.9, tokens=8_000)],
        leakage_check=LeakageReport(passed=True),
        total_input_tokens=8_000,
        total_output_tokens=0,
        pricing=ModelPricing(prompt_usd_per_1m=0.5, completion_usd_per_1m=1.5),
    )
    assert priced.est_cost_usd == pytest.approx(8_000 * 0.5 / 1_000_000)
    assert compare_runs(baseline, priced, BudgetConstraint(max_cost_usd=0.01)).decision == "keep"


def test_compare_runs_cost_budget_enforced_when_priced() -> None:
    from refolio.core.run_config import ModelPricing

    costly = build_report(
        dataset_dir="ds",
        split="dev",
        strategy="llm_baseline",
        clean_pages=0,
        per_page=[_page("a", 0.9, tokens=2_000_000)],
        leakage_check=LeakageReport(passed=True),
        total_input_tokens=2_000_000,
        total_output_tokens=0,
        pricing=ModelPricing(prompt_usd_per_1m=1.0, completion_usd_per_1m=1.0),
    )
    result = compare_runs(_report([_page("a", 0.5)]), costly, BudgetConstraint(max_cost_usd=1.0))
    assert result.decision == "revert"
    assert any("max_cost_usd" in r for r in result.reasons)
    assert result.cost_delta_usd is not None


def test_compare_runs_token_and_request_budgets() -> None:
    spendy = _report([_page("a", 0.9, tokens=500)])
    result = compare_runs(_report([_page("a", 0.5)]), spendy, BudgetConstraint(max_total_tokens=100))
    assert result.decision == "revert"
    assert any("max_total_tokens" in r for r in result.reasons)
    requesty = _report([_page("a", 0.9)])
    requesty.total_model_requests = 12
    result = compare_runs(
        _report([_page("a", 0.5)]), requesty, BudgetConstraint(max_model_requests=5)
    )
    assert result.decision == "revert"
    assert any("max_model_requests" in r for r in result.reasons)




def test_decide_candidate_from_ledger_scalars() -> None:
    """The autoresearch loop decides from the best keep row's scalars."""
    from refolio.eval.report import decide_candidate

    candidate = _report([_page("a", 0.62)])
    keep = decide_candidate(
        candidate, budget=BudgetConstraint(min_quality_gain=0.001), baseline_quality=0.60
    )
    assert keep.decision == "keep"
    assert keep.quality_delta == pytest.approx(0.02)
    revert = decide_candidate(
        candidate, budget=BudgetConstraint(min_quality_gain=0.001), baseline_quality=0.65
    )
    assert revert.decision == "revert"
