"""Tests for the autoresearch loop infrastructure (slice #5, part B).

Covers the Surface Guard (whitelist-only modification surface), the
append-only 13-column experiment ledger, and the full init / eval /
verify-holdout state machine including holdout misuse, lock enforcement,
budget fail-closed behavior and surface violations.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from refolio.autoresearch.errors import ExperimentError, LedgerError, SurfaceGuardError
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
    init_baseline,
    run_experiment,
    verify_holdout,
)
from refolio.autoresearch.surface_guard import (
    DEFAULT_ALLOWED_GLOBS,
    check_surface,
    path_allowed,
    resolve_head_commit,
)
from refolio.eval.dataset import load_dataset
from refolio.eval.dataset_lock import freeze_dataset
from refolio.eval.report import BudgetConstraint
from refolio.eval.runner import run_evaluation
from tests.eval_fixtures import make_eval_dataset


# ======================================================================
# Surface Guard
# ======================================================================
def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.email=test@example.com",
         "-c", "user.name=test", *args],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"git {args} failed: {proc.stderr}"
    return proc.stdout


def _make_repo(tmp_path: Path) -> Path:
    """A minimal git repo mirroring the Refolio layout, one baseline commit."""
    repo = tmp_path / "repo"
    for rel in (
        "src/refolio/strategy/noop.py",
        "src/refolio/core/page_ir.py",
        "src/refolio/eval/scoring.py",
        "src/refolio/autoresearch/loop.py",
        "tests/test_layer_boundary.py",
    ):
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# baseline {rel}\n", encoding="utf-8")
    _git(repo, "init")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "baseline")
    return repo


def test_path_allowed_default_globs() -> None:
    assert path_allowed("src/refolio/strategy/new_idea.py", DEFAULT_ALLOWED_GLOBS)
    assert path_allowed("src/refolio/strategy/deep/nested/idea.py", DEFAULT_ALLOWED_GLOBS)
    assert path_allowed("src/refolio/strategy/__init__.py", DEFAULT_ALLOWED_GLOBS)
    for path in (
        "src/refolio/eval/scoring.py",
        "src/refolio/core/page_ir.py",
        "src/refolio/autoresearch/loop.py",
        "tests/test_layer_boundary.py",
        "pyproject.toml",
        "README.md",
    ):
        assert not path_allowed(path, DEFAULT_ALLOWED_GLOBS), path


def test_surface_guard_clean_repo_is_allowed(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    result = check_surface(repo, "HEAD")
    assert result.allowed
    assert result.violations == ()
    assert result.changed_paths == ()


def test_surface_guard_strategy_change_allowed(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    (repo / "src/refolio/strategy/new_idea.py").write_text("TWEAK = True\n", encoding="utf-8")
    (repo / "src/refolio/strategy/noop.py").write_text("# tuned\n", encoding="utf-8")
    result = check_surface(repo, "HEAD")
    assert result.allowed
    assert set(result.changed_paths) == {
        "src/refolio/strategy/new_idea.py",
        "src/refolio/strategy/noop.py",
    }


def test_surface_guard_blocks_committed_core_change(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    (repo / "src/refolio/core/page_ir.py").write_text("# hacked\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "evil: touch the judge")
    result = check_surface(repo, "HEAD~1")
    assert not result.allowed
    assert result.violations == ("src/refolio/core/page_ir.py",)
    assert result.reason.startswith("surface_violation: files outside the allowed surface")


def test_surface_guard_blocks_eval_and_autoresearch_changes(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    (repo / "src/refolio/eval/scoring.py").write_text("# softer judge\n", encoding="utf-8")
    (repo / "src/refolio/autoresearch/loop.py").write_text("# looser guard\n", encoding="utf-8")
    result = check_surface(repo, "HEAD")
    assert not result.allowed
    assert set(result.violations) == {
        "src/refolio/eval/scoring.py",
        "src/refolio/autoresearch/loop.py",
    }


def test_surface_guard_blocks_untracked_files_outside_whitelist(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    (repo / "src/refolio/eval/leak_bypass.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "src/refolio/core/hidden_patch.py").write_text("y = 2\n", encoding="utf-8")
    # an untracked file INSIDE the whitelist is fine
    (repo / "src/refolio/strategy/idea_draft.py").write_text("z = 3\n", encoding="utf-8")
    result = check_surface(repo, "HEAD")
    assert not result.allowed
    assert set(result.violations) == {
        "src/refolio/eval/leak_bypass.py",
        "src/refolio/core/hidden_patch.py",
    }
    assert "src/refolio/strategy/idea_draft.py" in result.changed_paths
    assert "src/refolio/strategy/idea_draft.py" not in result.violations


def test_surface_guard_blocks_deleted_immutable_file(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    (repo / "tests/test_layer_boundary.py").unlink()
    result = check_surface(repo, "HEAD")
    assert not result.allowed
    assert result.violations == ("tests/test_layer_boundary.py",)


def test_surface_guard_blocks_boundary_test_change(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    (repo / "tests/test_layer_boundary.py").write_text("# weakened\n", encoding="utf-8")
    result = check_surface(repo, "HEAD")
    assert not result.allowed
    assert result.violations == ("tests/test_layer_boundary.py",)


def test_surface_guard_staged_change_counts(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    (repo / "src/refolio/eval/scoring.py").write_text("# staged hack\n", encoding="utf-8")
    _git(repo, "add", "src/refolio/eval/scoring.py")
    result = check_surface(repo, "HEAD")
    assert not result.allowed
    assert result.violations == ("src/refolio/eval/scoring.py",)


def test_surface_guard_custom_globs(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    (repo / "src/refolio/eval/scoring.py").write_text("# changed\n", encoding="utf-8")
    wide = ("src/refolio/strategy/**", "src/refolio/eval/**")
    assert check_surface(repo, "HEAD", allowed_globs=wide).allowed
    assert not check_surface(repo, "HEAD").allowed


def test_surface_guard_unknown_base_ref_raises(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    with pytest.raises(SurfaceGuardError, match="failed"):
        check_surface(repo, "definitely-not-a-ref")


def test_resolve_head_commit(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    expected = _git(repo, "rev-parse", "HEAD").strip()
    assert resolve_head_commit(repo) == expected
    assert resolve_head_commit(tmp_path / "not-a-repo") == "unknown"


# ======================================================================
# Ledger
# ======================================================================
def _row(**overrides: Any) -> LedgerRow:
    defaults: dict[str, Any] = {
        "exp_id": "exp-001",
        "commit": "abc123",
        "strategy": "rule_baseline",
        "split": "dev",
        "decision": "keep",
        "quality_score": 0.612345,
        "delta_vs_best": 0.012345,
        "hard_gate_pass_rate": 1.0,
        "mean_latency_ms": 4.25,
        "total_tokens": 0,
        "est_cost_usd": None,
        "total_model_requests": 0,
        "reason": "all budget constraints satisfied",
    }
    defaults.update(overrides)
    return LedgerRow(**defaults)


def test_ledger_columns_are_the_fixed_13_column_contract() -> None:
    assert LEDGER_COLUMNS == (
        "exp_id",
        "commit",
        "strategy",
        "split",
        "decision",
        "quality_score",
        "delta_vs_best",
        "hard_gate_pass_rate",
        "mean_latency_ms",
        "total_tokens",
        "est_cost_usd",
        "total_model_requests",
        "reason",
    )
    assert "\t".join(LEDGER_COLUMNS) == LEDGER_HEADER


def test_ledger_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "results.tsv"
    init_ledger(path)
    first = _row(exp_id="exp-000", strategy="noop", decision="keep", delta_vs_best=0.0)
    second = _row(est_cost_usd=0.0042, total_tokens=1500)
    append_row(path, first)
    append_row(path, second)
    rows = read_ledger(path)
    assert [r.exp_id for r in rows] == ["exp-000", "exp-001"]
    assert rows[0].quality_score == pytest.approx(0.612345)
    assert rows[1].est_cost_usd == pytest.approx(0.0042)
    assert rows[1].total_tokens == 1500


def test_ledger_row_sanitizes_tabs_and_newlines(tmp_path: Path) -> None:
    path = tmp_path / "results.tsv"
    init_ledger(path)
    noisy = _row(reason="line one\twith tab\nand newline\rchars")
    append_row(path, noisy)
    rows = read_ledger(path)
    assert rows[0].reason == "line one with tab and newline chars"
    assert len(rows[0].to_fields()) == 13


def test_ledger_none_cost_serializes_empty(tmp_path: Path) -> None:
    path = tmp_path / "results.tsv"
    init_ledger(path)
    append_row(path, _row(est_cost_usd=None))
    content = path.read_text(encoding="utf-8").splitlines()[1]
    fields = content.split("\t")
    assert fields[10] == ""
    assert read_ledger(path)[0].est_cost_usd is None


def test_ledger_missing_file_is_error(tmp_path: Path) -> None:
    with pytest.raises(LedgerError, match="does not exist"):
        read_ledger(tmp_path / "nope.tsv")


def test_ledger_init_refuses_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "results.tsv"
    init_ledger(path)
    with pytest.raises(LedgerError, match="refusing to overwrite"):
        init_ledger(path)


def test_ledger_corrupt_row_is_error(tmp_path: Path) -> None:
    path = tmp_path / "results.tsv"
    init_ledger(path)
    path.write_text(LEDGER_HEADER + "\nonly\tfour\tfields\there\tx\n", encoding="utf-8")
    with pytest.raises(LedgerError, match="13 tab-separated"):
        read_ledger(path)


def test_ledger_unknown_decision_is_error(tmp_path: Path) -> None:
    """R1 rework: decisions are validated against the fixed vocabulary."""
    path = tmp_path / "results.tsv"
    init_ledger(path)
    append_row(path, _row(decision="keep"))
    # hand-forge an illegal decision into the file (state tampering)
    lines = path.read_text(encoding="utf-8").splitlines()
    fields = lines[1].split("\t")
    fields[4] = " KEEP "
    lines[1] = "\t".join(fields)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(LedgerError, match="unknown decision"):
        read_ledger(path)
    fields[4] = "super_keep"
    lines[1] = "\t".join(fields)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(LedgerError, match="unknown decision"):
        read_ledger(path)


def test_ledger_wrong_header_is_error(tmp_path: Path) -> None:
    path = tmp_path / "results.tsv"
    path.write_text("a\tb\tc\n", encoding="utf-8")
    with pytest.raises(LedgerError, match="unexpected header"):
        read_ledger(path)


def test_ledger_best_keep_and_next_exp_id() -> None:
    rows = [
        _row(exp_id="exp-000", decision="keep", quality_score=0.5),
        _row(exp_id="exp-001", decision="revert", quality_score=0.9),  # revert: ignored
        _row(exp_id="exp-002", decision="keep", quality_score=0.7),
    ]
    assert best_keep_quality(rows) == pytest.approx(0.7)
    assert best_keep_quality([]) == 0.0
    assert next_exp_id(rows) == "exp-003"
    assert next_exp_id([]) == "exp-000"
    all_revert = [_row(exp_id="exp-000", decision="revert", quality_score=0.9)]
    assert best_keep_quality(all_revert) == 0.0


# ======================================================================
# Loop state machine (init / eval / verify-holdout)
# ======================================================================
@pytest.fixture()
def dev_dataset(tmp_path: Path) -> Path:
    return make_eval_dataset(tmp_path / "dev", case_id="case-1")


def test_init_baseline_writes_ledger_and_keep_row(dev_dataset: Path, tmp_path: Path) -> None:
    ledger = tmp_path / "results.tsv"
    outcome = init_baseline(dev_dataset, strategy="noop", ledger_path=ledger, repo_dir=tmp_path)
    assert outcome.exit_code == 0
    assert outcome.decision == "keep"
    rows = read_ledger(ledger)
    assert len(rows) == 1
    baseline = rows[0]
    assert baseline.exp_id == "exp-000"
    assert baseline.strategy == "noop"
    assert baseline.decision == "keep"
    assert baseline.split == "bootstrap"
    assert baseline.hard_gate_pass_rate == 1.0
    assert baseline.commit == resolve_head_commit(tmp_path) or baseline.commit == "unknown"
    assert baseline.reason == "baseline established (hard gate 100%)"


def test_init_baseline_gate_failure_is_explicit_non_zero(
    dev_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from refolio.eval import runner as runner_module
    from refolio.eval.leakage import LeakageReport

    monkeypatch.setattr(
        runner_module,
        "run_leakage_check",
        lambda _ds: LeakageReport(passed=False, scanned_files=["x"], hits=[]),
    )
    ledger = tmp_path / "results.tsv"
    outcome = init_baseline(dev_dataset, strategy="noop", ledger_path=ledger, repo_dir=tmp_path)
    assert outcome.exit_code == 2
    assert outcome.decision == "revert"
    rows = read_ledger(ledger)
    assert rows[0].decision == "revert"
    assert "hard gate FAILED" in rows[0].reason
    # every page carries the generic fallback failure line
    assert outcome.report is not None
    assert outcome.report.per_page[0].hard_gate_failures == ["anti-leakage self-check failed"]


def test_init_refuses_holdout_split(tmp_path: Path) -> None:
    root = make_eval_dataset(tmp_path / "holdout", case_id="h1")
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["split"] = "holdout"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ExperimentError, match="holdout"):
        init_baseline(root, strategy="noop", ledger_path=tmp_path / "results.tsv")


def test_init_refuses_existing_ledger(dev_dataset: Path, tmp_path: Path) -> None:
    ledger = tmp_path / "results.tsv"
    init_ledger(ledger)
    with pytest.raises(ExperimentError, match="refusing to overwrite"):
        init_baseline(dev_dataset, strategy="noop", ledger_path=ledger)


def test_init_refuses_unknown_strategy(dev_dataset: Path, tmp_path: Path) -> None:
    with pytest.raises(ExperimentError, match="unknown strategy"):
        init_baseline(dev_dataset, strategy="bogus", ledger_path=tmp_path / "results.tsv")


def test_eval_no_gain_reverts_by_default(dev_dataset: Path, tmp_path: Path) -> None:
    ledger = tmp_path / "results.tsv"
    assert init_baseline(dev_dataset, strategy="noop", ledger_path=ledger).exit_code == 0
    outcome = run_experiment(
        dev_dataset,
        strategy="noop",
        ledger_path=ledger,
        budget=BudgetConstraint(min_quality_gain=0.001),
        repo_dir=tmp_path,
    )
    assert outcome.exit_code == 2
    assert outcome.decision == "revert"
    assert any("min_quality_gain" in r for r in outcome.reasons)
    rows = read_ledger(ledger)
    assert len(rows) == 2
    assert rows[1].exp_id == "exp-001"
    assert rows[1].decision == "revert"
    assert rows[1].delta_vs_best == pytest.approx(0.0)


def test_eval_zero_min_delta_keeps_identical_run(dev_dataset: Path, tmp_path: Path) -> None:
    ledger = tmp_path / "results.tsv"
    assert init_baseline(dev_dataset, strategy="noop", ledger_path=ledger).exit_code == 0
    outcome = run_experiment(
        dev_dataset,
        strategy="noop",
        ledger_path=ledger,
        budget=BudgetConstraint(min_quality_gain=0.0),
        repo_dir=tmp_path,
    )
    assert outcome.exit_code == 0
    assert outcome.decision == "keep"
    rows = read_ledger(ledger)
    assert rows[1].decision == "keep"
    assert "all budget constraints satisfied" in rows[1].reason


def test_eval_keeps_real_improvement(dev_dataset: Path, tmp_path: Path) -> None:
    """The loop keeps a candidate whenever the judge reports a real gain."""
    ledger = tmp_path / "results.tsv"
    assert init_baseline(dev_dataset, strategy="noop", ledger_path=ledger).exit_code == 0
    dataset = load_dataset(dev_dataset)

    def improved_run(*_args: Any, **_kwargs: Any) -> Any:
        report, trace = run_evaluation(dataset, strategy_name="noop")
        # simulate a stronger strategy: the judge (untouched) reports the
        # quality; the loop must accept whatever gain it measures
        report.quality_score = report.quality_score + 0.05
        return report, trace

    monkeypatched = pytest.MonkeyPatch()
    monkeypatched.setattr("refolio.autoresearch.loop.run_evaluation", improved_run)
    try:
        outcome = run_experiment(
            dev_dataset,
            strategy="rule_baseline",
            ledger_path=ledger,
            budget=BudgetConstraint(min_quality_gain=0.001),
            repo_dir=tmp_path,
        )
    finally:
        monkeypatched.undo()
    assert outcome.exit_code == 0
    rows = read_ledger(ledger)
    assert rows[1].decision == "keep"
    assert rows[1].delta_vs_best == pytest.approx(0.05, abs=1e-4)


def test_eval_budget_fail_closed_on_unpriced_tokens(
    dev_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """max_cost_usd + token consumption without pricing => revert."""
    ledger = tmp_path / "results.tsv"
    assert init_baseline(dev_dataset, strategy="noop", ledger_path=ledger).exit_code == 0

    def consuming_run(*_args: Any, **_kwargs: Any) -> Any:
        report, _trace = run_evaluation(load_dataset(dev_dataset), strategy_name="noop")
        # simulate real consumption without pricing: the exact field state
        # run_evaluation would produce (est stays None, never a fake 0.0)
        report.total_tokens = 40_000
        report.pricing_configured = False
        report.est_cost_usd = None
        return report, _trace

    monkeypatch.setattr("refolio.autoresearch.loop.run_evaluation", consuming_run)
    outcome = run_experiment(
        dev_dataset,
        strategy="noop",
        ledger_path=ledger,
        budget=BudgetConstraint(max_cost_usd=0.01, min_quality_gain=0.0),
        repo_dir=tmp_path,
    )
    assert outcome.exit_code == 2
    assert any("pricing is not configured" in r for r in outcome.reasons)
    rows = read_ledger(ledger)
    assert rows[1].est_cost_usd is None


def test_eval_priced_tokens_within_budget_keep(
    dev_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from refolio.core.run_config import ModelPricing

    ledger = tmp_path / "results.tsv"
    assert init_baseline(dev_dataset, strategy="noop", ledger_path=ledger).exit_code == 0

    def consuming_run(*_args: Any, **_kwargs: Any) -> Any:
        report, _trace = run_evaluation(load_dataset(dev_dataset), strategy_name="noop")
        # simulate priced consumption: the field state run_evaluation would
        # produce with real telemetry under the passed pricing table
        report.total_tokens = 40_000
        report.pricing_configured = True
        report.est_cost_usd = 40_000 * 0.5 / 1_000_000
        return report, _trace

    monkeypatch.setattr("refolio.autoresearch.loop.run_evaluation", consuming_run)
    outcome = run_experiment(
        dev_dataset,
        strategy="noop",
        ledger_path=ledger,
        budget=BudgetConstraint(max_cost_usd=0.05, min_quality_gain=0.0),
        pricing=ModelPricing(prompt_usd_per_1m=0.5, completion_usd_per_1m=0.5),
        repo_dir=tmp_path,
    )
    assert outcome.exit_code == 0
    rows = read_ledger(ledger)
    assert rows[1].est_cost_usd == pytest.approx(40_000 * 0.5 / 1_000_000)


def test_eval_max_tokens_budget_reverts(
    dev_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = tmp_path / "results.tsv"
    assert init_baseline(dev_dataset, strategy="noop", ledger_path=ledger).exit_code == 0

    def consuming_run(*_args: Any, **_kwargs: Any) -> Any:
        report, _trace = run_evaluation(load_dataset(dev_dataset), strategy_name="noop")
        report.total_tokens = 99
        report.pricing_configured = True
        report.est_cost_usd = 99 * 0.5 / 1_000_000
        return report, _trace

    monkeypatch.setattr("refolio.autoresearch.loop.run_evaluation", consuming_run)
    outcome = run_experiment(
        dev_dataset,
        strategy="noop",
        ledger_path=ledger,
        budget=BudgetConstraint(max_total_tokens=10, min_quality_gain=0.0),
        repo_dir=tmp_path,
    )
    assert outcome.exit_code == 2
    assert any("max_total_tokens" in r for r in outcome.reasons)


def test_eval_surface_violation_rejects_before_judging(
    dev_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _make_repo(tmp_path / "repo")
    (repo / "src/refolio/eval/scoring.py").write_text("# tampered judge\n", encoding="utf-8")
    ledger = tmp_path / "results.tsv"
    assert init_baseline(dev_dataset, strategy="noop", ledger_path=ledger).exit_code == 0

    def must_not_run(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("the judge must not run when the surface guard rejects")

    monkeypatch.setattr("refolio.autoresearch.loop.run_evaluation", must_not_run)
    outcome = run_experiment(
        dev_dataset,
        strategy="noop",
        ledger_path=ledger,
        budget=BudgetConstraint(),
        base_ref="HEAD",
        repo_dir=repo,
    )
    assert outcome.exit_code == 2
    assert outcome.decision == "revert"
    assert outcome.report is None
    rows = read_ledger(ledger)
    assert rows[1].decision == "revert"
    assert rows[1].reason.startswith("surface_violation")
    assert "src/refolio/eval/scoring.py" in rows[1].reason


def test_eval_surface_clean_change_runs(dev_dataset: Path, tmp_path: Path) -> None:
    repo = _make_repo(tmp_path / "repo")
    (repo / "src/refolio/strategy/tuned.py").write_text("T = 1\n", encoding="utf-8")
    ledger = tmp_path / "results.tsv"
    assert init_baseline(dev_dataset, strategy="noop", ledger_path=ledger).exit_code == 0
    outcome = run_experiment(
        dev_dataset,
        strategy="noop",
        ledger_path=ledger,
        budget=BudgetConstraint(min_quality_gain=0.0),
        base_ref="HEAD",
        repo_dir=repo,
    )
    assert outcome.exit_code == 0
    rows = read_ledger(ledger)
    assert rows[1].commit != "unknown"
    assert rows[1].commit == resolve_head_commit(repo)


def test_eval_refuses_holdout_split(tmp_path: Path) -> None:
    root = make_eval_dataset(tmp_path / "holdout", case_id="h1")
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["split"] = "holdout"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    ledger = tmp_path / "results.tsv"
    init_ledger(ledger)
    with pytest.raises(ExperimentError, match="holdout"):
        run_experiment(root, strategy="noop", ledger_path=ledger, budget=BudgetConstraint())


def test_eval_requires_existing_ledger(dev_dataset: Path, tmp_path: Path) -> None:
    with pytest.raises(LedgerError, match="does not exist"):
        run_experiment(
            dev_dataset,
            strategy="noop",
            ledger_path=tmp_path / "missing.tsv",
            budget=BudgetConstraint(),
        )


def test_eval_refuses_corrupt_ledger(dev_dataset: Path, tmp_path: Path) -> None:
    from refolio.autoresearch.ledger import LEDGER_HEADER

    ledger = tmp_path / "results.tsv"
    ledger.write_text(LEDGER_HEADER + "\nbroken\n", encoding="utf-8")
    with pytest.raises(LedgerError, match="13 tab-separated"):
        run_experiment(dev_dataset, strategy="noop", ledger_path=ledger, budget=BudgetConstraint())


# ======================================================================
# R1 rework: ledger isolation guards (dev/holdout ledgers never mix)
# ======================================================================
def test_eval_refuses_ledger_containing_holdout_rows(
    dev_dataset: Path, tmp_path: Path
) -> None:
    """A Dev ledger that somehow holds a holdout row must fail-closed."""
    ledger = tmp_path / "results.tsv"
    assert init_baseline(dev_dataset, strategy="noop", ledger_path=ledger).exit_code == 0
    append_row(
        ledger,
        _row(exp_id="exp-001", strategy="noop", split="holdout", decision="holdout_pass"),
    )
    with pytest.raises(ExperimentError, match="holdout-split rows"):
        run_experiment(
            dev_dataset,
            strategy="noop",
            ledger_path=ledger,
            budget=BudgetConstraint(min_quality_gain=0.0),
        )


def test_eval_surface_violation_row_records_zero_cost(
    dev_dataset: Path, tmp_path: Path
) -> None:
    """The guard's early-exit row never ran: zero consumption => est 0.0
    (the empty cost cell is reserved for unpriced real consumption)."""
    repo = _make_repo(tmp_path / "repo")
    (repo / "src/refolio/eval/scoring.py").write_text("# tampered\n", encoding="utf-8")
    ledger = tmp_path / "results.tsv"
    assert init_baseline(dev_dataset, strategy="noop", ledger_path=ledger).exit_code == 0

    def must_not_run(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("the judge must not run when the surface guard rejects")

    monkeypatched = pytest.MonkeyPatch()
    monkeypatched.setattr("refolio.autoresearch.loop.run_evaluation", must_not_run)
    try:
        outcome = run_experiment(
            dev_dataset,
            strategy="noop",
            ledger_path=ledger,
            budget=BudgetConstraint(),
            base_ref="HEAD",
            repo_dir=repo,
        )
    finally:
        monkeypatched.undo()
    assert outcome.exit_code == 2
    rows = read_ledger(ledger)
    assert rows[1].decision == "revert"
    assert rows[1].total_tokens == 0
    assert rows[1].est_cost_usd == 0.0
    assert rows[1].reason.startswith("surface_violation")


def test_verify_holdout_refuses_dev_ledger(
    holdout_dataset: Path, dev_dataset: Path, tmp_path: Path
) -> None:
    """Passing the Dev ledger to verify-holdout fails closed (no mixing)."""
    dev_ledger = tmp_path / "results.tsv"
    assert init_baseline(dev_dataset, strategy="noop", ledger_path=dev_ledger).exit_code == 0
    with pytest.raises(ExperimentError, match="non-holdout-split rows"):
        verify_holdout(holdout_dataset, strategy="noop", ledger_path=dev_ledger)


def test_verify_holdout_accepts_pure_holdout_ledger(
    holdout_dataset: Path, tmp_path: Path
) -> None:
    ledger = tmp_path / "holdout_results.tsv"
    assert verify_holdout(holdout_dataset, strategy="noop", ledger_path=ledger).exit_code == 0
    # a second run on the same pure-holdout ledger is fine
    assert verify_holdout(holdout_dataset, strategy="noop", ledger_path=ledger).exit_code == 0
    rows = read_ledger(ledger)
    assert all(r.split == "holdout" for r in rows)


def test_eval_accepts_pure_dev_ledger(dev_dataset: Path, tmp_path: Path) -> None:
    ledger = tmp_path / "results.tsv"
    assert init_baseline(dev_dataset, strategy="noop", ledger_path=ledger).exit_code == 0
    outcome = run_experiment(
        dev_dataset,
        strategy="noop",
        ledger_path=ledger,
        budget=BudgetConstraint(min_quality_gain=0.0),
    )
    assert outcome.exit_code == 0


def test_eval_compares_against_best_keep_row(dev_dataset: Path, tmp_path: Path) -> None:
    """delta_vs_best anchors on the best keep row, not the last row."""
    ledger = tmp_path / "results.tsv"
    assert init_baseline(dev_dataset, strategy="noop", ledger_path=ledger).exit_code == 0
    # a strong keep row (hand-written into the ledger: state, not judgment)
    strong = _row(
        exp_id="exp-001",
        strategy="rule_baseline",
        decision="keep",
        quality_score=0.95,
        delta_vs_best=0.35,
    )
    append_row(ledger, strong)
    outcome = run_experiment(
        dev_dataset,
        strategy="noop",
        ledger_path=ledger,
        budget=BudgetConstraint(min_quality_gain=0.001),
        repo_dir=tmp_path,
    )
    assert outcome.exit_code == 2
    rows = read_ledger(ledger)
    assert rows[2].delta_vs_best == pytest.approx(rows[2].quality_score - 0.95)
    assert rows[2].delta_vs_best < 0


# ======================================================================
# verify-holdout
# ======================================================================
@pytest.fixture()
def holdout_dataset(tmp_path: Path) -> Path:
    root = make_eval_dataset(tmp_path / "holdout", case_id="h1")
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["split"] = "holdout"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    load_dataset(root)  # revalidate after the split edit
    freeze_dataset(root)
    return root


def test_verify_holdout_passes_on_frozen_holdout(
    holdout_dataset: Path, tmp_path: Path
) -> None:
    ledger = tmp_path / "holdout_results.tsv"
    outcome = verify_holdout(holdout_dataset, strategy="noop", ledger_path=ledger, repo_dir=tmp_path)
    assert outcome.exit_code == 0
    assert outcome.decision == "holdout_pass"
    rows = read_ledger(ledger)
    assert rows[0].decision == "holdout_pass"
    assert rows[0].split == "holdout"
    assert rows[0].reason == "frozen holdout verified (hard gate 100%)"


def test_verify_holdout_gate_failure_records_holdout_fail(
    holdout_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from refolio.eval import runner as runner_module
    from refolio.eval.leakage import LeakageReport

    monkeypatch.setattr(
        runner_module,
        "run_leakage_check",
        lambda _ds: LeakageReport(passed=False, scanned_files=["x"], hits=[]),
    )
    ledger = tmp_path / "holdout_results.tsv"
    outcome = verify_holdout(holdout_dataset, strategy="noop", ledger_path=ledger)
    assert outcome.exit_code == 2
    assert outcome.decision == "holdout_fail"
    assert read_ledger(ledger)[0].decision == "holdout_fail"


def test_verify_holdout_requires_holdout_split(dev_dataset: Path, tmp_path: Path) -> None:
    with pytest.raises(ExperimentError, match=r"must have split='holdout'"):
        verify_holdout(dev_dataset, strategy="noop", ledger_path=tmp_path / "h.tsv")


def test_verify_holdout_requires_frozen_dataset(tmp_path: Path) -> None:
    root = make_eval_dataset(tmp_path / "holdout", case_id="h1")
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["split"] = "holdout"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ExperimentError, match="not frozen"):
        verify_holdout(root, strategy="noop", ledger_path=tmp_path / "h.tsv")


def test_verify_holdout_fails_closed_on_tampered_lock(
    holdout_dataset: Path, tmp_path: Path
) -> None:
    gold = holdout_dataset / "cases" / "h1" / "gold.page_ir.json"
    payload = json.loads(gold.read_text(encoding="utf-8"))
    payload["blocks"][0]["payload"]["text"] = "tampered holdout"
    gold.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(Exception, match="hash mismatch"):
        verify_holdout(holdout_dataset, strategy="noop", ledger_path=tmp_path / "h.tsv")


def test_verify_holdout_appends_to_existing_ledger(
    holdout_dataset: Path, tmp_path: Path
) -> None:
    ledger = tmp_path / "holdout_results.tsv"
    assert verify_holdout(holdout_dataset, strategy="noop", ledger_path=ledger).exit_code == 0
    outcome = verify_holdout(holdout_dataset, strategy="noop", ledger_path=ledger)
    assert outcome.exit_code == 0
    rows = read_ledger(ledger)
    assert [r.exp_id for r in rows] == ["exp-000", "exp-001"]


# ======================================================================
# CLI wiring
# ======================================================================
def test_cli_autoresearch_help(capsys: pytest.CaptureFixture[str]) -> None:
    from refolio.service.cli import main

    with pytest.raises(SystemExit):
        main(["autoresearch", "--help"])
    out = capsys.readouterr().out
    assert "init" in out
    assert "eval" in out
    assert "verify-holdout" in out


def test_cli_autoresearch_without_subcommand() -> None:
    from refolio.service.cli import main

    assert main(["autoresearch"]) == 2


def test_cli_autoresearch_end_to_end(dev_dataset: Path, tmp_path: Path) -> None:
    from refolio.service.cli import main

    ledger = tmp_path / "results.tsv"
    init_code = main(
        [
            "autoresearch",
            "init",
            "--dataset-dir",
            str(dev_dataset),
            "--strategy",
            "noop",
            "--ledger",
            str(ledger),
            "--repo-dir",
            str(tmp_path),
        ]
    )
    assert init_code == 0
    eval_code = main(
        [
            "autoresearch",
            "eval",
            "--dataset-dir",
            str(dev_dataset),
            "--strategy",
            "noop",
            "--ledger",
            str(ledger),
            "--repo-dir",
            str(tmp_path),
        ]
    )
    assert eval_code == 2  # zero gain below min_delta
    # exit codes are distinct and scriptable
    assert init_code != eval_code


def test_cli_autoresearch_error_paths_use_exit_1(dev_dataset: Path, tmp_path: Path) -> None:
    from refolio.service.cli import main

    # missing ledger
    assert (
        main(
            [
                "autoresearch",
                "eval",
                "--dataset-dir",
                str(dev_dataset),
                "--strategy",
                "noop",
                "--ledger",
                str(tmp_path / "missing.tsv"),
            ]
        )
        == 1
    )
    # unknown strategy
    assert (
        main(
            [
                "autoresearch",
                "init",
                "--dataset-dir",
                str(dev_dataset),
                "--strategy",
                "bogus",
                "--ledger",
                str(tmp_path / "x.tsv"),
            ]
        )
        == 1
    )


def test_cli_autoresearch_eval_help_shows_gate_flags(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from refolio.service.cli import main

    with pytest.raises(SystemExit):
        main(["autoresearch", "eval", "--help"])
    out = capsys.readouterr().out
    for flag in ("--base-ref", "--min-delta", "--max-latency-ms", "--max-cost-usd",
                 "--max-tokens", "--max-requests", "--prompt-usd-per-1m"):
        assert flag in out, flag
# ======================================================================
# R2 rework: surface guard must not self-lock on the loop's own ledger
# ======================================================================
def test_eval_in_repo_ledger_does_not_self_lock(
    dev_dataset: Path, tmp_path: Path
) -> None:
    """--ledger results.tsv at the repo root: init -> strategy tweak ->
    eval --base-ref HEAD must pass the guard (the ledger's own untracked
    bookkeeping file must not re-trigger surface_violation forever)."""
    repo = _make_repo(tmp_path / "repo")
    ledger = repo / "results.tsv"
    assert init_baseline(
        dev_dataset, strategy="noop", ledger_path=ledger, repo_dir=repo
    ).exit_code == 0
    assert ledger.is_file()
    (repo / "src/refolio/strategy/tuned.py").write_text("T = 1\n", encoding="utf-8")
    outcome = run_experiment(
        dev_dataset,
        strategy="noop",
        ledger_path=ledger,
        budget=BudgetConstraint(min_quality_gain=0.0),
        base_ref="HEAD",
        repo_dir=repo,
    )
    assert outcome.exit_code == 0  # keep: no self-lock
    rows = read_ledger(ledger)
    assert rows[1].decision == "keep"
    assert "surface_violation" not in rows[1].reason


def test_in_repo_ledger_outside_repo_still_fine(dev_dataset: Path, tmp_path: Path) -> None:
    """Out-of-repo ledgers (the documented default) are unaffected."""
    repo = _make_repo(tmp_path / "repo")
    ledger = tmp_path / "results.tsv"  # outside the repo
    assert init_baseline(dev_dataset, strategy="noop", ledger_path=ledger, repo_dir=repo).exit_code == 0
    (repo / "src/refolio/strategy/tuned.py").write_text("T = 1\n", encoding="utf-8")
    outcome = run_experiment(
        dev_dataset,
        strategy="noop",
        ledger_path=ledger,
        budget=BudgetConstraint(min_quality_gain=0.0),
        base_ref="HEAD",
        repo_dir=repo,
    )
    assert outcome.exit_code == 0


def test_in_repo_ledger_in_protected_dir_is_blocked(
    dev_dataset: Path, tmp_path: Path
) -> None:
    """--ledger src/refolio/eval/sneaky.tsv must still be a violation: the
    exemption never applies inside protected directories."""
    repo = _make_repo(tmp_path / "repo")
    ledger = repo / "src" / "refolio" / "eval" / "sneaky.tsv"
    assert init_baseline(dev_dataset, strategy="noop", ledger_path=ledger, repo_dir=repo).exit_code == 0
    outcome = run_experiment(
        dev_dataset,
        strategy="noop",
        ledger_path=ledger,
        budget=BudgetConstraint(),
        base_ref="HEAD",
        repo_dir=repo,
    )
    assert outcome.exit_code == 2
    assert outcome.report is None  # rejected before judging
    rows = read_ledger(ledger)
    assert rows[1].reason.startswith("surface_violation")
    assert "src/refolio/eval/sneaky.tsv" in rows[1].reason


def test_in_repo_ledger_non_tsv_suffix_is_blocked(tmp_path: Path) -> None:
    """A protected-dir .py ledger is doubly blocked; and a root-level
    ledger with a non-.tsv suffix gets no exemption either."""
    repo = _make_repo(tmp_path / "repo")
    sneaky_py = repo / "src" / "refolio" / "eval" / "sneaky.py"
    sneaky_py.write_text("# not a ledger\n", encoding="utf-8")
    result = check_surface(repo, "HEAD", exempt_ledger=sneaky_py)
    assert not result.allowed
    assert "src/refolio/eval/sneaky.py" in result.violations

    root_txt = repo / "results.txt"
    root_txt.write_text("x\n", encoding="utf-8")
    result = check_surface(repo, "HEAD", exempt_ledger=root_txt)
    assert not result.allowed
    assert set(result.violations) == {"src/refolio/eval/sneaky.py", "results.txt"}


def test_tracked_in_repo_ledger_loses_exemption(
    dev_dataset: Path, tmp_path: Path
) -> None:
    """Once the ledger is committed/staged it re-joins the diff: modifying a
    tracked ledger is a violation (the exemption covers untracked only)."""
    repo = _make_repo(tmp_path / "repo")
    ledger = repo / "results.tsv"
    assert init_baseline(dev_dataset, strategy="noop", ledger_path=ledger, repo_dir=repo).exit_code == 0
    _git(repo, "add", "results.tsv")
    _git(repo, "commit", "-m", "track ledger")
    _git(repo, "add", "results.tsv")  # staged modification after tracking
    append_row(
        ledger,
        _row(
            exp_id="exp-009",
            strategy="noop",
            split="bootstrap",
            decision="keep",
            quality_score=0.5,
            delta_vs_best=0.0,
        ),
    )
    result = check_surface(repo, "HEAD", exempt_ledger=ledger)
    assert not result.allowed
    assert result.violations == ("results.tsv",)


def test_ledger_exemption_rel_conditions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _make_repo(tmp_path / "repo")
    from refolio.autoresearch.surface_guard import ledger_exemption_rel

    assert ledger_exemption_rel(repo, repo / "results.tsv") == "results.tsv"
    # a relative --ledger resolves against the process cwd (matching where
    # the loop actually writes the file)
    monkeypatch.chdir(repo)
    assert ledger_exemption_rel(repo, "./results.tsv") == "results.tsv"
    assert ledger_exemption_rel(repo, "results.tsv") == "results.tsv"
    monkeypatch.chdir(tmp_path)
    assert ledger_exemption_rel(repo, "./results.tsv") is None  # now outside
    # outside the repo: no exemption needed
    assert ledger_exemption_rel(repo, tmp_path / "elsewhere.tsv") is None
    # protected directories: never exempted
    assert ledger_exemption_rel(repo, repo / "src" / "x.tsv") is None
    assert ledger_exemption_rel(repo, repo / "tests" / "x.tsv") is None
    assert ledger_exemption_rel(repo, repo / "autoresearch" / "x.tsv") is None
    assert ledger_exemption_rel(repo, repo / ".github" / "x.tsv") is None
    # wrong suffix: never exempted
    assert ledger_exemption_rel(repo, repo / "results.py") is None
    assert ledger_exemption_rel(repo, repo / "results.txt") is None


def test_symlinked_ledger_into_protected_dir_is_blocked(tmp_path: Path) -> None:
    """A symlink ledger resolving into src/ resolves to the protected path
    and keeps the violation (resolve() follows symlinks)."""
    repo = _make_repo(tmp_path / "repo")
    target = repo / "src" / "refolio" / "eval" / "sneaky.tsv"
    target.write_text("", encoding="utf-8")
    link = repo / "results.tsv"
    try:
        link.symlink_to(target)
    except OSError:  # Windows may need privileges for symlinks
        pytest.skip("symlink creation unavailable on this host")
    result = check_surface(repo, "HEAD", exempt_ledger=link)
    assert not result.allowed
    # BOTH are violations: the symlink itself resolves into a protected dir
    # (no exemption), and its protected-dir target is an untracked file
    assert set(result.violations) == {"results.tsv", "src/refolio/eval/sneaky.tsv"}
# ======================================================================
# R3 authorized hardening (4 guardrail fixes)
# ======================================================================
def test_guard_detects_excluded_file_in_protected_dir(tmp_path: Path) -> None:
    """.git/info/exclude cannot hide an edit inside a protected tree: the
    guard surfaces ignored-untracked files under the protected code paths."""
    from refolio.autoresearch.surface_guard import check_surface

    repo = _make_repo(tmp_path / "repo")
    exclude = repo / ".git" / "info" / "exclude"
    exclude.write_text("src/refolio/eval/hack.py\n", encoding="utf-8")
    (repo / "src/refolio/eval/hack.py").write_text("# hidden judge edit\n", encoding="utf-8")
    result = check_surface(repo, "HEAD")
    assert not result.allowed
    assert "src/refolio/eval/hack.py" in result.violations


def test_guard_never_flags_runtime_artifacts(tmp_path: Path) -> None:
    """__pycache__/*.pyc/.pytest_cache residue from local tooling runs is
    filtered, even when gitignored inside protected trees."""
    from refolio.autoresearch.surface_guard import check_surface

    repo = _make_repo(tmp_path / "repo")
    exclude = repo / ".git" / "info" / "exclude"
    exclude.write_text(
        "src/refolio/eval/__pycache__/foo.pyc\n"
        "tests/cache/bar.pyo\n"
        "src/refolio/core/.mypy_cache/junk.json\n",
        encoding="utf-8",
    )
    pycache = repo / "src/refolio/eval/__pycache__"
    pycache.mkdir()
    (pycache / "foo.pyc").write_bytes(b"\x00bytecode")
    (repo / "tests/cache").mkdir()
    (repo / "tests/cache/bar.pyo").write_bytes(b"\x00bytecode")
    (repo / "src/refolio/core/.mypy_cache").mkdir()
    (repo / "src/refolio/core/.mypy_cache/junk.json").write_text("{}", encoding="utf-8")
    result = check_surface(repo, "HEAD")
    assert result.allowed, f"false positives: {result.violations}"
    assert not any(
        "__pycache__" in p or p.endswith((".pyc", ".pyo")) or ".mypy_cache" in p
        for p in result.changed_paths
    )


def test_guard_union_survives_worktree_restoration(tmp_path: Path) -> None:
    """An unauthorized commit made after the base ref stays flagged even
    after the worktree file is restored to the base version (the old
    worktree-only diff would have seen nothing)."""
    from refolio.autoresearch.surface_guard import check_surface

    repo = _make_repo(tmp_path / "repo")
    (repo / "src/refolio/eval/scoring.py").write_text("# hacked judge\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "evil commit after base")
    # restore the worktree file (and index) to the base version
    _git(repo, "checkout", "HEAD~1", "--", "src/refolio/eval/scoring.py")
    result = check_surface(repo, "HEAD~1")
    assert not result.allowed
    assert "src/refolio/eval/scoring.py" in result.violations


def test_guard_staged_change_still_flagged(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path / "repo")
    (repo / "src/refolio/eval/scoring.py").write_text("# staged\n", encoding="utf-8")
    _git(repo, "add", "src/refolio/eval/scoring.py")
    result = check_surface(repo, "HEAD")
    assert not result.allowed
    assert "src/refolio/eval/scoring.py" in result.violations


def test_status_uall_unrolls_subdir_ledger(
    dev_dataset: Path, tmp_path: Path
) -> None:
    """git status -uall -z reports exact file paths for new untracked
    subdirectories, so a subdir ledger (--ledger ledgers/results.tsv) gets
    the exemption and no longer self-locks the loop."""
    repo = _make_repo(tmp_path / "repo")
    ledger = repo / "ledgers" / "results.tsv"
    assert init_baseline(
        dev_dataset, strategy="noop", ledger_path=ledger, repo_dir=repo
    ).exit_code == 0
    assert ledger.is_file()
    (repo / "src/refolio/strategy/tuned.py").write_text("T = 1\n", encoding="utf-8")
    outcome = run_experiment(
        dev_dataset,
        strategy="noop",
        ledger_path=ledger,
        budget=BudgetConstraint(min_quality_gain=0.0),
        base_ref="HEAD",
        repo_dir=repo,
    )
    assert outcome.exit_code == 0  # keep: subdir ledger exempted
    rows = read_ledger(ledger)
    assert rows[1].decision == "keep"


def test_protected_ledger_dirs_match_case_insensitively(tmp_path: Path) -> None:
    """SRC/x.tsv (Windows-style casing) is still a protected-dir ledger."""
    from refolio.autoresearch.surface_guard import ledger_exemption_rel

    repo = _make_repo(tmp_path / "repo")
    assert ledger_exemption_rel(repo, repo / "SRC" / "sneaky.tsv") is None
    assert ledger_exemption_rel(repo, repo / "Tests" / "sneaky.tsv") is None
    assert ledger_exemption_rel(repo, repo / "ledgers" / "results.tsv") == (
        "ledgers/results.tsv"
    )


def test_uppercase_protected_ledger_still_violates(tmp_path: Path) -> None:
    """SRC/sneaky.tsv (untracked) is NOT exempted: it shows as a violation."""
    repo = _make_repo(tmp_path / "repo")
    sneaky = repo / "SRC" / "sneaky.tsv"
    sneaky.parent.mkdir(parents=True, exist_ok=True)
    sneaky.write_text("", encoding="utf-8")
    result = check_surface(repo, "HEAD", exempt_ledger=sneaky)
    assert not result.allowed
    # on case-insensitive filesystems git reports the canonical lowercase
    # path; the casefold-protected first segment is blocked either way
    assert len(result.violations) == 1
    violation = result.violations[0].casefold()
    assert violation.startswith("src/")
    assert violation.endswith("sneaky.tsv")
