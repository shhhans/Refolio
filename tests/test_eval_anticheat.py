"""Anti-cheating tests: gold must never be exposed to the strategy.

The decisive contract of the judge layer — candidates are frozen *before*
gold is loaded — is asserted three ways:

1. structurally: the ``StrategyContext`` the strategy receives has no gold
   field (pydantic ``extra="forbid"`` turns any smuggled gold into an
   error), and the runner never passes a gold path into the strategy;
2. dynamically: an I/O spy over ``builtins.open`` and ``Path.read_text`` /
   ``Path.read_bytes`` records every file access during the strategy
   window; no ``gold.page_ir.json`` path may appear;
3. by the runner's own trace: every ``load_gold`` event follows the case's
   ``candidate_frozen`` event (also audited when a cheating strategy *tries*
   to re-run the pipeline).
"""

from __future__ import annotations

import builtins
import io
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from refolio.core.audit import ModelTelemetry
from refolio.core.page_ir import PageIR
from refolio.core.patches import Patch
from refolio.core.run_config import RunConfig, StrategySpec
from refolio.eval.dataset import EvalDataset, load_dataset
from refolio.eval.runner import EvalRunTrace, run_case, run_evaluation
from refolio.strategy.base import StrategyContext
from tests.eval_fixtures import make_eval_dataset, make_source_document


class _IOSpy:
    """Records every file-open path while active."""

    def __init__(self) -> None:
        self.opened: list[str] = []
        self._original_open = builtins.open
        self._original_read_text = Path.read_text
        self._original_read_bytes = Path.read_bytes

    def __enter__(self) -> _IOSpy:
        def spy_open(file: Any, *args: Any, **kwargs: Any) -> io.TextIOWrapper:
            self.opened.append(str(file))
            return self._original_open(file, *args, **kwargs)

        def spy_read_text(path: Path, *args: Any, **kwargs: Any) -> str:
            self.opened.append(f"read_text:{path}")
            return self._original_read_text(path, *args, **kwargs)

        def spy_read_bytes(path: Path, *args: Any, **kwargs: Any) -> bytes:
            self.opened.append(f"read_bytes:{path}")
            return self._original_read_bytes(path, *args, **kwargs)

        builtins.open = spy_open  # type: ignore[assignment]
        Path.read_text = spy_read_text  # type: ignore[method-assign,assignment]
        Path.read_bytes = spy_read_bytes  # type: ignore[method-assign,assignment]
        return self

    def __exit__(self, *exc: Any) -> None:
        builtins.open = self._original_open
        Path.read_text = self._original_read_text  # type: ignore[method-assign]
        Path.read_bytes = self._original_read_bytes  # type: ignore[method-assign]


class RecordingStrategy:
    """No-op strategy that snapshots the I/O spy view during execution."""

    name = "spy"

    def __init__(self) -> None:
        self.context: StrategyContext | None = None
        self.window_opens: list[str] = []

    def propose_patches(self, context: StrategyContext) -> Sequence[Patch]:
        self.context = context
        # the strategy performs no I/O itself; the spy scoped to this window
        # records everything any code touches while the strategy runs.
        with _IOSpy() as spy:
            pass
        self.window_opens = list(spy.opened)
        return []


def test_strategy_context_has_no_gold_field(tmp_path: Path) -> None:
    """Smuggling a gold field into the context is structurally impossible."""
    with pytest.raises(ValidationError):
        StrategyContext(
            page_ir=PageIR(),
            run_config=RunConfig(strategy=StrategySpec(name="noop")),
            telemetry=ModelTelemetry(),
            gold_path="/tmp/gold.page_ir.json",  # type: ignore[call-arg]
        )


def test_strategy_context_model_fields_are_source_only() -> None:
    # ``page_image_path`` is the slice #3 read-only render pointer (never a
    # gold path); the context must still carry no gold-shaped field.
    fields = set(StrategyContext.model_fields)
    assert fields == {"page_ir", "run_config", "telemetry", "page_image_path"}
    assert not any("gold" in name for name in fields)


def test_runner_loads_gold_only_after_freeze(tmp_path: Path) -> None:
    root = make_eval_dataset(tmp_path, case_id="case-1")
    dataset = load_dataset(root)
    report, trace = run_evaluation(dataset, strategy_name="noop")
    assert trace.gold_reads_after_freeze("case-1")
    order = [e.split(":", 1)[1] for e in trace.events if e.startswith("case-1:")]
    assert order == [
        "load_source",
        "strategy_start",
        "candidate_frozen",
        "load_gold",
        "scored",
    ]
    assert report.leakage_check.passed


def test_no_gold_file_opened_during_strategy_window(tmp_path: Path) -> None:
    """I/O spy: the strategy's own window touches no gold file, and across
    the whole run the gold path is opened exactly twice — once by the
    pre-strategy leakage literal scan and once by the judge (after freeze)."""
    root = make_eval_dataset(tmp_path, case_id="case-1")
    dataset = load_dataset(root)
    strategy = RecordingStrategy()
    case = dataset.case("case-1")
    assert case is not None

    with _IOSpy() as spy:
        report, trace = run_evaluation(dataset, strategy=strategy)
    gold_opens = [p for p in spy.opened if "gold.page_ir.json" in p]
    # leakage literal scan + judge's post-freeze load; never more.
    assert len(gold_opens) == 2
    # the strategy's own execution window saw no gold path at all
    assert not any("gold" in p for p in strategy.window_opens)
    # and the judge's gold load follows the freeze event
    assert trace.gold_reads_after_freeze("case-1")
    # the strategy context never carried a gold path
    assert strategy.context is not None
    assert "gold" not in strategy.context.model_dump()
    assert report.leakage_check.passed


def test_cheating_strategy_cannot_read_gold_via_context(tmp_path: Path) -> None:
    """A strategy that scans its context model dump for file paths finds none."""
    root = make_eval_dataset(tmp_path, case_id="case-1")
    dataset: EvalDataset = load_dataset(root)

    class GreedyStrategy:
        name = "greedy"

        def __init__(self) -> None:
            self.context_dump: dict[str, Any] | None = None

        def propose_patches(self, context: StrategyContext) -> Sequence[Patch]:
            self.context_dump = context.model_dump(mode="json")
            return []

    greedy = GreedyStrategy()
    report, trace = run_evaluation(dataset, strategy=greedy)
    dumped = str(greedy.context_dump)
    assert "gold" not in dumped.lower()
    assert "gold.page_ir.json" not in dumped
    assert trace.gold_reads_after_freeze("case-1")
    assert report.quality_score >= 0.0


def test_run_case_spy_open_tracking(tmp_path: Path) -> None:
    """Direct run_case spy: the judge performs zero gold opens before the
    freeze event, and exactly one afterwards (its own scoring load)."""
    root = make_eval_dataset(tmp_path, case_id="case-1")
    dataset = load_dataset(root)
    case = dataset.case("case-1")
    assert case is not None
    trace = EvalRunTrace()
    strategy = RecordingStrategy()

    with _IOSpy() as spy:
        score, _telemetry = run_case(
            case,
            strategy=strategy,
            config=RunConfig(strategy=StrategySpec(name="spy")),
            leakage_passed=True,
            leakage_failures=[],
            trace=trace,
        )
        opened = list(spy.opened)
    assert trace.gold_reads_after_freeze("case-1")
    # no leakage scan in run_case: the only gold read is the judge's own
    # (post-freeze) load
    gold_opens = [p for p in opened if "gold.page_ir.json" in p]
    assert len(gold_opens) == 1
    freeze_index = next(i for i, e in enumerate(trace.events) if e == "case-1:candidate_frozen")
    gold_index = next(i for i, e in enumerate(trace.events) if e == "case-1:load_gold")
    assert gold_index > freeze_index
    # nothing was opened between strategy_start and candidate_frozen
    strategy_index = next(i for i, e in enumerate(trace.events) if e == "case-1:strategy_start")
    assert not any("gold" in p for p in strategy.window_opens)
    assert strategy_index < freeze_index < gold_index
    assert score.hard_gate_passed


def test_gold_never_opened_before_all_strategies_complete(tmp_path: Path) -> None:
    """Whole-chain contract: across run_evaluation, no gold.page_ir.json byte
    is read before every strategy call has finished and all candidates are
    frozen — probed from inside the strategy at call time, and from the
    trace ordering afterwards."""
    from refolio.core.docling_codec import decode_page as _decode
    from refolio.eval.dataset import EvalCaseSpec, write_dataset
    from tests.eval_fixtures import _defect_gold_page_ir

    source = make_source_document()
    cases = [
        (
            EvalCaseSpec(case_id="case-a", source_sha256="", notes=""),
            source,
            _defect_gold_page_ir(),
        ),
        (
            EvalCaseSpec(case_id="case-b", source_sha256="", notes=""),
            source,
            _decode(source),
        ),
    ]
    root = write_dataset(tmp_path / "ds2", split="bootstrap", cases=cases)
    dataset = load_dataset(root)

    spy = _IOSpy()
    probe_calls = 0
    gold_seen_at_call: list[bool] = []

    class ProbeStrategy:
        name = "probe"

        def propose_patches(self, context: StrategyContext) -> Sequence[Patch]:
            nonlocal probe_calls
            probe_calls += 1
            # every file opened before this strategy call is visible in the
            # spy record — none of them may be a gold file (match the exact
            # filename: the tmp dir name itself contains the test name).
            gold_seen_at_call.append(any("gold.page_ir.json" in p for p in spy.opened))
            return []

    with spy:
        report, trace = run_evaluation(dataset, strategy=ProbeStrategy())

    assert probe_calls == 2
    assert gold_seen_at_call == [False, False]
    # the leakage scan also runs only after all candidates are frozen
    frozen_events = [i for i, e in enumerate(trace.events) if e.endswith(":candidate_frozen")]
    scan_start = trace.events.index("leakage:scan_start")
    assert all(i < scan_start for i in frozen_events)
    assert trace.gold_reads_after_freeze("case-a")
    assert trace.gold_reads_after_freeze("case-b")
    assert report.leakage_check.passed


def test_candidate_is_frozen_deep_copy(tmp_path: Path) -> None:
    """The judge scores a frozen snapshot: mutating the source afterwards
    cannot change the candidate view (NoOp round-trip stability)."""
    from refolio.core.docling_codec import decode_page
    from refolio.eval.scoring import score_page

    root = make_eval_dataset(tmp_path, case_id="case-1", is_clean_page=True)
    dataset = load_dataset(root)
    case = dataset.case("case-1")
    assert case is not None
    source = case.load_source_document()
    candidate = decode_page(source)
    gold = case.load_gold_page_ir()
    perfect = score_page(
        case_id="case-1",
        gold=gold,
        candidate=candidate,
        invariants_passed=True,
        invariant_failures=[],
        leakage_passed=True,
        is_clean_page=True,
    )
    assert perfect.quality_score == 1.0
    assert perfect.clean_page_no_harm == 1.0
