"""Strategy registry, by-name loading (CLI/service) and page_image_path plumbing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from refolio.core.audit import ModelTelemetry
from refolio.core.errors import RefolioError
from refolio.core.page_ir import PageIR
from refolio.core.run_config import RunConfig, StrategySpec
from refolio.eval.dataset import EvalCaseSpec, load_dataset, write_dataset
from refolio.eval.errors import EvalRunError
from refolio.eval.runner import resolve_strategy, run_evaluation
from refolio.service.cli import main
from refolio.service.pipeline import run_repair
from refolio.strategy.base import RepairStrategy, StrategyContext
from refolio.strategy.registry import (
    STRATEGY_FACTORIES,
    UnknownStrategyError,
    available_strategy_names,
    create_strategy,
)
from tests.eval_fixtures import make_eval_dataset, make_source_document
from tests.strategy_fixtures import build_document, make_node


# ----------------------------------------------------------------------
# registry
# ----------------------------------------------------------------------
def test_available_strategy_names_are_the_slice_three_set() -> None:
    assert available_strategy_names() == [
        "hybrid_baseline",
        "llm_baseline",
        "noop",
        "rule_baseline",
    ]
    assert set(STRATEGY_FACTORIES) == set(available_strategy_names())


@pytest.mark.parametrize(
    ("name", "cls"),
    [
        ("noop", "NoOpStrategy"),
        ("rule_baseline", "RuleBaselineStrategy"),
        ("llm_baseline", "LLMBaselineStrategy"),
        ("hybrid_baseline", "HybridBaselineStrategy"),
    ],
)
def test_create_strategy_by_name(name: str, cls: str) -> None:
    strategy = create_strategy(name)
    assert type(strategy).__name__ == cls
    assert strategy.name == name
    # the registry returns protocol-satisfying strategies
    assert isinstance(strategy, RepairStrategy)


def test_create_unknown_strategy_lists_all_names() -> None:
    with pytest.raises(UnknownStrategyError) as exc_info:
        create_strategy("definitely-not-registered")
    message = str(exc_info.value)
    for name in available_strategy_names():
        assert name in message
    assert issubclass(UnknownStrategyError, RefolioError)


def test_runner_resolve_strategy_wraps_unknown_as_eval_error() -> None:
    with pytest.raises(EvalRunError) as exc_info:
        resolve_strategy("nope")
    assert "rule_baseline" in str(exc_info.value)


# ----------------------------------------------------------------------
# CLI --strategy / --strategy-param
# ----------------------------------------------------------------------
def test_cli_eval_run_unknown_strategy_exits_2(tmp_path: Path) -> None:
    exit_code = main(
        ["eval", "run", "--dataset-dir", str(tmp_path / "missing"), "--strategy", "bogus"]
    )
    assert exit_code == 2


def test_cli_strategy_param_parsing_json_types() -> None:
    from refolio.service.cli_eval import _parse_strategy_param

    assert _parse_strategy_param("timeout_s=120") == ("timeout_s", 120)
    assert _parse_strategy_param("use_vision=false") == ("use_vision", False)
    assert _parse_strategy_param("furniture_band=0.25") == ("furniture_band", 0.25)
    assert _parse_strategy_param("model=gemini-2.5-flash") == ("model", "gemini-2.5-flash")
    with pytest.raises(ValueError):
        _parse_strategy_param("no-separator")


def test_cli_eval_run_passes_params_to_run_config(tmp_path: Path, capsys: Any) -> None:
    root = make_eval_dataset(tmp_path, case_id="case-1")
    exit_code = main(
        [
            "eval",
            "run",
            "--dataset-dir",
            str(root),
            "--strategy",
            "rule_baseline",
            "--strategy-param",
            "furniture_enabled=false",
            "--strategy-param",
            "reorder_min_blocks=999",
        ]
    )
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "strategy: rule_baseline" in out


def test_cli_eval_run_rule_baseline_on_synthetic_dataset(tmp_path: Path, capsys: Any) -> None:
    root = make_eval_dataset(tmp_path, case_id="case-1")
    exit_code = main(["eval", "run", "--dataset-dir", str(root), "--strategy", "rule_baseline"])
    assert exit_code == 0
    assert "leakage check passed" in capsys.readouterr().out


# ----------------------------------------------------------------------
# service pipeline by-name loading
# ----------------------------------------------------------------------
def test_run_repair_loads_strategy_by_name() -> None:
    doc = make_source_document()
    config = RunConfig(strategy=StrategySpec(name="noop"))
    result = run_repair(doc, strategy_name="noop", config=config)
    assert result.accepted
    assert result.audit.telemetry.model_requests == 0


def test_run_repair_unknown_strategy_name_raises() -> None:
    doc = make_source_document()
    config = RunConfig(strategy=StrategySpec(name="noop"))
    with pytest.raises(UnknownStrategyError):
        run_repair(doc, strategy_name="bogus", config=config)


def test_run_repair_without_any_strategy_raises() -> None:
    with pytest.raises(ValueError):
        run_repair({}, config=RunConfig(strategy=StrategySpec(name="noop")))


# ----------------------------------------------------------------------
# page_image_path plumbing (runner -> context)
# ----------------------------------------------------------------------
class _ContextSpy:
    """Minimal strategy capturing the StrategyContext it receives."""

    name = "noop"

    def __init__(self) -> None:
        self.seen: StrategyContext | None = None

    def propose_patches(self, context: StrategyContext) -> list[Any]:
        self.seen = context
        return []


def _write_dataset_with_image(tmp_path: Path, *, with_image: bool) -> Path:
    source = make_source_document()
    spec = EvalCaseSpec(case_id="case-1", is_clean_page=True, source_sha256="", notes="t")
    images = {"case-1": b"\x89PNG-fake-bytes"} if with_image else None
    return write_dataset(
        tmp_path / "dataset",
        split="bootstrap",
        cases=[(spec, source, PageIR(page_no=1, blocks=[]))],
        page_images=images,
    )


def test_runner_passes_page_image_path_into_context(tmp_path: Path) -> None:
    root = _write_dataset_with_image(tmp_path, with_image=True)
    dataset = load_dataset(root)
    spy = _ContextSpy()
    run_evaluation(dataset, strategy=spy)
    assert spy.seen is not None
    assert spy.seen.page_image_path is not None
    assert spy.seen.page_image_path.name == "page.png"
    assert spy.seen.page_image_path.is_file()
    assert spy.seen.page_image_path.read_bytes() == b"\x89PNG-fake-bytes"


def test_runner_passes_none_page_image_path_when_absent(tmp_path: Path) -> None:
    root = _write_dataset_with_image(tmp_path, with_image=False)
    dataset = load_dataset(root)
    spy = _ContextSpy()
    run_evaluation(dataset, strategy=spy)
    assert spy.seen is not None
    assert spy.seen.page_image_path is None


def test_strategy_context_rejects_raw_key_style_fields() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        StrategyContext.model_validate(
            {
                "page_ir": {"blocks": []},
                "run_config": {"strategy": {"name": "noop"}},
                "telemetry": {},
                "api_key": "must-not-be-allowed",
            }
        )


def test_json_round_trip_of_registry_output() -> None:
    # patches produced by every registered strategy must stay JSON-serializable
    doc = build_document(
        [
            make_node("#/texts/0", "alpha beta gamma delta", bbox=(40.0, 720.0, 300.0, 710.0)),
            make_node("#/texts/1", "12", bbox=(40.0, 60.0, 80.0, 50.0)),
            make_node("#/texts/2", "content one", bbox=(40.0, 680.0, 300.0, 670.0)),
            make_node("#/texts/3", "content two", bbox=(40.0, 640.0, 300.0, 630.0)),
        ]
    )
    json.dumps([p.model_dump(mode="json") for p in _patches_of(doc, "rule_baseline")])
    json.dumps([p.model_dump(mode="json") for p in _patches_of(doc, "noop")])


def _patches_of(doc: dict[str, Any], name: str) -> list[Any]:
    from refolio.core.docling_codec import decode_page

    context = StrategyContext(
        page_ir=decode_page(doc),
        run_config=RunConfig(strategy=StrategySpec(name=name, params={})),
        telemetry=ModelTelemetry(),
    )
    return list(create_strategy(name).propose_patches(context))
