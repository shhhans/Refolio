"""``hybrid_baseline`` tests: explicit conflict resolution across policies.

The model side is deterministic (mocked HTTP seam); conflicts are created
between what the rule baseline genuinely proposes on a synthetic page and
what the mock model answers, then resolved under each policy.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from refolio.core.audit import ModelTelemetry
from refolio.core.docling_codec import decode_page
from refolio.core.run_config import RunConfig, StrategySpec
from refolio.core.transaction import apply_patches
from refolio.strategy.base import StrategyContext
from refolio.strategy.conflicts import (
    conflict_scope,
    merge_with_conflict_resolution,
    reconcile_furniture_and_reorder,
)
from refolio.strategy.hybrid_baseline import HybridBaselineStrategy
from tests.strategy_fixtures import build_document, make_node

FAKE_KEY = "hybrid-test-secret-000"
FAKE_BASE = "https://unit.test/v1/chat/completions"

# inverted single-column page: the rule baseline proposes a reorder
DOC = build_document(
    [
        make_node("#/texts/0", "block A", bbox=(60.0, 720.0, 480.0, 710.0)),
        make_node("#/texts/1", "block C", bbox=(60.0, 640.0, 480.0, 630.0)),
        make_node("#/texts/2", "block B", bbox=(60.0, 680.0, 480.0, 670.0)),
        make_node("#/texts/3", "block D", bbox=(60.0, 600.0, 480.0, 590.0)),
        make_node("#/texts/4", "block E", bbox=(60.0, 560.0, 480.0, 550.0)),
    ]
)


@pytest.fixture
def provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("REFOLIO_VLM_BASE_URL", "REFOLIO_VLM_MODEL", "REFOLIO_VLM_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("MINIMAX_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("REFOLIO_VLM_BASE_URL", FAKE_BASE)
    monkeypatch.setenv("REFOLIO_VLM_MODEL", "unit-model")
    monkeypatch.setenv("REFOLIO_VLM_API_KEY", FAKE_KEY)


def _mock_model(monkeypatch: pytest.MonkeyPatch, patches: list[dict[str, Any]]) -> None:
    """Patch the llm seam to answer a fixed controlled-JSON patch list."""

    def _post(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
        return {
            "choices": [{"message": {"content": json.dumps({"patches": patches})}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }

    from refolio.strategy import llm_client

    monkeypatch.setattr(llm_client, "_http_post_json", _post)


def _context(params: dict[str, Any] | None = None) -> StrategyContext:
    return StrategyContext(
        page_ir=decode_page(DOC),
        run_config=RunConfig(
            strategy=StrategySpec(name="hybrid_baseline", params=dict(params or {}))
        ),
        telemetry=ModelTelemetry(),
    )


def _rule_reorder_ids(patches: list[Any]) -> list[str] | None:
    for patch in patches:
        if patch.op == "reorder":
            return list(patch.payload["order"])
    return None


# ----------------------------------------------------------------------
# unit level: merge_with_conflict_resolution
# ----------------------------------------------------------------------
def _patch(pid: str, op: str, targets: list[str], payload: dict[str, Any]) -> Any:
    from refolio.core.patches import Patch

    return Patch(id=pid, op=op, target_ids=targets, payload=payload)  # type: ignore[arg-type]


def test_conflict_scope_reorder_is_global() -> None:
    a = _patch("a", "reorder", [], {"order": ["x", "y"]})
    b = _patch("b", "reorder", [], {"order": ["y", "x"]})
    assert conflict_scope(a) == conflict_scope(b) == ("reorder",)


def test_conflict_scope_label_ops_share_state() -> None:
    a = _patch("a", "set_furniture", ["t5"], {"furniture": True, "sub_role": "page_header"})
    b = _patch("b", "change_role", ["t5"], {"role": "paragraph"})
    assert conflict_scope(a) == conflict_scope(b)
    c = _patch("c", "set_furniture", ["t6"], {"furniture": True, "sub_role": "page_header"})
    assert conflict_scope(a) != conflict_scope(c)


@pytest.mark.parametrize(
    "policy",
    ["llm_wins", "rule_wins", "defer_on_conflict"],
)
def test_single_block_conflict_resolution(policy: str) -> None:
    rule = [_patch("rule-1", "set_furniture", ["t5"], {"furniture": True, "sub_role": "page_header"})]
    llm = [_patch("llm-1", "set_furniture", ["t5"], {"furniture": True, "sub_role": "page_footer"})]
    merged, notes = merge_with_conflict_resolution(rule, llm, policy)  # type: ignore[arg-type]
    ids = [p.id for p in merged]
    note = "\n".join(notes)
    if policy == "llm_wins":
        assert ids == ["llm-1"]
        assert "rejected rule" in note and "kept llm" in note
    elif policy == "rule_wins":
        assert ids == ["rule-1"]
        assert "kept rule" in note and "rejected llm" in note
    else:
        assert ids == []
        assert "deferred" in note


@pytest.mark.parametrize(
    "policy",
    ["llm_wins", "rule_wins", "defer_on_conflict"],
)
def test_global_reorder_conflict_resolution(policy: str) -> None:
    rule = [_patch("rule-r", "reorder", ["b", "a"], {"order": ["b", "a"]})]
    llm = [_patch("llm-r", "reorder", ["a", "b"], {"order": ["a", "b"]})]
    merged, notes = merge_with_conflict_resolution(rule, llm, policy)  # type: ignore[arg-type]
    ids = [p.id for p in merged]
    if policy == "llm_wins":
        assert ids == ["llm-r"]
    elif policy == "rule_wins":
        assert ids == ["rule-r"]
    else:
        assert ids == []
    assert notes  # every resolution is explicit


def test_no_conflict_union_preserves_both_sides() -> None:
    rule = [_patch("rule-1", "set_furniture", ["t5"], {"furniture": True, "sub_role": "page_header"})]
    llm = [_patch("llm-1", "change_role", ["t0"], {"role": "heading", "level": 1})]
    merged, notes = merge_with_conflict_resolution(rule, llm, "llm_wins")
    assert [p.id for p in merged] == ["llm-1", "rule-1"]
    assert notes == []


def test_reconciliation_removes_furniture_bound_blocks_from_reorder() -> None:
    rule = [
        _patch("rule-f", "set_furniture", ["t4"], {"furniture": True, "sub_role": "page_number"}),
        _patch("rule-r", "reorder", ["t0", "t1", "t4"], {"order": ["t0", "t1", "t4"]}),
    ]
    merged, notes = reconcile_furniture_and_reorder(rule)
    assert [p.op for p in merged] == ["set_furniture", "reorder"]
    assert merged[1].payload["order"] == ["t0", "t1"]
    assert any("removed furniture-bound targets ['t4']" in note for note in notes)
    assert any("rule-r" in note for note in notes)


# ----------------------------------------------------------------------
# strategy level (mock model)
# ----------------------------------------------------------------------
def test_hybrid_no_conflict_merges_and_applies(provider_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_model(
        monkeypatch,
        [{"op": "change_role", "target_ids": ["t0"], "payload": {"role": "heading", "level": 1}}],
    )
    context = _context()
    patches = list(HybridBaselineStrategy().propose_patches(context))
    ops = [p.op for p in patches]
    assert "reorder" in ops  # from the rule side
    assert "change_role" in ops  # from the model side
    result = apply_patches(DOC, patches)
    assert result.accepted, result.conflicts


@pytest.mark.parametrize(
    ("policy", "expected_sub_role_source"),
    [
        ("llm_wins", "llm"),
        ("rule_wins", "rule"),
        ("defer_on_conflict", None),
    ],
)
def test_hybrid_single_block_conflict_explicit_resolution(
    provider_env: None, monkeypatch: pytest.MonkeyPatch, policy: str, expected_sub_role_source: str | None
) -> None:
    """Rule binds t4 as furniture; the model binds the SAME block differently."""
    _mock_model(
        monkeypatch,
        [
            {
                "op": "set_furniture",
                "target_ids": ["t4"],
                "payload": {"furniture": True, "sub_role": "page_footer"},
            }
        ],
    )
    doc = build_document(
        [
            make_node("#/texts/0", "content one", bbox=(60.0, 720.0, 480.0, 700.0)),
            make_node("#/texts/1", "content two", bbox=(60.0, 690.0, 480.0, 670.0)),
            make_node("#/texts/2", "content three", bbox=(60.0, 660.0, 480.0, 640.0)),
            make_node("#/texts/3", "content four", bbox=(60.0, 630.0, 480.0, 610.0)),
            make_node("#/texts/4", "12", bbox=(260.0, 60.0, 280.0, 48.0)),
        ]
    )
    context = StrategyContext(
        page_ir=decode_page(doc),
        run_config=RunConfig(
            strategy=StrategySpec(name="hybrid_baseline", params={"conflict_policy": policy})
        ),
        telemetry=ModelTelemetry(),
    )
    patches = list(HybridBaselineStrategy().propose_patches(context))
    set_furniture = [p for p in patches if p.op == "set_furniture"]
    if expected_sub_role_source == "llm":
        assert [p.payload["sub_role"] for p in set_furniture] == ["page_footer"]
        assert all(p.target_ids == ["t4"] for p in set_furniture)
    elif expected_sub_role_source == "rule":
        assert [p.payload["sub_role"] for p in set_furniture] == ["page_number"]
        assert all(p.target_ids == ["t4"] for p in set_furniture)
    else:
        assert set_furniture == []
    notes = "\n".join(context.telemetry.strategy_notes)
    assert f"policy={policy}" in notes
    result = apply_patches(doc, patches)
    assert result.accepted, result.conflicts


def test_hybrid_reorder_conflict_respects_policy(
    provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rule side proposes its geometric reorder; the model proposes another."""
    _mock_model(
        monkeypatch,
        [
            {
                "op": "reorder",
                "target_ids": ["t0", "t1", "t2", "t3", "t4"],
                "payload": {"order": ["t1", "t0", "t2", "t3", "t4"]},
            }
        ],
    )
    for policy, expected in (
        ("llm_wins", ["t1", "t0", "t2", "t3", "t4"]),
        ("rule_wins", ["t0", "t2", "t1", "t3", "t4"]),
    ):
        context = _context({"conflict_policy": policy})
        patches = list(HybridBaselineStrategy().propose_patches(context))
        order = _rule_reorder_ids(patches)
        assert order == expected, (policy, order, [p.op for p in patches])
        result = apply_patches(DOC, patches)
        assert result.accepted, result.conflicts
    # defer: no reorder at all
    context = _context({"conflict_policy": "defer_on_conflict"})
    patches = list(HybridBaselineStrategy().propose_patches(context))
    assert all(p.op != "reorder" for p in patches)


def test_hybrid_reconciliation_rule_furniture_vs_model_reorder(
    provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rule binds t4 as furniture; model's reorder still contains t4."""
    _mock_model(
        monkeypatch,
        [
            {
                "op": "reorder",
                "target_ids": ["t0", "t1", "t2", "t3", "t4"],
                "payload": {"order": ["t0", "t1", "t2", "t4", "t3"]},
            }
        ],
    )
    doc = build_document(
        [
            make_node("#/texts/0", "content one", bbox=(60.0, 720.0, 480.0, 700.0)),
            make_node("#/texts/1", "content two", bbox=(60.0, 690.0, 480.0, 670.0)),
            make_node("#/texts/2", "content three", bbox=(60.0, 660.0, 480.0, 640.0)),
            make_node("#/texts/3", "content four", bbox=(60.0, 630.0, 480.0, 610.0)),
            make_node("#/texts/4", "12", bbox=(260.0, 60.0, 280.0, 48.0)),
        ]
    )
    context = StrategyContext(
        page_ir=decode_page(doc),
        run_config=RunConfig(
            strategy=StrategySpec(name="hybrid_baseline", params={"conflict_policy": "llm_wins"})
        ),
        telemetry=ModelTelemetry(),
    )
    patches = list(HybridBaselineStrategy().propose_patches(context))
    reorder = next(p for p in patches if p.op == "reorder")
    order = reorder.payload["order"]
    assert isinstance(order, list) and "t4" not in order  # reconciled
    result = apply_patches(doc, patches)
    assert result.accepted, result.conflicts
    assert result.output_doc is not None
    out_ir = decode_page(result.output_doc)
    footer = [b for b in out_ir.furniture_blocks() if b.payload.text == "12"]
    assert len(footer) == 1


def test_hybrid_invalid_policy_falls_back_with_note(
    provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_model(monkeypatch, [])
    context = _context({"conflict_policy": "model_always_wins"})
    list(HybridBaselineStrategy().propose_patches(context))
    notes = "\n".join(context.telemetry.strategy_notes)
    assert "invalid conflict_policy" in notes
    assert "llm_wins" in notes


def test_hybrid_records_model_telemetry_and_notes(
    provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_model(
        monkeypatch,
        [{"op": "change_role", "target_ids": ["t0"], "payload": {"role": "heading", "level": 1}}],
    )
    context = _context()
    list(HybridBaselineStrategy().propose_patches(context))
    assert context.telemetry.model_requests == 1
    assert context.telemetry.total_tokens == 15
    notes = "\n".join(context.telemetry.strategy_notes)
    assert "hybrid_baseline: policy=llm_wins" in notes


def test_hybrid_audit_record_carries_resolution_notes(
    provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from refolio.service.pipeline import run_repair

    _mock_model(
        monkeypatch,
        [
            {
                "op": "reorder",
                "target_ids": ["t0", "t1", "t2", "t3", "t4"],
                "payload": {"order": ["t1", "t0", "t2", "t3", "t4"]},
            }
        ],
    )
    result = run_repair(
        DOC,
        strategy_name="hybrid_baseline",
        config=RunConfig(strategy=StrategySpec(name="hybrid_baseline", params={})),
    )
    assert result.accepted
    notes = result.audit.telemetry.strategy_notes
    assert any("conflict[reorder]" in note and "llm_wins" in note for note in notes)
