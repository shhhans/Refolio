"""R1 rework regression tests (PR #7 review round 1).

One targeted test per review item:

1. ``run_repair`` passes ``page_image_path`` through to the strategy.
2. Every audit note (including model-controlled parse reasons) is
   API-key-redacted before it reaches the ``AuditRecord``.
3. The effective ``prompt_version`` is recorded on the ``AuditRecord``.
4. Provider-reported ``total_tokens`` is preserved verbatim in telemetry
   and audit (fallback ``input + output`` only when unreported).
5. Malformed responses (choices/usage/JSON/timeout) still count
   ``model_requests`` and real latency, and degrade gracefully.
6. Furniture/reorder reconciliation rewrites and rejections are explicitly
   audited (never silently swallowed).
7. Furniture edge bands use the *physical* page dimensions; isolated body
   content near the content span is never misclassified, and pages without
   physical size disable band detection conservatively.
8. ``ResolvedProvider`` repr hides the API key.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from refolio.core.audit import ModelTelemetry
from refolio.core.docling_codec import decode_page
from refolio.core.run_config import RunConfig, StrategySpec
from refolio.service.pipeline import run_repair
from refolio.strategy import llm_client
from refolio.strategy.base import StrategyContext
from refolio.strategy.conflicts import (
    conflict_scope,
    reconcile_furniture_and_reorder,
)
from refolio.strategy.geometry import PageGeometry
from refolio.strategy.hybrid_baseline import HybridBaselineStrategy
from refolio.strategy.llm_baseline import LLMBaselineStrategy
from refolio.strategy.llm_client import ResolvedProvider
from tests.strategy_fixtures import build_document, make_node

FAKE_KEY = "r1-review-secret-key-xyz"
FAKE_BASE = "https://unit.test/v1/chat/completions"

PARAMS = {
    "base_url": FAKE_BASE,
    "model": "unit-model",
    "api_key_env": "R1_TEST_KEY",
}


# ----------------------------------------------------------------------
# shared helpers
# ----------------------------------------------------------------------
@pytest.fixture
def provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("R1_TEST_KEY", FAKE_KEY)
    for var in ("REFOLIO_VLM_BASE_URL", "REFOLIO_VLM_MODEL", "REFOLIO_VLM_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("MINIMAX_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


def _mock_http(monkeypatch: pytest.MonkeyPatch, response: Any) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    def _post(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
        captured["url"] = url
        captured["payload"] = payload
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(llm_client, "_http_post_json", _post)
    return captured


def _ok_response(content: str, *, prompt: int = 10, completion: int = 20, total: int | None = None) -> dict[str, Any]:
    usage: dict[str, Any] = {"prompt_tokens": prompt, "completion_tokens": completion}
    if total is not None:
        usage["total_tokens"] = total
    return {"choices": [{"message": {"content": content}}], "usage": usage}


def _doc() -> dict[str, Any]:
    return build_document(
        [
            make_node("#/texts/0", "Quarterly Report Title", bbox=(40.0, 750.0, 500.0, 740.0)),
            make_node("#/texts/1", "left content block", bbox=(40.0, 700.0, 230.0, 690.0)),
            make_node("#/texts/2", "right content block", bbox=(290.0, 700.0, 500.0, 690.0)),
        ]
    )


def _patch(pid: str, op: str, targets: list[str], payload: dict[str, Any]) -> Any:
    from refolio.core.patches import Patch

    return Patch(id=pid, op=op, target_ids=targets, payload=payload)  # type: ignore[arg-type]


class _SpyStrategy:
    name = "noop"

    def __init__(self) -> None:
        self.seen: StrategyContext | None = None

    def propose_patches(self, context: StrategyContext) -> list[Any]:
        self.seen = context
        return []


# ----------------------------------------------------------------------
# item 1: run_repair passes page_image_path
# ----------------------------------------------------------------------
def test_run_repair_passes_page_image_path_to_strategy(tmp_path: Path) -> None:
    image = tmp_path / "page.png"
    image.write_bytes(b"\x89PNG-fake")
    spy = _SpyStrategy()
    result = run_repair(
        _doc(),
        strategy=spy,
        config=RunConfig(strategy=StrategySpec(name="noop")),
        page_image_path=image,
    )
    assert result.accepted
    assert spy.seen is not None
    assert spy.seen.page_image_path == image


def test_run_repair_page_image_path_defaults_to_none() -> None:
    spy = _SpyStrategy()
    run_repair(_doc(), strategy=spy, config=RunConfig(strategy=StrategySpec(name="noop")))
    assert spy.seen is not None
    assert spy.seen.page_image_path is None


def test_run_repair_accepts_string_page_image_path(tmp_path: Path) -> None:
    image = tmp_path / "page.png"
    image.write_bytes(b"\x89PNG-fake")
    spy = _SpyStrategy()
    run_repair(
        _doc(),
        strategy=spy,
        config=RunConfig(strategy=StrategySpec(name="noop")),
        page_image_path=str(image),
    )
    assert spy.seen is not None
    assert spy.seen.page_image_path == Path(image)


# ----------------------------------------------------------------------
# item 2: full audit-note key redaction (model-controlled text included)
# ----------------------------------------------------------------------
def test_audit_notes_redact_key_echoed_in_invalid_op_and_block_id(
    provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    malicious = json.dumps(
        {
            "patches": [
                {"op": f"delete_block_{FAKE_KEY}", "target_ids": ["t1"], "payload": {}},
                {"op": "set_furniture", "target_ids": [f"ghost_{FAKE_KEY}"], "payload": {"furniture": True, "sub_role": "page_header"}},
                {"op": "set_furniture", "target_ids": ["t1"], "payload": {"furniture": True, "sub_role": "page_footer"}},
            ]
        }
    )
    _mock_http(monkeypatch, _ok_response(malicious, prompt=7, completion=3, total=10))
    result = run_repair(
        _doc(),
        strategy=LLMBaselineStrategy(),
        config=RunConfig(strategy=StrategySpec(name="llm_baseline", params=PARAMS)),
    )
    assert result.accepted
    serialized = json.dumps(result.audit.model_dump(mode="json"), ensure_ascii=False)
    assert FAKE_KEY not in serialized
    notes = result.audit.telemetry.strategy_notes
    assert any("not in the allowed structural ops" in note for note in notes)
    assert any("unknown block id" in note for note in notes)
    assert any("***" in note for note in notes)


def test_client_error_messages_redact_key(provider_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_http(monkeypatch, RuntimeError(f"connection refused while authenticating {FAKE_KEY}"))
    result = run_repair(
        _doc(),
        strategy=LLMBaselineStrategy(),
        config=RunConfig(strategy=StrategySpec(name="llm_baseline", params=PARAMS)),
    )
    serialized = json.dumps(result.audit.model_dump(mode="json"), ensure_ascii=False)
    assert FAKE_KEY not in serialized
    assert "***" in serialized


# ----------------------------------------------------------------------
# item 3: effective prompt_version lands on the AuditRecord
# ----------------------------------------------------------------------
def test_default_prompt_version_recorded_in_audit(
    provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_http(monkeypatch, _ok_response(json.dumps({"patches": []})))
    result = run_repair(
        _doc(),
        strategy=LLMBaselineStrategy(),
        config=RunConfig(strategy=StrategySpec(name="llm_baseline", params=PARAMS)),
    )
    assert result.audit.prompt_version == "llm-baseline-v1"
    assert result.audit.telemetry.prompt_version == "llm-baseline-v1"
    assert '"prompt_version": "llm-baseline-v1"' in json.dumps(result.audit.model_dump(mode="json"))


def test_custom_prompt_version_recorded_in_audit(
    provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_http(monkeypatch, _ok_response(json.dumps({"patches": []})))
    params = {**PARAMS, "prompt_version": "r1-custom-v9"}
    result = run_repair(
        _doc(),
        strategy=LLMBaselineStrategy(),
        config=RunConfig(strategy=StrategySpec(name="llm_baseline", params=params)),
    )
    assert result.audit.prompt_version == "r1-custom-v9"


def test_hybrid_prompt_version_recorded_in_audit(
    provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_http(monkeypatch, _ok_response(json.dumps({"patches": []})))
    params = {**PARAMS, "prompt_version": "hybrid-v-test"}
    result = run_repair(
        _doc(),
        strategy=HybridBaselineStrategy(),
        config=RunConfig(strategy=StrategySpec(name="hybrid_baseline", params=params)),
    )
    assert result.audit.prompt_version == "hybrid-v-test"


def test_prompt_version_recorded_even_when_run_degrades(
    provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # no provider configured -> degrade before any request, version still audited
    _mock_http(monkeypatch, _ok_response(json.dumps({"patches": []})))
    params = {"prompt_version": "degraded-run-v1", "api_key_env": "R1_MISSING_KEY"}
    result = run_repair(
        _doc(),
        strategy=LLMBaselineStrategy(),
        config=RunConfig(strategy=StrategySpec(name="llm_baseline", params=params)),
    )
    assert result.audit.telemetry.model_requests == 0
    assert result.audit.prompt_version == "degraded-run-v1"


def test_noop_run_has_no_prompt_version() -> None:
    result = run_repair(_doc(), strategy_name="noop", config=RunConfig(strategy=StrategySpec(name="noop")))
    assert result.audit.prompt_version is None


def test_invalid_prompt_version_falls_back_with_note(
    provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_http(monkeypatch, _ok_response(json.dumps({"patches": []})))
    params = {**PARAMS, "prompt_version": 12345}
    result = run_repair(
        _doc(),
        strategy=LLMBaselineStrategy(),
        config=RunConfig(strategy=StrategySpec(name="llm_baseline", params=params)),
    )
    assert result.audit.prompt_version == "llm-baseline-v1"
    assert any("invalid prompt_version" in note for note in result.audit.telemetry.strategy_notes)


# ----------------------------------------------------------------------
# item 4: provider-reported total_tokens preserved
# ----------------------------------------------------------------------
def test_provider_total_tokens_preserved_in_telemetry_and_audit(
    provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_http(monkeypatch, _ok_response(json.dumps({"patches": []}), prompt=10, completion=20, total=100))
    result = run_repair(
        _doc(),
        strategy=LLMBaselineStrategy(),
        config=RunConfig(strategy=StrategySpec(name="llm_baseline", params=PARAMS)),
    )
    assert result.audit.telemetry.input_tokens == 10
    assert result.audit.telemetry.output_tokens == 20
    assert result.audit.telemetry.total_tokens == 100  # NOT 30
    audit_json = json.dumps(result.audit.model_dump(mode="json"))
    assert '"total_tokens": 100' in audit_json


def test_total_tokens_falls_back_to_input_plus_output_when_unreported(
    provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_http(monkeypatch, _ok_response(json.dumps({"patches": []}), prompt=10, completion=20))
    result = run_repair(
        _doc(),
        strategy=LLMBaselineStrategy(),
        config=RunConfig(strategy=StrategySpec(name="llm_baseline", params=PARAMS)),
    )
    assert result.audit.telemetry.total_tokens == 30


def test_record_request_fallback_and_explicit_total() -> None:
    telemetry = ModelTelemetry()
    telemetry.record_request(input_tokens=1, output_tokens=2, latency_ms=1.0)
    assert telemetry.total_tokens == 3
    telemetry.record_request(input_tokens=1, output_tokens=2, latency_ms=1.0, total_tokens=100)
    assert telemetry.total_tokens == 103
    with pytest.raises(ValueError):
        telemetry.record_request(input_tokens=1, output_tokens=2, latency_ms=1.0, total_tokens=-5)


# ----------------------------------------------------------------------
# item 5: malformed responses still count requests + latency
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    ("response", "expected_error_fragment", "client_error"),
    [
        ({"choices": "not-a-list", "usage": {"prompt_tokens": 5, "completion_tokens": 5}}, "malformed response: 'choices'", True),
        ({"choices": [], "usage": {}}, "malformed response: 'choices'", True),
        ({"choices": [{"message": {"content": "x"}}], "usage": "not-a-dict"}, "malformed response: 'usage'", True),
        ({"choices": [{"message": {"content": "x"}}]}, None, False),
        (json.JSONDecodeError("bad json", "{", 0), "JSONDecodeError", True),
        (TimeoutError("timed out"), "TimeoutError", True),
    ],
)
def test_malformed_responses_still_count_requests_and_latency(
    provider_env: None,
    monkeypatch: pytest.MonkeyPatch,
    response: Any,
    expected_error_fragment: str | None,
    client_error: bool,
) -> None:
    _mock_http(monkeypatch, response)
    context = StrategyContext(
        page_ir=decode_page(_doc()),
        run_config=RunConfig(strategy=StrategySpec(name="llm_baseline", params=PARAMS)),
        telemetry=ModelTelemetry(),
    )
    patches = list(LLMBaselineStrategy().propose_patches(context))
    assert patches == []  # graceful degradation
    telemetry = context.telemetry
    assert telemetry.model_requests == 1  # the request really happened
    assert telemetry.latency_ms > 0.0  # real elapsed time recorded
    notes = "\n".join(telemetry.strategy_notes)
    if client_error:
        assert "request failed; degraded to no-op" in notes
        assert expected_error_fragment is not None and expected_error_fragment in notes
    else:
        # usage absent entirely: zero-token honest count, degradation happens
        # at the parse layer instead
        assert "parse failure" in notes
    assert FAKE_KEY not in notes
    audit = run_repair(
        _doc(),
        strategy=_RecordingTelemetry(telemetry),
        config=RunConfig(strategy=StrategySpec(name="noop")),
    ).audit
    assert audit.telemetry.model_requests == 1


class _RecordingTelemetry:
    """Strategy that reuses a pre-recorded telemetry accumulator."""

    name = "noop"

    def __init__(self, telemetry: ModelTelemetry) -> None:
        self._telemetry = telemetry

    def propose_patches(self, context: StrategyContext) -> list[Any]:
        recorded = self._telemetry
        context.telemetry.model_requests = recorded.model_requests
        context.telemetry.latency_ms = recorded.latency_ms
        context.telemetry.total_tokens = recorded.total_tokens
        return []


def test_malformed_response_with_valid_usage_counts_tokens_too(
    provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # well-formed usage + malformed choices: the billed usage is preserved
    # (R2 item 3) while the request still degrades to empty patches
    response = {
        "choices": {"not": "a list"},
        "usage": {"prompt_tokens": 11, "completion_tokens": 22, "total_tokens": 33},
    }
    _mock_http(monkeypatch, response)
    context = StrategyContext(
        page_ir=decode_page(_doc()),
        run_config=RunConfig(strategy=StrategySpec(name="llm_baseline", params=PARAMS)),
        telemetry=ModelTelemetry(),
    )
    assert list(LLMBaselineStrategy().propose_patches(context)) == []
    assert context.telemetry.model_requests == 1
    assert context.telemetry.input_tokens == 11
    assert context.telemetry.output_tokens == 22
    assert context.telemetry.total_tokens == 33


# ----------------------------------------------------------------------
# item 6: reorder reconciliation is explicitly audited
# ----------------------------------------------------------------------
def test_reconciliation_full_drop_is_explicitly_audited() -> None:
    rule = [
        _patch("rule-f1", "set_furniture", ["t0"], {"furniture": True, "sub_role": "page_header"}),
        _patch("rule-f2", "set_furniture", ["t1"], {"furniture": True, "sub_role": "page_footer"}),
        _patch("rule-r", "reorder", ["t0", "t1"], {"order": ["t0", "t1"]}),
    ]
    merged, notes = reconcile_furniture_and_reorder(rule)
    assert all(p.op != "reorder" for p in merged)
    assert [p.op for p in merged] == ["set_furniture", "set_furniture"]
    assert len(notes) == 1
    note = notes[0]
    assert "rejected rule-r" in note
    assert "['t0', 't1']" in note
    assert "only 0 target(s) remain" in note
    assert "reorder requires >= 2" in note


def test_reconciliation_partial_removal_is_explicitly_audited() -> None:
    rule = [
        _patch("rule-f", "set_furniture", ["t2"], {"furniture": True, "sub_role": "page_number"}),
        _patch("rule-r", "reorder", ["t0", "t2", "t1"], {"order": ["t0", "t2", "t1"]}),
    ]
    merged, notes = reconcile_furniture_and_reorder(rule)
    reorder = next(p for p in merged if p.op == "reorder")
    assert reorder.payload["order"] == ["t0", "t1"]
    assert len(notes) == 1
    note = notes[0]
    assert "rewrote rule-r" in note
    assert "['t2']" in note
    assert "effective order ['t0', 't1']" in note


def test_reconciliation_without_furniture_adds_no_notes() -> None:
    rule = [_patch("rule-r", "reorder", ["t0", "t1"], {"order": ["t0", "t1"]})]
    merged, notes = reconcile_furniture_and_reorder(rule)
    assert [p.id for p in merged] == ["rule-r"]
    assert notes == []


def test_hybrid_strategy_surfaces_reconciliation_notes_in_audit(
    provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rule binds the footer; the model proposes a reorder still containing it."""
    _mock_model_reorder(monkeypatch)
    doc = build_document(
        [
            make_node("#/texts/0", "content one", bbox=(60.0, 720.0, 480.0, 700.0)),
            make_node("#/texts/1", "content two", bbox=(60.0, 690.0, 480.0, 670.0)),
            make_node("#/texts/2", "content three", bbox=(60.0, 660.0, 480.0, 640.0)),
            make_node("#/texts/3", "content four", bbox=(60.0, 630.0, 480.0, 610.0)),
            make_node("#/texts/4", "12", bbox=(260.0, 60.0, 280.0, 48.0)),
        ]
    )
    result = run_repair(
        doc,
        strategy=HybridBaselineStrategy(),
        config=RunConfig(strategy=StrategySpec(name="hybrid_baseline", params=PARAMS)),
    )
    assert result.accepted
    notes = result.audit.telemetry.strategy_notes
    assert any("reorder-reconcile" in note and "furniture-bound" in note for note in notes)
    assert any("hybrid_baseline: policy=llm_wins" in note for note in notes)


def _mock_model_reorder(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mock model answer: a reorder permutation that still contains the footer."""
    _mock_http(
        monkeypatch,
        _ok_response(
            json.dumps(
                {
                    "patches": [
                        {
                            "op": "reorder",
                            "target_ids": ["t0", "t1", "t2", "t3", "t4"],
                            "payload": {"order": ["t0", "t1", "t2", "t4", "t3"]},
                        }
                    ]
                }
            )
        ),
    )


def test_conflict_scope_still_detects_label_and_reorder_clashes() -> None:
    a = _patch("a", "set_furniture", ["t5"], {"furniture": True, "sub_role": "page_header"})
    b = _patch("b", "change_role", ["t5"], {"role": "paragraph"})
    assert conflict_scope(a) == conflict_scope(b)
    r1 = _patch("r1", "reorder", ["t0", "t1"], {"order": ["t0", "t1"]})
    r2 = _patch("r2", "reorder", ["t1", "t0"], {"order": ["t1", "t0"]})
    assert conflict_scope(r1) == conflict_scope(r2) == ("reorder",)


# ----------------------------------------------------------------------
# item 7: physical-page-size edge bands
# ----------------------------------------------------------------------
def _physical_page_doc(origin: str) -> dict[str, Any]:
    """Page 800x1000; furniture-line candidates at the physical edges only.

    TOPLEFT: header line y 20..40, orphan content y 300..400, footer y 960..975.
    BOTTOMLEFT: t = 1000 - y.
    """
    if origin == "TOPLEFT":
        header_bbox = (60.0, 20.0, 300.0, 40.0)
        orphan_bbox = (60.0, 300.0, 700.0, 400.0)
        footer_bbox = (350.0, 960.0, 380.0, 975.0)
        furniture_bbox = (60.0, 0.0, 200.0, 15.0)
    else:
        header_bbox = (60.0, 980.0, 300.0, 960.0)
        orphan_bbox = (60.0, 700.0, 700.0, 600.0)
        footer_bbox = (350.0, 40.0, 380.0, 25.0)
        furniture_bbox = (60.0, 1000.0, 200.0, 985.0)
    doc = build_document(
        [
            make_node("#/texts/0", "Orphan body paragraph", bbox=orphan_bbox, coord_origin=origin),
            make_node("#/texts/1", "12", bbox=footer_bbox, coord_origin=origin),
        ],
        furniture_nodes=[
            make_node(
                "#/texts/2",
                "Existing Header Line",
                label="page_header",
                parent="#/furniture",
                content_layer="furniture",
                bbox=furniture_bbox,
                coord_origin=origin,
            ),
        ],
        page_size={"size": {"width": 800.0, "height": 1000.0}, "page_no": 1},
    )
    doc["body"]["children"].insert(0, {"$ref": "#/texts/3"})
    doc["texts"].append(make_node("#/texts/3", "Daily Bulletin", bbox=header_bbox, coord_origin=origin))
    return doc


def _run_rule(doc: dict[str, Any]) -> tuple[list[Any], list[str]]:
    from refolio.strategy.rule_baseline import RuleBaselineStrategy

    context = StrategyContext(
        page_ir=decode_page(doc),
        run_config=RunConfig(strategy=StrategySpec(name="rule_baseline", params={})),
        telemetry=ModelTelemetry(),
    )
    patches = list(RuleBaselineStrategy().propose_patches(context))
    return patches, context.telemetry.strategy_notes


@pytest.mark.parametrize("origin", ["TOPLEFT", "BOTTOMLEFT"])
def test_physical_edges_recognized_and_isolated_content_never_furniture(origin: str) -> None:
    patches, _notes = _run_rule(_physical_page_doc(origin))
    furniture = [p for p in patches if p.op == "set_furniture"]
    by_target = {p.target_ids[0]: p.payload["sub_role"] for p in furniture}
    # physical edge lines are recognized...
    assert by_target.get("t3") == "page_header"  # y 20..40, corroborated by existing header furniture
    assert by_target.get("t1") == "page_number"  # y 960..975, page-number shape
    # ...while the isolated mid-page body block is never flagged
    assert "t0" not in by_target
    assert all(p.op != "set_furniture" or p.target_ids != ["t0"] for p in patches)


def test_both_origins_produce_identical_physical_decisions() -> None:
    topleft, _ = _run_rule(_physical_page_doc("TOPLEFT"))
    bottomleft, _ = _run_rule(_physical_page_doc("BOTTOMLEFT"))
    assert [(p.op, p.target_ids, p.payload) for p in topleft] == [
        (p.op, p.target_ids, p.payload) for p in bottomleft
    ]


def test_missing_physical_size_disables_band_furniture_conservatively() -> None:
    doc = _physical_page_doc("TOPLEFT")
    del doc["pages"]["1"]["size"]  # no physical metadata at all
    patches, notes = _run_rule(doc)
    assert all(p.op != "set_furniture" for p in patches)
    assert any(
        "no physical page size in PageIR; edge-band furniture detection disabled" in note
        for note in notes
    )


def test_malformed_page_size_disables_band_furniture_conservatively() -> None:
    doc = _physical_page_doc("TOPLEFT")
    doc["pages"]["1"]["size"] = {"width": "not-a-number"}
    patches, notes = _run_rule(doc)
    assert all(p.op != "set_furniture" for p in patches)
    assert any("edge-band furniture detection disabled" in note for note in notes)


def test_geometry_norms_are_physical_when_size_present() -> None:
    ir = decode_page(_physical_page_doc("TOPLEFT"))
    geometry = PageGeometry.from_page_ir(ir)
    assert geometry.has_physical_size
    assert geometry.physical_page_height == 1000.0
    box = geometry.box("t0")  # orphan block y 300..400
    assert box is not None
    assert geometry.norm_top(box) == pytest.approx(0.30)
    assert geometry.norm_bottom(box) == pytest.approx(0.40)


def test_geometry_bottomleft_uses_exact_physical_transform() -> None:
    ir = decode_page(_physical_page_doc("BOTTOMLEFT"))
    geometry = PageGeometry.from_page_ir(ir)
    box = geometry.box("t3")  # header line: t=980, b=960 -> y 20..40
    assert box is not None
    assert box.y_top == pytest.approx(20.0)
    assert box.y_bottom == pytest.approx(40.0)
    assert geometry.norm_top(box) == pytest.approx(0.02)


# ----------------------------------------------------------------------
# item 8: provider repr hides the key
# ----------------------------------------------------------------------
def test_provider_repr_hides_api_key() -> None:
    provider = ResolvedProvider(provider="unit", base_url=FAKE_BASE, model="m", api_key=FAKE_KEY)
    assert FAKE_KEY not in repr(provider)
    assert FAKE_KEY not in str(provider)
    # the key still works for auth headers
    assert provider.auth_headers()["Authorization"] == f"Bearer {FAKE_KEY}"
