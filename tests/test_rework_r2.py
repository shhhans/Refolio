"""R2 rework regression tests (PR #7 review round 2).

One targeted test group per review item:

1. Unified audit-secret collection: ``prompt_version`` (valid strings,
   invalid values, pre-provider-resolution) and every pre-validation note
   are key-redacted — including keys coming from *other* known provider
   env vars than the resolved one.
2. ``hybrid_baseline`` notes (invalid ``conflict_policy``, conflict and
   reconciliation records) pass the same unified redaction.
3. Malformed ``choices``/``message`` responses preserve the already-parsed
   ``usage`` in telemetry (billed responses are never audited as 0 tokens).
4. ``ChatResponse.total_tokens`` is ``int | None``: an explicitly reported
   ``0`` is preserved as ``0`` (never replaced by ``input + output``);
   ``None`` falls back to ``input + output``.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from refolio.core.audit import ModelTelemetry
from refolio.core.run_config import RunConfig, StrategySpec
from refolio.service.pipeline import run_repair
from refolio.strategy import llm_client
from refolio.strategy.conflicts import (
    merge_with_conflict_resolution,
    reconcile_furniture_and_reorder,
)
from refolio.strategy.hybrid_baseline import HybridBaselineStrategy
from refolio.strategy.llm_baseline import LLMBaselineStrategy
from refolio.strategy.llm_client import ChatResponse, collect_audit_secrets, sanitize
from tests.strategy_fixtures import build_document, make_node

FAKE_KEY = "r2-review-secret-key-abc"
FAKE_KEY_B = "r2-other-provider-key-99"
FAKE_BASE = "https://unit.test/v1/chat/completions"

PARAMS = {
    "base_url": FAKE_BASE,
    "model": "unit-model",
    "api_key_env": "R2_TEST_KEY",
}

_DOC = build_document(
    [
        make_node("#/texts/0", "Quarterly Report Title", bbox=(40.0, 750.0, 500.0, 740.0)),
        make_node("#/texts/1", "left content block", bbox=(40.0, 700.0, 230.0, 690.0)),
        make_node("#/texts/2", "right content block", bbox=(290.0, 700.0, 500.0, 690.0)),
        make_node("#/texts/3", "12", bbox=(260.0, 60.0, 280.0, 48.0)),
    ]
)


@pytest.fixture
def provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("R2_TEST_KEY", FAKE_KEY)
    for var in ("REFOLIO_VLM_BASE_URL", "REFOLIO_VLM_MODEL", "REFOLIO_VLM_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("MINIMAX_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.delenv("ARK_AGENT_API_KEY", raising=False)


def _mock_http(monkeypatch: pytest.MonkeyPatch, response: Any) -> None:
    def _post(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(llm_client, "_http_post_json", _post)


def _run_llm(params: dict[str, Any] | None = None) -> Any:
    return run_repair(
        _DOC,
        strategy=LLMBaselineStrategy(),
        config=RunConfig(
            strategy=StrategySpec(name="llm_baseline", params={**PARAMS, **(params or {})})
        ),
    )


def _ok_response(content: str, *, prompt: int = 10, completion: int = 20, total: int | None = None) -> dict[str, Any]:
    usage: dict[str, Any] = {"prompt_tokens": prompt, "completion_tokens": completion}
    if total is not None:
        usage["total_tokens"] = total
    return {"choices": [{"message": {"content": content}}], "usage": usage}


def _assert_no_key(audit: Any) -> None:
    serialized = json.dumps(audit.model_dump(mode="json"), ensure_ascii=False)
    assert FAKE_KEY not in serialized
    assert FAKE_KEY_B not in serialized


# ----------------------------------------------------------------------
# item 1: unified secret collection + prompt_version redaction
# ----------------------------------------------------------------------
def test_collect_audit_secrets_gathers_known_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MINIMAX_API_KEY", FAKE_KEY)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    secrets = collect_audit_secrets()
    assert FAKE_KEY in secrets
    # R3: short keys are credentials too — any non-empty value is collected
    monkeypatch.setenv("GEMINI_API_KEY", "abc12")
    secrets = collect_audit_secrets()
    assert "abc12" in secrets
    # only empty / whitespace-only values are skipped
    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    secrets = collect_audit_secrets()
    assert "   " not in secrets
    monkeypatch.setenv("GEMINI_API_KEY", "")
    assert "" not in collect_audit_secrets()
    # custom api_key_env names are collected from params
    monkeypatch.delenv("MINIMAX_API_KEY", raising=False)
    monkeypatch.setenv("MY_CUSTOM_KEY_ENV", FAKE_KEY_B)
    secrets = collect_audit_secrets({"api_key_env": "MY_CUSTOM_KEY_ENV"})
    assert FAKE_KEY_B in secrets


def test_sanitize_redacts_key_bearing_block_id_like_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("R2_TEST_KEY", FAKE_KEY)
    note = f"conflict[label]: kept llm llm-000[set_furniture -> t0_{FAKE_KEY}]"
    redacted = sanitize(note, collect_audit_secrets({"api_key_env": "R2_TEST_KEY"}))
    assert FAKE_KEY not in redacted
    assert "t0_***" in redacted


def test_prompt_version_with_key_is_redacted_before_provider_resolution(
    provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Valid prompt_version string containing the key; run degrades pre-resolution."""
    monkeypatch.delenv("R2_TEST_KEY", raising=False)
    monkeypatch.setenv("MINIMAX_API_KEY", FAKE_KEY)  # key visible via a known env var
    params = {"prompt_version": f"v1-key-{FAKE_KEY}"}
    result = _run_llm(params)
    assert result.audit.telemetry.model_requests == 0  # degraded before any request
    assert result.audit.prompt_version == "v1-key-***"
    _assert_no_key(result.audit)


def test_prompt_version_invalid_value_with_key_is_redacted(
    provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_http(monkeypatch, _ok_response(json.dumps({"patches": []})))
    params = {"prompt_version": {"nested": FAKE_KEY}}  # invalid type echoing the key
    result = _run_llm(params)
    assert result.audit.prompt_version == "llm-baseline-v1"
    notes = result.audit.telemetry.strategy_notes
    assert any("invalid prompt_version" in note for note in notes)
    _assert_no_key(result.audit)


def test_unexpected_failure_path_is_redacted_too(
    provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # no provider configured: the no-provider note itself carries no key, but
    # the audit must stay clean when env vars hold one
    monkeypatch.setenv("MINIMAX_API_KEY", FAKE_KEY)
    monkeypatch.delenv("R2_TEST_KEY", raising=False)
    params = {"api_key_env": "R2_TEST_KEY"}
    result = _run_llm(params)
    assert result.audit.telemetry.model_requests == 0
    _assert_no_key(result.audit)


def test_parse_notes_redact_keys_from_other_provider_env_vars(
    provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The echoed key belongs to a DIFFERENT known provider env var than the
    resolved provider's key: the unified collector must still redact it."""
    monkeypatch.setenv("MINIMAX_API_KEY", FAKE_KEY_B)
    malicious = json.dumps(
        {
            "patches": [
                {"op": f"drop_{FAKE_KEY_B}", "target_ids": ["t1"], "payload": {}},
                {"op": "set_furniture", "target_ids": [f"ghost_{FAKE_KEY_B}"], "payload": {"furniture": True, "sub_role": "page_header"}},
            ]
        }
    )
    _mock_http(monkeypatch, _ok_response(malicious))
    result = _run_llm()
    _assert_no_key(result.audit)
    notes = result.audit.telemetry.strategy_notes
    assert any("not in the allowed structural ops" in note for note in notes)
    assert any("unknown block id" in note for note in notes)


# ----------------------------------------------------------------------
# item 2: hybrid notes fully redacted
# ----------------------------------------------------------------------
def test_hybrid_invalid_conflict_policy_with_key_is_redacted(
    provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_http(monkeypatch, _ok_response(json.dumps({"patches": []})))
    params = {**PARAMS, "conflict_policy": f"policy_{FAKE_KEY}"}
    result = run_repair(
        _DOC,
        strategy=HybridBaselineStrategy(),
        config=RunConfig(strategy=StrategySpec(name="hybrid_baseline", params=params)),
    )
    assert result.accepted
    notes = result.audit.telemetry.strategy_notes
    assert any("invalid conflict_policy" in note for note in notes)
    _assert_no_key(result.audit)


def test_hybrid_conflict_notes_with_key_bearing_block_id_redacted(
    provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real rule/model conflict plus a key-bearing block-id echo in the
    model's dropped entry — every hybrid note path stays clean."""
    malicious = json.dumps(
        {
            "patches": [
                {
                    "op": "set_furniture",
                    "target_ids": ["t3"],
                    "payload": {"furniture": True, "sub_role": "page_footer"},
                },
                {
                    "op": "set_furniture",
                    "target_ids": [f"ghost_{FAKE_KEY}"],
                    "payload": {"furniture": True, "sub_role": "page_header"},
                },
            ]
        }
    )
    _mock_http(monkeypatch, _ok_response(malicious))
    result = run_repair(
        _DOC,
        strategy=HybridBaselineStrategy(),
        config=RunConfig(strategy=StrategySpec(name="hybrid_baseline", params=PARAMS)),
    )
    assert result.accepted
    notes = result.audit.telemetry.strategy_notes
    assert any("conflict[" in note for note in notes)  # the conflict was resolved
    assert any("unknown block id" in note for note in notes)  # the echo was dropped
    _assert_no_key(result.audit)


def test_conflict_and_reconciliation_notes_are_redacted_at_unit_level() -> None:
    """Direct proof: key-bearing ids interpolated into merge/reconcile notes
    are redacted by the unified sanitizer."""
    from refolio.core.patches import Patch

    def patch(pid: str, op: str, targets: list[str], payload: dict[str, Any]) -> Any:
        return Patch(id=pid, op=op, target_ids=targets, payload=payload)  # type: ignore[arg-type]

    rule = [
        patch(f"rule_{FAKE_KEY}", "set_furniture", ["t5"], {"furniture": True, "sub_role": "page_header"}),
        patch("rule-r", "reorder", ["t0", f"t1_{FAKE_KEY}"], {"order": ["t0", f"t1_{FAKE_KEY}"]}),
    ]
    llm = [patch("llm-000", "set_furniture", ["t5"], {"furniture": True, "sub_role": "page_footer"})]
    _merged, notes = merge_with_conflict_resolution(rule, llm, "llm_wins")
    raw = "\n".join(notes)
    assert FAKE_KEY in raw  # the note genuinely interpolates the key-bearing id
    redacted = sanitize(raw, (FAKE_KEY,))
    assert FAKE_KEY not in redacted

    _reconciled, reconcile_notes = reconcile_furniture_and_reorder(
        [patch("rule-f", "set_furniture", ["t2"], {"furniture": True, "sub_role": "page_number"}),
         patch("rule-r2", "reorder", ["t0", "t2", f"t1_{FAKE_KEY}"], {"order": ["t0", "t2", f"t1_{FAKE_KEY}"]}),]
    )
    raw_reconcile = "\n".join(reconcile_notes)
    assert FAKE_KEY in raw_reconcile  # the effective order carries the key-bearing id
    assert FAKE_KEY not in sanitize(raw_reconcile, (FAKE_KEY,))


# ----------------------------------------------------------------------
# item 3: malformed choices preserve parsed usage
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "response",
    [
        {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 34, "total_tokens": 50}},
        {"choices": "not-a-list", "usage": {"prompt_tokens": 12, "completion_tokens": 34, "total_tokens": 50}},
        {"choices": [{"message": "not-a-dict"}], "usage": {"prompt_tokens": 12, "completion_tokens": 34, "total_tokens": 50}},
    ],
)
def test_malformed_choices_preserve_parsed_usage(
    provider_env: None, monkeypatch: pytest.MonkeyPatch, response: dict[str, Any]
) -> None:
    _mock_http(monkeypatch, response)
    result = _run_llm()
    assert result.audit.telemetry.model_requests == 1
    assert result.audit.telemetry.input_tokens == 12
    assert result.audit.telemetry.output_tokens == 34
    assert result.audit.telemetry.total_tokens == 50
    assert result.audit.telemetry.latency_ms >= 0.0
    assert result.audit.accepted  # empty patch batch applies cleanly
    notes = "\n".join(result.audit.telemetry.strategy_notes)
    assert "request failed; degraded to no-op" in notes
    assert "malformed response: 'choices" in notes


def test_malformed_usage_type_still_degrades_without_usage(
    provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Usage that is itself malformed was never successfully parsed: the
    error carries no usage numbers (honest zeros)."""
    _mock_http(
        monkeypatch,
        {"choices": [{"message": {"content": "x"}}], "usage": "not-a-dict"},
    )
    result = _run_llm()
    assert result.audit.telemetry.model_requests == 1
    assert result.audit.telemetry.input_tokens == 0
    assert result.audit.telemetry.output_tokens == 0
    assert result.audit.telemetry.total_tokens == 0  # 0 + 0 fallback
    assert "malformed response: 'usage'" in "\n".join(result.audit.telemetry.strategy_notes)


def test_chat_response_error_carries_usage_directly() -> None:
    response = ChatResponse(
        prompt_tokens=12,
        completion_tokens=34,
        total_tokens=50,
        latency_ms=5.0,
        error="malformed response: 'choices' missing or invalid",
    )
    assert response.prompt_tokens == 12
    assert response.total_tokens == 50
    assert response.error is not None


# ----------------------------------------------------------------------
# item 4: total_tokens None vs explicit 0
# ----------------------------------------------------------------------
def test_explicit_zero_total_tokens_is_preserved(
    provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_http(monkeypatch, _ok_response(json.dumps({"patches": []}), prompt=10, completion=20, total=0))
    result = _run_llm()
    assert result.audit.telemetry.total_tokens == 0  # NOT replaced by 30
    telemetry_json = json.dumps(result.audit.model_dump(mode="json"))
    assert '"total_tokens": 0' in telemetry_json


def test_unreported_total_tokens_falls_back_to_input_plus_output(
    provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_http(monkeypatch, _ok_response(json.dumps({"patches": []}), prompt=10, completion=20))
    result = _run_llm()
    assert result.audit.telemetry.total_tokens == 30


def test_chat_response_distinguishes_none_from_zero() -> None:
    unreported = ChatResponse(prompt_tokens=10, completion_tokens=20)
    assert unreported.total_tokens is None
    zero = ChatResponse(prompt_tokens=10, completion_tokens=20, total_tokens=0)
    assert zero.total_tokens == 0


def test_record_request_strict_none_semantics() -> None:
    telemetry = ModelTelemetry()
    telemetry.record_request(input_tokens=10, output_tokens=20, latency_ms=1.0, total_tokens=0)
    assert telemetry.total_tokens == 0  # explicit 0 stays 0
    telemetry.record_request(input_tokens=10, output_tokens=20, latency_ms=1.0)
    assert telemetry.total_tokens == 30  # None falls back to in+out
    telemetry.record_request(input_tokens=10, output_tokens=20, latency_ms=1.0, total_tokens=100)
    assert telemetry.total_tokens == 130
    # invalid types collapse to None (never crash on provider garbage)
    assert llm_client._int_or_none("50") is None
    assert llm_client._int_or_none(-1) is None
    assert llm_client._int_or_none(50.0) is None
    assert llm_client._int_or_none(50) == 50
    assert llm_client._int_or_none(0) == 0


def test_usage_mismatch_note_reflects_preserved_zero(
    provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_http(monkeypatch, _ok_response(json.dumps({"patches": []}), prompt=10, completion=20, total=0))
    result = _run_llm()
    notes = "\n".join(result.audit.telemetry.strategy_notes)
    assert "usage mismatch" in notes  # 0 != 30 is reported, value preserved
