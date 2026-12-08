"""RunConfig + AuditRecord tests: serialization, versioning, stable hashes."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest
from pydantic import ValidationError

from refolio.core.audit import AuditRecord, Conflict, ModelTelemetry, PatchOutcome
from refolio.core.docling_codec import decode_page
from refolio.core.hashing import sha256_of_json
from refolio.core.invariants import InvariantReport
from refolio.core.patches import Patch
from refolio.core.run_config import (
    CONFIG_VERSION,
    InvariantOptions,
    ModelBudget,
    RunConfig,
    StrategySpec,
)
from refolio.core.transaction import apply_patches


# ----------------------------------------------------------------------
# RunConfig
# ----------------------------------------------------------------------
def _make_config(**overrides: Any) -> RunConfig:
    payload: dict[str, Any] = {
        "config_version": CONFIG_VERSION,
        "strategy": {"name": "llm-repair-v1", "params": {"temperature": 0.2, "max_patches": 8}},
        "model_budget": {"max_requests": 5, "max_input_tokens": 20000, "max_output_tokens": 4000},
        "invariants": {"check_refs": True, "check_geometry": True},
        "notes": "slice 1 baseline",
    }
    payload.update(overrides)
    return RunConfig.model_validate(payload)


def test_run_config_json_roundtrip() -> None:
    config = _make_config()
    data = config.to_json_dict()
    restored = RunConfig.from_json_dict(json.loads(json.dumps(data)))
    assert restored == config
    assert restored.config_version == CONFIG_VERSION


def test_run_config_rejects_wrong_version() -> None:
    data = _make_config().to_json_dict()
    data["config_version"] = "999"
    with pytest.raises(ValueError, match="unsupported config_version"):
        RunConfig.from_json_dict(data)


def test_run_config_hash_is_stable_across_key_order() -> None:
    a = _make_config()
    # same logical content, different dict insertion order in params
    b = RunConfig.model_validate(
        {
            "config_version": CONFIG_VERSION,
            "strategy": {"name": "llm-repair-v1", "params": {"max_patches": 8, "temperature": 0.2}},
            "model_budget": {"max_output_tokens": 4000, "max_input_tokens": 20000, "max_requests": 5},
            "invariants": {"check_geometry": True, "check_refs": True},
            "notes": "slice 1 baseline",
        }
    )
    assert a.canonical_json() == b.canonical_json()
    assert a.config_hash() == b.config_hash()
    assert len(a.config_hash()) == 64


def test_run_config_hash_changes_with_params() -> None:
    a = _make_config()
    b = _make_config()
    b.strategy.params["temperature"] = 0.7
    assert a.config_hash() != b.config_hash()


def test_run_config_validates_schema() -> None:
    with pytest.raises(ValidationError):
        RunConfig.model_validate({"strategy": {"name": "x"}, "config_version": CONFIG_VERSION, "bogus": 1})
    with pytest.raises(ValidationError):
        RunConfig.model_validate({"config_version": CONFIG_VERSION})  # strategy missing


# ----------------------------------------------------------------------
# ModelTelemetry
# ----------------------------------------------------------------------
def test_telemetry_accumulates() -> None:
    telemetry = ModelTelemetry()
    telemetry.record_request(input_tokens=100, output_tokens=50, latency_ms=250.5)
    telemetry.record_request(input_tokens=30, output_tokens=10, latency_ms=100.0)
    assert telemetry.model_requests == 2
    assert telemetry.input_tokens == 130
    assert telemetry.output_tokens == 60
    assert telemetry.total_tokens == 190
    assert telemetry.latency_ms == 350.5


def test_telemetry_merge_and_validation() -> None:
    a = ModelTelemetry(model_requests=1, input_tokens=10, output_tokens=5, total_tokens=15, latency_ms=10.0)
    b = ModelTelemetry(model_requests=2, input_tokens=20, output_tokens=8, total_tokens=28, latency_ms=30.0)
    a.add(b)
    assert a.model_requests == 3
    assert a.total_tokens == 43
    with pytest.raises(ValueError):
        ModelTelemetry().record_request(input_tokens=-1, output_tokens=0, latency_ms=0.0)


def test_noop_run_produces_zero_telemetry(minimal_doc: dict[str, Any]) -> None:
    from refolio.service.pipeline import run_repair
    from refolio.strategy.noop import NoOpStrategy

    result = run_repair(minimal_doc, strategy=NoOpStrategy(), config=_make_config())
    assert result.accepted
    assert result.audit.telemetry.model_requests == 0
    assert result.audit.telemetry.total_tokens == 0


# ----------------------------------------------------------------------
# AuditRecord
# ----------------------------------------------------------------------
def test_audit_record_full_flow(minimal_doc: dict[str, Any]) -> None:
    patches = [
        Patch(id="p1", op="change_role", target_ids=["t4"], payload={"role": "heading", "level": 2}),
        Patch(id="p2", op="change_role", target_ids=["nope"], payload={"role": "heading", "level": 2}),
    ]
    config = _make_config()
    result = apply_patches(minimal_doc, patches)
    assert not result.accepted

    audit = AuditRecord(
        config_version=config.config_version,
        config_hash=config.config_hash(),
        input_hash=sha256_of_json(minimal_doc),
        output_hash=sha256_of_json(minimal_doc),  # rejected batch -> source is the output
        accepted=False,
        applied_patches=[],
        rejected_patches=result.rejected_patches,
        conflicts=result.conflicts,
        invariant_report=result.invariant_report,
        telemetry=ModelTelemetry(),
    )
    data = json.loads(audit.model_dump_json())
    restored = AuditRecord.model_validate(data)
    assert restored == audit
    assert restored.run_id == audit.run_id
    assert len(restored.run_id) == 32
    assert restored.conflicts[0].patch_id == "p2"
    assert restored.conflicts[0].index == 1
    assert restored.conflicts[0].kind in ("invalid_target", "state_conflict")
    assert restored.input_hash == sha256_of_json(minimal_doc)


def test_audit_record_hashes_are_deterministic(minimal_doc: dict[str, Any]) -> None:
    h1 = sha256_of_json(minimal_doc)
    h2 = sha256_of_json(minimal_doc)
    assert h1 == h2
    assert len(h1) == 64
    other = copy.deepcopy(minimal_doc)
    other["name"] = "different"
    assert sha256_of_json(other) != h1


def test_audit_rejection_flow_records_conflict_details(minimal_doc: dict[str, Any]) -> None:
    result = apply_patches(
        minimal_doc,
        [Patch(id="x1", op="reorder", payload={"order": ["t0"]})],
    )
    assert not result.accepted
    conflict = result.conflicts[0]
    assert conflict.patch_id == "x1"
    assert conflict.index == 0
    assert conflict.op == "reorder"
    assert "permutation" in conflict.message
    assert result.rejected_patches[0].status == "rejected"


def test_audit_applied_flow(minimal_doc: dict[str, Any]) -> None:
    ir = decode_page(minimal_doc)
    assert ir.page_no == 1
    result = apply_patches(
        minimal_doc,
        [Patch(id="p1", op="change_role", target_ids=["t4"], payload={"role": "caption"})],
    )
    assert result.accepted
    assert result.applied_patches[0].status == "applied"
    assert result.conflicts == []
    assert result.invariant_report.passed


def _unused(*_args: Any) -> None:  # keep linters quiet about imports used for typing only
    _ = (InvariantOptions, ModelBudget, StrategySpec, Conflict, PatchOutcome, InvariantReport)
