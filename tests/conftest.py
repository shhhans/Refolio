"""Shared fixtures for the Refolio test suite."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

FIXTURES_DIR = Path(__file__).parent / "fixtures"
MINIMAL_DOC_PATH = FIXTURES_DIR / "minimal_docling_document.json"


def load_minimal_doc() -> dict[str, Any]:
    return json.loads(MINIMAL_DOC_PATH.read_text(encoding="utf-8"))


MIXED_LISTS_DOC_PATH = FIXTURES_DIR / "mixed_lists_document.json"


def load_mixed_lists_doc() -> dict[str, Any]:
    """Doc with mixed ``enumerated`` list segments and caption variants."""
    return json.loads(MIXED_LISTS_DOC_PATH.read_text(encoding="utf-8"))


EDGE_CASES_DOC_PATH = FIXTURES_DIR / "edge_cases_document.json"


def load_edge_cases_doc() -> dict[str, Any]:
    """Doc covering the five R2 list/container boundary scenarios."""
    return json.loads(EDGE_CASES_DOC_PATH.read_text(encoding="utf-8"))


@pytest.fixture()
def minimal_doc() -> dict[str, Any]:
    """The脱敏 minimal single-page DoclingDocument (fresh deep copy per test)."""
    return load_minimal_doc()


@pytest.fixture()
def source_copy(minimal_doc: dict[str, Any]) -> dict[str, Any]:
    """An independent deep copy to guard against accidental cross-test mutation."""
    return copy.deepcopy(minimal_doc)
