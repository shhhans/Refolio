"""Deterministic canonical hashing utilities.

All Refolio hashes (config hash, input/output hash) are SHA-256 over a
canonical JSON encoding: sorted keys, compact separators, UTF-8, no NaN/Inf.
The same logical value therefore always produces the same hash regardless of
dict insertion order.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any


def canonical_json(value: Any) -> str:
    """Serialize ``value`` to a canonical JSON string (stable across runs)."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def sha256_of_json(value: Any) -> str:
    """Deterministic SHA-256 hex digest of the canonical JSON of ``value``."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()
