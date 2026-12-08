"""Hard invariants over produced DoclingDocuments (slice #1 set).

The checker validates structural legality and geometry/resource fidelity —
it deliberately does NOT enforce character-level text conservation (that red
line is asserted by tests: structural changes with non-verbatim text must
pass as long as the hard invariants hold).

Checks
------
1. ``source_immutability``   input object/hash identical before and after
                             the whole decode/apply/encode pipeline.
2. ``ref_integrity``         every ``$ref`` resolves; structure is a valid
                             single-page DoclingDocument (validated by
                             rebuilding a NodeStore over the output).
3. ``tree_acyclic``          body/furniture/groups trees contain no cycles
                             and parent/children links agree both ways.
4. ``geometry_fidelity``     bbox/coord_origin tuples present in the input
                             survive in the output unless their node was
                             explicitly removed by a patch; no geometry is
                             invented.
5. ``image_uri_fidelity``    legal image URIs (``data:`` / ``http(s)://``)
                             survive unless their node was explicitly
                             removed; no URIs are invented.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from refolio.core.docling_document import ITEM_CONTAINERS, REF_KEY, NodeStore
from refolio.core.errors import DoclingDecodeError
from refolio.core.page_ir import FURNITURE_LABELS
from refolio.core.refs import is_ref, ref_head, ref_tail

_HTTP_URI_RE = re.compile(r"^https?://", re.IGNORECASE)


def is_legal_image_uri(uri: str) -> bool:
    """Readeva display contract: embedded data URIs or absolute http(s) URIs."""
    return uri.startswith("data:") or bool(_HTTP_URI_RE.match(uri))


class InvariantCheck(BaseModel):
    """Result of one hard invariant check."""

    model_config = ConfigDict(extra="forbid")

    name: str
    passed: bool
    skipped: bool = False
    violations: list[str] = Field(default_factory=list)


class InvariantReport(BaseModel):
    """Structured report over all hard invariant checks."""

    model_config = ConfigDict(extra="forbid")

    checks: list[InvariantCheck] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    @property
    def violations(self) -> list[str]:
        return [v for check in self.checks for v in check.violations]

    def failed_checks(self) -> list[InvariantCheck]:
        return [check for check in self.checks if not check.passed]


# ----------------------------------------------------------------------
# collectors
# ----------------------------------------------------------------------
def _iter_nodes(doc: dict[str, Any]) -> Iterable[dict[str, Any]]:
    for container in ITEM_CONTAINERS:
        for node in doc.get(container) or []:
            if isinstance(node, dict):
                yield node


def _bbox_key(bbox_raw: dict[str, Any], page_no: Any) -> tuple[str, str, str, str, str | None, str]:
    """Canonical geometry identity of one bbox entry."""
    origin = bbox_raw.get("coord_origin")
    return (
        repr(bbox_raw.get("l")),
        repr(bbox_raw.get("t")),
        repr(bbox_raw.get("r")),
        repr(bbox_raw.get("b")),
        origin if isinstance(origin, str) else None,
        str(page_no),
    )


def _fmt_geometry(entry: tuple[str, str, str, str, str | None, str]) -> str:
    left, top, right, bottom, origin, page = entry
    return (
        f"bbox(l={left}, t={top}, r={right}, b={bottom}, "
        f"coord_origin={origin!r}, page_no={page})"
    )


def prov_tuples(doc: dict[str, Any]) -> set[tuple[str, str, str, str, str | None, str]]:
    """Canonical (l, t, r, b, coord_origin, page_no) tuples of all nodes."""
    out: set[tuple[str, str, str, str, str | None, str]] = set()
    for node in _iter_nodes(doc):
        prov = node.get("prov")
        if not isinstance(prov, list):
            continue
        for entry in prov:
            if not isinstance(entry, dict):
                continue
            out.add(_bbox_key(entry.get("bbox") or {}, entry.get("page_no")))
    return out


def image_uris(doc: dict[str, Any]) -> set[str]:
    """Legal image URIs (data:/http(s)) across all picture nodes."""
    out: set[str] = set()
    for node in _iter_nodes(doc):
        image = node.get("image")
        if not isinstance(image, dict):
            continue
        uri = image.get("uri")
        if isinstance(uri, str) and is_legal_image_uri(uri):
            out.add(uri)
    return out


def _removed_prov_tuples(
    removed: Iterable[Any],
) -> set[tuple[str, str, str, str, str | None, str]]:
    from refolio.core.patch_ops import RemovedNode  # local import avoids a cycle at module load

    out: set[tuple[str, str, str, str, str | None, str]] = set()
    for record in removed:
        if isinstance(record, RemovedNode):
            for entry in record.prov_entries:
                out.add(_bbox_key(entry.get("bbox") or {}, entry.get("page_no")))
    return out


def _removed_image_uris(removed: Iterable[Any]) -> set[str]:
    from refolio.core.patch_ops import RemovedNode

    out: set[str] = set()
    for record in removed:
        if isinstance(record, RemovedNode):
            out.update(record.image_uris)
    return out


# ----------------------------------------------------------------------
# structural checks
# ----------------------------------------------------------------------
def _collect_all_refs(doc: dict[str, Any]) -> list[str]:
    """Every ref string reachable from the trees and node payloads."""
    refs: list[str] = []

    def walk(obj: Any) -> None:
        if isinstance(obj, dict):
            if REF_KEY in obj and isinstance(obj[REF_KEY], str) and is_ref(obj[REF_KEY]):
                refs.append(obj[REF_KEY])
                return  # a $ref wrapper is atomic
            for value in obj.values():
                if isinstance(value, str) and is_ref(value):
                    refs.append(value)
                elif isinstance(value, (dict, list)):
                    walk(value)
        elif isinstance(obj, list):
            for value in obj:
                if isinstance(value, str) and is_ref(value):
                    refs.append(value)
                elif isinstance(value, (dict, list)):
                    walk(value)

    for root_key in ("body", "furniture"):
        root = doc.get(root_key)
        if isinstance(root, dict):
            walk(root)
    for node in _iter_nodes(doc):
        walk(node)
    return refs


def _known_refs(doc: dict[str, Any]) -> set[str]:
    known = {"#/body", "#/furniture"}
    for node in _iter_nodes(doc):
        ref = node.get("self_ref")
        if isinstance(ref, str):
            known.add(ref)
        data = node.get("data")
        if isinstance(data, dict):
            for i, _cell in enumerate(data.get("table_cells") or []):
                self_ref = node.get("self_ref")
                if isinstance(self_ref, str):
                    known.add(f"{self_ref}/data/table_cells/{i}")
    return known


def check_ref_integrity(doc: dict[str, Any]) -> InvariantCheck:
    """Every ``$ref`` (tree links, captions, grid cells) resolves to a target."""
    violations: list[str] = []
    known = _known_refs(doc)
    for ref in _collect_all_refs(doc):
        if ref in known:
            continue
        # refs into table cells carry a tail after the node head
        if ref_head(ref) in known and ref_tail(ref).startswith("/data/table_cells/"):
            continue
        violations.append(f"dangling $ref {ref!r}")
    return InvariantCheck(
        name="ref_integrity", passed=not violations, violations=violations
    )


def check_tree_acyclic(doc: dict[str, Any]) -> InvariantCheck:
    """Tree linkage is consistent and acyclic (validated by NodeStore)."""
    violations: list[str] = []
    try:
        NodeStore(doc)
    except DoclingDecodeError as exc:
        violations.append(f"invalid document structure: {exc}")
    return InvariantCheck(name="tree_acyclic", passed=not violations, violations=violations)


# ----------------------------------------------------------------------
# fidelity checks
# ----------------------------------------------------------------------
def check_geometry_fidelity(
    source: dict[str, Any],
    output: dict[str, Any],
    removed: Iterable[Any],
) -> InvariantCheck:
    """Input geometry survives unless explicitly removed; nothing is invented."""
    removed_tuples = _removed_prov_tuples(removed)
    source_tuples = prov_tuples(source)
    output_tuples = prov_tuples(output)
    violations: list[str] = []
    lost = source_tuples - removed_tuples - output_tuples
    for entry in sorted(lost):
        violations.append(f"lost geometry {_fmt_geometry(entry)} without an explicit removal")
    invented = output_tuples - source_tuples
    for entry in sorted(invented):
        violations.append(f"invented geometry {_fmt_geometry(entry)} not present in the source")
    return InvariantCheck(
        name="geometry_fidelity", passed=not violations, violations=violations
    )


def check_image_uri_fidelity(
    source: dict[str, Any],
    output: dict[str, Any],
    removed: Iterable[Any],
) -> InvariantCheck:
    """Legal image URIs survive unless explicitly removed; nothing invented."""
    removed_uris = _removed_image_uris(removed)
    source_uris = image_uris(source)
    output_uris = image_uris(output)
    violations: list[str] = []
    for uri in sorted(source_uris - removed_uris - output_uris):
        violations.append(f"lost legal image URI {uri[:64]!r} without an explicit removal")
    for uri in sorted(output_uris - source_uris):
        violations.append(f"invented image URI {uri[:64]!r} not present in the source")
    return InvariantCheck(
        name="image_uri_fidelity", passed=not violations, violations=violations
    )


def check_source_immutability(
    source_before: dict[str, Any], source_after: dict[str, Any]
) -> InvariantCheck:
    """The source object is exactly unchanged by the whole pipeline."""
    violations: list[str] = []
    if source_before != source_after:
        violations.append("source document object changed during the pipeline")
    return InvariantCheck(
        name="source_immutability", passed=not violations, violations=violations
    )


def validate_output(
    source: dict[str, Any],
    output: dict[str, Any],
    *,
    removed: Iterable[Any] = (),
    source_after: dict[str, Any] | None = None,
    options: Any = None,
) -> InvariantReport:
    """Run every hard invariant check against a candidate output.

    ``options`` is an :class:`refolio.core.run_config.InvariantOptions`;
    disabled checks are reported as ``skipped`` (source immutability is
    transaction-enforced and never skippable).
    """
    check_refs = options is None or options.check_refs
    check_tree = options is None or options.check_tree
    check_geometry = options is None or options.check_geometry
    check_image_uris = options is None or options.check_image_uris

    def skipped(name: str) -> InvariantCheck:
        return InvariantCheck(name=name, passed=True, skipped=True)

    checks = [
        check_ref_integrity(output) if check_refs else skipped("ref_integrity"),
        check_tree_acyclic(output) if check_tree else skipped("tree_acyclic"),
        (
            check_geometry_fidelity(source, output, removed)
            if check_geometry
            else skipped("geometry_fidelity")
        ),
        (
            check_image_uri_fidelity(source, output, removed)
            if check_image_uris
            else skipped("image_uri_fidelity")
        ),
    ]
    if source_after is not None:
        checks.append(check_source_immutability(source, source_after))
    return InvariantReport(checks=checks)


# Re-exported so strategy/eval code can reason about furniture labels without
# importing page_ir internals.
__all__ = [
    "FURNITURE_LABELS",
    "InvariantCheck",
    "InvariantReport",
    "image_uris",
    "is_legal_image_uri",
    "prov_tuples",
    "validate_output",
]
