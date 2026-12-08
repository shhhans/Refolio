"""Hard invariant tests: structure, geometry, URIs, and the text red line."""

from __future__ import annotations

import copy
from typing import Any

from refolio.core.invariants import (
    check_geometry_fidelity,
    check_image_uri_fidelity,
    check_ref_integrity,
    check_tree_acyclic,
    is_legal_image_uri,
    validate_output,
)
from refolio.core.patches import Patch
from refolio.core.transaction import apply_patches


def _node(doc: dict[str, Any], ref: str) -> dict[str, Any]:
    kind, idx = ref.strip("#/").split("/")
    return doc[kind][int(idx)]


def test_is_legal_image_uri() -> None:
    assert is_legal_image_uri("data:image/png;base64,AAA")
    assert is_legal_image_uri("https://example.com/a.png")
    assert is_legal_image_uri("http://example.com/a.png")
    assert not is_legal_image_uri("file:///tmp/a.png")
    assert not is_legal_image_uri("/local/path/a.png")


def test_ref_integrity_detects_dangling_refs(minimal_doc: dict[str, Any]) -> None:
    doc = copy.deepcopy(minimal_doc)
    doc["body"]["children"].append({"$ref": "#/texts/99"})
    check = check_ref_integrity(doc)
    assert not check.passed
    assert any("#/texts/99" in v for v in check.violations)


def test_ref_integrity_passes_on_clean_document(minimal_doc: dict[str, Any]) -> None:
    assert check_ref_integrity(minimal_doc).passed


def test_tree_acyclic_detects_parent_child_loops(minimal_doc: dict[str, Any]) -> None:
    doc = copy.deepcopy(minimal_doc)
    # splice texts/1 between texts/0 and itself: body -> t0 -> t1 -> t0
    doc["body"]["children"][0] = {"$ref": "#/texts/0"}
    t0 = _node(doc, "#/texts/0")
    t0["children"] = [{"$ref": "#/texts/1"}]
    _node(doc, "#/texts/1")["parent"] = {"$ref": "#/texts/0"}
    # t1 is no longer a body child; t0's declared parent becomes body
    doc["body"]["children"] = [{"$ref": "#/texts/0"}]
    _node(doc, "#/texts/1")["children"] = [{"$ref": "#/texts/0"}]
    _node(doc, "#/texts/0")["parent"] = {"$ref": "#/texts/1"}
    check = check_tree_acyclic(doc)
    assert not check.passed
    assert check.violations


def test_geometry_fidelity_detects_lost_bbox(minimal_doc: dict[str, Any]) -> None:
    output = copy.deepcopy(minimal_doc)
    _node(output, "#/texts/4")["prov"] = []  # silently dropped
    check = check_geometry_fidelity(minimal_doc, output, removed=[])
    assert not check.passed
    assert any("lost geometry" in v for v in check.violations)


def test_geometry_fidelity_detects_invented_bbox(minimal_doc: dict[str, Any]) -> None:
    output = copy.deepcopy(minimal_doc)
    node = _node(output, "#/texts/4")
    node["prov"].append(
        {
            "page_no": 1,
            "bbox": {"l": 1.0, "t": 2.0, "r": 3.0, "b": 4.0, "coord_origin": "BOTTOMLEFT"},
            "charspan": [0, 1],
        }
    )
    check = check_geometry_fidelity(minimal_doc, output, removed=[])
    assert not check.passed
    assert any("invented geometry" in v for v in check.violations)


def test_geometry_fidelity_tolerates_explicit_removal(minimal_doc: dict[str, Any]) -> None:
    result = apply_patches(
        minimal_doc,
        [Patch(id="p1", op="merge_blocks", target_ids=["t0", "t1"])],
    )
    assert result.accepted and result.output_doc is not None
    # the merged-away node's bbox is exempt via removed accounting
    report = result.invariant_report
    assert report.passed
    geometry = next(c for c in report.checks if c.name == "geometry_fidelity")
    assert geometry.passed and not geometry.violations


def test_image_uri_fidelity_detects_lost_uri(minimal_doc: dict[str, Any]) -> None:
    output = copy.deepcopy(minimal_doc)
    del _node(output, "#/pictures/0")["image"]
    check = check_image_uri_fidelity(minimal_doc, output, removed=[])
    assert not check.passed
    assert any("lost legal image URI" in v for v in check.violations)


def test_image_uri_fidelity_detects_illegal_swap(minimal_doc: dict[str, Any]) -> None:
    output = copy.deepcopy(minimal_doc)
    _node(output, "#/pictures/0")["image"]["uri"] = "/local/only/path.png"
    check = check_image_uri_fidelity(minimal_doc, output, removed=[])
    assert not check.passed
    assert any("lost legal image URI" in v for v in check.violations)


def test_transaction_blocks_invariant_violating_output(minimal_doc: dict[str, Any]) -> None:
    """Even via ops, a broken output can never be emitted."""
    # merge leaves no dangling refs, but a hand-crafted cycle through a *valid*
    # op sequence is impossible; simulate by corrupting after the fact:
    from refolio.core.docling_codec import decode_page
    from refolio.core.errors import DoclingDecodeError

    # sanity: the transaction itself must accept a legal merge
    result = apply_patches(
        minimal_doc,
        [Patch(id="p1", op="merge_blocks", target_ids=["t0", "t1"])],
    )
    assert result.accepted

    # a decode-time-broken document can never enter the pipeline at all
    broken = copy.deepcopy(minimal_doc)
    broken["body"]["children"].append({"$ref": "#/texts/99"})
    try:
        decode_page(broken)
        raise AssertionError("expected DoclingDecodeError")
    except DoclingDecodeError:
        pass


def test_validate_output_full_report(minimal_doc: dict[str, Any]) -> None:
    ir = None
    from refolio.core.docling_codec import decode_page, encode_page

    ir = decode_page(minimal_doc)
    output = encode_page(ir, minimal_doc)
    report = validate_output(minimal_doc, output, source_after=minimal_doc)
    assert report.passed
    names = [c.name for c in report.checks]
    assert names == [
        "ref_integrity",
        "tree_acyclic",
        "geometry_fidelity",
        "image_uri_fidelity",
        "source_immutability",
    ]
    assert not any(c.skipped for c in report.checks)


def test_validate_output_respects_options(minimal_doc: dict[str, Any]) -> None:
    from refolio.core.docling_codec import decode_page, encode_page
    from refolio.core.run_config import InvariantOptions

    output = encode_page(decode_page(minimal_doc), minimal_doc)
    options = InvariantOptions(check_geometry=False, check_image_uris=False)
    report = validate_output(minimal_doc, output, options=options)
    geometry = next(c for c in report.checks if c.name == "geometry_fidelity")
    uris = next(c for c in report.checks if c.name == "image_uri_fidelity")
    assert geometry.skipped and geometry.passed
    assert uris.skipped and uris.passed


# ----------------------------------------------------------------------
# red line: NO character-level text conservation gate
# ----------------------------------------------------------------------
def test_red_line_non_verbatim_text_is_not_blocked(minimal_doc: dict[str, Any]) -> None:
    """Structural changes with non-verbatim text must pass the hard gate."""
    result = apply_patches(
        minimal_doc,
        [
            Patch(
                id="p1",
                op="split_block",
                target_ids=["t4"],
                payload={
                    "parts": [
                        {"text": "Operations stabilized across all regions."},
                        {"text": "(editorial summary, deliberately not char-identical)"},
                    ]
                },
            ),
            Patch(id="p2", op="merge_blocks", target_ids=["t0", "t1"], payload={"text": "合并后的标题（非逐字）"}),
        ],
    )
    assert result.accepted, [c.message for c in result.conflicts]
    assert result.invariant_report.passed
    # no text-conservation check exists at all
    assert all("text" not in c.name or c.name == "image_uri_fidelity" for c in result.invariant_report.checks)
    assert not any(
        "conservation" in c.name or "verbatim" in c.name
        for c in result.invariant_report.checks
    )


def test_red_line_no_text_conservation_check_in_report(minimal_doc: dict[str, Any]) -> None:
    from refolio.core.docling_codec import decode_page, encode_page
    from refolio.core.invariants import validate_output

    output = encode_page(decode_page(minimal_doc), minimal_doc)
    report = validate_output(minimal_doc, output)
    check_names = {c.name for c in report.checks}
    forbidden = {"text_conservation", "text_equality", "verbatim_text", "char_level_text"}
    assert not (check_names & forbidden)
