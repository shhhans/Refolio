"""Synthetic single-page DoclingDocument builders for strategy-layer tests.

Zero external files: every document is built from in-code dicts with
explicit bounding boxes so geometry-driven strategies are fully
deterministic under test.
"""

from __future__ import annotations

from typing import Any

DEFAULT_PAGE_SIZE = {"size": {"width": 540.0, "height": 780.0}, "page_no": 1}


def make_node(
    ref: str,
    text: str,
    *,
    label: str = "text",
    parent: str = "#/body",
    content_layer: str = "body",
    bbox: tuple[float, float, float, float] = (40.0, 700.0, 300.0, 690.0),
    coord_origin: str | None = "BOTTOMLEFT",
    level: int | None = None,
    enumerated: bool | None = None,
    marker: str | None = None,
) -> dict[str, Any]:
    """One Docling text node with explicit provenance."""
    x_left, y_top, x_right, y_bottom = bbox
    prov_bbox: dict[str, Any] = {"l": x_left, "t": y_top, "r": x_right, "b": y_bottom}
    if coord_origin is not None:
        prov_bbox["coord_origin"] = coord_origin
    node: dict[str, Any] = {
        "self_ref": ref,
        "parent": {"$ref": parent},
        "children": [],
        "content_layer": content_layer,
        "label": label,
        "prov": [{"page_no": 1, "bbox": prov_bbox, "charspan": [0, len(text)]}],
        "orig": text,
        "text": text,
    }
    if level is not None:
        node["level"] = level
    if enumerated is not None:
        node["enumerated"] = enumerated
    if marker is not None:
        node["marker"] = marker
    return node


def build_document(
    body_nodes: list[dict[str, Any]],
    *,
    furniture_nodes: list[dict[str, Any]] | None = None,
    page_size: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A minimal single-page DoclingDocument whose body root lists ``body_nodes``.

    All nodes must be direct ``#/body`` (resp. ``#/furniture``) children so
    they are top-level reorderable blocks.
    """
    doc: dict[str, Any] = {
        "schema_name": "DoclingDocument",
        "version": "1.10.0",
        "name": "strategy-test-page",
        "origin": {"mimetype": "application/pdf", "binary_hash": 1, "filename": "test.pdf"},
        "body": {
            "self_ref": "#/body",
            "children": [{"$ref": node["self_ref"]} for node in body_nodes],
            "content_layer": "body",
            "name": "_root_",
            "label": "unspecified",
        },
        "furniture": {
            "self_ref": "#/furniture",
            "children": [{"$ref": node["self_ref"]} for node in furniture_nodes or []],
            "content_layer": "furniture",
            "name": "_root_",
            "label": "unspecified",
        },
        "texts": [n for n in [*body_nodes, *(furniture_nodes or [])] if _is_text(n)],
        "tables": [],
        "pictures": [],
        "groups": [],
        "pages": {"1": page_size or DEFAULT_PAGE_SIZE},
    }
    return doc


def _is_text(node: dict[str, Any]) -> bool:
    return node["self_ref"].startswith("#/texts/")


def run_rule_baseline(doc: dict[str, Any], params: dict[str, Any] | None = None) -> list[Any]:
    """Decode + run the rule baseline; returns the proposed patch list."""
    from refolio.core.audit import ModelTelemetry
    from refolio.core.docling_codec import decode_page
    from refolio.core.run_config import RunConfig, StrategySpec
    from refolio.strategy.base import StrategyContext
    from refolio.strategy.rule_baseline import RuleBaselineStrategy

    context = StrategyContext(
        page_ir=decode_page(doc),
        run_config=RunConfig(
            strategy=StrategySpec(name="rule_baseline", params=dict(params or {}))
        ),
        telemetry=ModelTelemetry(),
    )
    return list(RuleBaselineStrategy().propose_patches(context))
