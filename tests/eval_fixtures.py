"""Synthetic fixture builders for the eval-layer tests.

Zero external path dependencies: everything is built from small in-code
DoclingDocument / reference-tree dicts shaped like the staged-verification
archive (r8 style), materialized into pytest tmp dirs.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from refolio.core.docling_codec import decode_page
from refolio.core.page_ir import ImagePayload, PageIR
from refolio.eval.dataset import EvalCaseSpec, write_dataset

PAGE_SIZE = {"size": {"width": 540.0, "height": 780.0}, "page_no": 1}


def make_text_node(
    ref: str,
    text: str,
    label: str = "text",
    *,
    parent: str = "#/body",
    content_layer: str = "body",
    level: int | None = None,
    enumerated: bool | None = None,
    marker: str | None = None,
) -> dict[str, Any]:
    node: dict[str, Any] = {
        "self_ref": ref,
        "parent": {"$ref": parent},
        "children": [],
        "content_layer": content_layer,
        "label": label,
        "prov": [
            {
                "page_no": 1,
                "bbox": {
                    "l": 40.0,
                    "t": 700.0,
                    "r": 300.0,
                    "b": 690.0,
                    "coord_origin": "BOTTOMLEFT",
                },
                "charspan": [0, len(text)],
            }
        ],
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


def make_source_document() -> dict[str, Any]:
    """A small defective parser output: split texts, junk body paragraphs,
    a footer stuck in the body, one list."""
    doc: dict[str, Any] = {
        "schema_name": "DoclingDocument",
        "version": "1.10.0",
        "name": "synthetic-page",
        "origin": {"mimetype": "application/pdf", "binary_hash": 1, "filename": "page-0001.pdf"},
        "furniture": {
            "self_ref": "#/furniture",
            "children": [],
            "content_layer": "furniture",
            "name": "_root_",
            "label": "unspecified",
        },
        "body": {
            "self_ref": "#/body",
            "children": [
                {"$ref": "#/texts/0"},
                {"$ref": "#/pictures/0"},
                {"$ref": "#/groups/0"},
                {"$ref": "#/texts/5"},
                {"$ref": "#/texts/6"},
            ],
            "content_layer": "body",
            "name": "_root_",
            "label": "unspecified",
        },
        "texts": [
            make_text_node("#/texts/0", "Fleet Menu", label="section_header", level=1),
            # split fragments that gold merges
            make_text_node("#/texts/1", "Orange juice with", parent="#/pictures/0"),
            make_text_node("#/texts/2", "ice cubes", parent="#/pictures/0"),
            make_text_node(
                "#/texts/3",
                "Pour the orange juice into the glass",
                label="list_item",
                parent="#/groups/0",
                enumerated=True,
                marker="1.",
            ),
            make_text_node(
                "#/texts/4",
                "Add two fresh ice cubes to the glass",
                label="list_item",
                parent="#/groups/0",
                enumerated=True,
                marker="2.",
            ),
            # junk hamburger-menu artifacts that gold moves to furniture
            make_text_node("#/texts/5", "Hamburger Menu Icon"),
            make_text_node("#/texts/6", "Page 1", label="page_footer", content_layer="furniture"),
        ],
        "tables": [],
        "pictures": [
            {
                "self_ref": "#/pictures/0",
                "parent": {"$ref": "#/body"},
                "children": [
                    {"$ref": "#/texts/1"},
                    {"$ref": "#/texts/2"},
                ],
                "content_layer": "body",
                "label": "picture",
                "prov": [
                    {
                        "page_no": 1,
                        "bbox": {
                            "l": 40.0,
                            "t": 500.0,
                            "r": 300.0,
                            "b": 400.0,
                            "coord_origin": "BOTTOMLEFT",
                        },
                    }
                ],
                "captions": [],
                "image": None,
            }
        ],
        "groups": [
            {
                "self_ref": "#/groups/0",
                "parent": {"$ref": "#/body"},
                "children": [{"$ref": "#/texts/3"}, {"$ref": "#/texts/4"}],
                "content_layer": "body",
                "name": "list",
                "label": "list",
            }
        ],
        "key_value_items": [],
        "form_items": [],
        "pages": {"1": PAGE_SIZE},
    }
    return doc


def make_reference_tree() -> dict[str, Any]:
    """r8-style human reference tree for :func:`make_source_document`."""
    return {
        "id": "root",
        "type": "page",
        "parent": None,
        "children": [
            {
                "id": "root.0",
                "type": "body",
                "parent": "root",
                "children": [
                    {
                        "id": "root.0.0",
                        "type": "title",
                        "parent": "root.0",
                        "children": [],
                        "text": "Fleet Menu",
                        "source_refs": [
                            {
                                "block_id": "p0001-b0001",
                                "parser_item_id": "p1::#/texts/0",
                                "docling_label": "section_header",
                            }
                        ],
                        "grounding_status": "source_refs_present",
                        "review_status": "confirmed",
                    },
                    {
                        "id": "root.0.1",
                        "type": "section_header",
                        "parent": "root.0",
                        "children": [
                            {
                                "id": "root.0.1.0",
                                "type": "picture",
                                "parent": "root.0.1",
                                "children": [
                                    {
                                        "id": "root.0.1.0.0",
                                        "type": "text",
                                        "parent": "root.0.1.0",
                                        "children": [],
                                        "text": "Orange juice with ice cubes",
                                        "source_refs": [
                                            {
                                                "block_id": "p0001-b0002",
                                                "parser_item_id": "p1::#/texts/1",
                                                "docling_label": "text",
                                            },
                                            {
                                                "block_id": "p0001-b0003",
                                                "parser_item_id": "p1::#/texts/2",
                                                "docling_label": "text",
                                            },
                                        ],
                                        "grounding_status": "source_refs_present",
                                        "review_status": "confirmed",
                                    },
                                    {
                                        "id": "root.0.1.0.1",
                                        "type": "marker",
                                        "parent": "root.0.1.0",
                                        "children": [],
                                        "text": "1",
                                        "source_refs": [
                                            {
                                                "block_id": "p0001-b0004",
                                                "parser_item_id": "p1::#/texts/1",
                                                "docling_label": "text",
                                            }
                                        ],
                                        "grounding_status": "source_refs_present",
                                        "review_status": "confirmed",
                                    },
                                ],
                                "source_refs": [
                                    {
                                        "block_id": "p0001-b0009",
                                        "parser_item_id": "p1::#/pictures/0",
                                        "docling_label": "picture",
                                    }
                                ],
                                "grounding_status": "source_refs_present",
                                "review_status": "confirmed",
                            }
                        ],
                        "text": "Cold Drinks",
                        "source_refs": [
                            {
                                "block_id": "p0001-b0010",
                                "parser_item_id": "p1::#/texts/1",
                                "docling_label": "text",
                            }
                        ],
                        "grounding_status": "source_refs_present",
                        "review_status": "confirmed",
                    },
                    {
                        "id": "root.0.2",
                        "type": "list",
                        "parent": "root.0",
                        "children": [
                            {
                                "id": "root.0.2.0",
                                "type": "list_item",
                                "parent": "root.0.2",
                                "children": [],
                                "text": "Pour the orange juice into the glass",
                                "source_refs": [
                                    {
                                        "block_id": "p0001-b0005",
                                        "parser_item_id": "p1::#/texts/3",
                                        "docling_label": "list_item",
                                    }
                                ],
                                "grounding_status": "source_refs_present",
                                "review_status": "confirmed",
                            },
                            {
                                "id": "root.0.2.1",
                                "type": "list_item",
                                "parent": "root.0.2",
                                "children": [],
                                "text": "Add two fresh ice cubes to the glass",
                                "source_refs": [
                                    {
                                        "block_id": "p0001-b0006",
                                        "parser_item_id": "p1::#/texts/4",
                                        "docling_label": "list_item",
                                    }
                                ],
                                "grounding_status": "source_refs_present",
                                "review_status": "confirmed",
                            },
                        ],
                        "source_refs": [
                            {
                                "block_id": "p0001-b0007",
                                "parser_item_id": "p1::#/groups/0",
                                "docling_label": "list",
                            }
                        ],
                        "grounding_status": "source_refs_present",
                        "review_status": "confirmed",
                    },
                ],
                "source_refs": [],
                "grounding_status": "structural_only",
                "review_status": "confirmed",
            },
            {
                "id": "root.1",
                "type": "furniture",
                "parent": "root",
                "children": [
                    {
                        "id": "root.1.0",
                        "type": "page_footer",
                        "parent": "root.1",
                        "children": [],
                        "text": "Page 1",
                        "source_refs": [
                            {
                                "block_id": "p0001-b0008",
                                "parser_item_id": "p1::#/texts/6",
                                "docling_label": "page_footer",
                            }
                        ],
                        "grounding_status": "source_refs_present",
                        "review_status": "confirmed",
                    },
                    {
                        "id": "root.1.1",
                        "type": "list",
                        "parent": "root.1",
                        "children": [],
                        "text": "",
                        "source_refs": [
                            {
                                "block_id": "p0001-b0011",
                                "parser_item_id": "p1::#/texts/5",
                                "docling_label": "text",
                            }
                        ],
                        "grounding_status": "source_refs_present",
                        "review_status": "confirmed",
                    },
                ],
                "text": "FURNITURE",
                "source_refs": [],
                "grounding_status": "structural_only",
                "review_status": "confirmed",
            },
        ],
    }


def make_archive(tmp_path: Path, *, pages: tuple[int, ...] = (1,), legacy: bool = False) -> Path:
    """Materialize a synthetic r8-style staged-verification archive."""
    for page in pages:
        parser_id = "11111111-2222-3333-4444-555555555555"
        page_dir = (
            tmp_path
            / "tests/fixtures/document_repair_sources"
            / parser_id
            / f"page-{page:04d}"
            / "docling"
            / "raw"
        )
        page_dir.mkdir(parents=True, exist_ok=True)
        doc = make_source_document()
        if legacy:
            doc["vlm_calls"] = [{"prompt": "x", "latency_ms": 1.0}]
            doc["operations_allowed"] = ["split", "merge"]
            doc["visual_enrichment"] = {"descriptions": ["ignored"]}
        (page_dir / "docling-document.json").write_text(
            json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        ref_dir = tmp_path / "data/annotations/r8/reference"
        ref_dir.mkdir(parents=True, exist_ok=True)
        tree = make_reference_tree()
        for node in _iter_tree(tree):
            item = node.get("source_refs") or []
            for ref in item:
                if isinstance(ref, dict) and "parser_item_id" in ref:
                    ref["parser_item_id"] = ref["parser_item_id"].replace("p1::", f"p{page}::")
        (ref_dir / f"p{page:03d}.json").write_text(
            json.dumps(tree, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return tmp_path


def _iter_tree(node: dict[str, Any]) -> Iterator[dict[str, Any]]:
    yield node
    for child in node.get("children") or []:
        if isinstance(child, dict):
            yield from _iter_tree(child)


def make_eval_dataset(
    tmp_path: Path,
    *,
    case_id: str = "case-1",
    is_clean_page: bool = False,
) -> Path:
    """Materialize a standard eval dataset (source + gold PageIR + manifest)."""
    source = make_source_document()
    dataset_root = tmp_path / "dataset"
    if is_clean_page:
        cases: list[tuple[EvalCaseSpec, dict[str, Any], PageIR]] = [
            (
                EvalCaseSpec(
                    case_id=case_id,
                    is_clean_page=True,
                    source_sha256="",
                    notes="synthetic clean page",
                ),
                source,
                decode_page(source),
            )
        ]
    else:
        cases = [
            (
                EvalCaseSpec(
                    case_id=case_id,
                    is_clean_page=False,
                    source_sha256="",
                    notes="synthetic defect page",
                ),
                source,
                _defect_gold_page_ir(),
            )
        ]
    write_dataset(dataset_root, split="bootstrap", cases=cases)
    return dataset_root


def _defect_gold_page_ir() -> PageIR:
    """Gold view of the synthetic page: merged fragments, junk as furniture."""
    from refolio.core.page_ir import (
        BBox,
        FurniturePayload,
        HeadingPayload,
        IRBlock,
        ListItem,
        ListPayload,
        ParagraphPayload,
        ProvEntry,
    )

    def prov(ref: str) -> list[ProvEntry]:
        return [
            ProvEntry(
                bbox=BBox(l=40.0, t=700.0, r=300.0, b=690.0),
                coord_origin="BOTTOMLEFT",
                page_no=1,
                source_refs=[ref],
            )
        ]

    blocks = [
        IRBlock(
            id="t0",
            kind="heading",
            order=0,
            payload=HeadingPayload(text="Fleet Menu", level=1),
            provenance=prov("#/texts/0"),
        ),
        IRBlock(
            id="t1#0",
            kind="paragraph",
            order=1,
            payload=ParagraphPayload(text="Cold Drinks"),
            provenance=prov("#/texts/1"),
        ),
        IRBlock(
            id="p0",
            kind="image",
            order=2,
            payload=_image_payload(),
            provenance=prov("#/pictures/0"),
        ),
        IRBlock(
            id="t1#1",
            kind="paragraph",
            order=3,
            payload=ParagraphPayload(text="Orange juice with ice cubes"),
            provenance=prov("#/texts/1"),
        ),
        IRBlock(
            id="g0",
            kind="list",
            order=4,
            payload=ListPayload(
                items=[
                    ListItem(
                        text="Pour the orange juice into the glass",
                        level=0,
                        ordered=False,
                        item_ref="#/texts/3",
                    ),
                    ListItem(
                        text="Add two fresh ice cubes to the glass",
                        level=0,
                        ordered=False,
                        item_ref="#/texts/4",
                    ),
                ],
                ordered=False,
                item_refs=["#/texts/3", "#/texts/4"],
            ),
            provenance=prov("#/texts/3"),
        ),
        IRBlock(
            id="t6",
            kind="furniture",
            furniture_order=0,
            payload=FurniturePayload(text="Page 1", sub_role="page_footer"),
            provenance=prov("#/texts/6"),
        ),
        IRBlock(
            id="t5",
            kind="furniture",
            furniture_order=1,
            payload=FurniturePayload(text="Hamburger Menu Icon", sub_role="text"),
            provenance=prov("#/texts/5"),
        ),
    ]
    return PageIR(page_no=1, blocks=blocks)


def _image_payload() -> ImagePayload:
    return ImagePayload()
