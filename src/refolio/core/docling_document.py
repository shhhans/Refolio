"""Raw DoclingDocument wrapper: validated node store over the JSON dict.

The raw dict is the single source of truth. :class:`NodeStore` indexes it for
fast, validated traversal and mutation:

- ``nodes``        self_ref -> node dict (shared references into ``doc``).
- ``parent_of``    node ref -> parent ref (``#/body``, ``#/furniture`` or a
                   node ref).
- ``children_of``  parent ref -> ordered child node refs.

Structural rules enforced at build time (these make the Readeva consumption
contract decodable and the encoder's job well-defined):

- ``schema_name == "DoclingDocument"`` and a ``body`` root exist.
- Exactly one page (single-page boundary); page info present.
- Only the four known item containers are populated (``texts``, ``tables``,
  ``pictures``, ``groups``); anything else is an explicit
  :class:`UnsupportedDocumentError`.
- Every node's ``self_ref`` matches ``#/<container>/<key>`` with the
  container it lives in, and keys are unique.
- Children are ``{"$ref": ...}`` wrappers (no inline nodes); every ref
  resolves; parent/children links agree in both directions (no orphans, no
  cycles).
"""

from __future__ import annotations

import copy
from typing import Any

from refolio.core.errors import (
    DoclingDecodeError,
    MissingPageInfoError,
    MultiPageDocumentError,
    UnsupportedDocumentError,
)
from refolio.core.refs import (
    ITEM_CONTAINERS,
    REF_KEY,
    ROOT_REFS,
    is_ref,
    node_ref,
    parse_node_ref,
)

SCHEMA_NAME = "DoclingDocument"

__all__ = [
    "ITEM_CONTAINERS",
    "REF_KEY",
    "ROOT_REFS",
    "SCHEMA_NAME",
    "SUPPORTED_TOP_KEYS",
    "UNSUPPORTED_CONTAINER_KEYS",
    "NodeStore",
    "make_furniture_root",
]

#: Containers a slice #1 document may populate.
SUPPORTED_TOP_KEYS = ("body", "furniture", *ITEM_CONTAINERS)
#: Known-but-unsupported containers: their presence must be explicit.
UNSUPPORTED_CONTAINER_KEYS = ("key_value_items", "form_items")


def make_furniture_root() -> dict[str, Any]:
    """Build an empty furniture root node (docling-compatible shape)."""
    return {
        "self_ref": "#/furniture",
        "children": [],
        "content_layer": "furniture",
        "name": "_root_",
        "label": "unspecified",
    }


class NodeStore:
    """Index over a raw single-page DoclingDocument dict (mutable)."""

    def __init__(self, doc: dict[str, Any]) -> None:
        self.doc = doc
        self.nodes: dict[str, dict[str, Any]] = {}
        self.parent_of: dict[str, str] = {}
        self.children_of: dict[str, list[str]] = {
            "#/body": [],
            "#/furniture": [],
        }
        self.containers: dict[str, list[dict[str, Any]]] = {}
        self._synthetic_counters: dict[str, int] = {}
        self._build()

    # ------------------------------------------------------------------
    # construction / validation
    # ------------------------------------------------------------------
    def _build(self) -> None:
        doc = self.doc
        if not isinstance(doc, dict):
            raise DoclingDecodeError("document must be a JSON object")
        if doc.get("schema_name") != SCHEMA_NAME:
            raise DoclingDecodeError(
                f"expected schema_name {SCHEMA_NAME!r}, got {doc.get('schema_name')!r}"
            )
        body = doc.get("body")
        if not isinstance(body, dict) or not isinstance(body.get("children"), list):
            raise DoclingDecodeError("document has no body tree")

        for key in UNSUPPORTED_CONTAINER_KEYS:
            if doc.get(key):
                raise UnsupportedDocumentError(
                    f"container {key!r} is outside the slice #1 boundary"
                )

        # page boundary
        pages = doc.get("pages")
        if not isinstance(pages, dict) or not pages:
            raise MissingPageInfoError("document carries no page information")
        if len(pages) > 1:
            raise MultiPageDocumentError(
                f"document has {len(pages)} pages; Refolio slice #1 is single-page only"
            )

        # containers
        for container in ITEM_CONTAINERS:
            value = doc.get(container, [])
            if not isinstance(value, list):
                raise DoclingDecodeError(f"container {container!r} must be a list")
            self.containers[container] = value
            for i, node in enumerate(value):
                if not isinstance(node, dict):
                    raise DoclingDecodeError(
                        f"{container}[{i}] is not an object (inline nodes unsupported)"
                    )
                ref = node.get("self_ref")
                if not isinstance(ref, str) or not is_ref(ref):
                    raise DoclingDecodeError(f"{container}[{i}] has no valid self_ref")
                kind, _key = parse_node_ref(ref)
                if kind != container:
                    raise DoclingDecodeError(
                        f"{container}[{i}] self_ref {ref!r} does not match its container"
                    )
                if ref in self.nodes:
                    raise DoclingDecodeError(f"duplicate node ref {ref!r}")
                self.nodes[ref] = node

        # trees: BFS from the roots, linking every reachable node's children
        # (two-way linkage, no orphans, no cycles).
        for root_ref, root_key in (("#/body", "body"), ("#/furniture", "furniture")):
            root = doc.get(root_key)
            if root_ref == "#/furniture" and not isinstance(root, dict):
                self.children_of["#/furniture"] = []
                continue  # furniture tree is optional
            if not isinstance(root, dict):
                raise DoclingDecodeError(f"root {root_key!r} must be an object")
            queue = [(root_ref, root, root_key)]
            while queue:
                parent_ref, parent_node, ctx = queue.pop(0)
                children = parent_node.get("children", [])
                if not isinstance(children, list):
                    raise DoclingDecodeError(f"{ctx}: 'children' must be a list")
                for i, wrapper in enumerate(children):
                    child_ref = self._link_child(
                        parent_ref, wrapper, context=f"{ctx}.children[{i}]"
                    )
                    declared = self._ref_of_wrapper(
                        self.nodes[child_ref].get("parent"), f"{child_ref}.parent"
                    )
                    if declared != parent_ref:
                        raise DoclingDecodeError(
                            f"node {child_ref!r} declares parent {declared!r} "
                            f"but is linked under {parent_ref!r}"
                        )
                    queue.append((child_ref, self.nodes[child_ref], child_ref))
        for ref in self.nodes:
            if ref not in self.parent_of:
                raise UnsupportedDocumentError(
                    f"node {ref!r} is not linked from any tree (orphan nodes unsupported)"
                )
        self._check_acyclic()

    def _ref_of_wrapper(self, wrapper: Any, context: str) -> str | None:
        if wrapper is None:
            return None
        if not isinstance(wrapper, dict) or REF_KEY not in wrapper:
            raise DoclingDecodeError(f"{context}: expected a $ref wrapper")
        ref = wrapper[REF_KEY]
        if not isinstance(ref, str) or not is_ref(ref):
            raise DoclingDecodeError(f"{context}: malformed ref {ref!r}")
        return ref

    def _link_child(self, parent_ref: str, wrapper: Any, context: str) -> str:
        child_ref = self._ref_of_wrapper(wrapper, context)
        if child_ref is None:
            raise DoclingDecodeError(f"{context}: empty ref")
        if child_ref in ROOT_REFS:
            raise DoclingDecodeError(f"{context}: tree links must point at nodes, not roots")
        siblings = self.children_of.setdefault(parent_ref, [])
        if child_ref in siblings:
            raise DoclingDecodeError(f"{context}: duplicate child {child_ref!r}")
        if child_ref not in self.nodes:
            raise DoclingDecodeError(f"{context}: ref {child_ref!r} does not resolve")
        if child_ref in self.parent_of:
            raise DoclingDecodeError(f"node {child_ref!r} linked from two parents")
        siblings.append(child_ref)
        self.parent_of[child_ref] = parent_ref
        return child_ref

    def _check_acyclic(self) -> None:
        state: dict[str, int] = {}

        def visit(ref: str) -> None:
            mark = state.get(ref, 0)
            if mark == 1:
                raise DoclingDecodeError(f"cycle detected through {ref!r}")
            if mark == 2:
                return
            state[ref] = 1
            for child in self.children_of.get(ref, []):
                visit(child)
            state[ref] = 2

        for root in ROOT_REFS:
            visit(root)

    # ------------------------------------------------------------------
    # queries
    # ------------------------------------------------------------------
    def node(self, ref: str) -> dict[str, Any]:
        """Resolve a node ref (roots ``#/body`` / ``#/furniture`` included)."""
        if ref in self.nodes:
            return self.nodes[ref]
        if ref == "#/body" and isinstance(self.doc.get("body"), dict):
            body: dict[str, Any] = self.doc["body"]
            return body
        if ref == "#/furniture" and isinstance(self.doc.get("furniture"), dict):
            furniture: dict[str, Any] = self.doc["furniture"]
            return furniture
        raise DoclingDecodeError(f"unknown node ref {ref!r}")

    def parent_ref(self, ref: str) -> str | None:
        return self.parent_of.get(ref)

    def children(self, parent_ref: str) -> list[str]:
        return list(self.children_of.get(parent_ref, []))

    def iter_subtree(self, ref: str) -> list[str]:
        """DFS pre-order node refs of the subtree rooted at ``ref``."""
        out: list[str] = [ref]
        for child in self.children_of.get(ref, []):
            out.extend(self.iter_subtree(child))
        return out

    def body_root_carrier(self, ref: str) -> str | None:
        """Climb from ``ref`` to the ``#/body`` child that carries it.

        Returns ``None`` when ``ref`` is not attached under the body root
        (furniture-resident or detached nodes).
        """
        current = ref
        while True:
            parent = self.parent_ref(current)
            if parent is None:
                return None
            if parent == "#/body":
                return current
            if parent == "#/furniture":
                return None
            current = parent

    def container_of(self, ref: str) -> str | None:
        try:
            kind, _key = parse_node_ref(ref)
        except ValueError:
            return None
        return kind if kind in self.containers else None

    def page_no(self) -> int:
        page_no: int = int(next(iter(self.doc["pages"].keys())))
        return page_no

    def page_size(self) -> tuple[float, float] | None:
        """Physical page ``(width, height)`` from ``pages[...].size``.

        ``None`` when the document carries no usable physical size metadata
        (consumers must stay conservative — never approximate the page
        extent from the observed content bounding box).
        """
        pages = self.doc.get("pages")
        if not isinstance(pages, dict) or not pages:
            return None
        info = next(iter(pages.values()), None)
        if not isinstance(info, dict):
            return None
        size = info.get("size")
        if not isinstance(size, dict):
            return None
        try:
            width = float(size["width"])
            height = float(size["height"])
        except (KeyError, TypeError, ValueError):
            return None
        if width <= 0 or height <= 0:
            return None
        return (width, height)

    # ------------------------------------------------------------------
    # mutation helpers (used by patch ops)
    # ------------------------------------------------------------------
    def new_synthetic_ref(self, container: str) -> str:
        """Allocate a unique synthetic ref inside ``container``.

        Synthetic refs are temporary identities for nodes created by patches
        (split/merge); the encoder re-indexes everything to numeric refs.
        """
        counter = self._synthetic_counters.get(container, 0)
        self._synthetic_counters[container] = counter + 1
        return node_ref(container, f"new-{counter}")

    def add_node(
        self, container: str, node: dict[str, Any], parent_ref: str, index: int | None = None
    ) -> str:
        """Append (or insert) ``node`` (already carrying a self_ref) to container+tree."""
        ref = node["self_ref"]
        if ref in self.nodes:
            raise DoclingDecodeError(f"node ref {ref!r} already exists")
        if container not in self.containers:
            raise DoclingDecodeError(f"unknown container {container!r}")
        self.containers[container].append(node)
        self.nodes[ref] = node
        self.attach(ref, parent_ref, index=index)
        new_ref: str = ref
        return new_ref

    def attach(self, ref: str, parent_ref: str, index: int | None = None) -> None:
        """Link ``ref`` under ``parent_ref`` (node must currently be detached)."""
        if ref in self.parent_of:
            raise DoclingDecodeError(f"node {ref!r} is already attached to {self.parent_of[ref]!r}")
        parent = self.node(parent_ref)
        wrappers = parent.setdefault("children", [])
        siblings = self.children_of.setdefault(parent_ref, [])
        wrapper = {REF_KEY: ref}
        if index is None:
            siblings.append(ref)
            wrappers.append(wrapper)
        else:
            siblings.insert(index, ref)
            wrappers.insert(index, wrapper)
        self.parent_of[ref] = parent_ref
        self.children_of.setdefault(ref, self.children_of.get(ref, []))
        node = self.node(ref)
        node["parent"] = {REF_KEY: parent_ref}

    def detach(self, ref: str) -> None:
        parent_ref = self.parent_of.pop(ref, None)
        if parent_ref is None:
            raise DoclingDecodeError(f"node {ref!r} is not attached")
        self.children_of[parent_ref].remove(ref)
        parent = self.node(parent_ref)
        parent["children"] = [
            w for w in parent.get("children", []) if w.get(REF_KEY) != ref
        ]

    def remove_node(self, ref: str) -> None:
        """Detach ``ref`` and drop it from its container array + index."""
        if self.children_of.get(ref):
            raise DoclingDecodeError(f"cannot remove {ref!r}: node still has children")
        self.detach(ref)
        node = self.nodes.pop(ref)
        self.children_of.pop(ref, None)
        container = self._container_list_of(node)
        container.remove(node)

    def set_children_order(self, parent_ref: str, refs: list[str]) -> None:
        """Replace ``parent_ref``'s child order with ``refs`` (same set)."""
        current = self.children_of.get(parent_ref, [])
        if sorted(refs) != sorted(current):
            raise DoclingDecodeError(
                f"children order for {parent_ref!r} must be a permutation of the current set"
            )
        self.children_of[parent_ref] = list(refs)
        parent = self.node(parent_ref)
        by_ref = {w.get(REF_KEY): w for w in parent.get("children", [])}
        parent["children"] = [by_ref[ref] for ref in refs]

    def ensure_furniture_root(self) -> str:
        """Guarantee a furniture tree exists; return its root ref."""
        root = self.doc.get("furniture")
        if isinstance(root, dict):
            self.children_of.setdefault("#/furniture", [])
            return "#/furniture"
        root = make_furniture_root()
        self.doc["furniture"] = root
        self.children_of["#/furniture"] = []
        return "#/furniture"

    # ------------------------------------------------------------------
    def _container_list_of(self, node: dict[str, Any]) -> list[dict[str, Any]]:
        for _container, nodes in self.containers.items():
            if node in nodes:
                return nodes
        raise DoclingDecodeError("node is not registered in any container")

    def snapshot(self) -> dict[str, Any]:
        """Deep copy of the raw document (for immutability checks)."""
        return copy.deepcopy(self.doc)
