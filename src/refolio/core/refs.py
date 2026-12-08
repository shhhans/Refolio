"""DoclingDocument JSON pointer (``$ref``) utilities.

Refs look like ``#/texts/0``, ``#/body``, ``#/furniture`` or
``#/tables/0/data/table_cells/3``. The *head* of a ref is the node identity
(``#/texts/0``); the remainder is a path inside that node's payload.

The encoder re-indexes arrays, so every ref must be rewritten through a
``refmap``; :func:`rewrite_refs_in` does this generically and in place.
"""

from __future__ import annotations

from typing import Any

REF_PREFIX = "#/"
REF_KEY = "$ref"

#: Top-level node containers the codec understands (Readeva consumption set).
ITEM_CONTAINERS: tuple[str, ...] = ("texts", "tables", "pictures", "groups")

#: Tree root pseudo-nodes.
ROOT_REFS: tuple[str, ...] = ("#/body", "#/furniture")


def is_ref(value: Any) -> bool:
    """True when ``value`` is a ref string like ``#/texts/0``."""
    return isinstance(value, str) and value.startswith(REF_PREFIX)


def ref_head(ref: str) -> str:
    """Return the node-identity head of a ref, e.g. ``#/tables/0``.

    For ``#/tables/0/data/table_cells/3`` the head is ``#/tables/0``; the tail
    (``/data/table_cells/3``) addresses a payload slot inside that node. Root
    refs (``#/body``, ``#/furniture``) are their own head.
    """
    parts = ref[len(REF_PREFIX) :].split("/")
    if len(parts) == 1:
        if parts[0] not in ("body", "furniture"):
            msg = f"malformed ref {ref!r}: expected '#/<container>/<index>'"
            raise ValueError(msg)
        return ref
    if len(parts) < 2:
        msg = f"malformed ref {ref!r}: expected '#/<container>/<index>'"
        raise ValueError(msg)
    return REF_PREFIX + "/".join(parts[:2])


def ref_tail(ref: str) -> str:
    """Return the payload path after the ref head (empty string if none)."""
    head = ref_head(ref)
    return ref[len(head) :]


def parse_node_ref(ref: str) -> tuple[str, str]:
    """Split a ref head into ``(container, key)``.

    ``#/texts/4`` -> ``("texts", "4")``. Raises ``ValueError`` on malformed
    refs (including bare root refs like ``#/body``).
    """
    parts = ref[len(REF_PREFIX) :].split("/")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        msg = f"malformed node ref {ref!r}: expected '#/<container>/<index>'"
        raise ValueError(msg)
    return parts[0], parts[1]


def node_ref(container: str, key: str | int) -> str:
    """Build a node ref from a container and key."""
    return f"{REF_PREFIX}{container}/{key}"


def _rewrite_ref_string(value: str, refmap: dict[str, str]) -> str:
    """Remap the head of one ref string; return it unchanged when unmapped."""
    head = ref_head(value)
    mapped = refmap.get(head)
    if mapped is None:
        return value
    return mapped + value[len(head) :]


def rewrite_refs_in(obj: Any, refmap: dict[str, str]) -> bool:
    """Rewrite every ref string inside ``obj`` through ``refmap`` (in place).

    Only the ref *head* is remapped; a tail such as ``/data/table_cells/3``
    is preserved. Values that are not refs (or heads not in ``refmap``) are
    left untouched. A ``{"$ref": ...}`` wrapper is rewritten as a unit and
    never re-entered, so no ref can be rewritten twice.

    Returns True when at least one ref was rewritten.
    """
    changed = False
    if isinstance(obj, dict):
        ref_value = obj.get(REF_KEY)
        if isinstance(ref_value, str) and is_ref(ref_value):
            rewritten = _rewrite_ref_string(ref_value, refmap)
            if rewritten != ref_value:
                obj[REF_KEY] = rewritten
                changed = True
            return changed  # a $ref wrapper is atomic; do not re-enter
        for key, value in obj.items():
            if isinstance(value, str) and is_ref(value):
                rewritten = _rewrite_ref_string(value, refmap)
                if rewritten != value:
                    obj[key] = rewritten
                    changed = True
            elif isinstance(value, (dict, list)):
                changed = rewrite_refs_in(value, refmap) or changed
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            if isinstance(value, str) and is_ref(value):
                head = ref_head(value)
                mapped = refmap.get(head)
                if mapped is not None:
                    obj[i] = mapped + value[len(head) :]
                    changed = True
            elif isinstance(value, (dict, list)):
                changed = rewrite_refs_in(value, refmap) or changed
    return changed
