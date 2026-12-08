"""Semantic patch model for structural document repair.

Slice #1 patches repair *structure only* — they never rewrite reader text
except where a structural operation inherently redefines block boundaries
(``split_block`` carries the part texts; ``merge_blocks`` carries the merged
text). Visual enrichment is out of scope.

A patch is a small serializable instruction: ``op`` + ``target_ids`` +
op-specific ``payload``. Payloads are validated by the op implementations at
application time (patches arrive from untrusted strategy output, so precise
conflict reporting at the transaction layer matters more than schema
gymnastics here).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

PatchOp = Literal[
    "change_role",
    "set_furniture",
    "reorder",
    "split_block",
    "merge_blocks",
    "update_list_hierarchy",
    "reorganize_table",
    "bind_caption",
    "unbind_caption",
]

PATCH_OPS: tuple[PatchOp, ...] = (
    "change_role",
    "set_furniture",
    "reorder",
    "split_block",
    "merge_blocks",
    "update_list_hierarchy",
    "reorganize_table",
    "bind_caption",
    "unbind_caption",
)


class Patch(BaseModel):
    """One semantic structural repair instruction."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    op: PatchOp
    #: Primary target block ids (semantics per op; usually exactly one).
    target_ids: list[str] = Field(default_factory=list)
    #: Op-specific payload; validated by the op implementation.
    payload: dict[
        str, bool | int | float | str | list[Any] | dict[str, Any] | None
    ] = Field(default_factory=dict)

    def describe(self) -> str:
        targets = ",".join(self.target_ids) or "-"
        return f"{self.id}[{self.op} -> {targets}]"
