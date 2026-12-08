"""Refolio: document parse repair agent and evaluation harness.

Refolio repairs the *structure* of parsed documents (block roles, reading
order, furniture membership, table/list geometry) on top of a PageIR decoded
from a DoclingDocument, under hard invariants and full auditability.

Package layout (four layers, one-way dependency direction):

- ``refolio.core``     fixed foundation: PageIR, codec, patches, transactions,
                       invariants, RunConfig, AuditRecord.
- ``refolio.strategy`` pluggable repair strategies (LLM-free in this slice).
- ``refolio.eval``     read-only judge layer (evaluation harness).
- ``refolio.service``  docling-serve compatible HTTP facade + CLI.

Dependency rule (enforced by tests): ``core`` and ``strategy`` never import
``eval``; ``eval`` may import ``core``.
"""

from refolio.version import __version__

__all__ = ["__version__"]
