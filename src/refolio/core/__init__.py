"""Fixed foundation layer: PageIR, codec, patches, invariants, config, audit.

Nothing in ``refolio.core`` (or ``refolio.strategy``) may import
``refolio.eval`` — the read-only judge layer sits strictly above the core
and the experiment surface (enforced by a dedicated unit test).
"""

from refolio.core.audit import AuditRecord, Conflict, ModelTelemetry, PatchOutcome
from refolio.core.docling_codec import decode_page, encode_page
from refolio.core.docling_document import NodeStore
from refolio.core.errors import (
    BatchRejectedError,
    CodecError,
    DoclingDecodeError,
    MissingPageInfoError,
    MultiPageDocumentError,
    PatchConflictError,
    RefolioError,
    StalePageIRError,
    UnsupportedDocumentError,
)
from refolio.core.hashing import canonical_json, sha256_of_json
from refolio.core.invariants import InvariantCheck, InvariantReport, validate_output
from refolio.core.page_ir import IRBlock, PageIR
from refolio.core.patches import PATCH_OPS, Patch
from refolio.core.run_config import (
    CONFIG_VERSION,
    InvariantOptions,
    ModelBudget,
    RunConfig,
    StrategySpec,
)
from refolio.core.transaction import TransactionResult, apply_patches
from refolio.version import __version__  # noqa: F401 (re-exported)

__all__ = [
    "CONFIG_VERSION",
    "PATCH_OPS",
    "AuditRecord",
    "BatchRejectedError",
    "CodecError",
    "Conflict",
    "DoclingDecodeError",
    "IRBlock",
    "InvariantCheck",
    "InvariantOptions",
    "InvariantReport",
    "MissingPageInfoError",
    "ModelBudget",
    "ModelTelemetry",
    "MultiPageDocumentError",
    "NodeStore",
    "PageIR",
    "Patch",
    "PatchConflictError",
    "PatchOutcome",
    "RefolioError",
    "RunConfig",
    "StalePageIRError",
    "StrategySpec",
    "TransactionResult",
    "UnsupportedDocumentError",
    "apply_patches",
    "canonical_json",
    "decode_page",
    "encode_page",
    "sha256_of_json",
    "validate_output",
]
