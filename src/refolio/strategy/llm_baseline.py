"""OpenAI-compatible model baseline (``llm_baseline``).

One real chat-completions request per page: the strategy renders the PageIR
into a compact JSON view (ids, kinds, order, text, normalized bboxes),
optionally attaches the single-page render (``page.png``) as a multimodal
``image_url`` part, and asks the model for a controlled-JSON list of
semantic structural patches referencing existing block ids.

Hard behavior contracts:

- **Structure only**: the prompt whitelists the structural ops and forbids
  any text rewrite or visual enrichment; parsed patches are re-validated
  against the source PageIR (op whitelist, block-id existence, kind
  compatibility, permutation completeness) before they become ``Patch``
  objects. Invalid entries are dropped with an explicit audit note, never
  applied and never silently swallowed.
- **Graceful degradation**: invalid JSON, unknown ops, illegal block ids,
  network errors and timeouts degrade to an empty patch list with the
  sanitized reason recorded in the audit notes — the strategy never raises
  and never crashes the run.
- **Truthful telemetry**: every issued request is counted
  (``model_requests``, real ``prompt_tokens`` / ``completion_tokens`` /
  ``total_tokens`` from the response usage, measured latency) regardless of
  whether the proposal is later accepted, rejected or unparseable.
- **Credential hygiene**: keys come only from environment variables; notes
  and errors are sanitized and never contain key material.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

from refolio.core.page_ir import (
    FurniturePayload,
    IRBlock,
    ListPayload,
    PageIR,
    ParagraphPayload,
    TablePayload,
)
from refolio.core.patch_ops import ROLE_LABELS
from refolio.core.patches import Patch
from refolio.strategy.base import StrategyContext
from refolio.strategy.conflicts import conflict_scope
from refolio.strategy.geometry import PageGeometry
from refolio.strategy.llm_client import (
    DEFAULT_MAX_IMAGE_BYTES,
    DEFAULT_TEMPERATURE,
    DEFAULT_TIMEOUT_S,
    ChatResponse,
    chat_completion,
    collect_audit_secrets,
    encode_page_image,
    resolve_provider,
    sanitize,
)

STRATEGY_NAME = "llm_baseline"

DEFAULT_PROMPT_VERSION = "llm-baseline-v1"

#: Ops the model may propose (structural only; split/merge would have to
#: carry rewritten boundary text, so they are out of scope for this baseline).
ALLOWED_LLM_OPS: tuple[str, ...] = (
    "set_furniture",
    "reorder",
    "change_role",
    "update_list_hierarchy",
    "bind_caption",
    "unbind_caption",
    "reorganize_table",
)

TEXT_KINDS = ("heading", "paragraph")
FURNITURE_SUB_ROLES = ("page_header", "page_footer", "page_number")

DEFAULT_PARAMS: dict[str, Any] = {
    "prompt_version": DEFAULT_PROMPT_VERSION,
    "timeout_s": DEFAULT_TIMEOUT_S,
    "temperature": DEFAULT_TEMPERATURE,
    "use_vision": True,
    "max_image_bytes": DEFAULT_MAX_IMAGE_BYTES,
    "max_block_chars": 400,
    "max_prompt_chars": 60_000,
    # provider/model overrides pass through resolve_provider:
    # base_url / api_key_env / provider / model
}

SYSTEM_PROMPT_TEMPLATE = """You repair the structure of one parsed document page. You receive the
page's semantic blocks as JSON (ids, kinds, reading order, text, bounding boxes) and
optionally the rendered page image.

Propose structural repairs ONLY, using exactly these operations:
- set_furniture: move a text block into the page furniture layer. payload:
  {"furniture": true, "sub_role": "page_header"|"page_footer"|"page_number"}.
- reorder: full permutation of the top-level body block ids in correct reading order.
  payload: {"order": ["<block_id>", ...]} - every top-level body block id exactly once.
- change_role: change a text block's role. payload: {"role": "heading", "level": <int>=1}
  or {"role": "paragraph"|"caption"|"footnote"|"code"|"formula"}.
- update_list_hierarchy: nesting depth per item of one list block.
  payload: {"levels": [<int>=0, ...]} - one integer per item, in item order.
- bind_caption / unbind_caption: bind or unbind a text block as caption of a
  table/picture. payload: {"caption_id": "<block_id>"}.
- reorganize_table: table row permutation and/or header row. payload:
  {"row_order": [<int>, ...], "column_header_row": <int>|null} (both optional).

Hard rules:
- Never rewrite, reword, translate or split any text. Never invent blocks or ids.
  Reference only the block ids present in the input.
- Do not describe images or add visual enrichment.
- Only propose a change when the evidence (geometry, roles, order, bindings) clearly
  supports it; return no patches for an already correct page.
- Answer with ONLY one JSON object, no prose, no code fences:
  {"patches": [{"op": "<op>", "target_ids": ["<block_id>", ...], "payload": {}}]}
- Use {"patches": []} when nothing needs repair.

prompt_version: {prompt_version}"""


class LLMBaselineStrategy:
    """One real model call per page; controlled JSON patches; graceful degradation."""

    name: str = STRATEGY_NAME

    def propose_patches(self, context: StrategyContext) -> Sequence[Patch]:
        params = _params_of(context)
        notes = context.telemetry.strategy_notes
        try:
            return self._propose(context, params, notes)
        except Exception as exc:  # the eval run must never crash on strategy bugs
            notes.append(
                sanitize(
                    f"llm_baseline: unexpected failure: {type(exc).__name__}",
                    collect_audit_secrets(params),
                )
            )
            return []

    def _propose(
        self,
        context: StrategyContext,
        params: dict[str, Any],
        notes: list[str],
    ) -> list[Patch]:
        # unified credential collection: every value that could leak into the
        # audit (resolved provider key, known provider env vars, custom
        # api_key_env target) is redacted from every note and field below —
        # including before provider resolution succeeds
        secrets = list(collect_audit_secrets(params))

        def audit(note: str) -> str:
            return sanitize(note, secrets)

        # the effective prompt version is auditable even when the run degrades
        # before any request; it is sanitized like every other audit field
        prompt_version = _prompt_version_of(params, notes, audit)
        context.telemetry.prompt_version = audit(prompt_version)
        provider = resolve_provider(params)
        if provider is not None and provider.api_key not in secrets:
            secrets.append(provider.api_key)
        if provider is None:
            notes.append(
                audit("llm_baseline: no OpenAI-compatible provider configured; degraded to no-op")
            )
            return []

        messages, request_notes = build_messages(
            context.page_ir,
            page_image_path=context.page_image_path,
            use_vision=bool(params["use_vision"]),
            prompt_version=prompt_version,
            max_block_chars=int(params["max_block_chars"]),
            max_prompt_chars=int(params["max_prompt_chars"]),
            max_image_bytes=int(params["max_image_bytes"]),
        )
        notes.extend(audit(note) for note in request_notes)
        if messages is None:
            return []

        response = chat_completion(
            provider,
            messages,
            timeout_s=float(params["timeout_s"]),
            temperature=float(params["temperature"]),
        )
        _record_telemetry(context, response, audit)

        if response.error is not None:
            notes.append(
                audit(f"llm_baseline: request failed; degraded to no-op ({response.error})")
            )
            return []

        patches, parse_notes = parse_llm_patches(response.content, context.page_ir)
        # parse notes interpolate model-controlled text (ops, block ids):
        # redact the configured key before anything reaches the audit
        notes.extend(audit(note) for note in parse_notes)
        patches, dedupe_notes = _dedupe(patches)
        notes.extend(audit(note) for note in dedupe_notes)
        if not patches and not parse_notes:
            notes.append("llm_baseline: model proposed no patches")
        return patches


# ----------------------------------------------------------------------
# request construction
# ----------------------------------------------------------------------
def build_messages(
    page_ir: PageIR,
    *,
    page_image_path: Any,
    use_vision: bool,
    prompt_version: str,
    max_block_chars: int,
    max_prompt_chars: int,
    max_image_bytes: int,
) -> tuple[list[dict[str, Any]] | None, list[str]]:
    """Build the chat messages; ``(None, notes)`` when the page is too large."""
    notes: list[str] = []
    geometry = PageGeometry.from_page_ir(page_ir)
    blocks_view: list[dict[str, Any]] = []
    for block in page_ir.blocks:
        entry: dict[str, Any] = {"id": block.id, "kind": block.kind}
        if block.is_furniture:
            payload = block.payload
            if isinstance(payload, FurniturePayload):
                entry["sub_role"] = payload.sub_role
                entry["text"] = _clip(payload.text, max_block_chars)
        else:
            entry["order"] = block.order
            entry["text"] = _clip(_text_of(block), max_block_chars)
            if block.kind == "heading":
                entry["level"] = block.payload.level  # type: ignore[union-attr]
            if block.kind == "list":
                entry["items"] = len(block.payload.items)  # type: ignore[union-attr]
            if block.kind == "table":
                entry["grid"] = [block.payload.rows, block.payload.cols]  # type: ignore[union-attr]
            if block.caption_of is not None:
                entry["caption_of"] = block.caption_of
        prov_entry = _bbox_view(block, geometry)
        if prov_entry is not None:
            entry["bbox"] = prov_entry
        blocks_view.append(entry)

    if geometry.usable and geometry.has_physical_size:
        bbox_note = (
            "bbox: normalized top-left coordinates (x/y in [0,1], y grows downward, "
            "relative to the physical page dimensions)"
        )
    elif geometry.usable:
        bbox_note = (
            "bbox: normalized top-left coordinates (x/y in [0,1], y grows downward, "
            "relative to the observed content span; no physical page size available)"
        )
    else:
        bbox_note = (
            "bbox: raw parser coordinates (geometry unreliable); "
            "coord_origin field gives the convention"
        )
    user_payload: dict[str, Any] = {
        "prompt_version": prompt_version,
        "page_no": page_ir.page_no,
        "bbox_note": bbox_note,
        "blocks": blocks_view,
    }
    text_part = json.dumps(user_payload, ensure_ascii=False)
    if len(text_part) > max_prompt_chars:
        notes.append(
            f"llm_baseline: page view exceeds max_prompt_chars ({len(text_part)} > "
            f"{max_prompt_chars}); no request issued"
        )
        return None, notes

    image_url: str | None = None
    if use_vision:
        if page_image_path is None:
            notes.append("llm_baseline: no page render available; text-only request")
        else:
            image_url = encode_page_image(str(page_image_path), max_bytes=max_image_bytes)
            if image_url is None:
                notes.append(
                    "llm_baseline: the page render is unreadable or too large; "
                    "text-only request"
                )
    else:
        notes.append("llm_baseline: use_vision disabled; text-only request")

    system_prompt = SYSTEM_PROMPT_TEMPLATE.replace("{prompt_version}", prompt_version)
    user_content: list[dict[str, Any]] = [{"type": "text", "text": text_part}]
    if image_url is not None:
        user_content.append({"type": "image_url", "image_url": {"url": image_url}})
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content if image_url is not None else text_part},
    ]
    return messages, notes


def _bbox_view(block: IRBlock, geometry: PageGeometry) -> dict[str, Any] | None:
    for entry in block.provenance:
        raw = entry.bbox
        view: dict[str, Any] = {
            "l": raw.l,
            "t": raw.t,
            "r": raw.r,
            "b": raw.b,
            "coord_origin": entry.coord_origin,
        }
        box = geometry.box(block.id)
        if box is not None and geometry.usable:
            view["norm"] = {
                "l": round(geometry.norm_left(box), 4),
                "t": round(geometry.norm_top(box), 4),
                "r": round(geometry.norm_right(box), 4),
                "b": round(geometry.norm_bottom(box), 4),
            }
        return view
    return None


def _text_of(block: IRBlock) -> str:
    payload = block.payload
    if isinstance(payload, (FurniturePayload, ParagraphPayload)):
        return payload.text
    if isinstance(payload, ListPayload):
        return "\n".join(item.text for item in payload.items)
    if isinstance(payload, TablePayload):
        return " | ".join(cell.text for cell in payload.cells)
    return ""


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"…[truncated {len(text) - limit} chars]"


# ----------------------------------------------------------------------
# response parsing + validation
# ----------------------------------------------------------------------
def parse_llm_patches(content: str, page_ir: PageIR) -> tuple[list[Patch], list[str]]:
    """Parse the model's controlled-JSON answer into validated patches.

    Every dropped entry leaves an explicit note (audit trail); valid entries
    become :class:`Patch` objects with deterministic ids.
    """
    notes: list[str] = []
    payload = _extract_json_object(content)
    if payload is None:
        notes.append("llm_baseline: parse failure: no valid JSON object in the model response")
        return [], notes
    raw_patches = payload.get("patches")
    if not isinstance(raw_patches, list):
        notes.append("llm_baseline: parse failure: response JSON has no 'patches' list")
        return [], notes

    blocks = {block.id: block for block in page_ir.blocks}
    top_level = [
        block.id
        for block in page_ir.body_blocks()
        if block.raw_anchor is not None and block.raw_anchor.parent_ref == "#/body"
    ]
    top_level_set = set(top_level)

    patches: list[Patch] = []
    for index, raw in enumerate(raw_patches):
        patch = _validate_entry(index, raw, blocks, top_level, top_level_set, notes)
        if patch is not None:
            patches.append(patch)
    return patches, notes


def _extract_json_object(content: str) -> dict[str, Any] | None:
    text = content.strip()
    if not text:
        return None
    candidates = [text]
    stripped = text.strip("`")
    if stripped.lower().startswith("json"):
        stripped = stripped[4:].strip()
    if stripped != text:
        candidates.append(stripped)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _validate_entry(
    index: int,
    raw: Any,
    blocks: dict[str, IRBlock],
    top_level: list[str],
    top_level_set: set[str],
    notes: list[str],
) -> Patch | None:
    label = f"llm entry #{index}"

    def drop(reason: str) -> None:
        notes.append(f"llm_baseline: dropped {label}: {reason}")

    if not isinstance(raw, dict):
        drop("entry is not an object")
        return None
    op = raw.get("op")
    if op not in ALLOWED_LLM_OPS:
        drop(f"op {op!r} not in the allowed structural ops")
        return None
    target_ids = raw.get("target_ids")
    if not isinstance(target_ids, list) or any(not isinstance(t, str) for t in target_ids):
        drop("target_ids must be a list of block-id strings")
        return None
    for target in target_ids:
        if target not in blocks:
            drop(f"unknown block id {target!r}")
            return None
    payload = raw.get("payload") or {}
    if not isinstance(payload, dict):
        drop("payload must be an object")
        return None

    checked = _check_payload(op, target_ids, payload, blocks, top_level, top_level_set)
    if checked is not None:
        drop(checked)
        return None

    values: dict[str, Any] = dict(payload)
    return Patch(
        id=f"llm-{index:03d}",
        op=op,
        target_ids=list(target_ids),
        payload=values,
    )


def _check_payload(
    op: str,
    target_ids: list[str],
    payload: dict[str, Any],
    blocks: dict[str, IRBlock],
    top_level: list[str],
    top_level_set: set[str],
) -> str | None:
    """Op-specific payload/kind validation; returns a drop reason or ``None``."""
    if op == "set_furniture":
        if len(target_ids) != 1:
            return "set_furniture requires exactly one target"
        kind = blocks[target_ids[0]].kind
        if kind not in TEXT_KINDS and kind != "furniture":
            return f"set_furniture target kind {kind!r} is not a text block"
        furniture = payload.get("furniture")
        if not isinstance(furniture, bool):
            return "set_furniture payload requires boolean 'furniture'"
        if furniture:
            sub_role = payload.get("sub_role")
            if sub_role not in FURNITURE_SUB_ROLES:
                return "set_furniture requires sub_role page_header/page_footer/page_number"
        return None
    if op == "reorder":
        order = payload.get("order")
        if not isinstance(order, list) or any(not isinstance(i, str) for i in order):
            return "reorder payload requires an 'order' list of block ids"
        if len(order) != len(top_level) or set(order) != top_level_set:
            return (
                "reorder 'order' must be a permutation of the top-level body blocks "
                f"{sorted(top_level_set)}"
            )
        return None
    if op == "change_role":
        if len(target_ids) != 1:
            return "change_role requires exactly one target"
        kind = blocks[target_ids[0]].kind
        if kind not in TEXT_KINDS:
            return f"change_role target kind {kind!r} is not a text block"
        role = payload.get("role")
        if role == "heading":
            level = payload.get("level")
            if not isinstance(level, int) or level < 1:
                return "change_role heading role requires integer 'level' >= 1"
        elif role not in ROLE_LABELS:
            return f"change_role unknown role {role!r}"
        return None
    if op == "update_list_hierarchy":
        if len(target_ids) != 1:
            return "update_list_hierarchy requires exactly one target"
        block = blocks[target_ids[0]]
        if block.kind != "list" or not isinstance(block.payload, ListPayload):
            return "update_list_hierarchy target is not a list block"
        levels = payload.get("levels")
        if (
            not isinstance(levels, list)
            or len(levels) != len(block.payload.items)
            or any(not isinstance(lv, int) or lv < 0 for lv in levels)
        ):
            return (
                f"update_list_hierarchy 'levels' must list one non-negative integer per item "
                f"({len(block.payload.items)} items)"
            )
        return None
    if op in ("bind_caption", "unbind_caption"):
        if len(target_ids) != 1:
            return f"{op} requires exactly one target"
        target = blocks[target_ids[0]]
        if target.kind not in ("table", "image"):
            return f"{op} target kind {target.kind!r} is not a table/picture"
        caption_id = payload.get("caption_id")
        if not isinstance(caption_id, str) or caption_id not in blocks:
            return f"{op} payload requires a known 'caption_id'"
        if blocks[caption_id].kind not in TEXT_KINDS:
            return f"{op} caption block kind {blocks[caption_id].kind!r} is not a text block"
        return None
    if op == "reorganize_table":
        if len(target_ids) != 1:
            return "reorganize_table requires exactly one target"
        block = blocks[target_ids[0]]
        if block.kind != "table" or not isinstance(block.payload, TablePayload):
            return "reorganize_table target is not a table block"
        row_order = payload.get("row_order")
        if row_order is not None:
            n_rows = block.payload.rows
            if (
                not isinstance(row_order, list)
                or len(row_order) != n_rows
                or any(not isinstance(i, int) or isinstance(i, bool) for i in row_order)
                or sorted(row_order) != list(range(n_rows))
            ):
                return f"reorganize_table 'row_order' must be a permutation of 0..{n_rows - 1}"
        if "column_header_row" in payload:
            header = payload["column_header_row"]
            if header is not None and (
                not isinstance(header, int)
                or isinstance(header, bool)
                or not 0 <= header < block.payload.rows
            ):
                return "reorganize_table 'column_header_row' out of range"
        return None
    return f"op {op!r} is not validated"  # pragma: no cover - whitelist above


# ----------------------------------------------------------------------
# strategy plumbing
# ----------------------------------------------------------------------
def _dedupe(patches: list[Patch]) -> tuple[list[Patch], list[str]]:
    """Keep the first patch per conflict scope; duplicate scopes are dropped."""
    notes: list[str] = []
    seen: dict[tuple[str | frozenset[str], ...], str] = {}
    out: list[Patch] = []
    for patch in patches:
        scope = conflict_scope(patch)
        first = seen.get(scope)
        if first is not None:
            notes.append(
                f"llm_baseline: dropped duplicate-scope patch {patch.describe()} "
                f"(kept {first})"
            )
            continue
        seen[scope] = patch.describe()
        out.append(patch)
    return out, notes


def _record_telemetry(
    context: StrategyContext,
    response: ChatResponse,
    audit: Callable[[str], str],
) -> None:
    """Fold the real request outcome into the telemetry accumulator.

    The provider-reported ``total_tokens`` is preserved verbatim — an
    explicitly reported ``0`` stays ``0`` — falling back to
    ``input + output`` only when the provider reported no usable total
    (``None``). Any mismatch is recorded in the audit notes for visibility.
    """
    context.telemetry.record_request(
        input_tokens=response.prompt_tokens,
        output_tokens=response.completion_tokens,
        latency_ms=response.latency_ms,
        total_tokens=response.total_tokens,
    )
    if response.total_tokens is not None and response.total_tokens != (
        response.prompt_tokens + response.completion_tokens
    ):
        context.telemetry.strategy_notes.append(
            audit(
                f"llm_baseline: usage mismatch (provider-reported total "
                f"{response.total_tokens} != prompt+completion "
                f"{response.prompt_tokens + response.completion_tokens}); "
                "provider total preserved"
            )
        )


def _prompt_version_of(
    params: dict[str, Any],
    notes: list[str],
    audit: Callable[[str], str],
) -> str:
    """Resolve the effective prompt version (audit-visible, type-checked)."""
    value = params.get("prompt_version", DEFAULT_PROMPT_VERSION)
    if isinstance(value, str) and value.strip():
        return value
    notes.append(
        audit(
            f"llm_baseline: invalid prompt_version {value!r}; using default "
            f"{DEFAULT_PROMPT_VERSION!r}"
        )
    )
    return DEFAULT_PROMPT_VERSION


def _params_of(context: StrategyContext) -> dict[str, Any]:
    merged = dict(DEFAULT_PARAMS)
    overrides = context.run_config.strategy.params
    for key, value in overrides.items():
        if key in ("base_url", "api_key_env", "provider", "model") or key in merged:
            merged[key] = value
    return merged


__all__ = [
    "ALLOWED_LLM_OPS",
    "DEFAULT_PARAMS",
    "DEFAULT_PROMPT_VERSION",
    "STRATEGY_NAME",
    "LLMBaselineStrategy",
    "build_messages",
    "parse_llm_patches",
]
# (keep alphabetical: sorted by ruff RUF022)
