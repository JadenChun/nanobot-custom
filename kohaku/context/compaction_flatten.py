"""Progressive flattened-text rendering for Mode 2 source compaction.

Pure rendering functions over canonical ``SummaryEvidence.nodes`` (or raw
message dicts): never mutates ``SummaryEvidence``, never alters checkpoint
boundaries, and always preserves literal ``artifact:<id>`` retrieval handles.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from enum import IntEnum
from typing import Any, cast

from kohaku.utils.helpers import sanitize_surrogates
from kohaku.utils.prompt_templates import render_template

TRANSCRIPT_CLIP = 2_000
_CLIP_HEAD = 1_000
_CLIP_TAIL = 1_000
_USER_CLIP = 4_000
SHRINK_STEPS: tuple[float, ...] = (0.85, 0.70, 0.50, 0.35)
_ARTIFACT_HANDLE_RE = re.compile(r"artifact:[A-Za-z0-9_.:-]+")
_IMAGE_BLOCK_TYPES = frozenset({"image_url", "input_image", "image"})


class FlattenLevel(IntEnum):
    FULL = 0
    OUTPUTS_CLIPPED = 1
    OUTPUTS_REMOVED = 2
    USER_ONLY = 3
    OMITTED = 4


def _extract_artifact_handles(text: str) -> list[str]:
    if "artifact:" not in text:
        return []
    seen: dict[str, None] = {}
    for match in _ARTIFACT_HANDLE_RE.finditer(text):
        seen.setdefault(match.group(0), None)
    return list(seen.keys())


def _safe_slice(text: str, start: int | None, end: int | None) -> str:
    return sanitize_surrogates(text[start:end])


def _preserve_missing_handles(clipped: str, original: str) -> str:
    handles = [h for h in _extract_artifact_handles(original) if h not in clipped]
    if not handles:
        return clipped
    return f"{clipped}\n[preserved artifacts: {', '.join(handles)}]"


def _clip_middle(text: str, max_chars: int, *, marker: str = "\n...[clipped]...\n") -> str:
    clean = sanitize_surrogates(text)
    if max_chars <= 0 or len(clean) <= max_chars:
        return clean
    if max_chars <= len(marker) + 16:
        head = _safe_slice(clean, None, max(1, max_chars))
        return _preserve_missing_handles(head, clean)
    head_len = min(_CLIP_HEAD, max(1, (max_chars - len(marker)) // 2))
    tail_len = min(_CLIP_TAIL, max(1, max_chars - len(marker) - head_len))
    clipped = _safe_slice(clean, None, head_len) + marker + _safe_slice(clean, -tail_len, None)
    return _preserve_missing_handles(clipped, clean)


def _render_content(content: object) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return sanitize_surrogates(content)
    if isinstance(content, list):
        parts: list[str] = []
        for raw_item in cast(list[object], content):
            if isinstance(raw_item, dict):
                block = cast(dict[str, Any], raw_item)
                btype = str(block.get("type") or "")
                if btype == "text":
                    text = block.get("text")
                    if isinstance(text, str) and text:
                        parts.append(sanitize_surrogates(text))
                elif btype in _IMAGE_BLOCK_TYPES:
                    parts.append("[image omitted]")
                else:
                    parts.append(sanitize_surrogates(json.dumps(block, ensure_ascii=False)))
            elif isinstance(raw_item, str):
                parts.append(sanitize_surrogates(raw_item))
            else:
                parts.append(sanitize_surrogates(str(raw_item)))
        return "\n".join(parts)
    if isinstance(content, dict):
        block = cast(dict[str, Any], content)
        if str(block.get("type") or "") in _IMAGE_BLOCK_TYPES:
            return "[image omitted]"
        return sanitize_surrogates(json.dumps(block, ensure_ascii=False))
    return sanitize_surrogates(str(content))


def _message_of(node: object) -> dict[str, Any]:
    msg = getattr(node, "message", None)
    if isinstance(msg, dict):
        return cast(dict[str, Any], msg)
    if isinstance(node, dict):
        return cast(dict[str, Any], node)
    raise TypeError(f"Unsupported evidence node type: {type(node).__name__}")


def _group_exchanges(nodes: Sequence[object]) -> list[list[dict[str, Any]]]:
    exchanges: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for node in nodes:
        msg = _message_of(node)
        role = msg.get("role")
        if role == "user":
            if current:
                exchanges.append(current)
            current = [msg]
        else:
            current.append(msg)
    if current:
        exchanges.append(current)
    return exchanges


def _render_tool_calls(tool_calls: object, *, clip_args: bool) -> list[str]:
    if not isinstance(tool_calls, list):
        return []
    lines: list[str] = []
    for raw_tc in cast(list[object], tool_calls):
        if not isinstance(raw_tc, dict):
            continue
        tc = cast(dict[str, Any], raw_tc)
        fn = tc.get("function")
        fn_dict = cast(dict[str, Any], fn) if isinstance(fn, dict) else None
        name = (
            str(fn_dict.get("name") or "")
            if fn_dict is not None
            else str(tc.get("name") or "")
        )
        raw_args = (
            fn_dict.get("arguments")
            if fn_dict is not None
            else tc.get("arguments")
        )
        args_str = (
            sanitize_surrogates(raw_args)
            if isinstance(raw_args, str)
            else sanitize_surrogates(json.dumps(raw_args, ensure_ascii=False))
            if raw_args is not None
            else "{}"
        )
        if clip_args and len(args_str) > TRANSCRIPT_CLIP:
            args_str = _clip_middle(args_str, TRANSCRIPT_CLIP)
        lines.append(f"[Tool call: {name}({args_str})]")
    return lines


def _render_exchange(exchange: list[dict[str, Any]], level: FlattenLevel) -> str:
    if level >= FlattenLevel.OMITTED:
        return ""
    lines: list[str] = []
    for msg in exchange:
        role = str(msg.get("role") or "")
        text = _render_content(msg.get("content"))
        if level == FlattenLevel.USER_ONLY:
            if role == "user":
                clipped = _clip_middle(text, _USER_CLIP) if len(text) > _USER_CLIP else text
                if clipped:
                    lines.append(f"User: {clipped}")
            continue
        if role == "user":
            if text:
                lines.append(f"User: {text}")
        elif role == "assistant":
            if text:
                lines.append(f"Assistant: {text}")
            lines.extend(
                _render_tool_calls(
                    msg.get("tool_calls"),
                    clip_args=(level >= FlattenLevel.OUTPUTS_REMOVED),
                )
            )
        elif role == "tool":
            tool_name = str(msg.get("name") or "tool")
            if level == FlattenLevel.FULL:
                lines.append(f"Tool({tool_name}): {text}")
            elif level == FlattenLevel.OUTPUTS_CLIPPED:
                clipped = _clip_middle(text, TRANSCRIPT_CLIP) if len(text) > TRANSCRIPT_CLIP else text
                lines.append(f"Tool({tool_name}): {clipped}")
            else:
                handles = _extract_artifact_handles(text)
                if handles:
                    lines.append(
                        f"Tool({tool_name}): [Tool result omitted; artifacts: {', '.join(handles)}]"
                    )
                else:
                    lines.append(f"Tool({tool_name}): [Tool result omitted]")
    return "\n".join(lines)


def _collect_exchange_handles(exchanges: Sequence[Sequence[dict[str, Any]]]) -> list[str]:
    seen: dict[str, None] = {}
    for exchange in exchanges:
        for msg in exchange:
            for handle in _extract_artifact_handles(_render_content(msg.get("content"))):
                seen.setdefault(handle, None)
            for line in _render_tool_calls(msg.get("tool_calls"), clip_args=False):
                for handle in _extract_artifact_handles(line):
                    seen.setdefault(handle, None)
    return list(seen.keys())


def _assemble_transcript(
    exchanges: list[list[dict[str, Any]]],
    levels: list[FlattenLevel],
    previous_summary: str | None,
) -> str:
    sections: list[str] = []
    if previous_summary:
        sections.append(f"<previous_summary>\n{sanitize_surrogates(previous_summary)}\n</previous_summary>")
    omitted_count = 0
    rendered_exchanges: list[str] = []
    for exchange, level in zip(exchanges, levels, strict=True):
        if level >= FlattenLevel.OMITTED:
            omitted_count += 1
            continue
        rendered = _render_exchange(exchange, level)
        if rendered:
            rendered_exchanges.append(rendered)
        else:
            # Assistant/tool-only exchanges have no user message at USER_ONLY;
            # retain any artifact handles so retrieval links are never dropped.
            handles = _collect_exchange_handles([exchange])
            if handles:
                rendered_exchanges.append(f"[preserved artifacts: {', '.join(handles)}]")
    if omitted_count > 0:
        sections.append(f"[{omitted_count} older exchanges omitted]")
    if rendered_exchanges:
        sections.extend(rendered_exchanges)
    elif exchanges:
        sections.append("[Historical exchanges condensed]")
        joined = "\n\n".join(sections)
        handles = [h for h in _collect_exchange_handles(exchanges) if h not in joined]
        if handles:
            sections.append(f"[preserved artifacts: {', '.join(handles)}]")
    return "\n\n".join(sections)


def flatten_source_evidence(
    nodes: Sequence[object],
    previous_summary: str | None,
    *,
    level: FlattenLevel | int | None = None,
    max_chars_budget: int | None = None,
) -> tuple[str, int]:
    """Render canonical source nodes into progressive plain text.

    When ``level`` is given explicitly, every exchange (except the newest at
    ``OMITTED``, which is always retained) uses that level. Otherwise, starts at
    ``FULL`` (0) and escalates the oldest exchanges first until the output fits
    ``max_chars_budget`` or all exchanges reach their maximum compaction level.
    """
    exchanges = _group_exchanges(nodes)
    if not exchanges:
        rendered = _assemble_transcript([], [], previous_summary)
        return rendered, int(FlattenLevel.FULL)

    n = len(exchanges)
    if level is not None:
        target = FlattenLevel(int(level))
        levels = [
            (FlattenLevel.USER_ONLY if (idx == n - 1 and target >= FlattenLevel.OMITTED) else target)
            for idx in range(n)
        ]
        rendered = _assemble_transcript(exchanges, levels, previous_summary)
        return rendered, int(target)

    levels = [FlattenLevel.FULL] * n
    rendered = _assemble_transcript(exchanges, levels, previous_summary)
    if max_chars_budget is None or len(rendered) <= max_chars_budget:
        return rendered, int(FlattenLevel.FULL)

    max_level_used = FlattenLevel.FULL
    while len(rendered) > max_chars_budget:
        # Escalate oldest exchange at the lowest current level first so every
        # exchange reaches level L before any reaches L+1, and never omit newest.
        candidates = [
            (idx, levels[idx])
            for idx in range(n)
            if levels[idx] < (FlattenLevel.USER_ONLY if idx == n - 1 else FlattenLevel.OMITTED)
        ]
        if not candidates:
            break
        min_level = min(lvl for _, lvl in candidates)
        target_idx = next(idx for idx, lvl in candidates if lvl == min_level)
        levels[target_idx] = FlattenLevel(int(levels[target_idx]) + 1)
        if levels[target_idx] > max_level_used:
            max_level_used = levels[target_idx]
        rendered = _assemble_transcript(exchanges, levels, previous_summary)

    if len(rendered) > max_chars_budget:
        # Even after omitting all older exchanges, the newest exchange exceeds
        # max_chars_budget: clip the rendered transcript while preserving
        # previous_summary and any artifact handles.
        prefix_parts: list[str] = []
        if previous_summary:
            prefix_parts.append(
                f"<previous_summary>\n{sanitize_surrogates(previous_summary)}\n</previous_summary>"
            )
        omitted_count = sum(1 for lvl in levels[:-1] if lvl >= FlattenLevel.OMITTED)
        if omitted_count > 0:
            prefix_parts.append(f"[{omitted_count} older exchanges omitted]")
        prefix = "\n\n".join(prefix_parts)
        newest_text = _render_exchange(exchanges[-1], levels[-1])
        if not newest_text:
            handles = _collect_exchange_handles([exchanges[-1]])
            newest_text = (
                f"[Historical exchanges condensed]\n[preserved artifacts: {', '.join(handles)}]"
                if handles
                else "[Historical exchanges condensed]"
            )
        room = max(64, max_chars_budget - len(prefix) - (2 if prefix else 0))
        clipped_newest = _clip_middle(newest_text, room)
        rendered = f"{prefix}\n\n{clipped_newest}" if prefix else clipped_newest

    return rendered, int(max_level_used)


def render_flattened_source_summary_messages(
    nodes: Sequence[object],
    previous_summary: str | None,
    *,
    level: FlattenLevel | int | None = None,
    max_chars_budget: int | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Render auxiliary summary messages from flattened source evidence."""
    flattened, used_level = flatten_source_evidence(
        nodes,
        previous_summary,
        level=level,
        max_chars_budget=max_chars_budget,
    )
    messages = [
        {"role": "system", "content": render_template("agent/compaction_summary.md", strip=True)},
        {"role": "user", "content": flattened},
    ]
    return messages, used_level
