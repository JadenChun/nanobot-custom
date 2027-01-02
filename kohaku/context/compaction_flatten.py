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

TRANSCRIPT_CLIP = 2_000
_USER_CLIP = 4_000
_MAX_HANDLE_APPENDIX_CHARS = 512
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


def _format_handles_appendix(
    handles: Sequence[str],
    *,
    max_chars: int = _MAX_HANDLE_APPENDIX_CHARS,
) -> str:
    if not handles or max_chars <= 0:
        return ""
    prefix = "[preserved artifacts: "
    suffix = "]"
    if max_chars <= len(prefix) + len(suffix) + 4:
        return ""
    kept: list[str] = []
    used = len(prefix) + len(suffix)
    for idx, handle in enumerate(handles):
        sep = ", " if kept else ""
        remaining = len(handles) - idx - 1
        overflow_note = f", +{remaining} more" if remaining > 0 else ""
        if used + len(sep) + len(handle) + len(overflow_note) > max_chars:
            if kept:
                more = len(handles) - idx
                return f"{prefix}{', '.join(kept)}, +{more} more{suffix}"
            return ""
        kept.append(handle)
        used += len(sep) + len(handle)
    return f"{prefix}{', '.join(kept)}{suffix}"


def _preserve_missing_handles(
    clipped: str,
    original: str,
    *,
    max_extra_chars: int = _MAX_HANDLE_APPENDIX_CHARS,
) -> str:
    handles = [h for h in _extract_artifact_handles(original) if h not in clipped]
    appendix = _format_handles_appendix(handles, max_chars=max_extra_chars)
    if not appendix:
        return clipped
    return f"{clipped}\n{appendix}"


def _clip_middle(text: str, max_chars: int, *, marker: str = "\n...[clipped]...\n") -> str:
    clean = sanitize_surrogates(text)
    if max_chars <= 0 or len(clean) <= max_chars:
        return clean
    if max_chars <= len(marker) + 16:
        head = _safe_slice(clean, None, max(1, max_chars))
        return _preserve_missing_handles(head, clean, max_extra_chars=min(_MAX_HANDLE_APPENDIX_CHARS, max(64, max_chars // 2)))
    available = max_chars - len(marker)
    head_len = max(1, available // 2)
    tail_len = max(1, available - head_len)
    clipped = _safe_slice(clean, None, head_len) + marker + _safe_slice(clean, -tail_len, None)
    extra_cap = min(_MAX_HANDLE_APPENDIX_CHARS, max(64, max_chars // 4))
    return _preserve_missing_handles(clipped, clean, max_extra_chars=extra_cap)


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


def _render_exchange_entry(
    exchange: list[dict[str, Any]],
    level: FlattenLevel,
    handles: Sequence[str],
) -> str:
    if level >= FlattenLevel.OMITTED:
        return ""
    rendered = _render_exchange(exchange, level)
    if level == FlattenLevel.USER_ONLY and handles:
        missing = [h for h in handles if h not in rendered]
        appendix = _format_handles_appendix(missing)
        if appendix:
            return f"{rendered}\n{appendix}" if rendered else appendix
    elif not rendered and handles:
        return _format_handles_appendix(handles)
    return rendered


def _assemble_rendered(
    rendered_by_idx: Sequence[str],
    omitted_count: int,
    previous_summary: str | None,
    all_handles: Sequence[str],
    *,
    max_handle_chars: int = _MAX_HANDLE_APPENDIX_CHARS,
) -> str:
    sections: list[str] = []
    if previous_summary:
        sections.append(
            f"<previous_summary>\n{sanitize_surrogates(previous_summary)}\n</previous_summary>"
        )
    if omitted_count > 0:
        sections.append(f"[{omitted_count} older exchanges omitted]")
    non_empty = [entry for entry in rendered_by_idx if entry]
    if non_empty:
        sections.extend(non_empty)
    elif rendered_by_idx or omitted_count > 0:
        sections.append("[Historical exchanges condensed]")
    joined = "\n\n".join(sections)
    if all_handles:
        missing = [h for h in all_handles if h not in joined]
        appendix = _format_handles_appendix(missing, max_chars=max_handle_chars)
        if appendix:
            joined = f"{joined}\n\n{appendix}" if joined else appendix
    return joined


def flatten_source_evidence(
    nodes: Sequence[object],
    previous_summary: str | None,
    *,
    level: FlattenLevel | int | None = None,
    min_level: FlattenLevel | int = FlattenLevel.FULL,
    max_chars_budget: int | None = None,
) -> tuple[str, int]:
    """Render canonical source nodes into progressive plain text.

    When ``level`` is given explicitly, every exchange (except the newest at
    ``OMITTED``, which is always retained) uses that level. Otherwise, starts at
    ``min_level`` (default ``FULL``) and escalates the oldest exchanges first
    until the output fits ``max_chars_budget`` or all exchanges reach their
    maximum compaction level.
    """
    exchanges = _group_exchanges(nodes)
    start_level = FlattenLevel(int(min_level))
    if not exchanges:
        rendered = _assemble_rendered([], 0, previous_summary, ())
        return rendered, int(start_level)

    n = len(exchanges)
    exchange_handles = [_collect_exchange_handles([ex]) for ex in exchanges]
    all_handles_seen: dict[str, None] = {}
    for handles in exchange_handles:
        for h in handles:
            all_handles_seen.setdefault(h, None)
    all_handles = list(all_handles_seen.keys())

    if level is not None:
        target = FlattenLevel(int(level))
        levels = [
            (FlattenLevel.USER_ONLY if (idx == n - 1 and target >= FlattenLevel.OMITTED) else target)
            for idx in range(n)
        ]
        rendered_by_idx = [
            _render_exchange_entry(exchanges[idx], levels[idx], exchange_handles[idx])
            for idx in range(n)
        ]
        omitted_count = sum(1 for lvl in levels if lvl >= FlattenLevel.OMITTED)
        rendered = _assemble_rendered(rendered_by_idx, omitted_count, previous_summary, all_handles)
        return rendered, int(target)

    prev_section = (
        f"<previous_summary>\n{sanitize_surrogates(previous_summary)}\n</previous_summary>"
        if previous_summary
        else ""
    )
    initial_levels = [
        (FlattenLevel.USER_ONLY if (idx == n - 1 and start_level >= FlattenLevel.OMITTED) else start_level)
        for idx in range(n)
    ]
    rendered_by_idx = [
        _render_exchange_entry(exchanges[idx], initial_levels[idx], exchange_handles[idx])
        for idx in range(n)
    ]
    levels = list(initial_levels)
    non_empty_count = sum(1 for entry in rendered_by_idx if entry)
    entries_chars = sum(len(entry) for entry in rendered_by_idx)
    omitted_count = sum(1 for lvl in levels if lvl >= FlattenLevel.OMITTED)

    def _current_len() -> int:
        section_count = (1 if prev_section else 0) + (1 if omitted_count > 0 else 0) + non_empty_count
        if section_count == 0:
            return len("[Historical exchanges condensed]")
        total = len(prev_section) + entries_chars
        if omitted_count > 0:
            total += len(f"[{omitted_count} older exchanges omitted]")
        total += max(0, section_count - 1) * 2
        return total

    if max_chars_budget is None or _current_len() <= max_chars_budget:
        rendered = _assemble_rendered(rendered_by_idx, omitted_count, previous_summary, all_handles)
        return rendered, int(start_level)

    max_level_used = start_level
    # O(N) incremental escalation: every exchange reaches level L before any reaches L+1,
    # oldest first, and the newest exchange (n - 1) is never omitted.
    for target_level in (
        FlattenLevel.OUTPUTS_CLIPPED,
        FlattenLevel.OUTPUTS_REMOVED,
        FlattenLevel.USER_ONLY,
        FlattenLevel.OMITTED,
    ):
        if target_level <= start_level:
            continue
        if _current_len() <= max_chars_budget:
            break
        limit_idx = n - 1 if target_level == FlattenLevel.OMITTED else n
        for idx in range(limit_idx):
            if _current_len() <= max_chars_budget:
                break
            old_entry = rendered_by_idx[idx]
            new_entry = _render_exchange_entry(exchanges[idx], target_level, exchange_handles[idx])
            if old_entry:
                non_empty_count -= 1
                entries_chars -= len(old_entry)
            if new_entry:
                non_empty_count += 1
                entries_chars += len(new_entry)
            rendered_by_idx[idx] = new_entry
            levels[idx] = target_level
            if target_level == FlattenLevel.OMITTED:
                omitted_count += 1
            if target_level > max_level_used:
                max_level_used = target_level

    handle_cap = min(_MAX_HANDLE_APPENDIX_CHARS, max(64, max_chars_budget // 4))
    rendered = _assemble_rendered(
        rendered_by_idx,
        omitted_count,
        previous_summary,
        all_handles,
        max_handle_chars=handle_cap,
    )

    if len(rendered) > max_chars_budget:
        # Even after omitting all older exchanges, the newest exchange exceeds
        # max_chars_budget: clip the rendered transcript while preserving
        # previous_summary and any artifact handles.
        prefix_parts: list[str] = []
        if prev_section:
            prefix_parts.append(prev_section)
        if omitted_count > 0:
            prefix_parts.append(f"[{omitted_count} older exchanges omitted]")
        prefix = "\n\n".join(prefix_parts)
        newest_text = rendered_by_idx[-1]
        if not newest_text:
            appendix = _format_handles_appendix(all_handles, max_chars=handle_cap)
            newest_text = (
                f"[Historical exchanges condensed]\n{appendix}"
                if appendix
                else "[Historical exchanges condensed]"
            )
        room = max(64, max_chars_budget - len(prefix) - (2 if prefix else 0))
        clipped_newest = _clip_middle(newest_text, room)
        rendered = f"{prefix}\n\n{clipped_newest}" if prefix else clipped_newest
        if all_handles:
            missing = [h for h in all_handles if h not in rendered]
            appendix = _format_handles_appendix(missing, max_chars=handle_cap)
            if appendix and len(rendered) + 2 + len(appendix) <= max_chars_budget + handle_cap:
                rendered = f"{rendered}\n\n{appendix}"

    return rendered, int(max_level_used)


def render_flattened_source_summary_messages(
    nodes: Sequence[object],
    previous_summary: str | None,
    *,
    level: FlattenLevel | int | None = None,
    min_level: FlattenLevel | int = FlattenLevel.FULL,
    max_chars_budget: int | None = None,
    append_delta: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    """Render auxiliary summary messages from flattened source evidence."""
    from kohaku.session.summary import compaction_summary_prompt

    flattened, used_level = flatten_source_evidence(
        nodes,
        previous_summary,
        level=level,
        min_level=min_level,
        max_chars_budget=max_chars_budget,
    )
    messages = [
        {"role": "system", "content": compaction_summary_prompt(append_delta=append_delta)},
        {"role": "user", "content": flattened},
    ]
    return messages, used_level
