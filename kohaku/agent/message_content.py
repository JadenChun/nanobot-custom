"""Safe text extraction and compaction for structured message content.

Tool results can be either ordinary strings or provider-native content blocks.
The latter may contain large base64 media payloads, so callers must not use
``str(content)`` or string methods on them directly.  This module deliberately
keeps only bounded textual fields and descriptive placeholders for media.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, cast

_DATA_URI_RE = re.compile(
    r"data:[^\s;,]+(?:;[^\s;,]+)*;base64,[A-Za-z0-9+/=_-]+",
    re.IGNORECASE,
)
_LONG_BASE64_RE = re.compile(
    r"(?<![A-Za-z0-9+/=_-])[A-Za-z0-9+/=_-]{48,}(?![A-Za-z0-9+/=_-])"
)

_TEXT_TYPES = frozenset({"text", "input_text", "output_text", "plain_text"})
_IMAGE_TYPES = frozenset({"image", "image_url", "input_image", "output_image"})
_AUDIO_TYPES = frozenset({"audio", "audio_url", "input_audio", "output_audio"})
_VIDEO_TYPES = frozenset({"video", "video_url", "input_video", "output_video"})
_STANDARD_CONTENT_TYPES = _TEXT_TYPES | _IMAGE_TYPES | _AUDIO_TYPES | _VIDEO_TYPES
_MAX_WRAPPER_DEPTH = 16


def _redact_encoded_text(value: str) -> str:
    """Remove data URIs and long encoded runs from otherwise useful text."""

    value = _DATA_URI_RE.sub("[embedded media omitted]", value)
    return _LONG_BASE64_RE.sub("[encoded content omitted]", value)


def _bounded_text(value: Any, *, max_chars: int = 4000) -> str:
    if not isinstance(value, str):
        return ""
    text = _redact_encoded_text(value).strip()
    if len(text) > max_chars:
        return text[:max_chars].rstrip() + "..."
    return text


def _media_placeholder(kind: str, block: Mapping[object, object]) -> str:
    """Describe media without exposing its URL or encoded payload."""

    label = ""
    for key in ("alt", "label", "description", "transcript", "title", "name"):
        candidate = _bounded_text(block.get(key), max_chars=240)
        if candidate:
            label = candidate
            break
    return f"[{kind} content omitted]" + (f" {label}" if label else "")


def _render_resource_link(block: Mapping[object, object]) -> str:
    """Return a bounded descriptive text form for an ACP resource link."""

    title = _bounded_text(block.get("title"), max_chars=2000)
    name = _bounded_text(block.get("name"), max_chars=240)
    uri = _bounded_text(block.get("uri"), max_chars=2000)
    if title:
        return f"{title} ({uri})" if uri and uri not in title else title
    if name and uri:
        return f"{name}: {uri}"
    return name or uri


def _render_diff(
    block: Mapping[object, object], *, max_chars: int | None = None,
) -> str:
    """Render an ACP diff block as readable text."""

    parts: list[str] = []
    path = block.get("path")
    if isinstance(path, str) and path.strip():
        parts.append(f"File change: {path.strip()}")
    old_text = block.get("oldText")
    if isinstance(old_text, str) and old_text:
        if max_chars is not None:
            old_text = _bounded_text(old_text, max_chars=max_chars)
        parts.append(f"Previous content:\n{old_text}")
    new_text = block.get("newText")
    if isinstance(new_text, str) and new_text:
        if max_chars is not None:
            new_text = _bounded_text(new_text, max_chars=max_chars)
        parts.append(f"New content:\n{new_text}")
    text = "\n".join(parts)
    if max_chars is not None and len(text) > max_chars:
        return text[:max_chars].rstrip() + "..."
    return text


def _render_embedded_resource(
    block: Mapping[object, object], *, max_chars: int | None = None,
) -> str:
    resource = block.get("resource")
    if not isinstance(resource, Mapping):
        return ""
    resource_map = cast(Mapping[object, object], resource)
    text = resource_map.get("text")
    if isinstance(text, str) and text.strip():
        return _bounded_text(text, max_chars=max_chars or 4000)
    return _render_resource_link(resource_map)


def _block_text(block: Mapping[object, object], *, _depth: int = 0) -> str:
    raw_type = block.get("type")
    block_type = raw_type.strip().lower() if isinstance(raw_type, str) else ""

    if block_type in _TEXT_TYPES:
        text = _bounded_text(block.get("text"))
        if text:
            return text
        return ""
    if block_type == "content":
        if _depth >= _MAX_WRAPPER_DEPTH or "content" not in block:
            return "[content content omitted]"
        inner = block.get("content")
        if isinstance(inner, Mapping):
            return _block_text(cast(Mapping[object, object], inner), _depth=_depth + 1)
        if isinstance(inner, str):
            return _bounded_text(inner)
        if isinstance(inner, Sequence) and not isinstance(inner, (str, bytes, bytearray)):
            parts: list[str] = []
            for item in cast(Sequence[object], inner):
                if isinstance(item, Mapping):
                    text = _block_text(cast(Mapping[object, object], item), _depth=_depth + 1)
                elif isinstance(item, str):
                    text = _bounded_text(item)
                else:
                    text = "[structured content omitted]"
                if text:
                    parts.append(text)
            return "\n".join(parts)
        return "[content content omitted]"
    if block_type == "resource_link":
        return _render_resource_link(block)
    if block_type == "diff":
        return _render_diff(block, max_chars=4000)
    if block_type == "resource":
        return _render_embedded_resource(block, max_chars=4000) or "[resource content omitted]"
    if block_type in _IMAGE_TYPES:
        return _media_placeholder("image", block)
    if block_type in _AUDIO_TYPES:
        return _media_placeholder("audio", block)
    if block_type in _VIDEO_TYPES:
        return _media_placeholder("video", block)

    # Some adapters omit ``type`` while still using native media fields.
    if any(key in block for key in ("image_url", "image", "image_data")):
        return _media_placeholder("image", block)
    if any(key in block for key in ("input_audio", "audio", "audio_url", "audio_data")):
        return _media_placeholder("audio", block)

    # Preserve an explicitly textual unknown block, but never recursively
    # stringify arbitrary mappings that may contain opaque payloads.
    for key in (
        "text",
        "value",
        "label",
        "description",
        "title",
        "name",
        "message",
        "error",
        "stderr",
        "stdout",
        "output",
    ):
        text = _bounded_text(block.get(key), max_chars=4000)
        if text:
            return text

    if block_type:
        safe_type = re.sub(r"[^a-zA-Z0-9_.-]", "", block_type)[:80] or "unknown"
        return f"[{safe_type} content omitted]"
    return "[structured content omitted]"


def _normalize_content_block(block: object, *, depth: int = 0) -> object:
    """Convert one legacy or non-standard tool-result block into a standard one."""

    if not isinstance(block, Mapping):
        return block
    block_map = cast(Mapping[object, object], block)
    raw_type = block_map.get("type")
    if not isinstance(raw_type, str):
        return block_map
    block_type = raw_type.strip().lower()
    if not block_type or block_type in _STANDARD_CONTENT_TYPES:
        return block_map
    if block_type == "content":
        if depth >= _MAX_WRAPPER_DEPTH or "content" not in block_map:
            return {"type": "text", "text": "[content block omitted]"}
        inner = block_map.get("content")
        if isinstance(inner, Mapping):
            normalized = _normalize_content_block(
                cast(Mapping[object, object], inner), depth=depth + 1,
            )
            if isinstance(normalized, Mapping):
                return dict(cast(Mapping[object, object], normalized))
            return {"type": "text", "text": content_to_text(normalized)}
        if isinstance(inner, list):
            parts: list[str] = []
            for item in cast(list[object], inner):
                normalized = _normalize_content_block(item, depth=depth + 1)
                if isinstance(normalized, Mapping):
                    normalized_map = cast(Mapping[object, object], normalized)
                    if isinstance(normalized_map.get("type"), str) and str(
                        normalized_map.get("type")
                    ).strip().lower() in _TEXT_TYPES:
                        text = normalized_map.get("text")
                        if isinstance(text, str) and text:
                            parts.append(text)
                    else:
                        parts.append(_block_text(normalized_map))
                elif isinstance(normalized, str) and normalized:
                    parts.append(normalized)
                else:
                    parts.append(content_to_text(normalized))
            return {"type": "text", "text": "\n".join(parts)}
        if isinstance(inner, str):
            return {"type": "text", "text": inner}
        if inner is None:
            return {"type": "text", "text": ""}
        return {"type": "text", "text": content_to_text(inner)}
    if block_type == "resource_link":
        text = _render_resource_link(block_map) or "[resource_link content omitted]"
        return {"type": "text", "text": text}
    if block_type == "diff":
        text = _render_diff(block_map, max_chars=None) or "[diff content omitted]"
        return {"type": "text", "text": text}
    if block_type == "resource":
        text = _render_embedded_resource(block_map, max_chars=None) or "[resource content omitted]"
        return {"type": "text", "text": text}
    return {"type": "text", "text": _block_text(block_map)}


def normalize_tool_result_content(content: Any) -> Any:
    """Normalize legacy ACP tool-result blocks without disturbing standard blocks.

    The conversion is one-to-one so source artifact block indices stay stable.
    The original content and its blocks are never mutated.
    """

    if isinstance(content, Mapping):
        return _normalize_content_block(cast(Mapping[object, object], content))
    if not isinstance(content, list):
        return content
    items = cast(list[object], content)
    result: list[object] = []
    changed = False
    for item in items:
        normalized = _normalize_content_block(item)
        if normalized is not item:
            changed = True
        result.append(normalized)
    return result if changed else items


def content_to_text(content: Any, *, max_chars: int = 12000) -> str:
    """Extract safe text/placeholders from string, structured, or media content."""

    if content is None:
        return ""
    if isinstance(content, str):
        return _bounded_text(content, max_chars=max_chars)
    if isinstance(content, (bytes, bytearray, memoryview)):
        return "[binary content omitted]"
    if isinstance(content, Mapping):
        text = _block_text(cast(Mapping[object, object], content))
    elif isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
        parts: list[str] = []
        for item in cast(Sequence[object], content):
            if isinstance(item, Mapping):
                text = _block_text(cast(Mapping[object, object], item))
            elif isinstance(item, str):
                text = _bounded_text(item)
            elif isinstance(item, (bytes, bytearray, memoryview)):
                text = "[binary content omitted]"
            else:
                text = "[structured content omitted]"
            if text:
                parts.append(text)
        text = "\n".join(parts)
    else:
        # Do not call repr/str on arbitrary tool values.  Type information is
        # enough to retain a useful bounded trace without leaking its content.
        text = f"[{type(content).__name__} content omitted]"

    if len(text) > max_chars:
        return text[:max_chars].rstrip() + "..."
    return text


def compact_content(
    content: Any,
    *,
    compacted_placeholder: str = "[compacted to save context]",
    cleared_placeholder: str = "[cleared to save context]",
    head_lines: int = 6,
    tail_lines: int = 4,
    max_chars: int = 700,
) -> str:
    """Return a bounded compacted representation of arbitrary message content."""

    text = content_to_text(content).strip()
    if not text:
        return cleared_placeholder
    if text.startswith(compacted_placeholder) or text == cleared_placeholder:
        return text

    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    if not lines:
        lines = [text]
    if len(lines) <= head_lines + tail_lines:
        snippet = "\n".join(lines)
    else:
        snippet = "\n".join([*lines[:head_lines], "...", *lines[-tail_lines:]])

    if len(snippet) > max_chars:
        head = snippet[: int(max_chars * 0.7)].rstrip()
        tail = snippet[-int(max_chars * 0.2):].lstrip()
        snippet = f"{head}\n...\n{tail}"
    return f"{compacted_placeholder}\n{snippet}"


__all__ = ["compact_content", "content_to_text", "normalize_tool_result_content"]
