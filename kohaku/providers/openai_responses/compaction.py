"""Server-compaction request helpers for OpenAI Responses routes."""

from __future__ import annotations


def resolve_compact_threshold(
    context_window_tokens: int | None,
    max_output_tokens: int,
) -> int | None:
    """Derive Codex-compatible 90% compaction headroom for a model window."""
    if context_window_tokens is None or context_window_tokens <= 0:
        return None
    ninety_percent = max(1, context_window_tokens * 9 // 10)
    output_headroom = max(1, context_window_tokens - max(1, max_output_tokens))
    return min(ninety_percent, output_headroom)


def is_compaction_compatibility_error(exc: Exception) -> bool:
    """Recognize endpoints that reject native Responses compaction fields."""
    if getattr(exc, "compaction_unsupported", False) is True:
        return True
    response = getattr(exc, "response", None)
    status_code = getattr(exc, "status_code", None)
    if status_code is None and response is not None:
        status_code = getattr(response, "status_code", None)
    body = (
        getattr(exc, "body", None)
        or getattr(exc, "doc", None)
        or getattr(response, "text", None)
        or str(exc)
    )
    text = str(body).lower()
    has_compaction_marker = any(
        marker in text
        for marker in ("context_management", "compact_threshold", "compaction_trigger")
    )
    if not has_compaction_marker:
        return False
    return isinstance(exc, TypeError) or status_code in {400, 404, 422}


__all__ = ["is_compaction_compatibility_error", "resolve_compact_threshold"]
