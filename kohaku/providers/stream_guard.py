"""Reject streaming responses that are not server-sent events.

A gateway or access proxy (for example Cloudflare Access with an expired
service token) can answer a streaming request with HTTP 200 and an HTML
sign-in page. SSE parsers find no events in it and report a misleading
"stream ended without a terminal event"; this guard names the real cause.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import cast

_EVENT_STREAM_MEDIA_TYPE = "text/event-stream"
_HTML_MEDIA_TYPES = frozenset({"text/html", "application/xhtml+xml"})
_MAX_JSON_ERROR_BYTES = 64 * 1024
_MAX_DETAIL_CHARS = 300


class StreamContentTypeError(RuntimeError):
    """A streaming request was answered with a document instead of an event stream.

    Carries normalized error fields so every provider error path can classify it
    without reading the raw body (which may be a sign-in page).
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None,
        content_type: str,
        error_kind: str | None,
        should_retry: bool | None,
        error_type: str | None = None,
        error_code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.content_type = content_type
        self.error_kind = error_kind
        self.should_retry = should_retry
        self.error_type = error_type
        self.error_code = error_code


def _media_type(headers: object) -> str | None:
    getter = getattr(headers, "get", None)
    if not callable(getter):
        return None
    value = getter("content-type")
    if not isinstance(value, str) or not value.strip():
        return None
    return value.split(";", 1)[0].strip().lower()


def _status_code(response: object) -> int | None:
    status = getattr(response, "status_code", None)
    return status if isinstance(status, int) and not isinstance(status, bool) else None


def _is_json_media_type(media_type: str) -> bool:
    return media_type == "application/json" or media_type.endswith("+json")


async def _read_bounded(response: object) -> bytes:
    aiter_bytes = getattr(response, "aiter_bytes", None)
    if not callable(aiter_bytes):
        return b""
    chunks: list[bytes] = []
    size = 0
    try:
        async for chunk in cast(AsyncIterator[object], aiter_bytes()):
            if not isinstance(chunk, bytes):
                break
            chunks.append(chunk)
            size += len(chunk)
            if size >= _MAX_JSON_ERROR_BYTES:
                break
    except Exception:
        # The body only refines the message; the content type already decided.
        pass
    return b"".join(chunks)[:_MAX_JSON_ERROR_BYTES]


def _json_error_fields(raw: bytes) -> tuple[str | None, str | None, str | None]:
    """Return (message, type, code) from an OpenAI-style JSON error body."""
    try:
        payload = cast(object, json.loads(raw.decode("utf-8", "ignore")))
    except Exception:
        return None, None, None
    if not isinstance(payload, dict):
        return None, None, None
    fields = cast(dict[str, object], payload)
    error = fields.get("error", fields)
    if isinstance(error, str):
        return error, None, None
    if not isinstance(error, dict):
        return None, None, None
    error_fields = cast(dict[str, object], error)
    message = error_fields.get("message")
    error_type = error_fields.get("type")
    error_code = error_fields.get("code")
    return (
        message if isinstance(message, str) else None,
        error_type if isinstance(error_type, str) else None,
        str(error_code) if isinstance(error_code, (str, int)) else None,
    )


async def ensure_event_stream(response: object, *, provider_label: str = "Provider") -> None:
    """Raise :class:`StreamContentTypeError` when a stream is an HTML or JSON document.

    Only definitive document types are rejected; a missing or unusual content
    type is left to the SSE parser so permissive local servers keep working.
    The raw body is never echoed, since it may be a sign-in page.
    """
    media_type = _media_type(getattr(response, "headers", None))
    if media_type is None or media_type == _EVENT_STREAM_MEDIA_TYPE:
        return
    status = _status_code(response)
    status_text = f"HTTP {status}" if status is not None else "HTTP status unknown"
    if media_type in _HTML_MEDIA_TYPES:
        raise StreamContentTypeError(
            f"{provider_label} returned an HTML page ({status_text}, {media_type}) "
            "instead of an event stream. The endpoint or a proxy in front of it "
            "likely requires sign-in (for example an expired Cloudflare Access "
            "token); re-authenticate or check the API base URL.",
            status_code=status,
            content_type=media_type,
            error_kind="auth",
            should_retry=False,
        )
    if not _is_json_media_type(media_type):
        return
    message, error_type, error_code = _json_error_fields(await _read_bounded(response))
    detail = f": {message.strip()[:_MAX_DETAIL_CHARS]}" if message and message.strip() else ""
    raise StreamContentTypeError(
        f"{provider_label} returned a JSON document ({status_text}) instead of an "
        f"event stream{detail}",
        status_code=status,
        content_type=media_type,
        error_kind=None,
        should_retry=None if (error_type or error_code) else False,
        error_type=error_type,
        error_code=error_code,
    )
