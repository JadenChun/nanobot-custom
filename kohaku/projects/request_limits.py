"""Mutation body limits shared by the HTTP and socket ingress paths."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from kohaku.remote.operations import OperationRegistryError, load_registry

DEFAULT_MUTATION_REQUEST_BYTES = 65_536
# Session keys embed channel conversation ids, some of which are long.
MAX_SESSION_KEY_CHARS = 1024
ORIGIN_FIELD_LIMITS: tuple[tuple[str, int], ...] = (
    ("store_identity", 128),
    ("session_key", MAX_SESSION_KEY_CHARS),
    ("incarnation", 128),
)


def origin_field_error(values: Mapping[str, object], *, label: str) -> str | None:
    """Return a validation message when a client-supplied origin exceeds its limits."""
    for field, maximum in ORIGIN_FIELD_LIMITS:
        value = values.get(field)
        if isinstance(value, str) and len(value) > maximum:
            return f"{label}.{field} allows at most {maximum} characters"
    return None


def mutation_payload_error(
    action: str,
    size_bytes: int,
    *,
    fallback_max_bytes: int | None = DEFAULT_MUTATION_REQUEST_BYTES,
) -> tuple[int, dict[str, Any]] | None:
    """Check byte length before a caller decodes or parses an HTTP body.

    Non-Projects socket operations can opt out of the fallback to preserve their
    existing behavior when the registry doesn't declare a request limit.
    """
    try:
        spec = load_registry().mutations.get(action)
    except OperationRegistryError:
        spec = None
    maximum = (
        spec.max_request_bytes
        if spec is not None and spec.max_request_bytes is not None
        else fallback_max_bytes
    )
    if maximum is None or size_bytes <= maximum:
        return None
    return 413, {
        "error": "request_too_large",
        "detail": f"Request body exceeds the {maximum}-byte limit.",
        "details": {"max_bytes": maximum},
    }
