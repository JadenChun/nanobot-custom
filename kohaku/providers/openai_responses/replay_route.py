"""Route identity, capability checks, and rejection matchers for Responses reasoning replay.

Companion to kohaku.providers.openai_responses.reasoning_replay (the payload
contract). This module owns the provider-side policy:

* Route tag: a payload is replayed only when its (provider, model) tag equals
  the target route. Every Responses provider computes the tag from the same two
  values: its _responses_state_provider() identity and the model name exactly
  as sent on the wire. Capture and send therefore cannot diverge.
* Capability: which models understand reasoning.context = "all_turns".
* Rejection matchers: narrow recognizers for the two 400s that mean a
  proxy/organization cannot take replayed reasoning or the context option, and
  the 400 that means a route does not accept the prompt_cache_key field.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, cast

from kohaku.providers.base import ProviderCallContext

ALL_TURNS_REASONING_CONTEXT = "all_turns"
ENCRYPTED_REASONING_INCLUDE = "reasoning.encrypted_content"


@dataclass(frozen=True, slots=True)
class ReplayTarget:
    """The provider route a Responses request is being built for."""

    provider: str
    model: str


def replay_target_for(
    provider: str,
    model: str,
    provider_context: ProviderCallContext | None,
    *,
    enabled: bool = True,
) -> ReplayTarget | None:
    """Return the replay target for a main request, or None when replay is off.

    Source-summary (auxiliary) requests never replay or capture reasoning: they
    are not part of the live model loop and must stay self-contained.
    """
    if not enabled or not provider or not model:
        return None
    if provider_context is not None and provider_context.source_summary_mode is not None:
        return None
    return ReplayTarget(provider=provider, model=model)


# ---------------------------------------------------------------------------
# Capability
# ---------------------------------------------------------------------------

_GPT_VERSION_RE = re.compile(r"(?:^|[^a-z0-9])gpt-(\d+)(?:\.(\d+))?(?![0-9.])")
_ALL_TURNS_MIN_VERSION = (5, 4)


def supports_all_turns_reasoning_context(model: str | None) -> bool:
    """True for GPT-5.4 and newer, including every GPT-6.x name.

    Route prefixes (codex/gpt-6.2-sol, openai-codex/gpt-5.6-sol, openai/gpt-5.4-mini)
    and deployment-style names that embed the model are accepted; gpt-5, gpt-5.3,
    gpt-4.1 and non-GPT names are not.
    """
    if not isinstance(cast(object, model), str) or not model:
        return False
    match = _GPT_VERSION_RE.search(model.lower())
    if match is None:
        return False
    version = (int(match.group(1)), int(match.group(2) or 0))
    return version >= _ALL_TURNS_MIN_VERSION


# ---------------------------------------------------------------------------
# Request-body helpers
# ---------------------------------------------------------------------------


def _is_replayed_reasoning_item(item: object) -> bool:
    if not isinstance(item, dict):
        return False
    record = cast(dict[str, Any], item)
    encrypted = record.get("encrypted_content")
    return record.get("type") == "reasoning" and isinstance(encrypted, str) and bool(encrypted)


def input_has_replayed_reasoning(items: Iterable[object]) -> bool:
    """True when a Responses input array carries replayable (encrypted) reasoning."""
    return any(_is_replayed_reasoning_item(item) for item in items)


def drop_replayed_reasoning_from_body(body: dict[str, Any]) -> bool:
    """Remove every encrypted reasoning item from body["input"] in place.

    Returns whether anything was removed. Plain DeepSeek-style reasoning items
    (no encrypted_content) are not replay and are kept.
    """
    raw_input = body.get("input")
    if not isinstance(raw_input, list):
        return False
    items = cast(list[object], raw_input)
    kept = [item for item in items if not _is_replayed_reasoning_item(item)]
    if len(kept) == len(items):
        return False
    body["input"] = kept
    return True


def drop_reasoning_context_from_body(body: dict[str, Any]) -> bool:
    """Remove reasoning.context from body in place; True if it was present."""
    reasoning = body.get("reasoning")
    if not isinstance(reasoning, dict) or "context" not in reasoning:
        return False
    options = {k: v for k, v in cast(dict[str, Any], reasoning).items() if k != "context"}
    if options:
        body["reasoning"] = options
    else:
        body.pop("reasoning", None)
    return True


# ---------------------------------------------------------------------------
# Rejection matchers
# ---------------------------------------------------------------------------

_REJECTION_STATUSES = frozenset({400, 422})
_INCLUDE_PARAM_RE = re.compile(r"""param["']?\s*[:=]\s*["']?include|["']include["']\s*[,\]]""")
_ENCRYPTED_REJECTION_MARKERS = (
    "could not be verified",
    "could not be decrypted",
    "could not be parsed",
    "could not be decoded",
    "failed to decrypt",
    "unable to decrypt",
    "cannot be decrypted",
    "decryption",
    "did not match",
    "is invalid",
    "invalid encrypted",
    "not valid",
    "verification failed",
)
_CONTEXT_REJECTION_MARKERS = (
    "unknown",
    "unsupported",
    "unrecognized",
    "not supported",
    "not permitted",
    "not allowed",
    "extra inputs",
    "unexpected",
    "invalid",
)
_REASONING_CONTEXT_RE = re.compile(r"reasoning\W{1,8}context\b")
_PROMPT_CACHE_KEY_RE = re.compile(r"prompt[\s_-]?cache[\s_-]?key")


def _error_status(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return status if isinstance(status, int) and not isinstance(status, bool) else None


def _error_text(exc: BaseException) -> str:
    parts: list[str] = []
    for value in (
        getattr(exc, "body", None),
        getattr(exc, "doc", None),
        getattr(getattr(exc, "response", None), "text", None),
        str(exc),
    ):
        if value is not None:
            parts.append(str(value))
    return " ".join(parts).lower()


def replay_rejection_in(status: int | None, text: str) -> bool:
    """Pure matcher: does this status and error text reject replayed reasoning?"""
    if status not in _REJECTION_STATUSES:
        return False
    text = text.lower()
    if "invalid_encrypted_content" in text:
        return True
    if "encrypted content" not in text and "encrypted_content" not in text:
        return False
    if _INCLUDE_PARAM_RE.search(text):
        return False
    return any(marker in text for marker in _ENCRYPTED_REJECTION_MARKERS)


def context_rejection_in(status: int | None, text: str) -> bool:
    """Pure matcher: does this status and error text reject reasoning.context?"""
    if status not in _REJECTION_STATUSES:
        return False
    text = text.lower()
    if _REASONING_CONTEXT_RE.search(text) is None:
        return False
    return any(marker in text for marker in _CONTEXT_REJECTION_MARKERS)


def is_reasoning_replay_rejection(exc: BaseException) -> bool:
    """True when a 400 says replayed encrypted reasoning cannot be accepted.

    Typical causes: a pooled key or organization that did not produce the blob,
    a proxy that rewrites items, or a different upstream account. Errors about
    the include parameter itself are not replay rejections. Transports that do
    not retain the raw error body set reasoning_replay_rejected on the exception.
    """
    if getattr(exc, "reasoning_replay_rejected", False) is True:
        return True
    return replay_rejection_in(_error_status(exc), _error_text(exc))


def is_reasoning_context_rejection(exc: BaseException) -> bool:
    """True when a 400 says the reasoning.context request field is not accepted."""
    if getattr(exc, "reasoning_context_rejected", False) is True:
        return True
    return context_rejection_in(_error_status(exc), _error_text(exc))


FALLBACK_REASONING_CONTEXT = "reasoning_context"
FALLBACK_REASONING_REPLAY = "reasoning_replay"


def prompt_cache_key_rejection_in(status: int | None, text: str) -> bool:
    """Pure matcher: does this status and error text reject prompt_cache_key?"""
    if status not in _REJECTION_STATUSES:
        return False
    text = text.lower()
    if _PROMPT_CACHE_KEY_RE.search(text) is None:
        return False
    return any(marker in text for marker in _CONTEXT_REJECTION_MARKERS)


def is_prompt_cache_key_rejection(exc: BaseException) -> bool:
    """True when a 400 says the prompt_cache_key request field is not accepted.

    Gateways that front an OpenAI Responses route but validate the body
    strictly reject the field by name. Transports that do not retain the raw
    error body set prompt_cache_key_rejected on the exception.
    """
    if getattr(exc, "prompt_cache_key_rejected", False) is True:
        return True
    return prompt_cache_key_rejection_in(_error_status(exc), _error_text(exc))


def drop_prompt_cache_key_from_body(body: dict[str, Any]) -> bool:
    """Remove prompt_cache_key from body in place; True if it was present."""
    return body.pop("prompt_cache_key", None) is not None


def apply_replay_fallback(
    body: dict[str, Any],
    exc: BaseException,
    retried: set[str],
) -> str | None:
    """Strip the replay feature a request error rejects, once per feature.

    Mutates *body* and returns the feature name (a FALLBACK_* constant) when a
    retry is warranted, else None. The caller records the name in *retried*,
    disables the feature for its route, and resends.
    """
    if (
        FALLBACK_REASONING_CONTEXT not in retried
        and is_reasoning_context_rejection(exc)
        and drop_reasoning_context_from_body(body)
    ):
        return FALLBACK_REASONING_CONTEXT
    if (
        FALLBACK_REASONING_REPLAY not in retried
        and is_reasoning_replay_rejection(exc)
        and drop_replayed_reasoning_from_body(body)
    ):
        return FALLBACK_REASONING_REPLAY
    return None


__all__ = [
    "ALL_TURNS_REASONING_CONTEXT",
    "ENCRYPTED_REASONING_INCLUDE",
    "FALLBACK_REASONING_CONTEXT",
    "FALLBACK_REASONING_REPLAY",
    "ReplayTarget",
    "apply_replay_fallback",
    "context_rejection_in",
    "drop_prompt_cache_key_from_body",
    "drop_reasoning_context_from_body",
    "drop_replayed_reasoning_from_body",
    "input_has_replayed_reasoning",
    "is_prompt_cache_key_rejection",
    "is_reasoning_context_rejection",
    "is_reasoning_replay_rejection",
    "prompt_cache_key_rejection_in",
    "replay_rejection_in",
    "replay_target_for",
    "supports_all_turns_reasoning_context",
]
