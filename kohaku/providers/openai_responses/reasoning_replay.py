"""Provider-tagged Responses reasoning items carried on in-memory assistant messages.

A Responses provider captures the encrypted reasoning items it produced and
attaches them to the assistant message under :data:`REASONING_REPLAY_KEY`.
When the next request inside the same turn is rebuilt from the transcript,
the converter replays those items only if the tag matches the target route.

The payload is private provider state. It must never reach canonical session
events, legacy session files, exports, traces, WebUI, or the Chat Completions
wire. Use :func:`strip_reasoning_replay` at every such boundary.

Payload shape (plain JSON so assistant messages stay deep-copyable)::

    {"provider": str, "model": str, "items": [{"type": "reasoning",
     "id": str?, "summary": list, "encrypted_content": str}, ...]}
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from typing import Any, cast

REASONING_REPLAY_KEY = "provider_reasoning"

ReasoningReplay = dict[str, Any]


def _object(value: object) -> dict[str, Any] | None:
    return cast(dict[str, Any], value) if isinstance(value, dict) else None


def _reasoning_item(value: object) -> dict[str, Any] | None:
    item = _object(value)
    if item is None or item.get("type") != "reasoning":
        return None
    encrypted = item.get("encrypted_content")
    if not isinstance(encrypted, str) or not encrypted:
        return None
    summary = item.get("summary")
    kept: dict[str, Any] = {
        "type": "reasoning",
        "summary": copy.deepcopy(cast(list[object], summary)) if isinstance(summary, list) else [],
        "encrypted_content": encrypted,
    }
    item_id = item.get("id")
    if isinstance(item_id, str) and item_id:
        kept["id"] = item_id
    return kept


def extract_reasoning_replay(
    output_items: Iterable[object],
    *,
    provider: str,
    model: str,
) -> ReasoningReplay | None:
    """Build a tagged payload from Responses output items, or None if none are replayable.

    Only reasoning items with non-empty encrypted_content are kept; plain
    summaries without the encrypted blob cannot be replayed statelessly.
    """
    items = [kept for raw in output_items if (kept := _reasoning_item(raw)) is not None]
    if not items or not provider or not model:
        return None
    return {"provider": provider, "model": model, "items": items}


def reasoning_replay_of(message: Mapping[str, Any]) -> ReasoningReplay | None:
    """Return the well-formed payload attached to *message*, if any."""
    payload = _object(message.get(REASONING_REPLAY_KEY))
    if payload is None:
        return None
    provider = payload.get("provider")
    model = payload.get("model")
    items = payload.get("items")
    if not isinstance(provider, str) or not isinstance(model, str) or not isinstance(items, list):
        return None
    return payload


def reasoning_replay_matches(payload: Mapping[str, Any], *, provider: str, model: str) -> bool:
    """True when *payload* was produced by the same provider route and model."""
    return payload.get("provider") == provider and payload.get("model") == model


def reasoning_input_items(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return Responses input items for replay, without server item IDs.

    Like Codex, the reasoning id is not sent: with store=false the server
    cannot resolve it, and the encrypted content is self-contained.
    """
    replay: list[dict[str, Any]] = []
    for raw in cast(list[object], payload.get("items") or []):
        item = _reasoning_item(raw)
        if item is None:
            continue
        item.pop("id", None)
        replay.append(item)
    return replay


def reasoning_replay_chars(payload: Mapping[str, Any]) -> int:
    """Total encrypted-content length, for request size estimates."""
    total = 0
    for raw in cast(list[object], payload.get("items") or []):
        item = _object(raw)
        if item is None:
            continue
        encrypted = item.get("encrypted_content")
        if isinstance(encrypted, str):
            total += len(encrypted)
    return total


def estimate_reasoning_replay_tokens(payload: Mapping[str, Any]) -> int:
    """Approximate input tokens a replayed payload costs.

    The encrypted blob is base64; Codex estimates its model cost from the
    decoded byte length. Use decoded bytes / 4 as a conservative token count.
    """
    return (reasoning_replay_chars(payload) * 3 // 4) // 4


def has_reasoning_replay(messages: Iterable[Mapping[str, Any]]) -> bool:
    """True when any message carries a reasoning replay payload."""
    return any(REASONING_REPLAY_KEY in message for message in messages)


def strip_reasoning_replay(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return *messages* with every reasoning replay payload removed.

    Messages without a payload are returned as the same objects; carrying
    messages are shallow-copied so callers' lists are never mutated.
    """
    if not has_reasoning_replay(messages):
        return messages
    stripped: list[dict[str, Any]] = []
    for message in messages:
        if REASONING_REPLAY_KEY in message:
            message = {k: v for k, v in message.items() if k != REASONING_REPLAY_KEY}
        stripped.append(message)
    return stripped
