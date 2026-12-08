"""Byte-stability of the Responses request prefix across consecutive turns (C3).

Prompt caching matches the longest identical prefix of the serialized request, so
every item already sent in turn N must serialize to the same bytes in turn N+1.
These tests build both requests through the real converters and provider body
builders and report the first differing item.
"""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from kohaku.providers.base import GenerationSettings, ProviderCallContext
from kohaku.providers.openai_codex_provider import OpenAICodexProvider
from kohaku.providers.openai_compat_provider import OpenAICompatProvider
from kohaku.providers.openai_responses import convert_messages
from kohaku.providers.registry import find_by_name

SYSTEM = {"role": "system", "content": "You are kohaku."}


def _call(call_id: str, name: str, arguments: Any) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _turn_n() -> list[dict[str, Any]]:
    """History as the runner holds it at the end of turn N."""
    return [
        SYSTEM,
        {"role": "user", "content": "read the file"},
        {
            "role": "assistant",
            "content": "reading",
            "tool_calls": [_call("call_1|fc_1", "read", '{"path": "a.txt", "limit": 5}')],
        },
        {"role": "tool", "tool_call_id": "call_1|fc_1", "content": "contents"},
        {"role": "assistant", "content": "done"},
    ]


def _turn_n1() -> list[dict[str, Any]]:
    return [*_turn_n(), {"role": "user", "content": "now the next"}]


def _serialize(item: Any) -> str:
    return json.dumps(item, sort_keys=False, ensure_ascii=False)


def _first_diff(a: list[Any], b: list[Any]) -> int | None:
    for index, (left, right) in enumerate(zip(a, b, strict=False)):
        if _serialize(left) != _serialize(right):
            return index
    return None


def _assert_prefix(first: list[Any], second: list[Any]) -> None:
    assert len(second) >= len(first)
    diff = _first_diff(first, second)
    assert diff is None, f"item {diff} changed:\n{_serialize(first[diff])}\n{_serialize(second[diff])}"


def test_converter_prefix_is_byte_stable_when_history_grows() -> None:
    instructions_a, items_a = convert_messages(_turn_n())
    instructions_b, items_b = convert_messages(_turn_n1())
    assert instructions_a == instructions_b
    _assert_prefix(items_a, items_b)


def test_item_ids_shift_only_when_a_non_rendering_message_precedes_them() -> None:
    """Positional ids (msg_<index>) are stable under append-only growth.

    A message that renders nothing (a developer message) renumbers the ids after
    it, but it also changes the request prefix, so it is not a cache-loss source
    in append-only flows. Nothing before it, and nothing when it is appended, moves.
    """
    plain = _turn_n()
    _, items_plain = convert_messages(plain)

    before = [plain[0], {"role": "developer", "content": "never rendered"}, *plain[1:]]
    _, items_before = convert_messages(before)
    assert [i.get("id") for i in items_plain if i.get("id", "").startswith("msg_")] == [
        "msg_2", "msg_4",
    ]
    assert [i.get("id") for i in items_before if i.get("id", "").startswith("msg_")] == [
        "msg_3", "msg_5",
    ]
    assert items_before[0] == items_plain[0]  # the user item before the shift is unchanged

    after = [*plain, {"role": "developer", "content": "never rendered"}]
    _, items_after = convert_messages(after)
    _assert_prefix(items_plain, items_after)


def test_tool_arguments_replay_canonically_whatever_the_provider_spacing() -> None:
    compact = _turn_n()
    spaced = _turn_n()
    spaced[2] = {
        **spaced[2],
        "tool_calls": [_call("call_1|fc_1", "read", '{"path":"a.txt",   "limit":5}')],
    }
    _, a = convert_messages(compact)
    _, b = convert_messages(spaced)
    assert [_serialize(i) for i in a] == [_serialize(i) for i in b]


def test_tool_output_blocks_serialize_deterministically() -> None:
    blocks = [{"type": "text", "text": "x"}]
    messages = [
        SYSTEM,
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "", "tool_calls": [_call("c1|fc_9", "read", "{}")]},
        {"role": "tool", "tool_call_id": "c1|fc_9", "content": blocks},
    ]
    _, first = convert_messages(messages)
    _, second = convert_messages(json.loads(json.dumps(messages)))
    assert [_serialize(i) for i in first] == [_serialize(i) for i in second]


# --- provider bodies --------------------------------------------------------


def _compat() -> OpenAICompatProvider:
    provider = OpenAICompatProvider(
        api_key="sk-test",
        api_base="https://api.openai.com/v1",
        default_model="gpt-6.2-sol",
        spec=find_by_name("openai"),
        api_type="responses",
    )
    provider.generation = GenerationSettings()
    client = MagicMock()
    client.api_key = "sk-test"
    client.responses.create = AsyncMock()
    provider._client = client
    return provider


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        },
    }
]


def test_compat_body_prefix_and_cache_key_are_stable() -> None:
    provider = _compat()
    context = ProviderCallContext(session_id="session-1")
    first = provider._build_responses_body(
        _turn_n(), TOOLS, None, 64, 0.7, None, None, context
    )
    second = provider._build_responses_body(
        _turn_n1(), TOOLS, None, 64, 0.7, None, None, context
    )
    assert first["instructions"] == second["instructions"]
    assert _serialize(first["tools"]) == _serialize(second["tools"])
    _assert_prefix(first["input"], second["input"])
    expected_key = hashlib.sha256(b"session-1").hexdigest()
    assert provider.supports_prompt_cache_key is True
    assert first["prompt_cache_key"] == second["prompt_cache_key"] == expected_key


@pytest.mark.asyncio
async def test_codex_wire_prefix_and_cache_key_are_stable(monkeypatch: pytest.MonkeyPatch) -> None:
    bodies: list[dict[str, Any]] = []
    headers_seen: list[dict[str, str]] = []

    async def fake_request(url: str, headers: dict[str, str], body: dict[str, Any], **_kw: Any) -> Any:
        from kohaku.providers.base import LLMResponse

        bodies.append(body)
        headers_seen.append(headers)
        return LLMResponse(content="ok")

    monkeypatch.setattr("kohaku.providers.openai_codex_provider._request_codex", fake_request)
    monkeypatch.setattr(
        "kohaku.providers.openai_codex_provider.get_codex_token",
        lambda **_kw: SimpleNamespace(account_id="acct", access="token"),
    )
    provider = OpenAICodexProvider(default_model="openai-codex/gpt-5.6-sol")
    context = ProviderCallContext(session_id="session-1")
    await provider.chat(_turn_n(), tools=TOOLS, max_tokens=64, provider_context=context)
    await provider.chat(_turn_n1(), tools=TOOLS, max_tokens=64, provider_context=context)
    first, second = bodies
    assert first["instructions"] == second["instructions"]
    assert _serialize(first["tools"]) == _serialize(second["tools"])
    _assert_prefix(first["input"], second["input"])
    expected_key = hashlib.sha256(b"session-1").hexdigest()
    assert first["prompt_cache_key"] == second["prompt_cache_key"] == expected_key
    assert headers_seen[0]["session-id"] == headers_seen[1]["session-id"] == expected_key
