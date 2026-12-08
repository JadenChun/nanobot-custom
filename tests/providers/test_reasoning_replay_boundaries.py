"""Reasoning replay isolation and pass-through at the provider boundaries (package A1).

The encrypted payload is private Responses state. It must not reach non-Responses
wires, and the wrappers around a leaf provider must hand it through untouched.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from kohaku.providers.anthropic_provider import AnthropicProvider
from kohaku.providers.base import LLMProvider, LLMResponse
from kohaku.providers.bedrock_provider import BedrockProvider
from kohaku.providers.conversation_state import ProviderConversationStateController
from kohaku.providers.legacy_fallback_provider import LegacyFallbackProvider
from kohaku.providers.openai_responses.reasoning_replay import REASONING_REPLAY_KEY
from kohaku.providers.pooled_provider import PooledProvider

BLOB = "U0VDUkVULUJMT0ItRE8tTk9ULUxFQUs="


def _payload(model: str = "m") -> dict[str, Any]:
    return {
        "provider": "p",
        "model": model,
        "items": [
            {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": BLOB}
        ],
    }


def _history() -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "read the file"},
        {
            "role": "assistant",
            "content": "calling",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read", "arguments": "{}"},
                }
            ],
            REASONING_REPLAY_KEY: _payload(),
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "contents"},
        {"role": "user", "content": "thanks"},
    ]


def _assert_clean(wire: object) -> None:
    dumped = json.dumps(wire, default=str)
    assert BLOB not in dumped
    assert REASONING_REPLAY_KEY not in dumped


# ---------------------------------------------------------------------------
# Non-Responses wires
# ---------------------------------------------------------------------------


def test_anthropic_wire_never_carries_the_payload() -> None:
    provider = AnthropicProvider(api_key="sk-test")
    kwargs = provider._build_kwargs(
        _history(), None, "claude-opus-5-5", 256, 0.2, None, None
    )
    assert kwargs["messages"]
    _assert_clean(kwargs)


def test_bedrock_wire_never_carries_the_payload() -> None:
    provider = BedrockProvider.__new__(BedrockProvider)
    system, converted = provider._convert_messages(_history())
    assert converted
    _assert_clean([system, converted])


# ---------------------------------------------------------------------------
# Wrappers pass the payload through
# ---------------------------------------------------------------------------


class _Scripted(LLMProvider):
    def __init__(self, responses: list[LLMResponse], key: str = "k") -> None:
        super().__init__(api_key=key, provider_name="fixture")
        self.responses = list(responses)

    def get_default_model(self) -> str:
        return "fixture-model"

    async def chat(self, **_kwargs: Any) -> LLMResponse:
        return self.responses.pop(0)

    async def chat_with_retry(self, *_args: Any, **_kwargs: Any) -> LLMResponse:
        return self.responses.pop(0)

    async def chat_stream(self, **_kwargs: Any) -> LLMResponse:
        return self.responses.pop(0)

    async def chat_stream_with_retry(self, *_args: Any, **_kwargs: Any) -> LLMResponse:
        return self.responses.pop(0)


def _with_payload(content: str = "ok") -> LLMResponse:
    return LLMResponse(content=content, reasoning_replay=_payload("fixture-model"))


@pytest.mark.asyncio
async def test_legacy_fallback_passes_payload_from_the_primary() -> None:
    primary = _Scripted([_with_payload()])
    fallback = _Scripted([])
    provider = LegacyFallbackProvider(
        primary, [SimpleNamespace(model="b", context_window_tokens=8192)], lambda _preset: fallback
    )
    response = await provider.chat_with_retry(messages=[{"role": "user", "content": "hi"}])
    assert response.reasoning_replay == _payload("fixture-model")


@pytest.mark.asyncio
async def test_legacy_fallback_passes_payload_from_the_fallback_route() -> None:
    primary = _Scripted(
        [
            LLMResponse(
                content="Error: 402 Payment Required",
                finish_reason="error",
            )
        ]
    )
    fallback = _Scripted([_with_payload("fallback")])
    provider = LegacyFallbackProvider(
        primary, [SimpleNamespace(model="b", context_window_tokens=8192)], lambda _preset: fallback
    )
    response = await provider.chat_with_retry(messages=[{"role": "user", "content": "hi"}])
    assert response.content == "fallback"
    assert response.reasoning_replay == _payload("fixture-model")


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_pooled_provider_passes_payload_through(stream: bool) -> None:
    leaf = _Scripted([_with_payload()], key="a")
    pool = PooledProvider([leaf], ["a"])
    messages = [{"role": "user", "content": "hi"}]
    response = await (
        pool.chat_stream(messages=messages) if stream else pool.chat(messages=messages)
    )
    assert response.reasoning_replay == _payload("fixture-model")


# ---------------------------------------------------------------------------
# Controller identity and usage estimates
# ---------------------------------------------------------------------------


def test_portable_identity_ignores_the_payload() -> None:
    live = _history()
    restored = [{k: v for k, v in m.items() if k != REASONING_REPLAY_KEY} for m in live]
    portable = ProviderConversationStateController._portable_messages
    assert portable(live) == portable(restored)
    assert all(REASONING_REPLAY_KEY not in m for m in portable(live))
    assert REASONING_REPLAY_KEY in live[2]


def test_estimated_usage_counts_the_replay_payload() -> None:
    provider = _Scripted([])
    kwargs: dict[str, Any] = {"messages": [{"role": "user", "content": "hi"}]}
    plain = provider._usage_for_call(LLMResponse(content="ok"), kwargs)
    big = _payload()
    big["items"][0]["encrypted_content"] = "A" * 40_000
    with_replay = provider._usage_for_call(
        LLMResponse(content="ok", reasoning_replay=big), kwargs
    )
    assert plain is not None and with_replay is not None
    assert with_replay.output_tokens > plain.output_tokens + 1_000
