"""Reasoning replay through the concrete Responses providers (package A1).

Each provider captures encrypted reasoning from a finished response, tags it with
its route, and replays it in the next request of the same turn. These tests drive
the real request builders and response parsers against mocked SDK clients.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from kohaku.providers.base import GenerationSettings, ProviderCallContext
from kohaku.providers.openai_compat_provider import OpenAICompatProvider
from kohaku.providers.openai_responses.reasoning_replay import REASONING_REPLAY_KEY
from kohaku.providers.registry import find_by_name

BLOB = "ZW5jcnlwdGVkLWJsb2I="
BLOB_2 = "c2Vjb25kLWJsb2I="
API_BASE = "https://proxy.example.test/v1"


class _HTTPError(Exception):
    def __init__(self, status: int, body: str) -> None:
        super().__init__(body)
        self.status_code = status
        self.body = body


def _response(
    *, blob: str = BLOB, text: str = "done", call: bool = False, status: str = "completed"
) -> dict[str, Any]:
    output: list[dict[str, Any]] = [
        {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": blob}
    ]
    if call:
        output.append(
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "read",
                "arguments": "{}",
            }
        )
    else:
        output.append(
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text}],
            }
        )
    return {
        "status": status,
        "output": output,
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
    }


def _provider(
    model: str = "codex/gpt-6.2-sol",
    client: Any | None = None,
    **kwargs: Any,
) -> OpenAICompatProvider:
    provider = OpenAICompatProvider(
        api_key="sk-test",
        api_base=API_BASE,
        default_model=model,
        extra_headers={"X-Proxy": "1"},
        spec=find_by_name("openai"),
        api_type="responses",
        **kwargs,
    )
    provider.generation = GenerationSettings()
    provider._client = client or _client([_response()])
    return provider


def _client(responses: list[Any]) -> MagicMock:
    client = MagicMock()
    client.api_key = "sk-test"
    client.responses.create = AsyncMock(side_effect=responses)
    client.chat.completions.create = AsyncMock()
    return client


def _calls(client: MagicMock) -> list[dict[str, Any]]:
    return [call.kwargs for call in client.responses.create.await_args_list]


def _reasoning_blobs(body: dict[str, Any]) -> list[str]:
    return [
        item["encrypted_content"]
        for item in body["input"]
        if isinstance(item, dict) and item.get("type") == "reasoning"
    ]


def _assistant_from(result: Any) -> dict[str, Any]:
    from kohaku.utils.helpers import build_assistant_message

    return build_assistant_message(
        result.content,
        tool_calls=[call.to_openai_tool_call() for call in result.tool_calls] or None,
        reasoning_content=result.reasoning_content,
        reasoning_replay=result.reasoning_replay,
    )


_TURN = [
    {"role": "system", "content": "be brief"},
    {"role": "user", "content": "read the file"},
]


async def _first_then_second(
    provider: OpenAICompatProvider,
    **chat_kwargs: Any,
) -> tuple[Any, list[dict[str, Any]]]:
    first = await provider.chat(messages=list(_TURN), max_tokens=64, **chat_kwargs)
    followup = [
        *_TURN,
        _assistant_from(first),
        {"role": "tool", "tool_call_id": "call_1|fc_1", "content": "contents"},
    ]
    await provider.chat(messages=followup, max_tokens=64, **chat_kwargs)
    return first, followup


# ---------------------------------------------------------------------------
# Compat provider: capture and replay
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_compat_captures_then_replays_in_next_request() -> None:
    client = _client([_response(call=True), _response()])
    provider = _provider(client=client)

    first, _ = await _first_then_second(provider)

    assert first.reasoning_replay is not None
    assert first.reasoning_replay["model"] == "codex/gpt-6.2-sol"
    assert first.reasoning_replay["provider"] == provider._responses_state_provider()
    assert first.reasoning_replay["items"][0]["encrypted_content"] == BLOB

    sent_first, sent_second = _calls(client)
    assert _reasoning_blobs(sent_first) == []
    assert _reasoning_blobs(sent_second) == [BLOB]
    for sent in (sent_first, sent_second):
        assert sent["store"] is False
        assert "reasoning.encrypted_content" in sent["include"]
    assert sent_second["reasoning"]["context"] == "all_turns"
    assert "context" not in sent_first.get("reasoning", {})
    reasoning_item = next(i for i in sent_second["input"] if i.get("type") == "reasoning")
    assert "id" not in reasoning_item
    assert sent_second["input"].index(reasoning_item) < next(
        n for n, i in enumerate(sent_second["input"]) if i.get("type") == "function_call"
    )


@pytest.mark.asyncio
async def test_compat_replays_for_text_only_answers() -> None:
    client = _client([_response(text="first answer"), _response(text="second")])
    provider = _provider(client=client)
    first = await provider.chat(messages=list(_TURN), max_tokens=64)
    await provider.chat(
        messages=[
            *_TURN,
            _assistant_from(first),
            {"role": "user", "content": "and now?"},
        ],
        max_tokens=64,
    )
    assert _reasoning_blobs(_calls(client)[1]) == [BLOB]


@pytest.mark.asyncio
async def test_compat_old_model_gets_no_context_and_no_include_by_capability() -> None:
    client = _client([_response(call=True), _response()])
    provider = _provider("gpt-5.3", client=client)
    await _first_then_second(provider)
    _, second = _calls(client)
    assert "context" not in second.get("reasoning", {})


@pytest.mark.asyncio
async def test_compat_summary_requests_neither_capture_nor_replay() -> None:
    client = _client([_response(call=True), _response()])
    provider = _provider(client=client)
    summary = ProviderCallContext(source_summary_mode="summarize")  # type: ignore[arg-type]
    first = await provider.chat(messages=list(_TURN), max_tokens=64, provider_context=summary)
    assert first.reasoning_replay is None

    carrying = [
        *_TURN,
        {
            "role": "assistant",
            "content": "x",
            REASONING_REPLAY_KEY: {
                "provider": provider._responses_state_provider(),
                "model": "codex/gpt-6.2-sol",
                "items": [{"type": "reasoning", "summary": [], "encrypted_content": BLOB}],
            },
        },
        {"role": "user", "content": "go on"},
    ]
    await provider.chat(messages=carrying, max_tokens=64, provider_context=summary)
    assert _reasoning_blobs(_calls(client)[1]) == []
    assert "context" not in _calls(client)[1].get("reasoning", {})


@pytest.mark.asyncio
async def test_compat_cross_model_tag_mismatch_drops_reasoning() -> None:
    client = _client([_response(call=True), _response()])
    provider = _provider(client=client)
    first = await provider.chat(messages=list(_TURN), max_tokens=64)
    assert first.reasoning_replay is not None

    await provider.chat(
        messages=[*_TURN, _assistant_from(first), {"role": "user", "content": "next"}],
        model="gpt-5.4",
        max_tokens=64,
    )
    assert _reasoning_blobs(_calls(client)[1]) == []


@pytest.mark.asyncio
async def test_compat_other_route_does_not_replay_foreign_payload() -> None:
    client = _client([_response(call=True), _response()])
    mine = _provider(client=client)
    first = await mine.chat(messages=list(_TURN), max_tokens=64)

    other_client = _client([_response()])
    other = OpenAICompatProvider(
        api_key="sk-test",
        api_base="https://other.example.test/v1",
        default_model="codex/gpt-6.2-sol",
        spec=find_by_name("openai"),
        api_type="responses",
    )
    other._client = other_client
    await other.chat(
        messages=[*_TURN, _assistant_from(first), {"role": "user", "content": "next"}],
        max_tokens=64,
    )
    assert _reasoning_blobs(_calls(other_client)[0]) == []


@pytest.mark.asyncio
async def test_compat_extra_body_model_override_is_the_tag() -> None:
    client = _client([_response(call=True), _response()])
    provider = _provider(client=client, extra_body={"model": "gpt-6.2-sol"})
    first, _ = await _first_then_second(provider)
    assert first.reasoning_replay is not None
    assert first.reasoning_replay["model"] == "gpt-6.2-sol"
    assert _reasoning_blobs(_calls(client)[1]) == [BLOB]


@pytest.mark.asyncio
async def test_compat_incomplete_response_is_not_captured() -> None:
    incomplete = _response()
    incomplete["status"] = "incomplete"
    incomplete["incomplete_details"] = {"reason": "max_output_tokens"}
    provider = _provider(client=_client([incomplete]))
    result = await provider.chat(messages=list(_TURN), max_tokens=64)
    assert result.reasoning_replay is None


@pytest.mark.asyncio
async def test_compat_chat_completions_wire_never_carries_payload() -> None:
    provider = OpenAICompatProvider(
        api_key="sk-test",
        api_base=API_BASE,
        default_model="gpt-4o",
        spec=find_by_name("openai"),
        api_type="chat_completions",
    )
    provider.generation = GenerationSettings()
    client = MagicMock()
    client.api_key = "sk-test"
    client.chat.completions.create = AsyncMock(
        return_value={
            "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    )
    provider._client = client
    payload = {
        "provider": "x",
        "model": "gpt-4o",
        "items": [{"type": "reasoning", "summary": [], "encrypted_content": BLOB}],
    }
    await provider.chat(
        messages=[
            *_TURN,
            {"role": "assistant", "content": "hi", REASONING_REPLAY_KEY: payload},
            {"role": "user", "content": "more"},
        ],
        max_tokens=16,
    )
    wire = json.dumps(client.chat.completions.create.await_args.kwargs, default=str)
    assert BLOB not in wire
    assert REASONING_REPLAY_KEY not in wire


# ---------------------------------------------------------------------------
# Compat provider: stream capture
# ---------------------------------------------------------------------------


class _Stream:
    def __init__(self, events: list[Any]) -> None:
        self._events = events

    def __aiter__(self) -> _Stream:
        self._iter = iter(self._events)
        return self

    async def __anext__(self) -> Any:
        try:
            return next(self._iter)
        except StopIteration:
            raise StopAsyncIteration from None

    async def close(self) -> None:
        return None


def _stream_for(response: dict[str, Any]) -> _Stream:
    events: list[Any] = [
        SimpleNamespace(type="response.output_item.done", output_index=i, item=item)
        for i, item in enumerate(response["output"])
    ]
    events.append(
        SimpleNamespace(
            type="response.completed",
            response=SimpleNamespace(
                status="completed", usage=None, output=response["output"]
            ),
        )
    )
    return _Stream(events)


@pytest.mark.asyncio
async def test_compat_stream_captures_and_replays() -> None:
    client = _client([_stream_for(_response(call=True)), _stream_for(_response())])
    provider = _provider(client=client)
    first = await provider.chat_stream(messages=list(_TURN), max_tokens=64)
    assert first.reasoning_replay is not None
    assert first.reasoning_replay["items"][0]["encrypted_content"] == BLOB

    await provider.chat_stream(
        messages=[
            *_TURN,
            _assistant_from(first),
            {"role": "tool", "tool_call_id": "call_1|fc_1", "content": "c"},
        ],
        max_tokens=64,
    )
    sent_second = _calls(client)[1]
    assert _reasoning_blobs(sent_second) == [BLOB]
    assert sent_second["reasoning"]["context"] == "all_turns"
    assert sent_second["stream"] is True


@pytest.mark.asyncio
async def test_compat_stream_summary_mode_does_not_capture() -> None:
    client = _client([_stream_for(_response())])
    provider = _provider(client=client)
    summary = ProviderCallContext(source_summary_mode="summarize")  # type: ignore[arg-type]
    result = await provider.chat_stream(
        messages=list(_TURN), max_tokens=64, provider_context=summary
    )
    assert result.reasoning_replay is None


# ---------------------------------------------------------------------------
# Compat provider: rejection retries
# ---------------------------------------------------------------------------

_CONTEXT_REJECTION = _HTTPError(400, "Unknown parameter: 'reasoning.context'.")
_REPLAY_REJECTION = _HTTPError(
    400, '{"error": {"code": "invalid_encrypted_content", "message": "could not be verified"}}'
)


async def _carrying_turn(provider: OpenAICompatProvider, client: MagicMock) -> Any:
    first = await provider.chat(messages=list(_TURN), max_tokens=64)
    return first, [
        *_TURN,
        _assistant_from(first),
        {"role": "tool", "tool_call_id": "call_1|fc_1", "content": "c"},
    ]


@pytest.mark.asyncio
async def test_compat_context_rejection_retries_without_context_and_sticks() -> None:
    client = _client([_response(call=True), _CONTEXT_REJECTION, _response(), _response()])
    provider = _provider(client=client)
    _, followup = await _carrying_turn(provider, client)

    await provider.chat(messages=followup, max_tokens=64)
    first_try, retry = _calls(client)[1], _calls(client)[2]
    assert first_try["reasoning"]["context"] == "all_turns"
    assert "context" not in retry.get("reasoning", {})
    assert _reasoning_blobs(retry) == [BLOB]
    assert provider._reasoning_context_available is False
    assert provider._reasoning_replay_available is True

    await provider.chat(messages=followup, max_tokens=64)
    assert "context" not in _calls(client)[3].get("reasoning", {})
    assert _reasoning_blobs(_calls(client)[3]) == [BLOB]


@pytest.mark.asyncio
async def test_compat_replay_rejection_retries_without_reasoning_and_sticks() -> None:
    client = _client([_response(call=True), _REPLAY_REJECTION, _response(), _response()])
    provider = _provider(client=client)
    _, followup = await _carrying_turn(provider, client)

    result = await provider.chat(messages=followup, max_tokens=64)
    assert result.finish_reason == "stop"
    retry = _calls(client)[2]
    assert _reasoning_blobs(retry) == []
    assert provider._reasoning_replay_available is False

    # Disabled for this instance: later requests neither replay nor capture.
    again = await provider.chat(messages=followup, max_tokens=64)
    assert _reasoning_blobs(_calls(client)[3]) == []
    assert again.reasoning_replay is None


@pytest.mark.asyncio
async def test_compat_second_failure_of_same_feature_is_raised_as_error() -> None:
    client = _client(
        [_response(call=True), _REPLAY_REJECTION, _REPLAY_REJECTION]
    )
    provider = _provider(client=client)
    _, followup = await _carrying_turn(provider, client)
    result = await provider.chat(messages=followup, max_tokens=64)
    assert result.finish_reason == "error"
    assert len(_calls(client)) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [429, 500, 503])
async def test_compat_unrelated_errors_are_not_treated_as_rejections(status: int) -> None:
    client = _client([_response(call=True), _HTTPError(status, "invalid_encrypted_content")])
    provider = _provider(client=client)
    _, followup = await _carrying_turn(provider, client)
    result = await provider.chat(messages=followup, max_tokens=64)
    assert result.finish_reason == "error"
    assert provider._reasoning_replay_available is True
    assert len(_calls(client)) == 2


@pytest.mark.asyncio
async def test_compat_single_attempt_does_not_retry() -> None:
    client = _client([_response(call=True), _REPLAY_REJECTION])
    provider = _provider(client=client)
    _, followup = await _carrying_turn(provider, client)
    ctx = ProviderCallContext(single_attempt=True)
    result = await provider.chat(messages=followup, max_tokens=64, provider_context=ctx)
    assert result.finish_reason == "error"
    assert len(_calls(client)) == 2
    assert provider._reasoning_replay_available is True


# ---------------------------------------------------------------------------
# include=["reasoning.encrypted_content"] must be sent whenever the route can replay
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("effort", [None, "none", "low", "high"])
@pytest.mark.parametrize("model", ["codex/gpt-6.2-sol", "gpt-6.2-sol", "gpt-5.4", "gpt-5.6"])
async def test_compat_include_is_sent_for_capable_models_with_or_without_effort(
    model: str, effort: str | None
) -> None:
    client = _client([_response()])
    provider = _provider(model, client=client)
    result = await provider.chat(
        messages=list(_TURN), max_tokens=64, reasoning_effort=effort
    )
    assert "reasoning.encrypted_content" in _calls(client)[0]["include"]
    assert result.reasoning_replay is not None


@pytest.mark.asyncio
async def test_compat_include_follows_the_wire_model_for_aliases() -> None:
    client = _client([_response(call=True), _response()])
    provider = _provider("cliproxy-sol", client=client, extra_body={"model": "gpt-6.2-sol"})
    first, _ = await _first_then_second(provider)
    sent_first, sent_second = _calls(client)
    assert "reasoning.encrypted_content" in sent_first["include"]
    assert first.reasoning_replay is not None
    assert _reasoning_blobs(sent_second) == [BLOB]
    assert sent_second["reasoning"]["context"] == "all_turns"


@pytest.mark.asyncio
async def test_compat_include_is_not_sent_for_non_reasoning_models_without_effort() -> None:
    client = _client([_response()])
    provider = _provider("gpt-4.1", client=client)
    await provider.chat(messages=list(_TURN), max_tokens=64)
    assert "include" not in _calls(client)[0]
