"""Reasoning replay through the Azure OpenAI and ChatGPT Codex providers (package A1)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from kohaku.providers.azure_openai_provider import AzureOpenAIProvider
from kohaku.providers.base import ProviderCallContext
from kohaku.providers.openai_codex_provider import OpenAICodexProvider
from kohaku.utils.helpers import build_assistant_message

BLOB = "ZW5jcnlwdGVkLWJsb2I="
BLOB_2 = "c2Vjb25kLWJsb2I="

_TURN = [
    {"role": "system", "content": "be brief"},
    {"role": "user", "content": "read the file"},
]


def _output(*, blob: str = BLOB, call: bool = True) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = [
        {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": blob}
    ]
    if call:
        items.append(
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "read",
                "arguments": "{}",
            }
        )
    else:
        items.append(
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "done"}],
            }
        )
    return items


def _followup(result: Any) -> list[dict[str, Any]]:
    assistant = build_assistant_message(
        result.content,
        tool_calls=[call.to_openai_tool_call() for call in result.tool_calls] or None,
        reasoning_content=result.reasoning_content,
        reasoning_replay=result.reasoning_replay,
    )
    return [
        *_TURN,
        assistant,
        {"role": "tool", "tool_call_id": "call_1|fc_1", "content": "contents"},
    ]


def _blobs(items: list[Any]) -> list[str]:
    return [
        item["encrypted_content"]
        for item in items
        if isinstance(item, dict) and item.get("type") == "reasoning"
    ]


class _HTTPError(Exception):
    def __init__(self, status: int, body: str) -> None:
        super().__init__(body)
        self.status_code = status
        self.body = body


CONTEXT_REJECTION = "Unknown parameter: 'reasoning.context'."
REPLAY_REJECTION = '{"error": {"code": "invalid_encrypted_content", "message": "could not be verified"}}'


# ---------------------------------------------------------------------------
# Azure OpenAI
# ---------------------------------------------------------------------------


def _sdk_response(output: list[dict[str, Any]]) -> MagicMock:
    resp = MagicMock()
    resp.model_dump = MagicMock(
        return_value={
            "output": output,
            "status": "completed",
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        }
    )
    return resp


def _azure(responses: list[Any], deployment: str = "gpt-6.2-sol") -> AzureOpenAIProvider:
    provider = AzureOpenAIProvider(
        api_key="k",
        api_base="https://test.openai.azure.com",
        default_model=deployment,
    )
    provider._client.responses = MagicMock()
    provider._client.responses.create = AsyncMock(side_effect=responses)
    return provider


def _azure_calls(provider: AzureOpenAIProvider) -> list[dict[str, Any]]:
    return [c.kwargs for c in provider._client.responses.create.await_args_list]


@pytest.mark.asyncio
async def test_azure_captures_tags_and_replays() -> None:
    provider = _azure([_sdk_response(_output()), _sdk_response(_output(call=False))])
    first = await provider.chat(list(_TURN), max_tokens=64)
    assert first.reasoning_replay is not None
    assert first.reasoning_replay["model"] == "gpt-6.2-sol"
    assert first.reasoning_replay["provider"] == provider._responses_state_provider()

    await provider.chat(_followup(first), max_tokens=64)
    sent_first, sent_second = _azure_calls(provider)
    assert _blobs(sent_first["input"]) == []
    assert _blobs(sent_second["input"]) == [BLOB]
    assert sent_second["store"] is False
    assert "reasoning.encrypted_content" in sent_second["include"]
    assert sent_second["reasoning"]["context"] == "all_turns"
    assert "context" not in sent_first.get("reasoning", {})


@pytest.mark.asyncio
async def test_azure_different_deployment_does_not_replay() -> None:
    provider = _azure([_sdk_response(_output()), _sdk_response(_output(call=False))])
    first = await provider.chat(list(_TURN), max_tokens=64)
    await provider.chat(_followup(first), model="gpt-5.4", max_tokens=64)
    assert _blobs(_azure_calls(provider)[1]["input"]) == []


@pytest.mark.asyncio
async def test_azure_summary_mode_neither_captures_nor_replays() -> None:
    provider = _azure([_sdk_response(_output()), _sdk_response(_output(call=False))])
    summary = ProviderCallContext(source_summary_mode="summarize")  # type: ignore[arg-type]
    first = await provider.chat(list(_TURN), max_tokens=64, provider_context=summary)
    assert first.reasoning_replay is None


@pytest.mark.asyncio
async def test_azure_context_rejection_retries_and_sticks() -> None:
    provider = _azure(
        [
            _sdk_response(_output()),
            _HTTPError(400, CONTEXT_REJECTION),
            _sdk_response(_output(call=False)),
            _sdk_response(_output(call=False)),
        ]
    )
    first = await provider.chat(list(_TURN), max_tokens=64)
    messages = _followup(first)
    await provider.chat(messages, max_tokens=64)
    calls = _azure_calls(provider)
    assert calls[1]["reasoning"]["context"] == "all_turns"
    assert "context" not in calls[2].get("reasoning", {})
    assert _blobs(calls[2]["input"]) == [BLOB]
    assert provider._reasoning_context_available is False

    await provider.chat(messages, max_tokens=64)
    assert "context" not in _azure_calls(provider)[3].get("reasoning", {})


@pytest.mark.asyncio
async def test_azure_replay_rejection_retries_without_reasoning_and_sticks() -> None:
    provider = _azure(
        [
            _sdk_response(_output()),
            _HTTPError(400, REPLAY_REJECTION),
            _sdk_response(_output(call=False)),
            _sdk_response(_output(call=False)),
        ]
    )
    first = await provider.chat(list(_TURN), max_tokens=64)
    messages = _followup(first)
    result = await provider.chat(messages, max_tokens=64)
    assert result.finish_reason == "stop"
    assert _blobs(_azure_calls(provider)[2]["input"]) == []
    assert provider._reasoning_replay_available is False

    again = await provider.chat(messages, max_tokens=64)
    assert _blobs(_azure_calls(provider)[3]["input"]) == []
    assert again.reasoning_replay is None


@pytest.mark.asyncio
async def test_azure_second_rejection_surfaces_as_error() -> None:
    provider = _azure(
        [_sdk_response(_output()), _HTTPError(400, REPLAY_REJECTION), _HTTPError(400, REPLAY_REJECTION)]
    )
    first = await provider.chat(list(_TURN), max_tokens=64)
    result = await provider.chat(_followup(first), max_tokens=64)
    assert result.finish_reason == "error"
    assert len(_azure_calls(provider)) == 3


# ---------------------------------------------------------------------------
# ChatGPT Codex (real _request_codex over a mock transport)
# ---------------------------------------------------------------------------


def _sse(output: list[dict[str, Any]]) -> str:
    chunks = [
        {"type": "response.output_item.done", "output_index": i, "item": item}
        for i, item in enumerate(output)
    ]
    chunks.append(
        {
            "type": "response.completed",
            "response": {"status": "completed", "output": output, "usage": None},
        }
    )
    return "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)


class _Wire:
    """A scripted Codex endpoint: each entry is an SSE body or an (status, text) error."""

    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.bodies: list[dict[str, Any]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        step = self.script.pop(0)
        if isinstance(step, tuple):
            status, text = step
            return httpx.Response(status, text=text, request=request)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, text=step, request=request
        )


def _install_wire(monkeypatch: pytest.MonkeyPatch, script: list[Any]) -> _Wire:
    wire = _Wire(script)
    original = httpx.AsyncClient

    def fake_client(*, timeout: float, verify: Any = True, **_kwargs: object) -> httpx.AsyncClient:
        return original(transport=httpx.MockTransport(wire.handler), timeout=timeout)

    monkeypatch.setattr("kohaku.providers.openai_codex_provider.httpx.AsyncClient", fake_client)
    monkeypatch.setattr(
        "kohaku.providers.openai_codex_provider.get_codex_token",
        lambda **_kwargs: SimpleNamespace(account_id="acct", access="token"),
    )
    return wire


@pytest.mark.asyncio
async def test_codex_captures_tags_and_replays(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = _install_wire(monkeypatch, [_sse(_output()), _sse(_output(call=False))])
    provider = OpenAICodexProvider(default_model="openai-codex/gpt-5.6-sol")
    first = await provider.chat(list(_TURN), max_tokens=64)

    assert first.reasoning_replay is not None
    assert first.reasoning_replay["model"] == "gpt-5.6-sol"
    assert first.reasoning_replay["provider"] == provider._responses_state_provider()

    await provider.chat(_followup(first), max_tokens=64)
    sent_first, sent_second = wire.bodies
    assert "reasoning.encrypted_content" in sent_first["include"]
    assert _blobs(sent_first["input"]) == []
    assert _blobs(sent_second["input"]) == [BLOB]
    assert sent_second["store"] is False
    assert sent_second["reasoning"]["context"] == "all_turns"
    assert all("id" not in i for i in sent_second["input"] if i.get("type") == "reasoning")


@pytest.mark.asyncio
async def test_codex_summary_mode_does_not_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = _install_wire(monkeypatch, [_sse(_output()), _sse(_output(call=False))])
    provider = OpenAICodexProvider(default_model="openai-codex/gpt-5.6-sol")
    first = await provider.chat(list(_TURN), max_tokens=64)
    summary = ProviderCallContext(source_summary_mode="summarize")  # type: ignore[arg-type]
    result = await provider.chat(_followup(first), max_tokens=64, provider_context=summary)
    assert result.reasoning_replay is None
    assert _blobs(wire.bodies[1]["input"]) == []
    assert "context" not in wire.bodies[1].get("reasoning", {})


@pytest.mark.asyncio
async def test_codex_other_model_does_not_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = _install_wire(monkeypatch, [_sse(_output()), _sse(_output(call=False))])
    provider = OpenAICodexProvider(default_model="openai-codex/gpt-5.6-sol")
    first = await provider.chat(list(_TURN), max_tokens=64)
    await provider.chat(_followup(first), model="openai-codex/gpt-5.4", max_tokens=64)
    assert _blobs(wire.bodies[1]["input"]) == []


@pytest.mark.asyncio
async def test_codex_context_rejection_retries_and_sticks(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = _install_wire(
        monkeypatch,
        [
            _sse(_output()),
            (400, json.dumps({"error": {"message": CONTEXT_REJECTION}})),
            _sse(_output(call=False)),
            _sse(_output(call=False)),
        ],
    )
    provider = OpenAICodexProvider(default_model="openai-codex/gpt-5.6-sol")
    first = await provider.chat(list(_TURN), max_tokens=64)
    messages = _followup(first)
    result = await provider.chat(messages, max_tokens=64)
    assert result.finish_reason == "stop"
    assert wire.bodies[1]["reasoning"]["context"] == "all_turns"
    assert "context" not in wire.bodies[2].get("reasoning", {})
    assert _blobs(wire.bodies[2]["input"]) == [BLOB]
    assert provider._reasoning_context_available is False

    await provider.chat(messages, max_tokens=64)
    assert "context" not in wire.bodies[3].get("reasoning", {})


@pytest.mark.asyncio
async def test_codex_replay_rejection_retries_without_reasoning_and_sticks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wire = _install_wire(
        monkeypatch,
        [
            _sse(_output()),
            (400, REPLAY_REJECTION),
            _sse(_output(call=False)),
            _sse(_output(call=False)),
        ],
    )
    provider = OpenAICodexProvider(default_model="openai-codex/gpt-5.6-sol")
    first = await provider.chat(list(_TURN), max_tokens=64)
    messages = _followup(first)
    result = await provider.chat(messages, max_tokens=64)
    assert result.finish_reason == "stop"
    assert _blobs(wire.bodies[2]["input"]) == []
    assert provider._reasoning_replay_available is False

    again = await provider.chat(messages, max_tokens=64)
    assert _blobs(wire.bodies[3]["input"]) == []
    assert again.reasoning_replay is None


@pytest.mark.asyncio
async def test_codex_unrelated_400_is_not_a_replay_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wire = _install_wire(monkeypatch, [_sse(_output()), (400, "something else entirely")])
    provider = OpenAICodexProvider(default_model="openai-codex/gpt-5.6-sol")
    first = await provider.chat(list(_TURN), max_tokens=64)
    result = await provider.chat(
        _followup(first),
        max_tokens=64,
        provider_context=ProviderCallContext(single_attempt=True),
    )
    assert result.finish_reason == "error"
    assert provider._reasoning_replay_available is True
    assert provider._reasoning_context_available is True
    assert len(wire.bodies) == 2
