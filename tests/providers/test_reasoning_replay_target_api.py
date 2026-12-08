"""Public ``LLMProvider.reasoning_replay_target`` equals the tag capture stamps."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from kohaku.providers.azure_openai_provider import AzureOpenAIProvider
from kohaku.providers.base import GenerationSettings, LLMProvider
from kohaku.providers.fallback_provider import FallbackProvider
from kohaku.providers.openai_codex_provider import OpenAICodexProvider
from kohaku.providers.openai_compat_provider import OpenAICompatProvider
from kohaku.providers.openai_responses.replay_route import ReplayTarget
from kohaku.providers.pooled_provider import PooledProvider
from kohaku.providers.registry import find_by_name

BLOB = "ZW5jcnlwdGVkLWJsb2I="
_TURN = [
    {"role": "system", "content": "be brief"},
    {"role": "user", "content": "hello"},
]


def _output() -> list[dict[str, Any]]:
    return [
        {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": BLOB},
        {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "done"}],
        },
    ]


def _tag(payload: dict[str, Any] | None) -> ReplayTarget:
    assert payload is not None
    return ReplayTarget(provider=payload["provider"], model=payload["model"])


class _Bare(LLMProvider):
    def get_default_model(self) -> str:
        return "bare"

    async def chat(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError


def test_base_makes_no_claim() -> None:
    assert _Bare(provider_name="bare").reasoning_replay_target() is None
    assert _Bare(provider_name="bare").reasoning_replay_target("anything") is None


# --- compat -----------------------------------------------------------------


def _compat(model: str, **kwargs: Any) -> tuple[OpenAICompatProvider, MagicMock]:
    provider = OpenAICompatProvider(
        api_key="sk-test",
        api_base="https://proxy.example.test/v1",
        default_model=model,
        spec=find_by_name("openai"),
        api_type="responses",
        **kwargs,
    )
    provider.generation = GenerationSettings()
    client = MagicMock()
    client.api_key = "sk-test"
    client.responses.create = AsyncMock(
        return_value={"status": "completed", "output": _output(), "usage": None}
    )
    provider._client = client
    return provider, client


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("default_model", "extra_body", "call_model"),
    [
        ("codex/gpt-6.2-sol", None, None),
        ("gpt-6.2-sol", None, None),
        ("gpt-6.2-sol", None, "gpt-5.6-sol"),
        ("cliproxy-sol", {"model": "gpt-6.2-sol"}, None),
        ("cliproxy-sol", {"model": "gpt-6.2-sol"}, "other-alias"),
    ],
)
async def test_compat_value_equals_captured_tag(
    default_model: str, extra_body: dict[str, Any] | None, call_model: str | None
) -> None:
    provider, client = _compat(default_model, extra_body=extra_body)
    expected = provider.reasoning_replay_target(call_model)
    assert expected is not None
    result = await provider.chat(messages=list(_TURN), model=call_model, max_tokens=64)
    assert _tag(result.reasoning_replay) == expected
    sent = client.responses.create.await_args.kwargs
    assert expected.model == sent["model"]
    assert expected.provider == provider._responses_state_provider()


def test_compat_override_wins_and_is_pure() -> None:
    provider, client = _compat("cliproxy-sol", extra_body={"model": "gpt-6.2-sol"})
    before = dict(vars(provider))
    target = provider.reasoning_replay_target()
    assert target is not None and target.model == "gpt-6.2-sol"
    assert provider.reasoning_replay_target("anything-else") == target
    assert dict(vars(provider)) == before
    client.responses.create.assert_not_called()


def test_compat_disabled_routes_have_no_target() -> None:
    provider, _ = _compat("gpt-6.2-sol")
    provider._reasoning_replay_available = False
    assert provider.reasoning_replay_target() is None
    deepseek = OpenAICompatProvider(
        api_key="k", default_model="deepseek-reasoner", spec=find_by_name("deepseek")
    )
    assert deepseek.reasoning_replay_target() is None


# --- azure ------------------------------------------------------------------


def _azure(deployment: str = "gpt-6.2-sol") -> AzureOpenAIProvider:
    provider = AzureOpenAIProvider(
        api_key="k", api_base="https://test.openai.azure.com", default_model=deployment
    )
    response = MagicMock()
    response.model_dump.return_value = {
        "status": "completed",
        "output": _output(),
        "usage": None,
    }
    provider._client.responses = MagicMock()
    provider._client.responses.create = AsyncMock(return_value=response)
    return provider


@pytest.mark.asyncio
@pytest.mark.parametrize("call_model", [None, "gpt-5.6-sol"])
async def test_azure_value_equals_captured_tag(call_model: str | None) -> None:
    provider = _azure()
    expected = provider.reasoning_replay_target(call_model)
    assert expected is not None
    assert expected.model == (call_model or "gpt-6.2-sol")
    result = await provider.chat(list(_TURN), model=call_model, max_tokens=64)
    assert _tag(result.reasoning_replay) == expected
    assert expected.provider == provider._responses_state_provider()


def test_azure_sticky_disable_removes_target() -> None:
    provider = _azure()
    provider._reasoning_replay_available = False
    assert provider.reasoning_replay_target() is None


# --- codex ------------------------------------------------------------------


def _sse(output: list[dict[str, Any]]) -> str:
    chunks: list[dict[str, Any]] = [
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


def _install_wire(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=_sse(_output()),
            request=request,
        )

    original = httpx.AsyncClient

    def fake_client(*, timeout: float, verify: Any = True, **_kwargs: object) -> httpx.AsyncClient:
        return original(transport=httpx.MockTransport(handler), timeout=timeout)

    monkeypatch.setattr("kohaku.providers.openai_codex_provider.httpx.AsyncClient", fake_client)
    monkeypatch.setattr(
        "kohaku.providers.openai_codex_provider.get_codex_token",
        lambda **_kwargs: SimpleNamespace(account_id="acct", access="token"),
    )
    return bodies


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("default_model", "extra_body", "call_model"),
    [
        ("openai-codex/gpt-5.6-sol", None, None),
        ("openai-codex/gpt-5.6-sol", None, "openai_codex/gpt-6.2-sol"),
        ("openai-codex/gpt-5.6-sol", None, "gpt-6.2-sol"),
        ("openai-codex/alias", {"model": "gpt-6.2-sol"}, None),
    ],
)
async def test_codex_value_equals_captured_tag(
    monkeypatch: pytest.MonkeyPatch,
    default_model: str,
    extra_body: dict[str, Any] | None,
    call_model: str | None,
) -> None:
    bodies = _install_wire(monkeypatch)
    provider = OpenAICodexProvider(default_model=default_model, extra_body=extra_body)
    expected = provider.reasoning_replay_target(call_model)
    assert expected is not None
    result = await provider.chat(list(_TURN), model=call_model, max_tokens=64)
    assert _tag(result.reasoning_replay) == expected
    assert expected.model == bodies[0]["model"]
    assert expected.provider == provider._responses_state_provider()


def test_codex_sticky_disable_removes_target() -> None:
    provider = OpenAICodexProvider(default_model="openai-codex/gpt-5.6-sol")
    provider._reasoning_replay_available = False
    assert provider.reasoning_replay_target() is None


# --- wrappers ---------------------------------------------------------------


def test_fallback_delegates_to_primary() -> None:
    primary, _ = _compat("gpt-6.2-sol")
    other, _ = _compat("gpt-5.6-sol")
    wrapper = FallbackProvider(primary, [object()], lambda _preset: other)
    assert wrapper.reasoning_replay_target() == primary.reasoning_replay_target()
    assert wrapper.reasoning_replay_target("gpt-5.6-sol") == primary.reasoning_replay_target(
        "gpt-5.6-sol"
    )
    assert wrapper.reasoning_replay_target() != other.reasoning_replay_target()


def test_pooled_delegates_to_anchor_leaf() -> None:
    leaves = [_compat("gpt-6.2-sol")[0] for _ in range(2)]
    pool = PooledProvider(list(leaves), ["a", "b"])
    assert pool.reasoning_replay_target() == leaves[0].reasoning_replay_target()
    assert pool.reasoning_replay_target() is not None


def test_nested_wrappers_reach_the_leaf() -> None:
    leaf = OpenAICodexProvider(default_model="openai-codex/gpt-5.6-sol")
    pool = PooledProvider([leaf], ["a"])
    wrapper = FallbackProvider(pool, [], lambda _preset: pool)
    assert wrapper.reasoning_replay_target() == leaf.reasoning_replay_target()
    assert wrapper.reasoning_replay_target() is not None
