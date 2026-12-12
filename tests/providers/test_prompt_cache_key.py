"""prompt_cache_key on OpenAI Responses routes: eligibility and the strip-and-retry path."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from kohaku.providers.base import GenerationSettings, ProviderCallContext
from kohaku.providers.openai_compat_provider import OpenAICompatProvider
from kohaku.providers.openai_responses import (
    drop_prompt_cache_key_from_body,
    is_prompt_cache_key_rejection,
)
from kohaku.providers.openai_responses.replay_route import prompt_cache_key_rejection_in
from kohaku.providers.registry import find_by_name

SESSION = "session-42"
EXPECTED_KEY = hashlib.sha256(SESSION.encode("utf-8")).hexdigest()
PROXY_BASE = "http://127.0.0.1:8317/v1"
MESSAGES = [{"role": "user", "content": "hello"}]


def _provider(
    *,
    api_base: str | None = PROXY_BASE,
    api_type: str = "responses",
    spec_name: str = "openai",
) -> OpenAICompatProvider:
    provider = OpenAICompatProvider(
        api_key="sk-test",
        api_base=api_base,
        default_model="gpt-5.6",
        spec=find_by_name(spec_name),
        api_type=api_type,
    )
    provider.generation = GenerationSettings()
    return provider


def _responses_body(provider: OpenAICompatProvider, session_id: str | None = SESSION) -> dict[str, Any]:
    return provider._build_responses_body(
        MESSAGES, None, None, 64, 0.7, None, None,
        ProviderCallContext(session_id=session_id),
    )


def _chat_kwargs(provider: OpenAICompatProvider, session_id: str | None = SESSION) -> dict[str, Any]:
    kwargs, _body = provider._prepare_chat_request(
        MESSAGES, None, None, 64, 0.7, None, None,
        stream=False,
        provider_context=ProviderCallContext(session_id=session_id),
    )
    return kwargs


# --- eligibility ------------------------------------------------------------


def test_custom_base_openai_spec_with_responses_sends_the_key() -> None:
    provider = _provider(api_base=PROXY_BASE, api_type="responses")
    assert provider.supports_prompt_cache_key is True
    assert _responses_body(provider)["prompt_cache_key"] == EXPECTED_KEY


def test_custom_base_chat_completions_does_not_send_the_key() -> None:
    provider = _provider(api_base=PROXY_BASE, api_type="chat_completions")
    assert provider.supports_prompt_cache_key is False
    assert "prompt_cache_key" not in _chat_kwargs(provider)
    assert "prompt_cache_key" not in _responses_body(provider)


def test_custom_base_auto_api_type_does_not_send_the_key() -> None:
    provider = _provider(api_base=PROXY_BASE, api_type="auto")
    assert provider.supports_prompt_cache_key is False
    assert "prompt_cache_key" not in _chat_kwargs(provider)


def test_custom_base_responses_keeps_the_key_off_chat_completions_fallback() -> None:
    provider = _provider(api_base=PROXY_BASE, api_type="responses")
    assert "prompt_cache_key" not in _chat_kwargs(provider)


@pytest.mark.parametrize("api_type", ["auto", "responses", "chat_completions"])
def test_direct_openai_sends_the_same_key_as_before(api_type: str) -> None:
    provider = _provider(api_base="https://api.openai.com/v1", api_type=api_type)
    assert provider.supports_prompt_cache_key is True
    assert _responses_body(provider)["prompt_cache_key"] == EXPECTED_KEY
    assert _chat_kwargs(provider)["prompt_cache_key"] == EXPECTED_KEY


def test_default_base_is_the_direct_endpoint() -> None:
    provider = _provider(api_base=None, api_type="auto")
    assert provider.supports_prompt_cache_key is True
    assert _responses_body(provider)["prompt_cache_key"] == EXPECTED_KEY


@pytest.mark.parametrize("spec_name", ["deepseek", "openrouter"])
def test_other_provider_specs_never_send_the_key(spec_name: str) -> None:
    provider = _provider(api_base="https://gateway.example/v1", api_type="responses", spec_name=spec_name)
    assert provider.supports_prompt_cache_key is False
    assert "prompt_cache_key" not in _responses_body(provider)
    assert "prompt_cache_key" not in _chat_kwargs(provider)


def test_no_session_id_means_no_key() -> None:
    provider = _provider()
    assert "prompt_cache_key" not in _responses_body(provider, session_id=None)


# --- rejection matcher ------------------------------------------------------


class _HTTPError(Exception):
    def __init__(self, status: int, body: str) -> None:
        super().__init__(body)
        self.status_code = status
        self.body = body


@pytest.mark.parametrize(
    ("status", "text", "expected"),
    [
        (400, "Unknown parameter: 'prompt_cache_key'.", True),
        (400, "unsupported field prompt_cache_key", True),
        (422, "extra inputs are not permitted: prompt_cache_key", True),
        (400, "Unrecognized request argument supplied: prompt cache key", True),
        (400, "Unknown parameter: 'reasoning.context'.", False),
        (400, "context_length_exceeded", False),
        (429, "Unknown parameter: 'prompt_cache_key'.", False),
        (500, "unsupported prompt_cache_key", False),
        (None, "unsupported prompt_cache_key", False),
        (400, "prompt_cache_key accepted", False),
    ],
)
def test_prompt_cache_key_rejection_matcher(status: int | None, text: str, expected: bool) -> None:
    assert prompt_cache_key_rejection_in(status, text) is expected
    if status is not None:
        assert is_prompt_cache_key_rejection(_HTTPError(status, text)) is expected


def test_transports_without_a_body_can_flag_the_rejection() -> None:
    exc = RuntimeError("bad request")
    exc.prompt_cache_key_rejected = True  # type: ignore[attr-defined]
    assert is_prompt_cache_key_rejection(exc) is True


def test_drop_prompt_cache_key_from_body() -> None:
    body: dict[str, Any] = {"model": "m", "prompt_cache_key": "k"}
    assert drop_prompt_cache_key_from_body(body) is True
    assert body == {"model": "m"}
    assert drop_prompt_cache_key_from_body(body) is False


# --- strip, retry once, disable ---------------------------------------------


def _completed(text: str = "ok") -> MagicMock:
    response = MagicMock()
    response.model_dump.return_value = {
        "status": "completed",
        "output": [{
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text}],
        }],
        "usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7},
    }
    return response


def _wire(provider: OpenAICompatProvider, *results: object) -> AsyncMock:
    create = AsyncMock(side_effect=list(results))
    provider._client = SimpleNamespace(responses=SimpleNamespace(create=create))
    return create


@pytest.mark.asyncio
async def test_400_naming_the_key_strips_retries_once_and_disables_it() -> None:
    provider = _provider()
    create = _wire(
        provider,
        _HTTPError(400, "Unknown parameter: 'prompt_cache_key'."),
        _completed("first"),
        _completed("second"),
    )
    context = ProviderCallContext(session_id=SESSION)

    first = await provider.chat(MESSAGES, provider_context=context)
    assert first.content == "first"
    assert create.await_count == 2
    sent_first, sent_retry = (call.kwargs for call in create.await_args_list)
    assert sent_first["prompt_cache_key"] == EXPECTED_KEY
    assert "prompt_cache_key" not in sent_retry

    second = await provider.chat(MESSAGES, provider_context=context)
    assert second.content == "second"
    assert create.await_count == 3
    assert "prompt_cache_key" not in create.await_args_list[2].kwargs
    assert provider._prompt_cache_key_available is False


@pytest.mark.asyncio
async def test_unrelated_400_keeps_the_key_and_raises() -> None:
    provider = _provider()
    create = _wire(provider, _HTTPError(400, "Unknown parameter: 'reasoning.context'."))
    context = ProviderCallContext(session_id=SESSION)

    with pytest.raises(_HTTPError):
        await provider._create_response_with_compaction_fallback(
            provider._client,
            _responses_body(provider),
            context,
        )
    assert create.await_count == 1
    assert provider._prompt_cache_key_available is True


@pytest.mark.asyncio
async def test_key_rejection_after_the_strip_is_not_retried_again() -> None:
    provider = _provider()
    create = _wire(
        provider,
        _HTTPError(400, "Unknown parameter: 'prompt_cache_key'."),
        _HTTPError(400, "Unknown parameter: 'prompt_cache_key'."),
    )

    with pytest.raises(_HTTPError):
        await provider._create_response_with_compaction_fallback(
            provider._client,
            _responses_body(provider),
            ProviderCallContext(session_id=SESSION),
        )
    assert create.await_count == 2


@pytest.mark.asyncio
async def test_disabling_is_per_provider_instance() -> None:
    first = _provider()
    _wire(first, _HTTPError(400, "Unknown parameter: 'prompt_cache_key'."), _completed())
    await first.chat(MESSAGES, provider_context=ProviderCallContext(session_id=SESSION))
    assert first._prompt_cache_key_available is False

    other = _provider()
    assert other._prompt_cache_key_available is True
    assert _responses_body(other)["prompt_cache_key"] == EXPECTED_KEY
