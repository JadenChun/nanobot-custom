"""Streaming routes report a sign-in/HTML page instead of a missing terminal event."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import httpx
import httpx2
import pytest
from openai import AsyncOpenAI

from kohaku.providers.azure_openai_provider import AzureOpenAIProvider
from kohaku.providers.base import GenerationSettings, LLMResponse
from kohaku.providers.error_classification import classify_provider_error
from kohaku.providers.openai_codex_provider import OpenAICodexProvider
from kohaku.providers.openai_compat_provider import OpenAICompatProvider
from kohaku.providers.openai_responses import MISSING_TERMINAL_EVENT_MESSAGE
from kohaku.providers.registry import find_by_name
from kohaku.providers.stream_guard import StreamContentTypeError, ensure_event_stream
from kohaku.providers.xai_grok_provider import _request_xai, _xai_error_response

_SECRET = "cf-secret-token-value"
_LOGIN_PAGE = (
    "<!DOCTYPE html><html><head><title>Sign in \u30fb Cloudflare Access</title></head>"
    "<body>login</body></html>"
)
_MESSAGES = [{"role": "user", "content": "hello"}]


def _html(status: int = 200) -> httpx2.Response:
    return httpx2.Response(
        status,
        headers={"content-type": "text/html;charset=UTF-8"},
        content=_LOGIN_PAGE.encode(),
    )


def _sse(events: list[dict[str, Any]]) -> bytes:
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events).encode()


def _truncated_sse() -> httpx2.Response:
    return httpx2.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=_sse([{"type": "response.output_text.delta", "delta": "partial"}]),
    )


def _compat_with(handler: Any, *, api_type: str = "responses") -> OpenAICompatProvider:
    provider = OpenAICompatProvider(
        api_key="sk-test",
        api_base="https://proxy.example.test/v1",
        default_model="gpt-6.2-sol",
        spec=find_by_name("openai"),
        api_type=api_type,
        extra_headers={"cf-access-token": _SECRET},
    )
    provider.generation = GenerationSettings()
    provider._client = AsyncOpenAI(
        api_key="sk-test",
        base_url="https://proxy.example.test/v1",
        max_retries=0,
        default_headers={"cf-access-token": _SECRET},
        # Production clients follow redirects (SDK default and the proxy client).
        http_client=httpx2.AsyncClient(
            transport=httpx2.MockTransport(handler), follow_redirects=True,
        ),
    )
    return provider


def _assert_auth_page_error(result: LLMResponse) -> None:
    assert result.finish_reason == "error"
    assert result.content is not None
    assert "HTML page" in result.content
    assert "re-authenticate" in result.content
    assert MISSING_TERMINAL_EVENT_MESSAGE not in result.content
    assert _SECRET not in result.content
    assert "<html" not in result.content.lower()
    classification = classify_provider_error(result)
    assert classification.category == "auth"
    assert classification.retryable is False


# --- guard ------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers",
    [
        {"content-type": "text/event-stream"},
        {"content-type": "text/event-stream; charset=utf-8"},
        {},
        {"content-type": "text/plain"},
        {"content-type": "application/octet-stream"},
    ],
)
async def test_event_streams_and_unknown_types_pass(headers: dict[str, str]) -> None:
    await ensure_event_stream(httpx.Response(200, headers=headers, content=b"data: {}\n\n"))


@pytest.mark.asyncio
async def test_missing_or_mock_response_is_ignored() -> None:
    await ensure_event_stream(None)
    await ensure_event_stream(SimpleNamespace(headers=object()))


@pytest.mark.asyncio
async def test_html_page_is_a_non_retryable_auth_error() -> None:
    with pytest.raises(StreamContentTypeError) as caught:
        await ensure_event_stream(
            httpx.Response(200, headers={"content-type": "text/html"}, content=b"<html/>"),
        )
    error = caught.value
    assert error.error_kind == "auth"
    assert error.should_retry is False
    assert error.status_code == 200
    assert "HTTP 200, text/html" in str(error)
    assert "<html" not in str(error)


@pytest.mark.asyncio
async def test_json_document_surfaces_its_error() -> None:
    body = {"error": {"message": "streaming disabled", "type": "invalid_request_error"}}
    with pytest.raises(StreamContentTypeError) as caught:
        await ensure_event_stream(
            httpx.Response(200, headers={"content-type": "application/json"}, json=body),
        )
    error = caught.value
    assert "JSON document" in str(error)
    assert "streaming disabled" in str(error)
    assert error.error_type == "invalid_request_error"
    assert error.error_kind is None


# --- compat SDK routes --------------------------------------------------------


@pytest.mark.asyncio
async def test_compat_responses_stream_reports_login_page() -> None:
    provider = _compat_with(lambda _request: _html())
    result = await provider.chat_stream(messages=list(_MESSAGES), max_tokens=64)
    _assert_auth_page_error(result)


@pytest.mark.asyncio
async def test_compat_responses_stream_reports_redirected_login_page() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.host == "proxy.example.test":
            return httpx2.Response(
                302,
                headers={"location": "https://team.cloudflareaccess.com/cdn-cgi/access/login"},
            )
        return _html()

    provider = _compat_with(handler)
    result = await provider.chat_stream(messages=list(_MESSAGES), max_tokens=64)
    _assert_auth_page_error(result)


@pytest.mark.asyncio
async def test_compat_responses_stream_forbidden_page_is_auth() -> None:
    provider = _compat_with(lambda _request: _html(403))
    result = await provider.chat_stream(messages=list(_MESSAGES), max_tokens=64)
    assert result.finish_reason == "error"
    assert MISSING_TERMINAL_EVENT_MESSAGE not in (result.content or "")
    classification = classify_provider_error(result)
    assert classification.category == "auth"
    assert classification.retryable is False


@pytest.mark.asyncio
async def test_compat_truncated_event_stream_keeps_missing_terminal_error() -> None:
    provider = _compat_with(lambda _request: _truncated_sse())
    result = await provider.chat_stream(messages=list(_MESSAGES), max_tokens=64)
    assert result.finish_reason == "error"
    assert MISSING_TERMINAL_EVENT_MESSAGE in (result.content or "")


@pytest.mark.asyncio
async def test_compat_chat_completions_stream_reports_login_page() -> None:
    provider = _compat_with(lambda _request: _html(), api_type="chat_completions")
    provider.default_model = "gpt-4.1"
    result = await provider.chat_stream(messages=list(_MESSAGES), max_tokens=64)
    _assert_auth_page_error(result)


# --- azure / codex / xai --------------------------------------------------------


@pytest.mark.asyncio
async def test_azure_stream_reports_login_page() -> None:
    provider = AzureOpenAIProvider(
        api_key="k", api_base="https://test.openai.azure.com", default_model="gpt-6.2-sol",
    )
    provider._client = AsyncOpenAI(
        api_key="k",
        base_url="https://test.openai.azure.com/openai/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(lambda _r: _html())),
    )
    result = await provider.chat_stream(messages=list(_MESSAGES), max_tokens=64)
    _assert_auth_page_error(result)


def _patch_raw_client(monkeypatch: pytest.MonkeyPatch, module: str) -> None:
    original = httpx.AsyncClient

    def fake_client(**kwargs: Any) -> httpx.AsyncClient:
        return original(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(
                    200,
                    headers={"content-type": "text/html; charset=utf-8"},
                    content=_LOGIN_PAGE.encode(),
                ),
            ),
            timeout=kwargs["timeout"],
        )

    monkeypatch.setattr(f"{module}.httpx.AsyncClient", fake_client)


@pytest.mark.asyncio
async def test_codex_stream_reports_login_page(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_raw_client(monkeypatch, "kohaku.providers.openai_codex_provider")
    monkeypatch.setattr(
        "kohaku.providers.openai_codex_provider.get_codex_token",
        lambda **_kwargs: SimpleNamespace(account_id="acct", access="token"),
    )
    provider = OpenAICodexProvider(default_model="openai-codex/gpt-6.2-sol")
    result = await provider.chat(list(_MESSAGES), max_tokens=64)
    _assert_auth_page_error(result)


@pytest.mark.asyncio
async def test_xai_stream_reports_login_page(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_raw_client(monkeypatch, "kohaku.providers.xai_grok_provider")
    with pytest.raises(StreamContentTypeError) as caught:
        await _request_xai("https://xai.example.test/v1/responses", {}, {"model": "grok"})
    _assert_auth_page_error(_xai_error_response(caught.value))
