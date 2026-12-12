"""Supplied headers and query overrides are copied, not aliased, at construction."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from kohaku.providers.openai_compat_provider import OpenAICompatProvider
from kohaku.providers.registry import find_by_name


def _openai(
    *,
    extra_headers: dict[str, str] | None = None,
    extra_query: dict[str, str] | None = None,
) -> OpenAICompatProvider:
    spec = find_by_name("openai")
    assert spec is not None
    return OpenAICompatProvider(
        api_key="static-key",
        default_model="gpt-5.6",
        spec=spec,
        api_type="responses",
        extra_headers=extra_headers,
        extra_query=extra_query,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("extra_headers", "extra_query"),
    [
        ({"Authorization": "Bearer overridden-account"}, None),
        ({"OpenAI-Organization": "overridden-organization"}, None),
        ({}, None),
        (None, {"api-key": "overridden-account"}),
        (None, {}),
    ],
)
async def test_supplied_transport_overrides_are_copied_at_construction(
    monkeypatch: pytest.MonkeyPatch,
    extra_headers: dict[str, str] | None,
    extra_query: dict[str, str] | None,
) -> None:
    source = extra_headers if extra_headers is not None else extra_query
    assert source is not None
    expected_headers = dict(extra_headers or {})
    expected_query = dict(extra_query or {})
    provider = _openai(extra_headers=extra_headers, extra_query=extra_query)

    source.clear()
    assert provider.extra_headers == expected_headers
    assert provider._extra_query == expected_query

    client_factory = MagicMock()
    monkeypatch.setattr(
        "kohaku.providers.openai_compat_provider.AsyncOpenAI",
        client_factory,
    )
    await provider._ensure_client()

    source["after-client-init"] = "must-not-affect-provider"
    assert provider.extra_headers == expected_headers
    assert provider._extra_query == expected_query
    assert client_factory.call_args is not None
    client_kwargs = client_factory.call_args.kwargs
    if extra_headers is not None:
        for name, value in expected_headers.items():
            assert client_kwargs["default_headers"][name] == value
    if extra_query is not None and expected_query:
        assert client_kwargs["default_query"] == expected_query
