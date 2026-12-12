"""Tests for dynamic reasoning_effort_values_for resolution across catalogs and models."""

from __future__ import annotations

import httpx
import pytest

from kohaku.config.schema import ProviderConfig
from kohaku.providers import github_copilot_provider
from kohaku.providers.model_catalog import (
    clear_discovered_reasoning_efforts,
    discover_provider_models,
)
from kohaku.providers.oauth_model_catalog import OAuthModelCatalog
from kohaku.providers.registry import (
    ProviderModelSpec,
    find_by_name,
    reasoning_effort_values_for,
)


@pytest.fixture(autouse=True)
def _reset_discovered_efforts_cache() -> None:
    clear_discovered_reasoning_efforts()
    yield
    clear_discovered_reasoning_efforts()


@pytest.mark.parametrize(
    ("provider", "model", "expected"),
    [
        ("moonshot", "kimi-k3", ["", "max"]),
        ("mistral", "mistral-medium-3-5", ["", "high"]),
        ("mistral", "magistral-medium-latest", [""]),
        ("anthropic", "claude-opus-4-7", ["", "low", "medium", "high", "xhigh", "max"]),
        ("anthropic", "claude-opus-4-7-20260501", ["", "low", "medium", "high", "xhigh", "max"]),
        ("anthropic", "claude-opus-4-6", ["", "low", "medium", "high", "max"]),
        ("anthropic", "claude-opus-5", ["", "low", "medium", "high", "xhigh", "max"]),
        ("anthropic", "claude-sonnet-5", ["", "low", "medium", "high", "xhigh", "max"]),
        ("anthropic", "claude-sonnet-4-6", ["", "low", "medium", "high"]),
        (
            "bedrock",
            "bedrock/global.anthropic.claude-opus-4-7",
            ["", "low", "medium", "high", "xhigh", "max"],
        ),
        (
            "openrouter",
            "anthropic/claude-opus-4.7",
            ["", "low", "medium", "high", "xhigh", "max"],
        ),
        ("openai", "gpt-5.6-sol", ["", "low", "medium", "high", "xhigh", "max", "ultra"]),
        ("openai", "gpt-5.6-luna", ["", "low", "medium", "high", "xhigh", "max"]),
        (
            "openai_codex",
            "openai-codex/gpt-6.2-sol",
            ["", "low", "medium", "high", "xhigh", "max", "ultra"],
        ),
        (
            "openai_codex",
            "openai-codex/gpt-6.2-astra",
            ["", "low", "medium", "high", "xhigh", "max", "ultra"],
        ),
        (
            "openai_codex",
            "openai-codex/gpt-6-luna",
            ["", "low", "medium", "high", "xhigh", "max"],
        ),
        ("openai", "gpt-5.5", ["", "low", "medium", "high", "xhigh"]),
        ("openai", "gpt-5.4", ["", "low", "medium", "high", "xhigh"]),
        ("openai", "gpt-5.4-mini", ["", "low", "medium", "high", "xhigh"]),
        ("openai", "gpt-5.2", ["", "low", "medium", "high", "xhigh"]),
        ("openai", "gpt-5.1-codex-max", ["", "low", "medium", "high", "xhigh"]),
        ("openrouter", "openai/gpt-5.4", ["", "low", "medium", "high", "xhigh"]),
        ("openai", "gpt-5.4-image-2", ["", "low", "medium", "high"]),
        ("openai", "gpt-4.1", ["", "low", "medium", "high"]),
    ],
)
def test_reasoning_effort_values_for_known_models(
    provider: str,
    model: str,
    expected: list[str],
) -> None:
    assert reasoning_effort_values_for(provider, model) == expected


def test_reasoning_effort_values_uses_live_oauth_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog = OAuthModelCatalog(
        fallback_models=(),
        fetch=lambda _proxy: (
            ProviderModelSpec(
                id="github-copilot/custom-frontier-model",
                label="Custom Frontier",
                reasoning_efforts=("low", "medium", "high", "xhigh", "max"),
            ),
        ),
    )
    catalog.get(cache_key="acct-1")
    monkeypatch.setattr(github_copilot_provider, "_GITHUB_COPILOT_MODEL_CATALOG", catalog)

    assert reasoning_effort_values_for(
        "github_copilot",
        "github-copilot/custom-frontier-model",
    ) == ["", "low", "medium", "high", "xhigh", "max"]


def test_reasoning_effort_values_uses_discovered_http_catalog() -> None:
    spec = find_by_name("openrouter")
    assert spec is not None

    def fake_get(url: str, **_kwargs: object) -> httpx.Response:
        return httpx.Response(
            200,
            request=httpx.Request("GET", url),
            json={
                "data": [
                    {
                        "id": "acme/super-reasoner-1",
                        "supported_reasoning_levels": [
                            {"effort": "low"},
                            {"effort": "high"},
                            {"effort": "xhigh"},
                            {"effort": "max"},
                        ],
                    },
                    {
                        "id": "acme/copilot-shaped-model",
                        "capabilities": {
                            "supports": {
                                "reasoning_effort": ["minimal", "medium", "max"],
                            }
                        },
                    },
                ]
            },
        )

    payload = discover_provider_models(
        spec,
        ProviderConfig(api_key="sk-or-test"),
        http_get=fake_get,
    )
    assert payload["status"] == "available"
    assert reasoning_effort_values_for("openrouter", "acme/super-reasoner-1") == [
        "",
        "low",
        "high",
        "xhigh",
        "max",
    ]
    assert reasoning_effort_values_for("openrouter", "acme/copilot-shaped-model") == [
        "",
        "minimal",
        "medium",
        "max",
    ]
