"""Automatic output budget: local headroom, and the cap each provider puts on the wire."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from kohaku.config.schema import AgentDefaults, ModelPresetConfig
from kohaku.providers.anthropic_provider import AnthropicProvider
from kohaku.providers.azure_openai_provider import AzureOpenAIProvider
from kohaku.providers.base import GenerationSettings, ProviderCallContext
from kohaku.providers.bedrock_provider import BedrockProvider
from kohaku.providers.openai_compat_provider import OpenAICompatProvider
from kohaku.providers.output_budget import (
    AUTO_OUTPUT_TOKENS_MAX,
    AUTO_OUTPUT_TOKENS_MIN,
    CHAT_COMPLETIONS_AUTO_OUTPUT_CAP,
    LEGACY_CLAUDE_AUTO_OUTPUT_CAP,
    UNKNOWN_WINDOW_OUTPUT_TOKENS,
    auto_output_token_budget,
    messages_api_auto_output_cap,
    resolve_output_token_budget,
)
from kohaku.providers.registry import find_by_name

_MESSAGES = [{"role": "user", "content": "hi"}]
_AUX = ProviderCallContext(source_summary_mode="canonical")


@pytest.mark.parametrize(
    ("window", "expected"),
    [
        (None, UNKNOWN_WINDOW_OUTPUT_TOKENS),
        (0, UNKNOWN_WINDOW_OUTPUT_TOKENS),
        (4_000, AUTO_OUTPUT_TOKENS_MIN),
        (200_000, 20_000),
        (1_000_000, AUTO_OUTPUT_TOKENS_MAX),
    ],
)
def test_auto_budget_is_a_bounded_tenth_of_the_window(window, expected) -> None:
    assert auto_output_token_budget(window) == expected


def test_configured_max_tokens_overrides_the_automatic_budget() -> None:
    assert resolve_output_token_budget(3_000, 200_000) == 3_000
    assert resolve_output_token_budget(None, 200_000) == 20_000


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("claude-sonnet-4-6", 20_000),
        ("claude-3-7-sonnet-latest", 20_000),
        ("claude-3-5-haiku-latest", LEGACY_CLAUDE_AUTO_OUTPUT_CAP),
        ("anthropic.claude-3-haiku-20240307-v1:0", LEGACY_CLAUDE_AUTO_OUTPUT_CAP),
        ("kimi-k2", CHAT_COMPLETIONS_AUTO_OUTPUT_CAP),
    ],
)
def test_messages_api_auto_cap(model: str, expected: int) -> None:
    assert messages_api_auto_output_cap(model, 20_000) == expected


def test_preset_without_max_tokens_resolves_to_automatic_budget() -> None:
    generation = ModelPresetConfig(model="openai/gpt-6.2").to_generation_settings()
    assert generation.max_tokens == 20_000
    assert generation.max_tokens_explicit is False


def test_preset_with_max_tokens_is_explicit() -> None:
    preset = ModelPresetConfig(model="openai/gpt-6.2", max_tokens=3_000)
    generation = preset.to_generation_settings()
    assert generation.max_tokens == 3_000
    assert generation.max_tokens_explicit is True


def test_agent_defaults_leave_max_tokens_unset() -> None:
    assert AgentDefaults().max_tokens is None
    legacy = AgentDefaults.model_validate({"maxTokens": {"input": 100_000}})
    assert legacy.max_tokens is None
    assert legacy.context_window_tokens == 100_000


def _responses_provider(*, explicit: bool) -> OpenAICompatProvider:
    spec = find_by_name("github_copilot")
    assert spec is not None
    provider = OpenAICompatProvider(
        api_key="x", default_model="gpt-6.2", api_base=spec.default_api_base, spec=spec,
    )
    provider.generation = GenerationSettings(max_tokens_explicit=explicit)
    return provider


@pytest.mark.parametrize(
    ("explicit", "context", "expected"),
    [(False, None, None), (True, None, 2048), (False, _AUX, 2048)],
)
def test_responses_body_sends_cap_only_when_configured_or_auxiliary(
    explicit: bool, context: ProviderCallContext | None, expected: int | None,
) -> None:
    body = _responses_provider(explicit=explicit)._build_responses_body(
        _MESSAGES, None, "github-copilot/gpt-6.2", 2048, 0.5, "high", None, context,
    )
    assert body.get("max_output_tokens") == expected


@pytest.mark.parametrize(
    ("explicit", "context", "expected"),
    [(False, None, None), (True, None, 2048), (False, _AUX, 2048)],
)
def test_azure_body_sends_cap_only_when_configured_or_auxiliary(
    explicit: bool, context: ProviderCallContext | None, expected: int | None,
) -> None:
    provider = AzureOpenAIProvider(api_key="k", api_base="https://r.com", default_model="gpt-4o")
    provider.generation = GenerationSettings(max_tokens_explicit=explicit)
    body = provider._build_body(_MESSAGES, None, None, 2048, 0.7, None, None, context)
    assert body.get("max_output_tokens") == expected


def _chat_kwargs(model: str, max_tokens: int, *, explicit: bool = False, auxiliary=False):
    spec = find_by_name("aihubmix")
    assert spec is not None
    provider = OpenAICompatProvider(api_key="x", default_model=model, spec=spec)
    provider.generation = GenerationSettings(max_tokens_explicit=explicit)
    return provider._build_kwargs(
        _MESSAGES, None, f"aihubmix/{model}", max_tokens, 0.3, None, None, auxiliary=auxiliary,
    )


@pytest.mark.parametrize("model", ["gpt-6.2", "gpt-5.4", "o3"])
def test_chat_completions_reasoning_model_omits_automatic_cap(model: str) -> None:
    kwargs = _chat_kwargs(model, 20_000)
    assert "max_tokens" not in kwargs
    assert "max_completion_tokens" not in kwargs


def test_chat_completions_reasoning_model_keeps_auxiliary_cap() -> None:
    kwargs = _chat_kwargs("gpt-6.2", 1_200, auxiliary=True)
    assert kwargs["max_completion_tokens"] == 1_200


def test_chat_completions_other_models_get_bounded_automatic_cap() -> None:
    assert _chat_kwargs("gpt-4o", 20_000)["max_tokens"] == CHAT_COMPLETIONS_AUTO_OUTPUT_CAP
    assert _chat_kwargs("gpt-4o", 2_000)["max_tokens"] == 2_000
    assert _chat_kwargs("gpt-4o", 20_000, explicit=True)["max_tokens"] == 20_000


def _anthropic_kwargs(model: str, max_tokens: int, *, explicit: bool = False):
    with patch("anthropic.AsyncAnthropic"):
        provider = AnthropicProvider(api_key="sk-test", default_model=model)
    provider.generation = GenerationSettings(max_tokens_explicit=explicit)
    return provider._build_kwargs(
        _MESSAGES, None, None, max_tokens, 0.7, None, None, supports_caching=False,
    )


def test_anthropic_auto_cap_follows_model_limits() -> None:
    assert _anthropic_kwargs("claude-sonnet-4-6", 20_000)["max_tokens"] == 20_000
    legacy = _anthropic_kwargs("claude-3-5-haiku-latest", 20_000)
    assert legacy["max_tokens"] == LEGACY_CLAUDE_AUTO_OUTPUT_CAP
    explicit = _anthropic_kwargs("claude-3-5-haiku-latest", 6_000, explicit=True)
    assert explicit["max_tokens"] == 6_000


class _FakeBedrockClient:
    pass


def _bedrock_kwargs(model: str, *, explicit: bool, temperature: float = 0.3):
    provider = BedrockProvider(region="us-east-1", client=_FakeBedrockClient())
    provider.generation = GenerationSettings(max_tokens_explicit=explicit)
    return provider._build_kwargs(
        messages=_MESSAGES, tools=None, model=f"bedrock/{model}", max_tokens=20_000,
        temperature=temperature, reasoning_effort=None, tool_choice=None,
    )


def test_bedrock_claude_keeps_automatic_cap() -> None:
    kwargs = _bedrock_kwargs("anthropic.claude-sonnet-4-6", explicit=False)
    assert kwargs["inferenceConfig"]["maxTokens"] == 20_000


def test_bedrock_other_models_send_cap_only_when_configured() -> None:
    auto = _bedrock_kwargs("amazon.nova-lite-v1:0", explicit=False)
    assert "maxTokens" not in auto.get("inferenceConfig", {})
    explicit = _bedrock_kwargs("amazon.nova-lite-v1:0", explicit=True)
    assert explicit["inferenceConfig"]["maxTokens"] == 20_000
