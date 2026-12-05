"""Regression tests for universal PromptUsageAnchor capture, consumption, and invalidation."""

from __future__ import annotations

from dataclasses import replace

import pytest

from kohaku.agent.context_governance import (
    ContextGovernanceConfig,
    ContextGovernor,
    ModelRequestState,
)
from kohaku.agent.runner import AgentRunner, RecordedResponse
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.context.budget import PromptUsageAnchor, TokenMeter, prompt_prefix_digest
from kohaku.providers.anthropic_provider import AnthropicProvider
from kohaku.providers.base import GenerationSettings, LLMResponse, LLMUsage
from kohaku.providers.conversation_state import ProviderConversationStateController
from kohaku.providers.openai_codex_provider import OpenAICodexProvider
from kohaku.session.source_projection import RuntimeNode, SourceNode
from kohaku.session.source_request import SourceRequestLedger, SourceTranscript
from kohaku.utils.helpers import estimate_message_tokens
from kohaku.utils.llm_runtime import LLMRuntime


@pytest.mark.parametrize(
    ("provider_factory", "model"),
    [
        (lambda: OpenAICodexProvider(default_model="gpt-5.6-sol"), "gpt-5.6-sol"),
        (
            lambda: AnthropicProvider(api_key="test-key", default_model="claude-sonnet-4-5"),
            "claude-sonnet-4-5",
        ),
    ],
)
def test_universal_prompt_usage_anchor_capture_delta_and_invalidation(
    provider_factory,
    model: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = provider_factory()
    initial_messages = [
        {"role": "system", "content": "System prompt"},
        {"role": "user", "content": "Large historical prompt " * 200},
    ]
    tools = [
        {
            "type": "function",
            "function": {"name": "exec", "parameters": {"type": "object"}},
        },
    ]
    transcript = SourceTranscript((
        RuntimeNode("sys", initial_messages[0]),
        SourceNode("evt-1", initial_messages[1]),
    ))
    ledger = SourceRequestLedger(transcript, initial_eligible_ids=frozenset())
    config = ContextGovernanceConfig(
        provider=provider,
        model=model,
        tools=ToolRegistry(),
        workspace=None,
        session_key="test:universal-anchor",
        max_tool_result_chars=16_000,
        context_window_tokens=500_000,
        max_tokens=4096,
        generation=GenerationSettings(max_tokens=4096),
    )
    state = ModelRequestState(
        config,
        ProviderConversationStateController(
            provider=provider,
            model=model,
            messages=initial_messages,
            session_id="test:universal-anchor",
        ),
        source=ledger,
        messages=list(initial_messages),
        tool_definitions=list(tools),
    )

    response = LLMResponse(
        content="Calling tool",
        finish_reason="stop",
        usage=LLMUsage.reported(input_tokens=128_000, output_tokens=150),
    )
    spec = type("Spec", (), {"runtime": LLMRuntime(provider, model, config.generation, 500_000)})()
    recorded = RecordedResponse(
        response=response,
        source_event_id=None,
        local_usage_anchor_eligible=True,
    )
    AgentRunner()._record_request_usage(spec, state, response, recorded_response=recorded)

    anchor = state.prompt_usage_anchor
    assert isinstance(anchor, PromptUsageAnchor)
    assert anchor.provider_name == provider.provider_name
    assert anchor.model == model
    assert anchor.prompt_tokens == 128_000
    assert anchor.anchored_message_count == 2
    assert anchor.anchored_prefix_digest == prompt_prefix_digest(initial_messages, tools)

    # Next turn appends one small tool result (~100 bytes). Must NOT re-tokenize full prefix.
    monkeypatch.setattr(
        "kohaku.context.budget.estimate_prompt_tokens_chain",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("must use anchor plus delta instead of full re-tokenization")
        ),
    )
    tool_delta = {"role": "tool", "tool_call_id": "c1", "name": "exec", "content": "x" * 100}
    next_messages = [*initial_messages, tool_delta]
    estimated, source = TokenMeter.estimate_anchored_tokens(
        provider,
        model,
        next_messages,
        tools,
        anchor=anchor,
        projection_epoch=ledger.projection_epoch,
    )
    assert source == "provider_usage_anchor_plus_delta"
    assert estimated == 128_000 + estimate_message_tokens(tool_delta)

    # Invalidation 1: route/model switch falls back cleanly.
    fallback_called = []

    def fallback_counter(p, m, msgs, t):
        fallback_called.append(m)
        return 999, "fallback"

    count, src = TokenMeter.estimate_anchored_tokens(
        provider,
        "different-model",
        next_messages,
        tools,
        anchor=anchor,
        projection_epoch=ledger.projection_epoch,
        fallback=fallback_counter,
    )
    assert (count, src) == (999, "fallback")
    assert fallback_called == ["different-model"]

    # Invalidation 2: projection_epoch bump invalidates anchor.
    count, src = TokenMeter.estimate_anchored_tokens(
        provider,
        model,
        next_messages,
        tools,
        anchor=anchor,
        projection_epoch=ledger.projection_epoch + 1,
        fallback=fallback_counter,
    )
    assert (count, src) == (999, "fallback")

    # Invalidation 3: tool schema change invalidates anchor.
    changed_tools = [{"type": "function", "function": {"name": "other"}}]
    count, src = TokenMeter.estimate_anchored_tokens(
        provider,
        model,
        next_messages,
        changed_tools,
        anchor=anchor,
        projection_epoch=ledger.projection_epoch,
        fallback=fallback_counter,
    )
    assert (count, src) == (999, "fallback")


@pytest.mark.asyncio
async def test_governor_prepare_request_clears_stale_epoch_prompt_anchor() -> None:
    provider = OpenAICodexProvider(default_model="gpt-5.6-sol")
    messages = [{"role": "user", "content": "hello"}]
    transcript = SourceTranscript((
        RuntimeNode("sys", {"role": "system", "content": "sys"}),
        SourceNode("evt-1", messages[0]),
    ))
    ledger = SourceRequestLedger(transcript, initial_eligible_ids=frozenset({"evt-1"}))
    config = ContextGovernanceConfig(
        provider=provider,
        model="gpt-5.6-sol",
        tools=ToolRegistry(),
        workspace=None,
        session_key="test:epoch-clear",
        max_tool_result_chars=16_000,
        context_window_tokens=500_000,
        max_tokens=4096,
        generation=GenerationSettings(max_tokens=4096),
    )
    anchor = PromptUsageAnchor(
        provider_name=provider.provider_name,
        model="gpt-5.6-sol",
        projection_epoch=ledger.projection_epoch,
        anchored_message_count=2,
        anchored_prefix_digest=prompt_prefix_digest(transcript.messages(), None),
        prompt_tokens=128_000,
        output_tokens=100,
    )
    ledger.replace_projection(transcript)
    state = ModelRequestState(
        config,
        ProviderConversationStateController(
            provider=provider,
            model="gpt-5.6-sol",
            messages=transcript.messages(),
            session_id="test:epoch-clear",
        ),
        source=ledger,
        prompt_usage_anchor=anchor,
    )
    _prepared, ctx = await ContextGovernor().prepare_request(
        state,
        transcript.messages(),
        tool_definitions=None,
    )
    assert state.prompt_usage_anchor is None
    assert ctx is not None and ctx.prompt_usage_anchor is None
