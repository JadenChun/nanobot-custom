"""Regression tests for universal PromptUsageAnchor capture, consumption, and invalidation."""

from __future__ import annotations

from types import SimpleNamespace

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
from kohaku.providers.base import (
    GenerationSettings,
    LLMResponse,
    LLMUsage,
    ProviderCallContext,
    ProviderConversationState,
)
from kohaku.providers.conversation_state import ProviderConversationStateController
from kohaku.providers.openai_codex_provider import OpenAICodexProvider
from kohaku.providers.openai_compat_provider import OpenAICompatProvider
from kohaku.providers.registry import find_by_name
from kohaku.session.source_projection import RuntimeNode, SourceNode
from kohaku.session.source_request import SourceRequestLedger, SourceTranscript
from kohaku.utils.helpers import build_assistant_message, estimate_message_tokens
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


# --- C4: anchor + local delta replaces the bound-state context_tokens estimate ---

_ANCHOR_TOOLS: list[dict] = [
    {"type": "function", "function": {"name": "exec", "parameters": {"type": "object"}}},
]
_ANCHOR_PREFIX = [
    {"role": "system", "content": "System prompt"},
    {"role": "user", "content": "Anchored prompt"},
]


def _replayed_assistant(content: str, *, encrypted_chars: int = 40_000) -> dict:
    return build_assistant_message(
        content,
        reasoning_replay={
            "provider": "openai",
            "model": "gpt-6.1",
            "items": [{
                "type": "reasoning",
                "summary": [],
                "encrypted_content": "A" * encrypted_chars,
            }],
        },
    )


def _prefix_anchor(
    *,
    prompt_tokens: int = 1_000,
    output_tokens: int = 150,
    reasoning_tokens: int | None = None,
) -> PromptUsageAnchor:
    return PromptUsageAnchor(
        provider_name="anchor-test",
        model="m",
        projection_epoch=None,
        anchored_message_count=len(_ANCHOR_PREFIX),
        anchored_prefix_digest=prompt_prefix_digest(_ANCHOR_PREFIX, _ANCHOR_TOOLS),
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
    )


def _estimate(messages: list[dict], anchor: PromptUsageAnchor | None, fallback=None):
    provider = SimpleNamespace(provider_name="anchor-test")
    return TokenMeter.estimate_anchored_tokens(
        provider, "m", messages, _ANCHOR_TOOLS, anchor=anchor, fallback=fallback,
    )


def test_anchor_estimate_adds_output_tokens_and_skips_the_response_message() -> None:
    assistant = {"role": "assistant", "content": "Calling " * 500}
    tool = {"role": "tool", "tool_call_id": "c1", "name": "exec", "content": "ok"}

    estimated, source = _estimate([*_ANCHOR_PREFIX, assistant, tool], _prefix_anchor())

    assert source == "provider_usage_anchor_plus_delta"
    # output_tokens stands in for the assistant response; only the tool result is local.
    assert estimated == 1_000 + 150 + estimate_message_tokens(tool)
    assert estimate_message_tokens(assistant) > 150  # the local estimate would differ


def test_anchor_estimate_does_not_double_count_replayed_reasoning() -> None:
    assistant = _replayed_assistant("Calling")
    tool = {"role": "tool", "tool_call_id": "c1", "name": "exec", "content": "ok"}
    replay_tokens = estimate_message_tokens(assistant) - estimate_message_tokens(
        {"role": "assistant", "content": "Calling"},
    )
    assert replay_tokens > 1_000

    estimated, _ = _estimate([*_ANCHOR_PREFIX, assistant, tool], _prefix_anchor())

    assert estimated == 1_000 + 150 + estimate_message_tokens(tool)


def test_anchor_estimate_counts_replayed_reasoning_on_later_messages() -> None:
    first = _replayed_assistant("first")
    tool = {"role": "tool", "tool_call_id": "c1", "name": "exec", "content": "ok"}
    later = _replayed_assistant("second")

    estimated, _ = _estimate([*_ANCHOR_PREFIX, first, tool, later], _prefix_anchor())

    assert estimated == (
        1_000 + 150 + estimate_message_tokens(tool) + estimate_message_tokens(later)
    )


def test_anchor_estimate_without_reported_output_estimates_the_response_locally() -> None:
    assistant = _replayed_assistant("Calling")

    estimated, _ = _estimate(
        [*_ANCHOR_PREFIX, assistant], _prefix_anchor(output_tokens=0),
    )

    assert estimated == 1_000 + estimate_message_tokens(assistant)


def test_anchor_estimate_does_not_add_output_when_no_response_message_follows() -> None:
    tool = {"role": "tool", "tool_call_id": "c1", "name": "exec", "content": "ok"}

    estimated, _ = _estimate([*_ANCHOR_PREFIX, tool], _prefix_anchor())
    unchanged, _ = _estimate(list(_ANCHOR_PREFIX), _prefix_anchor())

    assert estimated == 1_000 + estimate_message_tokens(tool)
    assert unchanged == 1_000


def test_no_anchor_falls_back_to_the_full_local_estimate_with_replayed_reasoning() -> None:
    assistant = _replayed_assistant("Calling")
    messages = [*_ANCHOR_PREFIX, assistant]
    seen: list[list[dict]] = []

    def fallback(_provider, _model, msgs, _tools):
        seen.append(msgs)
        return 777, "local"

    assert _estimate(messages, None, fallback) == (777, "local")
    assert seen == [messages]

    # The real local estimator counts the replayed payload exactly once.
    plain, _ = _estimate([*_ANCHOR_PREFIX, {"role": "assistant", "content": "Calling"}], None)
    replayed, _ = _estimate(messages, None)
    assert replayed - plain == estimate_message_tokens(assistant) - estimate_message_tokens(
        {"role": "assistant", "content": "Calling"},
    )


def test_stale_anchor_prefix_falls_back_to_the_local_estimate() -> None:
    messages = [{"role": "system", "content": "Rewritten"}, *_ANCHOR_PREFIX[1:]]

    assert _estimate(messages, _prefix_anchor(), lambda *_a: (555, "local")) == (555, "local")


def _legacy_direct_openai() -> OpenAICompatProvider:
    spec = find_by_name("openai")
    assert spec is not None
    return OpenAICompatProvider(
        api_key="static-key",
        default_model="gpt-6.1",
        spec=spec,
        api_type="responses",
    )


def test_legacy_direct_openai_estimates_from_the_anchor_not_bound_context_tokens() -> None:
    provider = _legacy_direct_openai()
    assert provider.supports_bound_conversation_state()
    model = "gpt-6.1"
    messages = [dict(m) for m in _ANCHOR_PREFIX]
    config = ContextGovernanceConfig(
        provider=provider,
        model=model,
        tools=ToolRegistry(),
        workspace=None,
        session_key="test:legacy-openai",
        max_tool_result_chars=16_000,
        context_window_tokens=500_000,
        max_tokens=4096,
        generation=GenerationSettings(max_tokens=4096),
    )
    state = ModelRequestState(
        config,
        ProviderConversationStateController(
            provider=provider, model=model, messages=messages, session_id="test:legacy-openai",
        ),
        messages=list(messages),
        tool_definitions=list(_ANCHOR_TOOLS),
    )
    # A bound-state response carries its own server context figure; it must be ignored.
    response = LLMResponse(
        content="Calling",
        finish_reason="stop",
        usage=LLMUsage.reported(input_tokens=40_000, output_tokens=500),
        provider_state=ProviderConversationState(
            kind="openai_responses",
            provider="openai",
            model=model,
            version=1,
            payload={"items": [], "context_tokens": 9_999_999},
        ),
    )
    spec = type("Spec", (), {"runtime": LLMRuntime(provider, model, config.generation, 500_000)})()
    recorded = RecordedResponse(response=response, source_event_id=None, local_usage_anchor_eligible=True)
    AgentRunner()._record_request_usage(spec, state, response, recorded_response=recorded)
    anchor = state.prompt_usage_anchor
    assert anchor is not None and anchor.prompt_tokens == 40_000 and anchor.output_tokens == 500

    assistant = {"role": "assistant", "content": "Calling"}
    tool = {"role": "tool", "tool_call_id": "c1", "name": "exec", "content": "ok"}
    pressure = ContextGovernor().request_pressure(
        config,
        [*messages, assistant, tool],
        state.usage,
        usage_matches_messages=False,
        tool_definitions=list(_ANCHOR_TOOLS),
        provider_context=ProviderCallContext(prompt_usage_anchor=anchor),
    )
    assert pressure is None  # 40_500 + delta is far below the window, not 9_999_999

    estimated, source = TokenMeter.estimate_anchored_tokens(
        provider, model, [*messages, assistant, tool], _ANCHOR_TOOLS, anchor=anchor,
    )
    assert source == "provider_usage_anchor_plus_delta"
    assert estimated == 40_000 + 500 + estimate_message_tokens(tool)


_TOOL = {"role": "tool", "tool_call_id": "c1", "name": "exec", "content": "ok"}


def test_anchor_estimate_drops_reasoning_that_is_not_replayed() -> None:
    assistant = {"role": "assistant", "content": "Calling"}

    estimated, _ = _estimate(
        [*_ANCHOR_PREFIX, assistant, _TOOL], _prefix_anchor(reasoning_tokens=100),
    )

    # 100 of the 150 reported output tokens were hidden reasoning that the next
    # request does not carry, so only the visible 50 count.
    assert estimated == 1_000 + 50 + estimate_message_tokens(_TOOL)


def test_anchor_estimate_adds_the_replay_payload_once_for_replayed_reasoning() -> None:
    assistant = _replayed_assistant("Calling")
    replay_tokens = estimate_message_tokens(assistant) - estimate_message_tokens(
        {"role": "assistant", "content": "Calling"},
    )
    assert replay_tokens > 1_000

    estimated, _ = _estimate(
        [*_ANCHOR_PREFIX, assistant, _TOOL], _prefix_anchor(reasoning_tokens=100),
    )

    assert estimated == 1_000 + 50 + replay_tokens + estimate_message_tokens(_TOOL)


def test_anchor_estimate_clamps_reasoning_to_the_reported_output() -> None:
    assistant = {"role": "assistant", "content": "Calling"}

    estimated, _ = _estimate(
        [*_ANCHOR_PREFIX, assistant, _TOOL], _prefix_anchor(reasoning_tokens=9_999),
    )

    assert estimated == 1_000 + estimate_message_tokens(_TOOL)


def test_anchor_estimate_keeps_output_unchanged_when_reasoning_is_unreported() -> None:
    assistant = _replayed_assistant("Calling")

    estimated, _ = _estimate(
        [*_ANCHOR_PREFIX, assistant, _TOOL], _prefix_anchor(reasoning_tokens=None),
    )

    # Reasoning cannot be separated from the output, and adding the payload on top
    # would count it twice, so the reported output stands alone.
    assert estimated == 1_000 + 150 + estimate_message_tokens(_TOOL)
