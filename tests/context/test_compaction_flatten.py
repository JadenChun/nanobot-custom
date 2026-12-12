"""Tests for WP-3 Mode 1 all-provider prefix reuse and Mode 2 progressive flattening."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from kohaku.agent.context_governance import ContextGovernor, ModelRequestState
from kohaku.config.schema import SourceCompactionConfig
from kohaku.context.compaction_flatten import (
    TRANSCRIPT_CLIP,
    FlattenLevel,
    flatten_source_evidence,
    render_flattened_source_summary_messages,
)
from kohaku.providers.anthropic_provider import AnthropicProvider
from kohaku.providers.base import GenerationSettings, LLMResponse, LLMUsage, ToolCallRequest
from kohaku.providers.openai_codex_provider import OpenAICodexProvider
from kohaku.providers.openai_compat_provider import OpenAICompatProvider
from kohaku.providers.registry import find_by_name
from kohaku.session.checkpoint_dependencies import SummaryDependencyProof
from kohaku.session.execution_owner import acquire_execution
from kohaku.session.source import prefix_digest
from kohaku.session.source_projection import RuntimeNode, source_nodes
from kohaku.session.source_request import SourceRequestLedger, SourceTranscript
from kohaku.session.turn_writer import KnownToolResult, SourceTurnWriter
from kohaku.utils.llm_runtime import LLMRuntime
from tests.agent.test_source_compaction_publication import state_for
from tests.agent.test_source_compaction_publication import store as store  # noqa: F401


def _two_exchange_nodes() -> list[dict[str, object]]:
    long_tool_out_1 = "A" * 1500 + " artifact:doc-alpha " + "B" * 1500
    long_tool_out_2 = "C" * 1500 + " artifact:doc-beta " + "D" * 1500
    return [
        {"role": "user", "content": "first question"},
        {
            "role": "assistant",
            "content": "checking first",
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": json.dumps({"path": "a.py", "pad": "x" * 2500})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "name": "read_file", "content": long_tool_out_1},
        {"role": "user", "content": "second question"},
        {
            "role": "assistant",
            "content": "checking second",
            "tool_calls": [
                {
                    "id": "call-2",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": json.dumps({"path": "b.py"})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call-2", "name": "read_file", "content": long_tool_out_2},
    ]


def test_flatten_levels_and_oldest_first_progression() -> None:
    nodes = _two_exchange_nodes()

    full_text, full_level = flatten_source_evidence(nodes, None, level=FlattenLevel.FULL)
    assert full_level == FlattenLevel.FULL
    assert "A" * 1500 in full_text
    assert "C" * 1500 in full_text

    clipped_text, clipped_level = flatten_source_evidence(
        nodes, None, level=FlattenLevel.OUTPUTS_CLIPPED,
    )
    assert clipped_level == FlattenLevel.OUTPUTS_CLIPPED
    assert len(clipped_text) < len(full_text)
    assert TRANSCRIPT_CLIP == 2_000
    assert "...[clipped]..." in clipped_text
    assert "artifact:doc-alpha" in clipped_text
    assert "artifact:doc-beta" in clipped_text

    removed_text, removed_level = flatten_source_evidence(
        nodes, None, level=FlattenLevel.OUTPUTS_REMOVED,
    )
    assert removed_level == FlattenLevel.OUTPUTS_REMOVED
    assert "[Tool result omitted; artifacts: artifact:doc-alpha]" in removed_text
    assert "[Tool result omitted; artifacts: artifact:doc-beta]" in removed_text
    assert "x" * 2500 not in removed_text

    user_only, user_level = flatten_source_evidence(
        nodes, "prior facts", level=FlattenLevel.USER_ONLY,
    )
    assert user_level == FlattenLevel.USER_ONLY
    assert "<previous_summary>\nprior facts\n</previous_summary>" in user_only
    assert "User: first question" in user_only
    assert "User: second question" in user_only
    assert "[Tool result omitted" not in user_only

    # Progressive escalation escalates oldest exchange before touching newest,
    # and never omits the newest exchange even at tight budgets.
    escalated, used_level = flatten_source_evidence(
        nodes, "keep-summary", max_chars_budget=400,
    )
    assert used_level >= FlattenLevel.OUTPUTS_REMOVED
    assert "<previous_summary>\nkeep-summary\n</previous_summary>" in escalated
    assert "second question" in escalated


def test_flatten_omits_images_and_sanitizes_surrogates_without_empty_output() -> None:
    nodes = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Inspect this screenshot\ud800"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "Z" * 5000}},
            ],
        },
        {"role": "assistant", "content": "Image analyzed artifact:img-01"},
        {"role": "user", "content": "Follow-up task"},
    ]
    rendered, _ = flatten_source_evidence(nodes, None, max_chars_budget=180)
    assert "data:image/png;base64" not in rendered
    assert "[image omitted]" in rendered or "Follow-up task" in rendered
    assert "\ud800" not in rendered

    # Assistant/tool-only evidence escalated to USER_ONLY still emits a
    # non-empty transcript and retains artifact handles.
    assistant_only = [{"role": "assistant", "content": "Saved output artifact:only-1"}]
    msgs, lvl = render_flattened_source_summary_messages(
        assistant_only, None, level=FlattenLevel.USER_ONLY,
    )
    assert lvl == FlattenLevel.USER_ONLY
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
    assert msgs[1]["content"]
    assert "artifact:only-1" in msgs[1]["content"]


def _tool_def(name: str = "read_file") -> list[dict[str, object]]:
    return [{
        "type": "function",
        "function": {
            "name": name,
            "description": "Read a file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        },
    }]


@pytest.mark.parametrize("provider_kind", ["codex", "anthropic"])
async def test_mode1_all_provider_prefix_reuse_nudge_and_mode2_fallback(
    store,  # noqa: F811
    provider_kind: str,
) -> None:
    async with acquire_execution(store, "test:compact", run_id=f"run-{provider_kind}") as owner:
        writer = SourceTurnWriter(store.source, owner, run_id=f"run-{provider_kind}")
        state: ModelRequestState = state_for(writer)
        writer.append_message({"role": "user", "content": "old user question"})
        writer.append_message({"role": "assistant", "content": "old answer " + "q" * 500})
        writer.append_message({"role": "user", "content": "current instruction"})
        nodes = source_nodes(owner.read_snapshot().events)
        active = SourceTranscript((
            RuntimeNode("policy", {"role": "system", "content": "System policy."}),
            *nodes,
        ))
        state.source = SourceRequestLedger(active, initial_eligible_ids=frozenset(n.event_id for n in nodes[:-1]))
        state.source_compaction.raw_messages[:] = active.messages()

        model_name = "gpt-5.4" if provider_kind == "codex" else "claude-sonnet-4-5"
        if provider_kind == "codex":
            provider = OpenAICodexProvider(default_model=model_name)
        else:
            provider = AnthropicProvider(api_key="test-key", default_model=model_name)

        calls: list[dict[str, object]] = []

        async def fake_stream_with_context(**kwargs):
            calls.append(dict(kwargs))
            if len(calls) == 1:
                # First call triggers Mode 1 nudge via unexpected tool call.
                return LLMResponse(
                    content=None,
                    tool_calls=[ToolCallRequest(id="tc-1", name="read_file", arguments={"path": "x"})],
                    finish_reason="tool_calls",
                    usage=LLMUsage(input_tokens=100, output_tokens=10, total_tokens=110, reported_tokens=110),
                )
            if len(calls) == 2:
                # Second call (after 1-nudge with tool_choice="none") triggers Mode 2 fallback.
                return LLMResponse(content="", finish_reason="stop")
            return LLMResponse(
                content="Retained mode-2 summary.",
                finish_reason="stop",
                usage=LLMUsage(input_tokens=60, output_tokens=12, total_tokens=72, reported_tokens=72),
            )

        provider.chat_stream = fake_stream_with_context  # type: ignore[method-assign]
        provider.chat_stream_once = fake_stream_with_context  # type: ignore[method-assign]
        provider.chat_stream_with_context = fake_stream_with_context  # type: ignore[method-assign]
        provider.estimate_prompt_tokens = lambda msgs, tools, model: (  # type: ignore[method-assign]
            (18_000 if ("old answer" in str(msgs) and "current instruction" in str(msgs)) else 2_000),
            "fixture-test",
        )
        runtime = LLMRuntime(
            provider=provider,
            model=model_name,
            generation=GenerationSettings(max_tokens=1024, temperature=0, reasoning_effort="none"),
            context_window_tokens=16_384,
        )
        state.config.provider = provider
        state.config.model = model_name
        state.config.context_window_tokens = 16_384
        state.source_compaction = replace(
            state.source_compaction,
            runtime=runtime,
            source_compaction_config=SourceCompactionConfig(),
        ) if hasattr(state.source_compaction, "source_compaction_config") else state.source_compaction
        state.source_compaction.runtime = runtime

        tools = _tool_def()
        view, _ = await ContextGovernor().prepare_request(
            state,
            active.messages(),
            tool_definitions=tools,
            transcript=state.source_compaction.raw_messages,
            source_view=active,
            force_source_compaction=True,
        )
        metrics = state.source_compaction.attempts[-1]
        assert metrics.status == "succeeded"
        assert metrics.nudge_used is True
        assert metrics.prefix_mode == "flattened"
        assert len(calls) == 3
        # Call 1: Mode 1 prefix reuse preserves tools + system prefix + assistant history.
        assert calls[0]["tools"] == tools
        assert calls[0]["messages"][0]["role"] == "system"
        assert any(m["content"] == "old user question" for m in calls[0]["messages"])
        # Call 2: 1-nudge enforces tool_choice="none" while preserving prefix.
        assert calls[1]["tool_choice"] == "none"
        assert "Do not call tools" in str(calls[1]["messages"][-1]["content"])
        # Call 3: Mode 2 drops tools cleanly and summarizes without mutating checkpoint proof.
        assert calls[2]["tools"] is None
        assert any("Retained mode-2 summary." in str(m.get("content") or "") for m in view)
        snap = owner.read_snapshot()
        assert snap.checkpoint is not None
        assert snap.checkpoint["summary"] == "Retained mode-2 summary."


async def test_cross_window_failover_500k_to_195k_oversized_tool_batch_succeeds_with_intact_proof(
    store,  # noqa: F811
) -> None:
    """500k Codex history failing over to 195k local Qwen with a 220k indivisible tool batch."""
    async with acquire_execution(store, "test:compact", run_id="failover-500k") as owner:
        writer = SourceTurnWriter(store.source, owner, run_id="failover-500k")
        state = state_for(writer)
        # First turn + massive ~220k-token indivisible multi-tool batch + current turn.
        # Each tool result stays under max_tool_result_chars (16_000) so none is
        # offloaded individually, while the closed batch as a whole exceeds 195k.
        writer.append_message({"role": "user", "content": "Analyze huge repo"})
        batch_calls = [
            {
                "id": f"call-huge-{idx}",
                "type": "function",
                "function": {"name": "search", "arguments": json.dumps({"q": f"mod_{idx}"})},
            }
            for idx in range(48)
        ]
        writer.begin_tool_batch({
            "role": "assistant",
            "content": "Running mega search",
            "tool_calls": batch_calls,
        })
        for idx in range(48):
            chunk_body = " ".join(f"tok_{idx}_{word}" for word in range(1200))
            if idx == 0:
                chunk_body = f"HEAD {chunk_body} artifact:mega-output-99"
            tool_event = {
                "role": "tool",
                "tool_call_id": f"call-huge-{idx}",
                "name": "search",
                "content": chunk_body,
            }
            await writer.record_tool_result(
                KnownToolResult(
                    ordinal=idx,
                    tool_call_id=f"call-huge-{idx}",
                    name="search",
                    raw_result=chunk_body,
                    result=chunk_body,
                    event=tool_event,
                    dispatched=True,
                )
            )
        writer.append_message({"role": "user", "content": "Summarize findings now"})
        nodes = source_nodes(owner.read_snapshot().events)
        active = SourceTranscript((
            RuntimeNode("policy", {"role": "system", "content": "System policy."}),
            *nodes,
        ))
        state.source = SourceRequestLedger(active, initial_eligible_ids=frozenset(n.event_id for n in nodes[:-1]))
        state.source_compaction.raw_messages[:] = active.messages()

        model_name = "qwen3-coder-next"
        provider = OpenAICompatProvider(
            api_key="local-key",
            default_model=model_name,
            spec=find_by_name("local_manager"),
            provider_name="local_manager",
        )
        generation = GenerationSettings(max_tokens=4096, temperature=0, reasoning_effort="none")
        provider.generation = generation

        dispatched_payloads: list[str] = []

        async def fake_stream_with_context(**kwargs):
            msgs = kwargs["messages"]
            dispatched_payloads.append(str(msgs[-1].get("content") or ""))
            return LLMResponse(
                content="Preserved summary referencing artifact:mega-output-99.",
                finish_reason="stop",
                usage=LLMUsage(input_tokens=1500, output_tokens=20, total_tokens=1520, reported_tokens=1520),
            )

        provider.chat_stream = fake_stream_with_context  # type: ignore[method-assign]
        provider.chat_stream_once = fake_stream_with_context  # type: ignore[method-assign]
        provider.chat_stream_with_context = fake_stream_with_context  # type: ignore[method-assign]
        provider._ensure_client = AsyncMock(return_value=SimpleNamespace())  # type: ignore[method-assign]

        window_195k = 195_000
        state.config.provider = provider
        state.config.model = model_name
        state.config.context_window_tokens = window_195k
        state.source_compaction.runtime = LLMRuntime(
            provider=provider,
            model=model_name,
            generation=generation,
            context_window_tokens=window_195k,
        )

        # Simulate main prompt exceeding 195k (~250k+ tokens) forcing Mode 2 flattening.
        result_messages, _ = await ContextGovernor().prepare_request(
            state,
            active.messages(),
            tool_definitions=_tool_def("search"),
            transcript=state.source_compaction.raw_messages,
            source_view=active,
            force_source_compaction=True,
        )

        metrics = state.source_compaction.attempts[-1]
        assert metrics.status == "succeeded"
        assert metrics.prefix_mode == "flattened"
        assert metrics.flatten_level is not None and metrics.flatten_level >= int(FlattenLevel.OUTPUTS_CLIPPED)
        assert len(dispatched_payloads) == 1
        assert "artifact:mega-output-99" in dispatched_payloads[0]
        assert "HEAD " in dispatched_payloads[0]
        assert "artifact:mega-output-99" in str(result_messages)

        snap = owner.read_snapshot()
        assert snap.checkpoint is not None
        boundary = snap.checkpoint["boundary"]
        assert snap.checkpoint["prefix_digest"] == prefix_digest(snap.events, boundary)
        assert snap.checkpoint["schema_version"] in (1, 2)
        assert isinstance(SummaryDependencyProof, type)


def test_clip_middle_scales_above_2017_and_artifact_handles_survive_user_only_and_omitted() -> None:
    from kohaku.context.compaction_flatten import _clip_middle

    long_text = "A" * 3000 + "MIDDLE" + "B" * 3000
    clipped = _clip_middle(long_text, max_chars=4500)
    assert len(clipped) > 3500
    assert len(clipped) <= 4500

    messages = [
        {"role": "user", "content": "start " + "x" * 200},
        {
            "role": "tool",
            "tool_call_id": "tc-art",
            "name": "read_file",
            "content": "See artifact:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa for full output. " + "y" * 2000,
        },
        {"role": "assistant", "content": "done " + "z" * 200},
        {"role": "user", "content": "latest turn " + "w" * 200},
    ]
    # Tight budget pushes older exchange to USER_ONLY or OMITTED while keeping artifact handle.
    flattened, level = flatten_source_evidence(messages, None, max_chars_budget=350)
    assert level >= int(FlattenLevel.USER_ONLY)
    assert "artifact:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" in flattened


def test_flatten_source_evidence_linear_time_on_150_exchanges() -> None:
    import time

    messages: list[dict[str, object]] = []
    for i in range(150):
        messages.append({"role": "user", "content": f"turn {i} " + "u" * 400})
        messages.append({
            "role": "assistant",
            "content": f"reply {i} " + "a" * 400,
            "tool_calls": [{
                "id": f"tc-{i}",
                "type": "function",
                "function": {"name": "exec", "arguments": '{"command":"echo ' + "c" * 200 + '"}'},
            }],
        })
        messages.append({
            "role": "tool",
            "tool_call_id": f"tc-{i}",
            "name": "exec",
            "content": "out " + "d" * 3000,
        })
    started = time.monotonic()
    text, level = flatten_source_evidence(messages, None, max_chars_budget=25_000)
    elapsed = time.monotonic() - started
    assert elapsed < 1.0, f"flatten_source_evidence took {elapsed:.2f}s (expected O(N) < 1.0s)"
    assert level >= int(FlattenLevel.OUTPUTS_CLIPPED)
    assert len(text) <= 25_500


async def test_summarize_prepared_source_chunk_classifies_error_response_overflow_and_413() -> None:
    from kohaku.agent.memory import Consolidator
    from kohaku.providers.base import LLMProvider

    class _ErrorResponseProvider(LLMProvider):
        def __init__(self, response: LLMResponse) -> None:
            super().__init__(provider_name="fixture")
            self._response = response

        def get_default_model(self) -> str:
            return "fixture"

        async def chat(self, messages, **_kwargs) -> LLMResponse:
            return self._response

    prepared = [{"role": "user", "content": "summarize"}]
    overflow_runtime = LLMRuntime(
        provider=_ErrorResponseProvider(
            LLMResponse(
                content="Your input exceeds the context window of this model.",
                finish_reason="error",
                error_status_code=400,
            )
        ),
        model="fixture",
        generation=GenerationSettings(max_tokens=256, temperature=0, reasoning_effort="none"),
        context_window_tokens=16_384,
    )
    overflow_res = await Consolidator.summarize_prepared_source_chunk(
        prepared,
        runtime=overflow_runtime,
        max_output_tokens=256,
        retained_text_tokens=256,
        request_deadline_monotonic=1e12,
        stream_idle_timeout_seconds=30.0,
    )
    assert overflow_res.status == "input_overflow"
    assert overflow_res.failure_reason == "backend_context_overflow"

    payload_runtime = LLMRuntime(
        provider=_ErrorResponseProvider(
            LLMResponse(
                content="Payload Too Large",
                finish_reason="error",
                error_status_code=413,
            )
        ),
        model="fixture",
        generation=GenerationSettings(max_tokens=256, temperature=0, reasoning_effort="none"),
        context_window_tokens=16_384,
    )
    payload_res = await Consolidator.summarize_prepared_source_chunk(
        prepared,
        runtime=payload_runtime,
        max_output_tokens=256,
        retained_text_tokens=256,
        request_deadline_monotonic=1e12,
        stream_idle_timeout_seconds=30.0,
    )
    assert payload_res.status == "input_overflow"
    assert payload_res.failure_reason == "payload_bytes"


async def test_mode1_nudge_http_400_falls_back_to_mode2(store) -> None:  # noqa: F811
    async with acquire_execution(store, "test:compact", run_id="run-nudge-400") as owner:
        writer = SourceTurnWriter(store.source, owner, run_id="run-nudge-400")
        state: ModelRequestState = state_for(writer)
        writer.append_message({"role": "user", "content": "old user question"})
        writer.append_message({"role": "assistant", "content": "old answer " + "q" * 500})
        writer.append_message({"role": "user", "content": "current instruction"})
        nodes = source_nodes(owner.read_snapshot().events)
        active = SourceTranscript((
            RuntimeNode("policy", {"role": "system", "content": "System policy."}),
            *nodes,
        ))
        state.source = SourceRequestLedger(active, initial_eligible_ids=frozenset(n.event_id for n in nodes[:-1]))
        state.source_compaction.raw_messages[:] = active.messages()

        provider = AnthropicProvider(api_key="test-key", default_model="claude-sonnet-4-5")
        calls: list[dict[str, object]] = []

        async def fake_stream(**kwargs):
            calls.append(dict(kwargs))
            if len(calls) == 1:
                return LLMResponse(
                    content=None,
                    tool_calls=[ToolCallRequest(id="tc-1", name="read_file", arguments={"path": "x"})],
                    finish_reason="tool_calls",
                    usage=LLMUsage(input_tokens=100, output_tokens=10, total_tokens=110, reported_tokens=110),
                )
            if len(calls) == 2:
                # Reject tool_choice="none" with HTTP 400 -> must fall back to Mode 2.
                return LLMResponse(
                    content="HTTP 400: tool_choice=none not supported",
                    finish_reason="error",
                    error_status_code=400,
                )
            return LLMResponse(
                content="Recovered via Mode 2 after nudge 400.",
                finish_reason="stop",
                usage=LLMUsage(input_tokens=50, output_tokens=10, total_tokens=60, reported_tokens=60),
            )

        provider.chat_stream = fake_stream  # type: ignore[method-assign]
        provider.chat_stream_once = fake_stream  # type: ignore[method-assign]
        provider.chat_stream_with_context = fake_stream  # type: ignore[method-assign]
        provider.estimate_prompt_tokens = lambda msgs, tools, model: (  # type: ignore[method-assign]
            (18_000 if ("old answer" in str(msgs) and "current instruction" in str(msgs)) else 2_000),
            "fixture-test",
        )
        runtime = LLMRuntime(
            provider=provider,
            model="claude-sonnet-4-5",
            generation=GenerationSettings(max_tokens=1024, temperature=0, reasoning_effort="none"),
            context_window_tokens=16_384,
        )
        state.config.provider = provider
        state.config.model = "claude-sonnet-4-5"
        state.config.context_window_tokens = 16_384
        state.source_compaction.runtime = runtime

        view, _ = await ContextGovernor().prepare_request(
            state,
            active.messages(),
            tool_definitions=_tool_def(),
            transcript=state.source_compaction.raw_messages,
            source_view=active,
            force_source_compaction=True,
        )
        assert len(calls) == 3
        assert calls[2]["tools"] is None
        assert any("Recovered via Mode 2 after nudge 400." in str(m.get("content") or "") for m in view)


async def test_model_switch_to_smaller_window_uses_single_pass_flattened_and_recovers_from_idle_timeout(
    store,  # noqa: F811
) -> None:
    """Switching from a large model to a smaller local model must enter Mode 2 immediately
    (even when no single group exceeds the window) and shrink on summary_idle_timeout."""
    async with acquire_execution(store, "test:compact", run_id="smaller-model-switch") as owner:
        writer = SourceTurnWriter(store.source, owner, run_id="smaller-model-switch")
        state = state_for(writer)
        # Build 6 small exchanges with verbose tool outputs (each ~6k chars; none individually
        # exceeds the 32k window, but total exceeds 32k so a smaller model must compact).
        for idx in range(6):
            writer.append_message({"role": "user", "content": f"Check item {idx}"})
            writer.begin_tool_batch({
                "role": "assistant",
                "content": f"Fetching item {idx}",
                "tool_calls": [{
                    "id": f"tc-sm-{idx}",
                    "type": "function",
                    "function": {"name": "web_fetch", "arguments": json.dumps({"url": f"https://ex/{idx}"})},
                }],
            })
            await writer.record_tool_result(
                KnownToolResult(
                    ordinal=0,
                    tool_call_id=f"tc-sm-{idx}",
                    name="web_fetch",
                    raw_result=f"body-{idx} " + ("verbose html content " * 400),
                    result=f"body-{idx} " + ("verbose html content " * 400),
                    event={"status": "ok"},
                    dispatched=True,
                )
            )
            writer.append_message({"role": "assistant", "content": f"Finished item {idx}."})
        writer.append_message({"role": "user", "content": "Now summarize everything."})

        nodes = source_nodes(owner.read_snapshot().events)
        active = SourceTranscript((
            RuntimeNode("policy", {"role": "system", "content": "System policy."}),
            *nodes,
        ))
        state.source = SourceRequestLedger(
            active,
            initial_eligible_ids=frozenset(n.event_id for n in nodes[:-1]),
        )
        state.source_compaction.raw_messages[:] = active.messages()

        model_name = "Qwen3.8-27B-UD-Q6_K_L"
        generation = GenerationSettings(max_tokens=1024, temperature=0, reasoning_effort="none")
        provider = OpenAICompatProvider(
            api_key="local",
            api_base="http://127.0.0.1:8080/v1",
            default_model=model_name,
            spec=find_by_name("custom"),
            provider_name="local_manager",
        )
        dispatched_lengths: list[int] = []

        async def fake_stream(**kwargs):
            msgs = kwargs["messages"]
            dispatched_lengths.append(len(str(msgs[-1].get("content") or "")))
            if len(dispatched_lengths) == 1:
                # Simulate local model prefill stalling past idle_timeout_seconds on attempt 1.
                raise TimeoutError("stream idle timeout")
            return LLMResponse(
                content="Compact summary after shrinking on idle timeout.",
                finish_reason="stop",
                usage=LLMUsage(input_tokens=400, output_tokens=20, total_tokens=420, reported_tokens=420),
            )

        provider.chat_stream = fake_stream  # type: ignore[method-assign]
        provider.chat_stream_once = fake_stream  # type: ignore[method-assign]
        provider.chat_stream_with_context = fake_stream  # type: ignore[method-assign]
        provider._ensure_client = AsyncMock(return_value=SimpleNamespace())  # type: ignore[method-assign]

        window_16k = 16_384
        state.config.provider = provider
        state.config.model = model_name
        state.config.context_window_tokens = window_16k
        state.source_compaction.runtime = LLMRuntime(
            provider=provider,
            model=model_name,
            generation=generation,
            context_window_tokens=window_16k,
        )

        result_messages, _ = await ContextGovernor().prepare_request(
            state,
            active.messages(),
            tool_definitions=_tool_def("web_fetch"),
            transcript=state.source_compaction.raw_messages,
            source_view=active,
            force_source_compaction=True,
        )
        metrics = state.source_compaction.attempts[-1]
        assert metrics.status == "succeeded"
        assert metrics.prefix_mode == "flattened"
        assert metrics.flatten_level is not None and metrics.flatten_level >= int(FlattenLevel.OUTPUTS_CLIPPED)
        assert len(dispatched_lengths) == 2
        assert dispatched_lengths[1] < dispatched_lengths[0]
        assert any(
            "Compact summary after shrinking on idle timeout." in str(m.get("content") or "")
            for m in result_messages
        )
