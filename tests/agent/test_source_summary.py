"""Bounded auxiliary source summaries never archive or fall back to raw text."""

import asyncio
from unittest.mock import Mock

import httpx
import pytest
from openai import AsyncOpenAI

from kohaku.agent.memory import Consolidator
from kohaku.providers.base import (
    GenerationSettings,
    LLMProvider,
    LLMResponse,
    LLMUsage,
    ToolCallRequest,
)
from kohaku.providers.openai_compat_provider import OpenAICompatProvider
from kohaku.providers.pooled_provider import PooledProvider
from kohaku.providers.registry import find_by_name
from kohaku.providers.request_budget import FinalizedRequestBudgetExceeded
from kohaku.utils.llm_runtime import LLMRuntime


class SummaryProvider(LLMProvider):
    def __init__(self, response):
        super().__init__(provider_name='fixture')
        self.response = response
        self.calls = []
        self.contexts = []

    def get_default_model(self):
        return 'fixture'

    async def chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        if isinstance(self.response, BaseException):
            raise self.response
        if self.response == 'wait':
            await asyncio.Event().wait()
        return self.response

    async def chat_with_context(self, *, provider_context, **kwargs):
        self.contexts.append(provider_context)
        return await self.chat(**kwargs)

    async def chat_stream(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        if isinstance(self.response, BaseException):
            raise self.response
        if self.response == 'wait':
            await asyncio.Event().wait()
        return self.response

    async def chat_stream_with_context(self, *, provider_context, **kwargs):
        self.contexts.append(provider_context)
        return await self.chat_stream(**kwargs)


def runtime(provider, window=8192):
    return LLMRuntime(provider, 'fixture', GenerationSettings(max_tokens=256), window)


async def test_summary_is_observed_once_and_has_no_store_dependency():
    usage = LLMUsage(input_tokens=10, output_tokens=3, total_tokens=13, reported_tokens=13)
    provider = SummaryProvider(LLMResponse(content='Objective; evidence; next action.', usage=usage))
    observer = Mock()
    provider.set_llm_call_observer(observer)
    source = [{'role': 'user', 'content': 'objective'}]
    result = await Consolidator.summarize_source_chunk(source, 'prior facts', runtime=runtime(provider))
    assert result.status == 'complete' and result.calls == 1 and result.usage == usage
    assert result.provider == 'fixture' and result.model == 'fixture'
    assert len(provider.calls) == 1
    messages, kwargs = provider.calls[0]
    assert kwargs['tools'] is None
    assert provider.contexts[0].conversation_state is None
    assert provider.contexts[0].request_limits.total_tokens == 8192
    assert provider.contexts[0].request_limits.completion_reserve_tokens == 2048
    assert provider.contexts[0].stream_idle_timeout_seconds is None
    assert provider.contexts[0].request_deadline_monotonic is None
    assert provider.contexts[0].single_attempt is False
    assert provider.contexts[0].source_summary_mode is None
    assert 'prior facts' in messages[1]['content'] and 'objective' in messages[1]['content']
    assert source == [{'role': 'user', 'content': 'objective'}]
    observer.assert_called_once()


async def test_prepared_summary_sends_the_exact_preflighted_payload_unchanged():
    provider = SummaryProvider(LLMResponse(content='Prepared summary.'))
    prepared = [
        {'role': 'system', 'content': 'preflighted instruction'},
        {'role': 'user', 'content': '{"exact":"canonical evidence"}'},
    ]
    result = await Consolidator.summarize_prepared_source_chunk(
        prepared, runtime=runtime(provider), max_output_tokens=32,
    )
    assert result.status == 'complete'
    assert provider.calls[0][0] is prepared
    assert provider.calls[0][0] == prepared
    assert provider.calls[0][1]['tools'] is None
    assert provider.contexts[0].request_limits.total_tokens == 8192


@pytest.mark.parametrize(('response', 'expected_status'), [
    (LLMResponse(content=''), 'invalid_response'),
    (LLMResponse(content='partial', finish_reason='length'), 'invalid_response'),
    (LLMResponse(content='error', finish_reason='error'), 'provider_error'),
    (
        LLMResponse(content='tool', tool_calls=[ToolCallRequest(id='x', name='write_file', arguments={})]),
        'invalid_response',
    ),
    (LLMResponse(content='word ' * 5000), 'invalid_response'),
    (RuntimeError('provider failure'), 'provider_error'),
])
async def test_invalid_summary_has_no_raw_fallback_or_retry(response, expected_status):
    provider = SummaryProvider(response)
    result = await Consolidator.summarize_source_chunk([{'role': 'user', 'content': 'raw evidence'}],
        None, runtime=runtime(provider), max_output_tokens=32)
    assert result.status == expected_status and result.summary is None
    assert result.calls == 1 and len(provider.calls) == 1


async def test_auxiliary_overflow_causes_zero_transport():
    provider = SummaryProvider(LLMResponse(content='should not run'))
    result = await Consolidator.summarize_source_chunk([{'role': 'tool', 'content': 'large ' * 1000}],
        None, runtime=runtime(provider, window=512))
    assert result.status == 'input_overflow' and result.calls == 0
    assert provider.calls == []


async def test_finalized_auxiliary_budget_rejection_has_no_summary_candidate():
    provider = SummaryProvider(FinalizedRequestBudgetExceeded())

    result = await Consolidator.summarize_prepared_source_chunk(
        [{'role': 'user', 'content': 'preflighted'}], runtime=runtime(provider),
    )

    assert result.status == 'input_overflow'
    assert result.summary is None
    assert result.calls == 0


async def test_timeout_is_bounded_and_does_not_retry():
    provider = SummaryProvider('wait')
    result = await Consolidator.summarize_source_chunk([{'role': 'user', 'content': 'input'}],
        None, runtime=runtime(provider), timeout_seconds=0.01)
    assert result.status == 'timeout' and result.summary is None and len(provider.calls) == 1


async def test_cancellation_propagates_without_candidate():
    provider = SummaryProvider(asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        await Consolidator.summarize_source_chunk([{'role': 'user', 'content': 'input'}],
            None, runtime=runtime(provider))
    assert len(provider.calls) == 1


async def test_foreground_summary_uses_once_stream_and_absolute_deadline():
    class StreamingSummaryProvider(SummaryProvider):
        async def chat_stream(self, messages, **kwargs):
            self.calls.append((messages, kwargs))
            return self.response

        async def chat_stream_with_context(self, *, provider_context, **kwargs):
            self.contexts.append(provider_context)
            return await self.chat_stream(**kwargs)

    provider = StreamingSummaryProvider(LLMResponse(content="bounded facts."))
    deadline = asyncio.get_running_loop().time() + 900.0
    result = await Consolidator.summarize_prepared_source_chunk(
        [{"role": "user", "content": "preflighted"}],
        runtime=runtime(provider),
        max_output_tokens=32,
        request_deadline_monotonic=deadline,
        stream_idle_timeout_seconds=300.0,
        source_summary_mode="canonical",
    )

    assert result.status == "complete" and result.summary == "bounded facts."
    assert result.calls == 1 and len(provider.calls) == 1
    context = provider.contexts[0]
    assert context.single_attempt is True
    assert context.request_deadline_monotonic == deadline
    assert context.stream_idle_timeout_seconds == 300.0
    assert context.source_summary_mode == "canonical"
    assert context.conversation_state is None
    assert "on_content_delta" not in provider.calls[0][1]


async def test_foreground_pooled_pacing_timeout_reports_zero_physical_calls():
    requests: list[httpx.Request] = []
    leaf = OpenAICompatProvider(
        api_key="fixture",
        default_model="Qwen3.8-27B-UD-Q6_K_XL",
        provider_name="local_manager",
        spec=find_by_name("local_manager"),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"choices": []}, request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        leaf._client = AsyncOpenAI(
            api_key="fixture",
            base_url="http://manager.test/v1",
            http_client=http_client,
            max_retries=0,
        )
        pooled = PooledProvider([leaf], ["fixture"], rate_limit=1)
        await pooled._pool.admit()
        source_runtime = LLMRuntime(
            pooled,
            "Qwen3.8-27B-UD-Q6_K_XL",
            GenerationSettings(max_tokens=128),
            8_192,
        )
        deadline = asyncio.get_running_loop().time() + 0.03
        result = await Consolidator.summarize_prepared_source_chunk(
            [{"role": "user", "content": "source evidence"}],
            runtime=source_runtime,
            max_output_tokens=32,
            request_deadline_monotonic=deadline,
            stream_idle_timeout_seconds=1.0,
            source_summary_mode="canonical",
        )

    assert result.status == "timeout"
    assert result.failure_reason == "summary_overall_timeout"
    assert result.calls == 0
    assert requests == []


async def test_runtime_system_messages_cannot_enter_summary_evidence():
    provider = SummaryProvider(LLMResponse(content='should not run'))
    with pytest.raises(ValueError, match='source evidence'):
        await Consolidator.summarize_source_chunk([{'role': 'system', 'content': 'current policy'}],
            None, runtime=runtime(provider))
    assert provider.calls == []


async def test_summary_does_not_fallback_or_rotate_credentials():
    from kohaku.providers.fallback_provider import FallbackProvider
    from kohaku.providers.pooled_provider import PooledProvider

    primary = SummaryProvider(LLMResponse(content='rate limit', finish_reason='error', error_status_code=429))
    spare = SummaryProvider(LLMResponse(content='must not run'))
    pooled = PooledProvider([primary, spare], ['fixture-one', 'fixture-two'])
    factory = Mock(side_effect=AssertionError('unexpected fallback'))
    routed = FallbackProvider(pooled, [object()], factory)
    result = await Consolidator.summarize_source_chunk([{'role': 'user', 'content': 'input'}],
        None, runtime=runtime(routed))
    assert result.status == 'provider_error' and result.calls == 1
    assert len(primary.calls) == 1 and spare.calls == []
    factory.assert_not_called()


async def test_auxiliary_disables_anthropic_output_budget_expansion():
    from kohaku.providers.anthropic_provider import AnthropicProvider

    provider = SummaryProvider(LLMResponse(content='facts'))
    captured = LLMRuntime(provider, 'claude-sonnet-4-5',
        GenerationSettings(max_tokens=256, reasoning_effort='high'), 8192)
    await Consolidator.summarize_source_chunk([{'role': 'user', 'content': 'input'}],
        None, runtime=captured, max_output_tokens=256)
    messages, kwargs = provider.calls[0]
    anthropic = object.__new__(AnthropicProvider)
    anthropic.default_model = captured.model
    anthropic.extra_headers = {}
    anthropic.generation = GenerationSettings()
    built = anthropic._build_kwargs(messages, None, captured.model, kwargs['max_tokens'],
        kwargs['temperature'], kwargs['reasoning_effort'], None)
    assert built['max_tokens'] == 256
    assert built.get('thinking', {}).get('type') != 'enabled'


async def test_compaction_transient_520_retries_within_deadline_and_stays_pinned(monkeypatch):
    from kohaku.providers.fallback_provider import FallbackProvider

    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr("kohaku.agent.memory.asyncio.sleep", fake_sleep)

    responses = [
        LLMResponse(content="HTTP 520: Cloudflare origin error", finish_reason="error", error_status_code=520),
        LLMResponse(content="Recovered summary after 520."),
    ]

    class SequenceProvider(SummaryProvider):
        async def chat_stream(self, messages, **kwargs):
            self.calls.append((messages, kwargs))
            return responses.pop(0)

    primary = SequenceProvider(None)
    factory = Mock(side_effect=AssertionError("compaction must stay pinned to primary leaf"))
    routed = FallbackProvider(primary, [object()], factory)
    attempt_calls = 0

    def on_attempt(_kind: str) -> None:
        nonlocal attempt_calls
        attempt_calls += 1

    deadline = asyncio.get_running_loop().time() + 120.0
    result = await Consolidator.summarize_prepared_source_chunk(
        [{"role": "user", "content": "evidence"}],
        runtime=runtime(routed),
        max_output_tokens=32,
        request_deadline_monotonic=deadline,
        stream_idle_timeout_seconds=30.0,
        source_summary_mode="canonical",
        on_transport_attempt=on_attempt,
        max_transient_retries=3,
    )
    assert result.status == "complete"
    assert result.summary == "Recovered summary after 520."
    assert result.calls == 2
    assert len(primary.calls) == 2
    assert delays == [1.0]
    factory.assert_not_called()


async def test_compaction_retry_aborts_immediately_when_deadline_too_close(monkeypatch):
    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr("kohaku.agent.memory.asyncio.sleep", fake_sleep)

    provider = SummaryProvider(
        LLMResponse(content="HTTP 520", finish_reason="error", error_status_code=520),
    )
    # Remaining time is 2.5s (< delay 1.0 + 2.0s headroom) -> must NOT sleep or retry!
    deadline = asyncio.get_running_loop().time() + 2.5
    result = await Consolidator.summarize_prepared_source_chunk(
        [{"role": "user", "content": "evidence"}],
        runtime=runtime(provider),
        max_output_tokens=32,
        request_deadline_monotonic=deadline,
        stream_idle_timeout_seconds=30.0,
        source_summary_mode="canonical",
        max_transient_retries=3,
    )
    assert result.status == "provider_error"
    assert result.calls == 1
    assert len(provider.calls) == 1
    assert delays == []
