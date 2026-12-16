"""Tests for provider-scoped PriorityProvider and priority lane ContextVar."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any

import pytest

from kohaku.providers.base import (
    GenerationSettings,
    LLMProvider,
    LLMResponse,
    ProviderCallContext,
)
from tests.providers.priority_provider_harness import (
    PriorityProvider,
    get_provider_priority_lane,
    provider_priority_lane,
)


class _RecordingLatencyProvider(LLMProvider):
    """Fake provider recording execution order, concurrency, and streaming deltas."""

    def __init__(
        self,
        *,
        provider_name: str = "local_manager",
        default_model: str = "qwen2.5-32b",
        call_delay_s: float = 0.01,
    ) -> None:
        super().__init__(provider_name=provider_name)
        self._default_model = default_model
        self._call_delay_s = call_delay_s
        self.order: list[str] = []
        self.in_flight = 0
        self.max_in_flight = 0
        self.started_events: dict[str, asyncio.Event] = {}
        self.release_gates: dict[str, asyncio.Event] = {}

    def get_default_model(self) -> str:
        return self._default_model

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        reasoning_effort: str | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> LLMResponse:
        _ = tools, model, max_tokens, temperature, reasoning_effort, tool_choice
        label = str(messages[0]["content"])
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        self.order.append(label)
        if label in self.started_events:
            self.started_events[label].set()
        try:
            gate = self.release_gates.get(label)
            if gate is not None:
                await gate.wait()
            elif self._call_delay_s > 0:
                await asyncio.sleep(self._call_delay_s)
            return LLMResponse(content=f"reply:{label}", finish_reason="stop")
        finally:
            self.in_flight -= 1

    async def chat_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        reasoning_effort: str | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        on_content_delta: Callable[[str], Awaitable[None]] | None = None,
        on_thinking_delta: Callable[[str], Awaitable[None]] | None = None,
        on_tool_call_delta: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> LLMResponse:
        _ = on_thinking_delta, on_tool_call_delta
        response = await self.chat(
            messages=messages,
            tools=tools,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            tool_choice=tool_choice,
        )
        if on_content_delta is not None and response.content:
            await on_content_delta(response.content)
        return response


def test_priority_lane_contextvar_defaults_and_resets() -> None:
    assert get_provider_priority_lane() == "interactive"

    with provider_priority_lane("worker") as outer:
        assert outer == "worker"
        assert get_provider_priority_lane() == "worker"
        with provider_priority_lane("maintenance") as inner:
            assert inner == "maintenance"
            assert get_provider_priority_lane() == "maintenance"
        assert get_provider_priority_lane() == "worker"

    assert get_provider_priority_lane() == "interactive"

    with pytest.raises(ValueError, match="Unknown priority lane"):
        provider_priority_lane("invalid")  # type: ignore[arg-type]


async def test_priority_lane_async_context_and_exception_cleanup() -> None:
    assert get_provider_priority_lane() == "interactive"
    with pytest.raises(RuntimeError, match="boom"):
        async with provider_priority_lane("maintenance"):
            assert get_provider_priority_lane() == "maintenance"
            raise RuntimeError("boom")
    assert get_provider_priority_lane() == "interactive"


async def test_fifo_default_vs_priority_interactive_latency_improvement() -> None:
    async def _run(enabled: bool) -> tuple[list[str], Any]:
        leaf = _RecordingLatencyProvider(call_delay_s=0.015)
        leaf.started_events["worker-0"] = asyncio.Event()
        gate = asyncio.Event()
        leaf.release_gates["worker-0"] = gate
        provider = PriorityProvider(leaf, max_concurrent=1, enabled=enabled, max_deferrals=10)

        async def _call(label: str, lane: Any) -> LLMResponse:
            with provider_priority_lane(lane):
                return await provider.chat([{"role": "user", "content": label}])

        tasks = [
            asyncio.create_task(_call("worker-0", "worker")),
        ]
        await leaf.started_events["worker-0"].wait()

        # Enqueue maintenance and worker turns first, then interactive turn.
        tasks.append(asyncio.create_task(_call("maint-1", "maintenance")))
        tasks.append(asyncio.create_task(_call("worker-1", "worker")))
        tasks.append(asyncio.create_task(_call("worker-2", "worker")))
        tasks.append(asyncio.create_task(_call("interactive-1", "interactive")))
        await asyncio.sleep(0)

        gate.set()
        await asyncio.gather(*tasks)
        assert leaf.max_in_flight == 1
        return leaf.order, provider.metrics()

    fifo_order, fifo_metrics = await _run(enabled=False)
    prio_order, prio_metrics = await _run(enabled=True)

    # Default enabled=False preserves strict FIFO order.
    assert fifo_metrics.enabled is False
    assert fifo_order == ["worker-0", "maint-1", "worker-1", "worker-2", "interactive-1"]

    # Priority mode runs interactive-1 right after active worker-0, before queued worker/maint!
    assert prio_metrics.enabled is True
    assert prio_order[0] == "worker-0"
    assert prio_order[1] == "interactive-1"
    assert prio_order.index("worker-1") < prio_order.index("maint-1")
    assert prio_metrics.lanes["interactive"].p95_wait_ms < fifo_metrics.lanes["interactive"].p95_wait_ms
    assert prio_metrics.completed_count == 5


async def test_anti_starvation_fairness_aging_promotes_background_work() -> None:
    leaf = _RecordingLatencyProvider(call_delay_s=0.004)
    leaf.started_events["holder"] = asyncio.Event()
    holder_gate = asyncio.Event()
    leaf.release_gates["holder"] = holder_gate

    provider = PriorityProvider(leaf, max_concurrent=1, enabled=True, max_deferrals=2)

    async def _call(label: str, lane: Any) -> None:
        with provider_priority_lane(lane):
            await provider.chat([{"role": "user", "content": label}])

    holder_task = asyncio.create_task(_call("holder", "interactive"))
    await leaf.started_events["holder"].wait()

    # Queue maintenance & worker ahead of continuous interactive arrivals.
    maint_task = asyncio.create_task(_call("maint-aged", "maintenance"))
    worker_task = asyncio.create_task(_call("worker-aged", "worker"))
    int_tasks = [asyncio.create_task(_call(f"int-{i}", "interactive")) for i in range(6)]
    await asyncio.sleep(0)

    holder_gate.set()
    await asyncio.gather(holder_task, maint_task, worker_task, *int_tasks)

    metrics = provider.metrics()
    assert metrics.completed_count == 9
    assert metrics.promoted_count >= 1
    assert metrics.lanes["maintenance"].completed_count == 1
    assert metrics.lanes["worker"].completed_count == 1
    # Must run before the tail of the interactive stream (anti-starvation!).
    assert leaf.order.index("maint-aged") < len(leaf.order) - 1
    assert leaf.order.index("worker-aged") < len(leaf.order) - 1


async def test_wait_age_promotion_prevents_time_starvation() -> None:
    leaf = _RecordingLatencyProvider(call_delay_s=0.002)
    leaf.started_events["first"] = asyncio.Event()
    first_gate = asyncio.Event()
    leaf.release_gates["first"] = first_gate

    provider = PriorityProvider(
        leaf,
        max_concurrent=1,
        enabled=True,
        max_deferrals=100,
        max_wait_age_s=0.01,
    )

    async def _call(label: str, lane: Any) -> None:
        with provider_priority_lane(lane):
            await provider.chat([{"role": "user", "content": label}])

    first = asyncio.create_task(_call("first", "interactive"))
    await leaf.started_events["first"].wait()

    aged = asyncio.create_task(_call("aged-worker", "worker"))
    await asyncio.sleep(0.015)
    late_int = asyncio.create_task(_call("late-int", "interactive"))
    await asyncio.sleep(0)

    first_gate.set()
    await asyncio.gather(first, aged, late_int)

    assert leaf.order.index("aged-worker") < leaf.order.index("late-int")
    assert provider.metrics().promoted_count >= 1


async def test_independent_cloud_provider_has_zero_contention() -> None:
    local_leaf = _RecordingLatencyProvider(provider_name="local_manager", call_delay_s=0.03)
    local_leaf.started_events["local-hold"] = asyncio.Event()
    local_gate = asyncio.Event()
    local_leaf.release_gates["local-hold"] = local_gate
    scheduled_local = PriorityProvider(local_leaf, max_concurrent=1, enabled=True)

    cloud_leaf = _RecordingLatencyProvider(
        provider_name="openai", default_model="openai/gpt-4o", call_delay_s=0.002
    )

    local_task = asyncio.create_task(
        scheduled_local.chat([{"role": "user", "content": "local-hold"}])
    )
    await local_leaf.started_events["local-hold"].wait()

    t0 = time.monotonic()
    cloud_responses = await asyncio.gather(
        *(
            cloud_leaf.chat([{"role": "user", "content": f"cloud-{i}"}])
            for i in range(4)
        )
    )
    cloud_elapsed_ms = (time.monotonic() - t0) * 1000.0

    assert len(cloud_responses) == 4
    assert cloud_elapsed_ms < 25.0
    assert scheduled_local.active_slots == 1

    local_gate.set()
    await local_task
    assert scheduled_local.active_slots == 0


async def test_streaming_and_cancellation_never_leak_slots() -> None:
    leaf = _RecordingLatencyProvider(call_delay_s=0.01)
    leaf.started_events["stream-1"] = asyncio.Event()
    stream1_gate = asyncio.Event()
    leaf.release_gates["stream-1"] = stream1_gate

    provider = PriorityProvider(leaf, max_concurrent=1, enabled=True)

    deltas: list[str] = []

    async def _on_delta(chunk: str) -> None:
        deltas.append(chunk)

    # 1. Start stream-1 and hold it inside the slot.
    stream1_task = asyncio.create_task(
        provider.chat_stream(
            [{"role": "user", "content": "stream-1"}],
            on_content_delta=_on_delta,
        )
    )
    await leaf.started_events["stream-1"].wait()
    assert provider.active_slots == 1

    # 2. Queue a waiter and cancel it while waiting.
    cancelled_waiter = asyncio.create_task(
        provider.chat([{"role": "user", "content": "cancelled-queued"}])
    )
    await asyncio.sleep(0)
    assert provider.queued_count == 1
    cancelled_waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled_waiter
    assert provider.queued_count == 0

    # 3. Cancel active stream-1 while in flight -> slot MUST be released!
    stream1_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stream1_task
    assert provider.active_slots == 0

    # 4. Subsequent stream-with-context runs immediately and delivers deltas.
    ctx = ProviderCallContext(session_id="sess_1")
    res = await provider.chat_stream_with_context(
        provider_context=ctx,
        messages=[{"role": "user", "content": "stream-2"}],
        on_content_delta=_on_delta,
    )
    assert res.content == "reply:stream-2"
    assert deltas == ["reply:stream-2"]
    assert provider.active_slots == 0

    # 5. Cancellation right after slot handoff (granted future before task resumes).
    leaf.started_events["hold-2"] = asyncio.Event()
    hold2_gate = asyncio.Event()
    leaf.release_gates["hold-2"] = hold2_gate
    hold2_task = asyncio.create_task(provider.chat([{"role": "user", "content": "hold-2"}]))
    await leaf.started_events["hold-2"].wait()

    handoff_victim = asyncio.create_task(
        provider.chat([{"role": "user", "content": "handoff-victim"}])
    )
    survivor = asyncio.create_task(
        provider.chat([{"role": "user", "content": "survivor"}])
    )
    await asyncio.sleep(0)

    # Release hold-2 (grants slot to handoff_victim), then cancel handoff_victim before it awaits inner.
    hold2_gate.set()
    await hold2_task
    handoff_victim.cancel()
    with pytest.raises(asyncio.CancelledError):
        await handoff_victim

    survivor_res = await survivor
    assert survivor_res.content == "reply:survivor"
    assert provider.active_slots == 0


async def test_wrapper_delegation_and_positional_arg_contract() -> None:
    leaf = _RecordingLatencyProvider(provider_name="lmstudio", default_model="qwen2.5-32b", call_delay_s=0.0)
    provider = PriorityProvider(leaf, max_concurrent=1, enabled=False)

    assert provider.inner is leaf
    assert provider.provider_name == "lmstudio"
    assert provider.get_default_model() == "qwen2.5-32b"

    gen = GenerationSettings(temperature=0.2, max_tokens=1024)
    provider.generation = gen
    assert leaf.generation == gen
    assert provider.generation == gen

    res = await provider.chat([{"role": "user", "content": "pos"}], None, "qwen2.5-32b")
    assert res.content == "reply:pos"

    with pytest.raises(TypeError):
        await provider.chat([], None, None, 1, 0.5, None, None, "extra")
