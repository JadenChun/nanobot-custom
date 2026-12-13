"""Optional provider-scoped priority scheduling wrapper for constrained LLM slots.

This module implements the WP-10 single-slot responsiveness experiment:
- Strictly **provider-scoped**: each ``PriorityProvider`` instance guards only
  its wrapped ``LLMProvider`` (e.g. a local single-slot ``local_manager``).
  Independent Cloud providers are never wrapped in a shared global semaphore.
- Priority lanes (``interactive`` > ``worker`` > ``maintenance``) are bound per
  async task via the ``provider_priority_lane(...)`` ContextVar helper with safe
  default ``"interactive"``.
- Anti-starvation fairness aging promotes deferred ``worker`` / ``maintenance``
  waiters after ``max_deferrals`` bypasses (or optional ``max_wait_age_s``) so
  background work cannot starve indefinitely under continuous interactive load.
- ``enabled=False`` by default preserves strict FIFO admission as the
  production baseline unless benchmark measurements justify enabling priority.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from collections.abc import Awaitable, Callable
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from types import TracebackType
from typing import TYPE_CHECKING, Any, Literal

from kohaku.providers.base import (
    GenerationSettings,
    LLMCallObserver,
    LLMProvider,
    LLMResponse,
    PreparedRequestBudgetPreview,
    ProviderCallContext,
)
from kohaku.providers.capabilities import ModelCapabilities
from kohaku.providers.native_compaction import NativeCompaction
from kohaku.providers.request_budget import (
    RequestBudgetPolicy,
    TransportMeasurement,
)

if TYPE_CHECKING:
    from kohaku.providers.openai_responses.replay_route import ReplayTarget

PriorityLane = Literal["interactive", "worker", "maintenance"]

PRIORITY_LANES: tuple[PriorityLane, ...] = ("interactive", "worker", "maintenance")
_LANE_RANK: dict[PriorityLane, int] = {
    "interactive": 0,
    "worker": 1,
    "maintenance": 2,
}

_PRIORITY_LANE_VAR: ContextVar[PriorityLane] = ContextVar(
    "kohaku_provider_priority_lane",
    default="interactive",
)


def _normalize_lane(lane: str) -> PriorityLane:
    if lane == "interactive":
        return "interactive"
    if lane == "worker":
        return "worker"
    if lane == "maintenance":
        return "maintenance"
    raise ValueError(
        f"Unknown priority lane {lane!r}; expected one of {PRIORITY_LANES}"
    )


def get_provider_priority_lane() -> PriorityLane:
    """Return the active provider priority lane for the current async context."""
    raw = _PRIORITY_LANE_VAR.get()
    if raw in _LANE_RANK:
        return raw
    return "interactive"


class _PriorityLaneGuard:
    """Sync/async context manager binding ``_PRIORITY_LANE_VAR`` safely."""

    def __init__(self, lane: PriorityLane) -> None:
        self._lane: PriorityLane = _normalize_lane(lane)
        self._token: Token[PriorityLane] | None = None

    def __enter__(self) -> PriorityLane:
        self._token = _PRIORITY_LANE_VAR.set(self._lane)
        return self._lane

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._token is not None:
            _PRIORITY_LANE_VAR.reset(self._token)
            self._token = None

    async def __aenter__(self) -> PriorityLane:
        return self.__enter__()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.__exit__(exc_type, exc, tb)


def provider_priority_lane(lane: PriorityLane) -> _PriorityLaneGuard:
    """Bind the provider priority lane for the current task/scope.

    Supports both ``with provider_priority_lane("worker"):`` and
    ``async with provider_priority_lane("worker"):``.
    """
    return _PriorityLaneGuard(lane)


def _percentile(sorted_values: list[float], p: float) -> float:
    """Compute linear-interpolated percentile ``p`` in ``[0.0, 1.0]``."""
    if not sorted_values:
        return 0.0
    n = len(sorted_values)
    if n == 1:
        return sorted_values[0]
    pos = p * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_values[lo]
    weight = pos - lo
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * weight


@dataclass(frozen=True, slots=True)
class LaneMetrics:
    """Wait-time and completion telemetry for one priority lane."""

    lane: PriorityLane
    admitted_count: int
    completed_count: int
    promoted_count: int
    cancelled_count: int
    p50_wait_ms: float
    p95_wait_ms: float
    max_wait_ms: float
    mean_wait_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "lane": self.lane,
            "admitted_count": self.admitted_count,
            "completed_count": self.completed_count,
            "promoted_count": self.promoted_count,
            "cancelled_count": self.cancelled_count,
            "p50_wait_ms": self.p50_wait_ms,
            "p95_wait_ms": self.p95_wait_ms,
            "max_wait_ms": self.max_wait_ms,
            "mean_wait_ms": self.mean_wait_ms,
        }


@dataclass(frozen=True, slots=True)
class PriorityMetrics:
    """Provider-scoped scheduling telemetry across all priority lanes."""

    provider_name: str
    enabled: bool
    max_concurrent: int
    admitted_count: int
    completed_count: int
    promoted_count: int
    cancelled_count: int
    p50_wait_ms: float
    p95_wait_ms: float
    max_wait_ms: float
    lanes: dict[PriorityLane, LaneMetrics] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider_name": self.provider_name,
            "enabled": self.enabled,
            "max_concurrent": self.max_concurrent,
            "admitted_count": self.admitted_count,
            "completed_count": self.completed_count,
            "promoted_count": self.promoted_count,
            "cancelled_count": self.cancelled_count,
            "p50_wait_ms": self.p50_wait_ms,
            "p95_wait_ms": self.p95_wait_ms,
            "max_wait_ms": self.max_wait_ms,
            "lanes": {lane: stats.to_dict() for lane, stats in self.lanes.items()},
        }


@dataclass(slots=True)
class _PriorityWaiter:
    seq: int
    lane: PriorityLane
    enqueued_at_ns: int
    future: asyncio.Future[None]
    deferrals: int = 0
    promoted: bool = False
    granted: bool = False
    cancelled: bool = False


class PriorityProvider(LLMProvider):
    """Provider-scoped concurrency & priority scheduler wrapping one ``LLMProvider``.

    - When ``enabled=False`` (the default), enforces ``max_concurrent`` in strict
      FIFO order while still collecting identical ``PriorityMetrics``.
    - When ``enabled=True``, admits ``interactive`` > ``worker`` > ``maintenance``
      subject to anti-starvation fairness aging (``max_deferrals`` and optional
      ``max_wait_age_s``).
    """

    def __init__(
        self,
        inner: LLMProvider,
        *,
        max_concurrent: int = 1,
        enabled: bool = False,
        max_deferrals: int = 3,
        max_wait_age_s: float | None = None,
        max_metric_samples: int = 10_000,
    ) -> None:
        if isinstance(max_concurrent, bool) or max_concurrent < 1:
            raise ValueError("max_concurrent must be a positive integer")
        if isinstance(max_deferrals, bool) or max_deferrals < 0:
            raise ValueError("max_deferrals must be a non-negative integer")
        if max_wait_age_s is not None and max_wait_age_s < 0:
            raise ValueError("max_wait_age_s must be non-negative when provided")
        if isinstance(max_metric_samples, bool) or max_metric_samples < 1:
            raise ValueError("max_metric_samples must be a positive integer")

        self._inner = inner
        inner_generation = inner.generation
        super().__init__(
            api_key=inner.api_key,
            api_base=inner.api_base,
            provider_name=inner.provider_name,
        )
        self._inner.generation = inner_generation
        self.supports_native_tool_search = inner.supports_native_tool_search

        self._max_concurrent = max_concurrent
        self._enabled = enabled
        self._max_deferrals = max_deferrals
        self._max_wait_age_ns: int | None = (
            int(max_wait_age_s * 1_000_000_000) if max_wait_age_s is not None else None
        )
        self._max_metric_samples = max_metric_samples

        self._active_slots = 0
        self._seq = 0
        self._waiters: list[_PriorityWaiter] = []

        self._wait_samples_ms: dict[PriorityLane, deque[float]] = {
            lane: deque(maxlen=max_metric_samples) for lane in PRIORITY_LANES
        }
        self._lane_admitted: dict[PriorityLane, int] = {lane: 0 for lane in PRIORITY_LANES}
        self._lane_completed: dict[PriorityLane, int] = {lane: 0 for lane in PRIORITY_LANES}
        self._lane_promoted: dict[PriorityLane, int] = {lane: 0 for lane in PRIORITY_LANES}
        self._lane_cancelled: dict[PriorityLane, int] = {lane: 0 for lane in PRIORITY_LANES}

    @property
    def inner(self) -> LLMProvider:
        return self._inner

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def max_concurrent(self) -> int:
        return self._max_concurrent

    @property
    def active_slots(self) -> int:
        return self._active_slots

    @property
    def queued_count(self) -> int:
        return sum(1 for w in self._waiters if not w.cancelled and not w.future.done())

    @property
    def generation(self) -> GenerationSettings:
        return self._inner.generation

    @generation.setter
    def generation(self, value: GenerationSettings) -> None:
        self._inner.generation = value

    def get_default_model(self) -> str:
        return self._inner.get_default_model()

    def native_tool_search_for_model(self, model: str | None) -> bool:
        return self._inner.native_tool_search_for_model(model)

    def model_capabilities(
        self,
        model: str,
        *,
        context_window_tokens: int,
        max_output_tokens: int | None = None,
    ) -> ModelCapabilities:
        return self._inner.model_capabilities(
            model,
            context_window_tokens=context_window_tokens,
            max_output_tokens=max_output_tokens,
        )

    def set_llm_call_observer(self, observer: LLMCallObserver | None) -> None:
        super().set_llm_call_observer(observer)
        self._inner.set_llm_call_observer(observer)

    def supports_native_compaction(self, model: str | None = None) -> bool:
        return self._inner.supports_native_compaction(model)

    def accepts_native_compaction(
        self,
        compaction: NativeCompaction,
        model: str | None = None,
    ) -> bool:
        return self._inner.accepts_native_compaction(compaction, model)

    def reasoning_replay_target(self, model: str | None = None) -> ReplayTarget | None:
        return self._inner.reasoning_replay_target(model)

    @property
    def supports_source_summary(self) -> bool:
        return self._inner.supports_source_summary

    @property
    def supports_prefix_summary(self) -> bool:
        return self._inner.supports_prefix_summary

    def validate_finalized_request(
        self,
        body: dict[str, Any],
        *,
        transport: str,
        model: str | None,
        provider_context: ProviderCallContext | None = None,
        completion_reserve_tokens: int | None = None,
        policy: RequestBudgetPolicy = "strict",
    ) -> TransportMeasurement | None:
        return self._inner.validate_finalized_request(
            body,
            transport=transport,
            model=model,
            provider_context=provider_context,
            completion_reserve_tokens=completion_reserve_tokens,
            policy=policy,
        )

    def preview_request_budget(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        model: str | None,
        generation: GenerationSettings,
        provider_context: ProviderCallContext,
        stream: bool,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> PreparedRequestBudgetPreview | None:
        return self._inner.preview_request_budget(
            messages=messages,
            tools=tools,
            model=model,
            generation=generation,
            provider_context=provider_context,
            stream=stream,
            tool_choice=tool_choice,
        )

    def reset_metrics(self) -> None:
        """Clear accumulated wait-time and completion telemetry."""
        for lane in PRIORITY_LANES:
            self._wait_samples_ms[lane].clear()
            self._lane_admitted[lane] = 0
            self._lane_completed[lane] = 0
            self._lane_promoted[lane] = 0
            self._lane_cancelled[lane] = 0

    def metrics(self) -> PriorityMetrics:
        """Return an immutable snapshot of per-lane and aggregate wait telemetry."""
        lane_summaries: dict[PriorityLane, LaneMetrics] = {}
        all_samples: list[float] = []
        for lane in PRIORITY_LANES:
            samples = sorted(self._wait_samples_ms[lane])
            all_samples.extend(samples)
            mean_ms = (sum(samples) / len(samples)) if samples else 0.0
            lane_summaries[lane] = LaneMetrics(
                lane=lane,
                admitted_count=self._lane_admitted[lane],
                completed_count=self._lane_completed[lane],
                promoted_count=self._lane_promoted[lane],
                cancelled_count=self._lane_cancelled[lane],
                p50_wait_ms=_percentile(samples, 0.50),
                p95_wait_ms=_percentile(samples, 0.95),
                max_wait_ms=samples[-1] if samples else 0.0,
                mean_wait_ms=mean_ms,
            )

        all_samples.sort()
        return PriorityMetrics(
            provider_name=self.provider_name,
            enabled=self._enabled,
            max_concurrent=self._max_concurrent,
            admitted_count=sum(self._lane_admitted.values()),
            completed_count=sum(self._lane_completed.values()),
            promoted_count=sum(self._lane_promoted.values()),
            cancelled_count=sum(self._lane_cancelled.values()),
            p50_wait_ms=_percentile(all_samples, 0.50),
            p95_wait_ms=_percentile(all_samples, 0.95),
            max_wait_ms=all_samples[-1] if all_samples else 0.0,
            lanes=lane_summaries,
        )

    def _record_admitted(self, lane: PriorityLane, *, wait_ms: float, promoted: bool) -> None:
        self._wait_samples_ms[lane].append(wait_ms)
        self._lane_admitted[lane] += 1
        if promoted:
            self._lane_promoted[lane] += 1

    def _prune_waiters(self) -> None:
        self._waiters = [w for w in self._waiters if not w.cancelled and not w.future.done()]

    def _select_next_waiter(self) -> _PriorityWaiter | None:
        self._prune_waiters()
        if not self._waiters:
            return None

        if not self._enabled:
            winner = min(self._waiters, key=lambda w: w.seq)
            self._waiters.remove(winner)
            return winner

        now_ns = time.monotonic_ns()
        for waiter in self._waiters:
            if waiter.promoted:
                continue
            if waiter.deferrals >= self._max_deferrals and _LANE_RANK[waiter.lane] > 0:
                waiter.promoted = True
                continue
            if (
                self._max_wait_age_ns is not None
                and _LANE_RANK[waiter.lane] > 0
                and (now_ns - waiter.enqueued_at_ns) >= self._max_wait_age_ns
            ):
                waiter.promoted = True

        winner = min(
            self._waiters,
            key=lambda w: (0 if w.promoted else _LANE_RANK[w.lane], w.seq),
        )
        self._waiters.remove(winner)

        for remaining in self._waiters:
            if remaining.seq < winner.seq:
                remaining.deferrals += 1
                if (
                    remaining.deferrals >= self._max_deferrals
                    and _LANE_RANK[remaining.lane] > 0
                ):
                    remaining.promoted = True

        return winner

    async def _acquire_slot(self, lane: PriorityLane) -> None:
        if self._active_slots < self._max_concurrent and not self._waiters:
            self._active_slots += 1
            self._record_admitted(lane, wait_ms=0.0, promoted=False)
            return

        loop = asyncio.get_running_loop()
        self._seq += 1
        waiter = _PriorityWaiter(
            seq=self._seq,
            lane=lane,
            enqueued_at_ns=time.monotonic_ns(),
            future=loop.create_future(),
        )
        self._waiters.append(waiter)
        try:
            await waiter.future
        except BaseException as exc:
            waiter.cancelled = True
            if waiter in self._waiters:
                self._waiters.remove(waiter)
            if waiter.granted:
                self._release_slot()
            if isinstance(exc, asyncio.CancelledError):
                self._lane_cancelled[lane] += 1
            raise

        wait_ms = max(0.0, (time.monotonic_ns() - waiter.enqueued_at_ns) / 1_000_000.0)
        self._record_admitted(lane, wait_ms=wait_ms, promoted=waiter.promoted)

    def _release_slot(self) -> None:
        if self._active_slots > 0:
            self._active_slots -= 1
        while self._active_slots < self._max_concurrent and self._waiters:
            winner = self._select_next_waiter()
            if winner is None:
                break
            if winner.cancelled or winner.future.done():
                continue
            winner.granted = True
            self._active_slots += 1
            winner.future.set_result(None)

    async def _run_guarded(self, call: Callable[[], Awaitable[LLMResponse]]) -> LLMResponse:
        lane = get_provider_priority_lane()
        await self._acquire_slot(lane)
        try:
            response = await call()
        except asyncio.CancelledError:
            self._lane_cancelled[lane] += 1
            raise
        except BaseException:
            self._lane_completed[lane] += 1
            raise
        else:
            self._lane_completed[lane] += 1
            return response
        finally:
            self._release_slot()

    @staticmethod
    def _bind_positional_args(
        args: tuple[object, ...],
        kwargs: dict[str, Any],
        *,
        stream: bool,
    ) -> None:
        names = (
            "tools",
            "model",
            "max_tokens",
            "temperature",
            "reasoning_effort",
            "tool_choice",
        )
        if stream:
            names = (*names, "on_content_delta", "on_thinking_delta", "on_tool_call_delta")
        method = "chat_stream" if stream else "chat"
        if len(args) > len(names):
            raise TypeError(f"{method}() accepts at most {len(names) + 1} positional arguments")
        for name in names[: len(args)]:
            if name in kwargs:
                raise TypeError(f"{method}() got multiple values for argument '{name}'")
        kwargs.update(zip(names, args))

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *args: object,
        **kwargs: Any,
    ) -> LLMResponse:
        self._bind_positional_args(args, kwargs, stream=False)
        kwargs["messages"] = messages
        return await self._run_guarded(lambda: self._inner.chat(**kwargs))

    async def chat_with_context(
        self,
        *,
        provider_context: ProviderCallContext,
        **kwargs: Any,
    ) -> LLMResponse:
        return await self._run_guarded(
            lambda: self._inner.chat_with_context(provider_context=provider_context, **kwargs)
        )

    async def chat_stream(
        self,
        messages: list[dict[str, Any]],
        *args: object,
        **kwargs: Any,
    ) -> LLMResponse:
        self._bind_positional_args(args, kwargs, stream=True)
        kwargs["messages"] = messages
        return await self._run_guarded(lambda: self._inner.chat_stream(**kwargs))

    async def chat_stream_with_context(
        self,
        *,
        provider_context: ProviderCallContext,
        **kwargs: Any,
    ) -> LLMResponse:
        return await self._run_guarded(
            lambda: self._inner.chat_stream_with_context(
                provider_context=provider_context, **kwargs
            )
        )


__all__ = [
    "LaneMetrics",
    "PRIORITY_LANES",
    "PriorityLane",
    "PriorityMetrics",
    "PriorityProvider",
    "get_provider_priority_lane",
    "provider_priority_lane",
]
