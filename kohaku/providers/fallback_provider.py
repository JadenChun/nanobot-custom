"""Provider wrapper that transparently fails over to fallback models on error."""

# pyright: reportIncompatibleMethodOverride=false, reportIncompatibleVariableOverride=false

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from loguru import logger

if TYPE_CHECKING:
    from kohaku.providers.openai_responses.replay_route import ReplayTarget
    from kohaku.utils.llm_runtime import LLMRuntime

from kohaku.events import RetryStatusEvent
from kohaku.providers.base import (
    GenerationSettings,
    LLMCallObserver,
    LLMProvider,
    LLMResponse,
    PreparedRequestBudgetPreview,
    ProviderCallContext,
    ProviderConversationState,
    ProviderRequestRejected,
    ProviderRouteChanged,
    RetryEventCallback,
    RetryStatusCallback,
    track_stream_delivery,
)
from kohaku.providers.error_classification import classify_provider_error
from kohaku.providers.native_compaction import NativeCompaction
from kohaku.providers.output_budget import resolve_output_token_budget
from kohaku.providers.request_budget import PreparedRequestRoute

# Circuit breaker tuned to match OpenAICompatProvider's Responses API breaker.
_PRIMARY_FAILURE_THRESHOLD = 3
_PRIMARY_COOLDOWN_S = 60
_FALLBACK_ERROR_KINDS = frozenset({
    "timeout",
    "connection",
    "server_error",
    "rate_limit",
    "overloaded",
})
_AUTHENTICATION_ERROR_KINDS = frozenset({
    "authentication",
    "auth",
    "permission",
})
_AUTHENTICATION_ERROR_TOKENS = (
    "authentication_error",
    "authentication error",
    "invalid_api_key",
    "invalid api key",
    "incorrect_api_key",
    "incorrect api key",
    "expired_api_key",
    "expired api key",
    "invalid credential",
    "expired credential",
    "credential has expired",
    "credentials have expired",
    "invalid_token",
    "invalid token",
    "expired_token",
    "expired token",
    "unauthorized",
    "permission_denied",
    "permission denied",
    "access_denied",
    "account_deactivated",
    "organization_deactivated",
    "not logged in",
)
_NON_FALLBACK_ERROR_KINDS = frozenset({
    "content_filter",
    "refusal",
    "context_length",
    "invalid_request",
})
_FALLBACK_ERROR_TOKENS = (
    "rate_limit",
    "rate limit",
    "too_many_requests",
    "too many requests",
    "overloaded",
    "server_error",
    "server error",
    "temporarily unavailable",
    "timeout",
    "timed out",
    "connection",
    "empty",  # API returned empty choices (e.g. DeepSeek peak hours), transient
    "insufficient_quota",
    "insufficient quota",
    "quota_exceeded",
    "quota exceeded",
    "quota_exhausted",
    "quota exhausted",
    "billing_hard_limit",
    "insufficient_balance",
    "balance",
    "out of credits",
)


FallbackModelObserver = Callable[[str], Awaitable[None]]


def _fallback_output_budget(fallback: Any) -> tuple[int, bool]:
    """Return a fallback preset's output budget and whether it was configured."""
    configured = getattr(fallback, "max_tokens", None)
    if not isinstance(configured, int) or isinstance(configured, bool):
        configured = None
    window = getattr(fallback, "context_window_tokens", None)
    if not isinstance(window, int) or isinstance(window, bool):
        window = None
    return resolve_output_token_budget(configured, window), configured is not None


class FallbackProvider(LLMProvider):
    """Wrap a primary provider and transparently failover to fallback models.

    When the primary model returns a fallbackable error before any delta has been
    delivered, the wrapper tries each fallback model in order. Content, reasoning,
    and tool-call delivery prohibit replay, including timeout recovery.
    Each fallback model may reside on a different provider — a factory
    callable creates the underlying provider on-the-fly.

    Key design:
    - Failover is request-scoped (the wrapper itself is stateless between turns).
    - Retrying entry points exhaust one provider's retry policy before failover.
    - Skipped after any externally delivered delta to avoid duplicate output.
    - Recursive failover is prevented by the factory returning plain providers.
    - Primary provider is circuit-broken after repeated failures to avoid
      wasting requests on a known-bad endpoint.
    """

    supports_stream_recover_callback = True

    def __init__(
        self,
        primary: LLMProvider,
        fallback_presets: list[Any],
        provider_factory: Callable[[Any], LLMProvider],
        fallback_model_observer: FallbackModelObserver | None = None,
        primary_context_window_tokens: int | None = None,
    ):
        primary_generation = primary.generation
        self._primary = primary
        super().__init__(provider_name=primary.provider_name)
        self._primary.generation = primary_generation
        self._fallback_presets = list(fallback_presets)
        self._provider_factory = provider_factory
        self._fallback_model_observer = fallback_model_observer
        self._primary_context_window_tokens = primary_context_window_tokens
        self._has_fallbacks = bool(fallback_presets)
        self._primary_failures = 0
        self._primary_tripped_at: float | None = None

    @property
    def anchor_provider(self) -> LLMProvider:
        return self._primary

    @property
    def generation(self) -> GenerationSettings:
        return self._primary.generation

    @generation.setter
    def generation(self, value: GenerationSettings) -> None:
        self._primary.generation = value

    def get_default_model(self) -> str:
        return self._primary.get_default_model()

    def reasoning_replay_target(self, model: str | None = None) -> ReplayTarget | None:
        """Delegate to the primary leaf, which serves the next request."""
        return self._primary.reasoning_replay_target(model)

    def context_usage_window_for_route(self, route: PreparedRequestRoute | None) -> int | None:
        """Attribute capacity only to the captured leaf, never its inherited budget."""
        if route is None or route.purpose != "main":
            return None
        if route.fallback_index == 0:
            return route.context_window_tokens if route.provider == self._primary.provider_name else None
        index = route.fallback_index - 1
        if index >= len(self._fallback_presets):
            return None
        preset = self._fallback_presets[index]
        window = getattr(preset, "context_window_tokens", None)
        if type(window) is not int or window <= 0 or getattr(preset, "model", None) != route.model:
            return None
        return route.context_window_tokens

    def set_fallback_model_observer(self, observer: FallbackModelObserver | None) -> None:
        """Attach a process-level observer without changing request call signatures."""
        self._fallback_model_observer = observer

    def set_llm_call_observer(self, observer: LLMCallObserver | None) -> None:
        """Attach usage recording to the primary and future fallback leaves."""
        super().set_llm_call_observer(observer)
        self._primary.set_llm_call_observer(observer)

    def can_resume_conversation_state(
        self,
        state: ProviderConversationState,
        model: str | None = None,
    ) -> bool:
        return self._primary.can_resume_conversation_state(state, model)

    def supports_native_compaction(self, model: str | None = None) -> bool:
        return self._primary.supports_native_compaction(model)

    def accepts_native_compaction(
        self,
        compaction: NativeCompaction,
        model: str | None = None,
    ) -> bool:
        """An archive request stays on the captured primary leaf."""
        return self._primary.accepts_native_compaction(compaction, model)

    @property
    def supports_source_summary(self) -> bool:
        """Auxiliary summaries stay on the captured primary leaf."""
        return self._primary.supports_source_summary

    @property
    def supports_prefix_summary(self) -> bool:
        """Historical-prefix Mode 1 summaries follow the captured primary leaf."""
        return self._primary.supports_prefix_summary

    @staticmethod
    def _with_leaf_context_window(
        response: LLMResponse,
        window: object,
        *,
        provider_name: str | None = None,
        model: str | None = None,
    ) -> LLMResponse:
        updates: dict[str, Any] = {}
        if type(window) is int and window > 0:
            updates["context_window_tokens"] = window
        if provider_name and not response.response_provider:
            updates["response_provider"] = provider_name
        if model and not response.response_model:
            updates["response_model"] = model
        if updates:
            return replace(response, **updates)
        return response

    @staticmethod
    def _strip_bound_continuation(response: LLMResponse) -> LLMResponse:
        """Prevent a routing wrapper from exposing a leaf-bound receipt."""
        states = {}
        for field in ("provider_state",):
            state = getattr(response, field)
            if state is not None and (
                state.conversation_binding is not None
                or state.transport_receipt is not None
                or state.continuation_metadata_present
            ):
                states[field] = replace(
                    state,
                    conversation_binding=None,
                    transport_receipt=None,
                    continuation_metadata_present=False,
                )
        if response.local_usage_receipt is not None and (
            response.usage is None or response.finish_reason == "error"
        ):
            response = replace(response, local_usage_receipt=None)
        return replace(response, **states) if states else response

    def _primary_call_context(
        self,
        provider_context: ProviderCallContext,
        model: str | None,
    ) -> ProviderCallContext:
        context_window_tokens = (
            self._primary_context_window_tokens
            if self._primary_context_window_tokens is not None
            else provider_context.context_window_tokens
        )
        if not self._primary.supports_native_compaction(model):
            context_window_tokens = None
        request_limits = provider_context.request_limits
        if request_limits is not None and self._primary_context_window_tokens is not None:
            request_limits = request_limits.for_model_window(self._primary_context_window_tokens)
        return replace(
            provider_context,
            conversation_state=provider_context.conversation_state,
            request_limits=request_limits,
            context_window_tokens=context_window_tokens,
        )

    def _primary_available(self) -> bool:
        """Return True if the primary provider is not currently tripped."""
        if self._primary_tripped_at is None:
            return True
        if time.monotonic() - self._primary_tripped_at >= _PRIMARY_COOLDOWN_S:
            # Half-open: allow one probe attempt.
            return True
        return False

    def _fallback_call_context(
        self,
        fallback: Any,
        fallback_provider: LLMProvider,
        provider_context: ProviderCallContext,
        fallback_model: str,
    ) -> ProviderCallContext:
        """Reprice one fallback leaf exactly as its dispatch will be prepared."""
        state = provider_context.conversation_state
        if state is not None and not fallback_provider.can_resume_conversation_state(
            state,
            fallback_model,
        ):
            state = None
        native_compaction = provider_context.native_compaction
        if native_compaction is not None and not fallback_provider.accepts_native_compaction(
            native_compaction,
            fallback_model,
        ):
            # Never drop the item the request depends on: an empty item makes the
            # leaf reject the request instead of sending it without its history.
            native_compaction = replace(native_compaction, items=())
        context_window_tokens = (
            fallback.context_window_tokens
            if fallback_provider.supports_native_compaction(fallback_model)
            else None
        )
        request_limits = provider_context.request_limits
        if request_limits is not None:
            limit_updates: dict[str, Any] = {
                "completion_reserve_tokens": _fallback_output_budget(fallback)[0],
            }
            if fallback.context_window_tokens is not None:
                # The primary's budget must not cap a fallback with a larger
                # context window. Reprice the whole leaf, not only the clamp.
                limit_updates["total_tokens"] = fallback.context_window_tokens
                limit_updates["model_context_window_tokens"] = (
                    fallback.context_window_tokens
                )
            request_limits = replace(request_limits, **limit_updates)
        return replace(
            provider_context,
            conversation_state=state,
            native_compaction=native_compaction,
            request_limits=request_limits,
            context_window_tokens=context_window_tokens,
        )

    @staticmethod
    def _route_start_index(provider_context: object) -> int:
        if not isinstance(provider_context, ProviderCallContext):
            return 0
        candidate = provider_context.route_candidate_index
        consumed = provider_context.route_consumed_through
        safe_candidate = candidate if type(candidate) is int and candidate > 0 else 0
        safe_consumed = consumed if type(consumed) is int else -1
        return max(safe_candidate, safe_consumed + 1)

    def _preview_candidate(
        self,
        provider_context: ProviderCallContext,
        model: str | None,
        generation: GenerationSettings,
    ) -> tuple[
        LLMProvider,
        ProviderCallContext,
        str | None,
        GenerationSettings,
        int,
    ] | None:
        """Select the same leaf and generation facts the next dispatch will use."""
        start_index = self._route_start_index(provider_context)
        if not self._has_fallbacks or (start_index == 0 and self._primary_available()):
            return (
                self._primary,
                self._primary_call_context(provider_context, model),
                model,
                generation,
                0,
            )
        fallback_offset = max(0, start_index - 1)
        for index, fallback in enumerate(self._fallback_presets[fallback_offset:], start=fallback_offset):
            try:
                fallback_provider = self._provider_factory(fallback)
            except Exception:
                continue
            fallback_model = str(fallback.model)
            fallback_budget, fallback_budget_explicit = _fallback_output_budget(fallback)
            fallback_generation = replace(
                generation,
                max_tokens=fallback_budget,
                max_tokens_explicit=fallback_budget_explicit,
                temperature=fallback.temperature,
            )
            if fallback.reasoning_effort is None:
                fallback_generation = replace(fallback_generation, reasoning_effort=None)
            else:
                fallback_generation = replace(
                    fallback_generation,
                    reasoning_effort=fallback.reasoning_effort,
                )
            return (
                fallback_provider,
                self._fallback_call_context(
                    fallback,
                    fallback_provider,
                    provider_context,
                    fallback_model,
                ),
                fallback_model,
                fallback_generation,
                index + 1,
            )
        return None

    def resolve_leaf_runtime(
        self,
        runtime: LLMRuntime,
        *,
        fallback_index: int,
    ) -> LLMRuntime | None:
        """Return the concrete leaf LLMRuntime for an active fallback route."""
        if fallback_index <= 0 or fallback_index > len(self._fallback_presets):
            return None
        fallback = self._fallback_presets[fallback_index - 1]
        try:
            fallback_provider = self._provider_factory(fallback)
            fallback_provider.set_llm_call_observer(self._llm_call_observer)
        except Exception:
            return None
        fallback_model = str(fallback.model)
        fallback_window = (
            fallback.context_window_tokens
            if isinstance(getattr(fallback, "context_window_tokens", None), int)
            and fallback.context_window_tokens > 0
            else runtime.context_window_tokens
        )
        fallback_budget, fallback_budget_explicit = _fallback_output_budget(fallback)
        fallback_generation = replace(
            runtime.generation,
            max_tokens=fallback_budget,
            max_tokens_explicit=fallback_budget_explicit,
            temperature=fallback.temperature,
            reasoning_effort=fallback.reasoning_effort,
        )
        return replace(
            runtime,
            provider=fallback_provider,
            model=fallback_model,
            generation=fallback_generation,
            context_window_tokens=fallback_window,
        )

    @staticmethod
    def _verify_route(
        provider: LLMProvider,
        provider_context: object,
        model: str | None,
        fallback_index: int,
        *,
        consumed_through: int = -1,
    ) -> None:
        if not isinstance(provider_context, ProviderCallContext):
            return
        selected = provider_context.selected_route
        if selected is None:
            return
        actual_model = model or provider.get_default_model()
        if (
            selected.fallback_index != fallback_index
            or selected.provider != provider.provider_name
            or selected.model != actual_model
        ):
            raise ProviderRouteChanged(
                expected=selected.route_token,
                actual=f"{provider.provider_name}:{actual_model}:{fallback_index}",
                actual_provider=provider.provider_name,
                actual_model=actual_model,
                actual_fallback_index=fallback_index,
                consumed_through=consumed_through,
            )

    async def chat_once(self, **kwargs: Any) -> LLMResponse:
        """Keep bounded auxiliary work on its captured primary model."""
        provider_context = kwargs.get("provider_context")
        if isinstance(provider_context, ProviderCallContext):
            self._verify_route(
                self._primary,
                provider_context,
                kwargs.get("model"),
                0,
            )
            kwargs["provider_context"] = self._primary_call_context(
                provider_context,
                kwargs.get("model"),
            )
        return self._strip_bound_continuation(await self._primary.chat_once(**kwargs))

    async def chat_stream_once(self, **kwargs: Any) -> LLMResponse:
        """Stream one auxiliary request through the captured primary only."""
        provider_context = kwargs.get("provider_context")
        if isinstance(provider_context, ProviderCallContext):
            self._verify_route(
                self._primary,
                provider_context,
                kwargs.get("model"),
                0,
            )
            kwargs["provider_context"] = self._primary_call_context(
                provider_context,
                kwargs.get("model"),
            )
        return self._strip_bound_continuation(
            await self._primary.chat_stream_once(**kwargs)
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
        """Preview the actual selected leaf, including its fallback repricing.

        Auxiliary work remains bound to the captured primary exactly like
        ``chat_once``/``chat_stream_once``; main requests use the next attempt
        decision so a circuit-open primary does not silently certify another
        leaf's quote.
        """
        auxiliary = (
            provider_context.single_attempt
            or provider_context.source_summary_mode is not None
        )
        if auxiliary:
            selected = (
                self._primary,
                self._primary_call_context(provider_context, model),
                model,
                generation,
                0,
            )
        else:
            selected = self._preview_candidate(provider_context, model, generation)
        if selected is None:
            return None
        provider, context, selected_model, selected_generation, fallback_index = selected
        preview = provider.preview_request_budget(
            messages=messages,
            tools=tools,
            model=selected_model,
            generation=selected_generation,
            provider_context=context,
            stream=stream,
            tool_choice=tool_choice,
        )
        if preview is not None and preview.route is not None:
            preview = replace(
                preview,
                route=replace(
                    preview.route,
                    purpose="source_summary" if auxiliary else "main",
                    fallback_index=fallback_index,
                ),
            )
        return preview

    async def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        kwargs["messages"] = messages
        if not self._has_fallbacks:
            return self._strip_bound_continuation(await self._primary.chat(**kwargs))
        return self._strip_bound_continuation(await self._try_with_fallback(
            lambda p, kw: p.chat(**kw), kwargs, has_streamed=None
        ))

    async def _run_chat_with_retry(
        self,
        kw: dict[str, Any],
        original_messages: list[dict[str, Any]],
        *,
        stream: bool,
        retry_mode: str,
        on_retry_wait: RetryEventCallback | None,
        on_retry_exhausted: RetryEventCallback | None,
        on_retry_status: RetryStatusCallback | None,
        should_retry_guard: Callable[[], bool] | None = None,
        on_stream_recover: Callable[[], Awaitable[None]] | None = None,
    ) -> LLMResponse:
        """Retry each provider before advancing through the fallback chain."""
        call_kwargs = dict(kw)
        provider_context = call_kwargs.get("provider_context")
        if isinstance(provider_context, ProviderCallContext):
            call_kwargs["provider_context"] = self._primary_call_context(
                provider_context,
                call_kwargs.get("model"),
            )
        if not self._has_fallbacks:
            call_kwargs.update({
                "retry_mode": retry_mode,
                "on_retry_wait": on_retry_wait,
                "on_retry_exhausted": on_retry_exhausted,
                "on_retry_status": on_retry_status,
            })
            if stream:
                return self._strip_bound_continuation(
                    await self._primary.chat_stream_with_retry(**call_kwargs)
                )
            return self._strip_bound_continuation(await self._primary.chat_with_retry(**call_kwargs))

        has_streamed: list[bool] | None = None
        recover_stream = on_stream_recover
        if stream:
            streamed = [False]
            has_streamed = streamed
            track_stream_delivery(call_kwargs, streamed)

        async def _call_provider(
            provider: LLMProvider,
            provider_kwargs: dict[str, Any],
        ) -> LLMResponse:
            if stream:
                return await provider.chat_stream_with_retry(**provider_kwargs)
            return await provider.chat_with_retry(**provider_kwargs)

        return self._strip_bound_continuation(await self._retry_with_fallback(
            _call_provider,
            call_kwargs,
            original_messages,
            retry_mode=retry_mode,
            on_retry_wait=on_retry_wait,
            on_retry_exhausted=on_retry_exhausted,
            on_retry_status=on_retry_status,
            has_streamed=has_streamed,
            on_stream_recover=recover_stream,
            persistent_retry_guard=should_retry_guard,
        ))

    async def chat_with_context(
        self,
        *,
        provider_context: ProviderCallContext,
        **kwargs: Any,
    ) -> LLMResponse:
        call_kwargs: dict[str, Any] = dict(kwargs)
        call_kwargs["provider_context"] = self._primary_call_context(
            provider_context,
            kwargs.get("model"),
        )
        if not self._has_fallbacks:
            return self._strip_bound_continuation(
                await self._primary.chat_with_context(**call_kwargs)
            )
        return self._strip_bound_continuation(await self._try_with_fallback(
            lambda p, kw: p.chat_with_context(**kw),
            call_kwargs,
            has_streamed=None,
        ))

    async def chat_stream(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        kwargs["messages"] = messages
        on_stream_recover = kwargs.pop("on_stream_recover", None)
        if not self._has_fallbacks:
            return self._strip_bound_continuation(await self._primary.chat_stream(**kwargs))

        has_streamed: list[bool] = [False]
        track_stream_delivery(kwargs, has_streamed)
        return self._strip_bound_continuation(await self._try_with_fallback(
            lambda p, kw: p.chat_stream(**kw),
            kwargs,
            has_streamed=has_streamed,
            on_stream_recover=on_stream_recover,
        ))

    async def _retry_with_fallback(
        self,
        call: Callable[[LLMProvider, dict[str, Any]], Awaitable[LLMResponse]],
        kwargs: dict[str, Any],
        original_messages: list[dict[str, Any]],
        *,
        retry_mode: str,
        on_retry_wait: RetryEventCallback | None,
        on_retry_exhausted: RetryEventCallback | None,
        on_retry_status: RetryStatusCallback | None,
        has_streamed: list[bool] | None,
        on_stream_recover: Callable[[], Awaitable[None]] | None,
        persistent_retry_guard: Callable[[], bool] | None,
    ) -> LLMResponse:
        """Retry each candidate, deferring terminal events until the chain fails."""

        async def _call_chain(**chain_kwargs: Any) -> LLMResponse:
            last_exhausted_message: str | None = None
            last_exhausted_status: RetryStatusEvent | None = None

            async def _capture_exhaustion(message: str) -> None:
                nonlocal last_exhausted_message
                last_exhausted_message = message

            async def _capture_status(status: RetryStatusEvent) -> None:
                nonlocal last_exhausted_status
                if status.state == "exhausted":
                    last_exhausted_status = status
                elif on_retry_status:
                    await on_retry_status(status)

            async def _clear_status_for_fallback() -> None:
                if last_exhausted_status is not None and on_retry_status is not None:
                    await on_retry_status(
                        replace(
                            last_exhausted_status,
                            state="cleared",
                            next_retry_at=None,
                        )
                    )

            async def _call_candidate(
                provider: LLMProvider,
                candidate_kwargs: dict[str, Any],
            ) -> LLMResponse:
                nonlocal last_exhausted_message, last_exhausted_status
                last_exhausted_message = None
                last_exhausted_status = None
                return await call(provider, {
                    **candidate_kwargs,
                    "retry_mode": "standard",
                    "on_retry_wait": on_retry_wait,
                    "on_retry_exhausted": _capture_exhaustion,
                    "on_retry_status": _capture_status,
                })

            response = await self._try_with_fallback(
                _call_candidate,
                chain_kwargs,
                has_streamed=has_streamed,
                on_stream_recover=on_stream_recover,
                on_fallback_attempt=_clear_status_for_fallback,
            )
            if retry_mode != "persistent" and response.finish_reason == "error":
                if last_exhausted_message and on_retry_exhausted:
                    await on_retry_exhausted(last_exhausted_message)
                if last_exhausted_status and on_retry_status:
                    await on_retry_status(last_exhausted_status)
            return response

        if retry_mode != "persistent":
            return self._strip_bound_continuation(await _call_chain(**kwargs))
        return self._strip_bound_continuation(await self._run_with_retry(
            _call_chain,
            dict(kwargs),
            original_messages,
            retry_mode="persistent",
            on_retry_wait=on_retry_wait,
            on_retry_exhausted=on_retry_exhausted,
            on_retry_status=on_retry_status,
            should_retry_guard=persistent_retry_guard,
            on_stream_recover=on_stream_recover,
        ))

    async def chat_stream_with_context(
        self,
        *,
        provider_context: ProviderCallContext,
        **kwargs: Any,
    ) -> LLMResponse:
        if provider_context.single_attempt:
            return await self.chat_stream_once(
                provider_context=provider_context,
                **kwargs,
            )
        on_stream_recover = kwargs.pop("on_stream_recover", None)
        call_kwargs: dict[str, Any] = dict(kwargs)
        call_kwargs["provider_context"] = self._primary_call_context(
            provider_context,
            kwargs.get("model"),
        )
        if not self._has_fallbacks:
            return self._strip_bound_continuation(
                await self._primary.chat_stream_with_context(**call_kwargs)
            )

        has_streamed: list[bool] = [False]
        track_stream_delivery(call_kwargs, has_streamed)
        return self._strip_bound_continuation(await self._try_with_fallback(
            lambda p, kw: p.chat_stream_with_context(**kw),
            call_kwargs,
            has_streamed=has_streamed,
            on_stream_recover=on_stream_recover,
        ))

    async def _try_with_fallback(
        self,
        call: Callable[[LLMProvider, dict[str, Any]], Awaitable[LLMResponse]],
        kwargs: dict[str, Any],
        has_streamed: list[bool] | None,
        on_stream_recover: Callable[[], Awaitable[None]] | None = None,
        on_fallback_attempt: Callable[[], Awaitable[None]] | None = None,
    ) -> LLMResponse:
        primary_model = kwargs.get("model") or self._primary.get_default_model()
        provider_context = kwargs.get("provider_context")
        start_index = self._route_start_index(provider_context)
        consumed_through = (
            provider_context.route_consumed_through
            if isinstance(provider_context, ProviderCallContext)
            and type(provider_context.route_consumed_through) is int
            else -1
        )
        primary_was_attempted = False
        primary_response: LLMResponse | None = None
        primary_error = "unknown error"
        # A primary error eligible for failover did not return a replacement
        # continuation, so the incoming primary state remains reusable.
        preserve_primary_state = True

        if start_index <= 0 and self._primary_available():
            primary_was_attempted = True
            self._verify_route(
                self._primary,
                kwargs.get("provider_context"),
                kwargs.get("model"),
                0,
                consumed_through=consumed_through,
            )
            response, primary_exception = await self._call_provider(
                call, self._primary, kwargs
            )
            if primary_exception is not None:
                logger.warning(
                    "Primary model '{}' raised {} before responding",
                    primary_model, type(primary_exception).__name__,
                )
            if response.finish_reason != "error":
                self._primary_failures = 0
                self._primary_tripped_at = None
                return self._with_leaf_context_window(
                    response,
                    self._primary_context_window_tokens,
                    provider_name=self._primary.provider_name,
                    model=primary_model,
                )
            primary_response = response
            primary_error = (response.content or primary_error)[:120]

            if has_streamed is not None and has_streamed[0]:
                return response

            if not self._should_fallback(response):
                logger.warning(
                    "Primary model '{}' failed with non-fallbackable error: {}",
                    primary_model,
                    (response.content or "")[:120],
                )
                return response

            consumed_through = max(consumed_through, 0)
            self._primary_failures += 1
            if self._primary_failures >= _PRIMARY_FAILURE_THRESHOLD:
                self._primary_tripped_at = time.monotonic()
                logger.warning(
                    "Primary model '{}' circuit open after {} consecutive failures",
                    primary_model, self._primary_failures,
                )
        else:
            logger.debug(
                "Primary model '{}' {}; skipping",
                primary_model,
                "route candidate advanced"
                if start_index > 0
                else "circuit open",
            )

        last_response = primary_response
        primary_skipped = not primary_was_attempted
        for idx, fallback in enumerate(self._fallback_presets):
            fallback_model = fallback.model
            if idx + 1 < start_index:
                continue
            if has_streamed is not None and has_streamed[0]:
                break
            if (
                primary_response is not None
                and self._is_authentication_failure(primary_response)
                and fallback.provider
                and fallback.provider == self._primary.provider_name
            ):
                logger.info(
                    "Skipping fallback '{}' on the same provider after authentication failure",
                    fallback_model,
                )
                continue
            if idx == 0 and primary_skipped:
                logger.info(
                    "Primary model '{}' {}; trying fallback '{}'",
                    primary_model,
                    "route candidate advanced" if start_index > 0 else "circuit open",
                    fallback_model,
                )
            elif idx == 0:
                logger.info(
                    "Primary model '{}' failed: {}; trying fallback '{}'",
                    primary_model, primary_error, fallback_model,
                )
            else:
                logger.info(
                    "Fallback '{}' also failed, trying next fallback '{}'",
                    self._fallback_presets[idx - 1].model, fallback_model,
                )
            if on_fallback_attempt is not None:
                await on_fallback_attempt()
            try:
                fallback_provider = self._provider_factory(fallback)
                fallback_provider.set_llm_call_observer(self._llm_call_observer)
            except Exception as exc:
                logger.warning(
                    "Failed to create provider for fallback '{}': {}", fallback_model, exc
                )
                continue

            fallback_kwargs = {
                **kwargs,
                "model": fallback_model,
                "max_tokens": _fallback_output_budget(fallback)[0],
                "temperature": fallback.temperature,
            }
            provider_context = fallback_kwargs.get("provider_context")
            if isinstance(provider_context, ProviderCallContext):
                fallback_kwargs["provider_context"] = self._fallback_call_context(
                    fallback,
                    fallback_provider,
                    provider_context,
                    fallback_model,
                )
            self._verify_route(
                fallback_provider,
                fallback_kwargs.get("provider_context"),
                fallback_model,
                idx + 1,
                consumed_through=consumed_through,
            )
            if fallback.reasoning_effort is None:
                fallback_kwargs.pop("reasoning_effort", None)
            else:
                fallback_kwargs["reasoning_effort"] = fallback.reasoning_effort
            try:
                fallback_response, fallback_exception = await self._call_provider(
                    call, fallback_provider, fallback_kwargs
                )
            except ProviderRequestRejected as exc:
                if exc.fallback_index is None:
                    exc.fallback_index = idx + 1
                exc.consumed_through = max(exc.consumed_through, consumed_through)
                raise
            if fallback_exception is not None:
                logger.warning(
                    "Fallback '{}' raised {}",
                    fallback_model, type(fallback_exception).__name__,
                )

            if fallback_response.finish_reason != "error":
                # Do not publish a model switch merely because a fallback was
                # attempted.  A fallback can fail just like the primary, and
                # the WebUI would otherwise show a misleading success signal.
                # Publish only after this response is known to be usable.
                await self._notify_fallback_model(fallback_model)
                logger.info(
                    "Fallback '{}' succeeded after primary '{}' failed",
                    fallback_model, primary_model,
                )
                return self._with_leaf_context_window(
                    fallback_response,
                    getattr(fallback, "context_window_tokens", None),
                    provider_name=fallback_provider.provider_name,
                    model=fallback_model,
                )

            last_response = fallback_response
            consumed_through = max(consumed_through, idx + 1)
            logger.warning(
                "Fallback '{}' also failed: {}",
                fallback_model,
                (fallback_response.content or "")[:120],
            )

        logger.warning(
            "All {} fallback model(s) failed",
            len(self._fallback_presets),
        )
        # Return the last error response we saw (primary or last fallback).
        if last_response is not None:
            return replace(
                last_response,
                preserve_provider_state_on_error=preserve_primary_state,
            )
        # Primary was skipped and no fallback returned a response. Keep the result
        # transient until the primary circuit is eligible for another probe.
        retry_after_s = (
            max(
                0.1,
                _PRIMARY_COOLDOWN_S - (time.monotonic() - self._primary_tripped_at),
            )
            if self._primary_tripped_at is not None
            else None
        )
        return LLMResponse(
            content=f"Primary model '{primary_model}' circuit open and no fallbacks available",
            finish_reason="error",
            preserve_provider_state_on_error=preserve_primary_state,
            error_retry_after_s=retry_after_s,
            error_should_retry=True,
        )

    @staticmethod
    async def _call_provider(
        call: Callable[[LLMProvider, dict[str, Any]], Awaitable[LLMResponse]],
        provider: LLMProvider,
        kwargs: dict[str, Any],
    ) -> tuple[LLMResponse, Exception | None]:
        """Turn provider exceptions into error responses without swallowing cancellation."""
        try:
            return await call(provider, kwargs), None
        except asyncio.CancelledError:
            raise
        except ProviderRequestRejected:
            raise
        except Exception as exc:
            response = LLMProvider._error_response_from_exception(exc)
            if response.error_kind is None and any(
                token in (str(exc).strip() or type(exc).__name__).lower()
                for token in _AUTHENTICATION_ERROR_TOKENS
            ):
                response.error_kind = "authentication"
            return response, exc

    async def _notify_fallback_model(self, model: str) -> None:
        if self._fallback_model_observer is None:
            return
        try:
            await self._fallback_model_observer(model)
        except Exception:
            logger.exception("fallback model observer failed for '{}'", model)

    @staticmethod
    def _should_fallback(response: LLMResponse) -> bool:
        return classify_provider_error(response).fallbackable

    @staticmethod
    def _is_authentication_failure(response: LLMResponse) -> bool:
        return classify_provider_error(response).category == "auth"
