"""Staging fallback policy on the upstream provider call surfaces."""
from __future__ import annotations

import secrets
import time
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import replace
from typing import Any, Generic, Protocol, TypedDict, TypeVar, Unpack

from kohaku.providers.base import (
    GenerationSettings,
    LLMCallObserver,
    LLMProvider,
    LLMResponse,
    PreparedRequestBudgetPreview,
    ProviderCallContext,
    ProviderConversationState,
    RetryEventCallback,
    RetryStatusCallback,
)
from kohaku.providers.error_classification import classify_provider_error
from kohaku.providers.fallback_provider import FallbackModelObserver, FallbackProvider
from kohaku.providers.native_compaction import NativeCompaction

_OWNER = '_nanobot_legacy_candidate'


class _FallbackPreset(Protocol):
    @property
    def model(self) -> str: ...

    @property
    def context_window_tokens(self) -> int | None: ...


_Preset = TypeVar('_Preset', bound=_FallbackPreset)


class _FallbackOptions(TypedDict, total=False):
    fallback_model_observer: FallbackModelObserver | None
    primary_context_window_tokens: int | None


class LegacyFallbackProvider(FallbackProvider, Generic[_Preset]):
    """One ordered traversal per request; only quota/rate failures advance."""

    _fallback_presets: list[_Preset]
    _provider_factory: Callable[[_Preset], LLMProvider]

    def __init__(
        self,
        primary: LLMProvider,
        fallback_presets: list[_Preset],
        provider_factory: Callable[[_Preset], LLMProvider],
        **kwargs: Unpack[_FallbackOptions],
    ) -> None:
        if not fallback_presets:
            raise ValueError("Legacy fallback requires at least one fallback candidate")
        generation = primary.generation
        self._candidates = (primary, *(provider_factory(preset) for preset in fallback_presets))
        self._owners = tuple(secrets.token_hex(32) for _ in self._candidates)
        self._cooldowns = [0.0] * len(self._candidates)
        super().__init__(primary, fallback_presets, provider_factory, **kwargs)
        self.generation = generation

    @property
    def generation(self) -> GenerationSettings:
        return self._candidates[0].generation

    @generation.setter
    def generation(self, value: GenerationSettings) -> None:
        for candidate in self._candidates:
            candidate.generation = value

    def set_llm_call_observer(self, observer: LLMCallObserver | None) -> None:
        super().set_llm_call_observer(observer)
        for candidate in self._candidates:
            candidate.set_llm_call_observer(observer)

    def _model(self, slot: int, override: str | None = None) -> str:
        return (override or self._primary.get_default_model()) if slot == 0 else self._fallback_presets[slot - 1].model

    def _state(
        self, slot: int, state: ProviderConversationState | None, model: str,
    ) -> ProviderConversationState | None:
        if state is None or state.payload.get(_OWNER) != self._owners[slot]:
            return None
        clean = replace(state, payload=deepcopy({k: v for k, v in state.payload.items() if k != _OWNER}),
                        pending_messages=deepcopy(state.pending_messages))
        return clean if self._candidates[slot].can_resume_conversation_state(clean, model) else None

    def can_resume_conversation_state(
        self, state: ProviderConversationState, model: str | None = None,
    ) -> bool:
        return any(self._state(slot, state, self._model(slot, model)) is not None
                   for slot in range(len(self._candidates)))

    def supports_native_compaction(self, model: str | None = None) -> bool:
        return any(candidate.supports_native_compaction(self._model(slot, model))
                   for slot, candidate in enumerate(self._candidates))

    def _native_compaction_slot(self, compaction: NativeCompaction | None) -> int | None:
        if compaction is None or compaction.owner is None:
            return None
        for slot, owner in enumerate(self._owners):
            if compaction.owner == owner:
                return slot
        return None

    def accepts_native_compaction(
        self, compaction: NativeCompaction, model: str | None = None,
    ) -> bool:
        slot = self._native_compaction_slot(compaction)
        return slot is not None and self._candidates[slot].accepts_native_compaction(
            compaction.with_owner(None), self._model(slot, model),
        )

    def _primary_call_context(
        self, provider_context: ProviderCallContext, model: str | None,
    ) -> ProviderCallContext:
        # Capacity and state are resolved only after the destination is selected.
        return provider_context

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
        """Use the same ready/cooling order as one staged dispatch attempt."""
        now = time.monotonic()
        ready = [slot for slot, expiry in enumerate(self._cooldowns) if expiry <= now]
        cooling = sorted(
            (slot for slot, expiry in enumerate(self._cooldowns) if expiry > now),
            key=lambda slot: (self._cooldowns[slot], slot),
        )
        for slot in (*ready, *cooling):
            local = self._kwargs(slot, {
                "provider_context": provider_context,
                "model": model,
            })
            context = local.get("provider_context")
            if not isinstance(context, ProviderCallContext):
                continue
            return self._candidates[slot], context, self._model(slot, model), generation, slot
        return None

    def _kwargs(self, slot: int, kwargs: dict[str, Any]) -> dict[str, Any]:
        local = dict(kwargs)
        local['model'] = self._model(slot, kwargs.get('model'))
        context = local.get('provider_context')
        if isinstance(context, ProviderCallContext):
            capacity = (self._primary_context_window_tokens or context.context_window_tokens) if slot == 0 else self._fallback_presets[slot - 1].context_window_tokens
            request_limits = context.request_limits
            if request_limits is not None and capacity is not None:
                request_limits = request_limits.for_model_window(capacity)
            native_compaction = context.native_compaction
            if native_compaction is not None:
                # Only the producing slot may consume the item; any other slot gets
                # an empty marker so it rejects rather than send the request
                # without the history the item stands in for.
                native_compaction = (
                    native_compaction.with_owner(None)
                    if self._native_compaction_slot(native_compaction) == slot
                    else replace(native_compaction, items=())
                )
            local['provider_context'] = replace(
                context, conversation_state=self._state(slot, context.conversation_state, local['model']),
                native_compaction=native_compaction,
                request_limits=request_limits,
                context_window_tokens=capacity if self._candidates[slot].supports_native_compaction(local['model']) else None,
                local_usage_anchor=None)
        return local

    def _tag(self, slot: int, response: LLMResponse) -> LLMResponse:
        states: dict[str, Any] = {}
        for field in ('provider_state',):
            state: ProviderConversationState | None = getattr(response, field)
            if state is not None:
                states[field] = replace(
                    state,
                    payload={**deepcopy(state.payload), _OWNER: self._owners[slot]},
                    pending_messages=deepcopy(state.pending_messages),
                    conversation_binding=None,
                    transport_receipt=None,
                    continuation_metadata_present=False,
                )
        if response.native_compaction is not None:
            states['native_compaction'] = response.native_compaction.with_owner(
                self._owners[slot]
            )
        if slot > 0 and response.finish_reason != 'error':
            updates: dict[str, Any] = {'local_usage_receipt': None}
            if not response.response_provider:
                updates['response_provider'] = self._candidates[slot].provider_name
            if not response.response_model:
                updates['response_model'] = self._model(slot)
            return replace(response, **states, **updates)
        if not states and response.local_usage_receipt is None:
            return response
        return replace(response, **states, local_usage_receipt=None)

    async def chat_stream_once(self, **kwargs: Any) -> LLMResponse:
        """Keep one auxiliary stream on the captured primary preset."""
        local = self._kwargs(0, kwargs)
        return self._tag(0, await self._candidates[0].chat_stream_once(**local))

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
        """Bind auxiliary previews to the captured primary slot's own facts."""
        auxiliary = (
            provider_context.single_attempt
            or provider_context.source_summary_mode is not None
        )
        if not auxiliary:
            return super().preview_request_budget(
                messages=messages,
                tools=tools,
                model=model,
                generation=generation,
                provider_context=provider_context,
                stream=stream,
                tool_choice=tool_choice,
            )
        local = self._kwargs(0, {
            "provider_context": provider_context,
            "model": model,
        })
        context = local.get("provider_context")
        if not isinstance(context, ProviderCallContext):
            return None
        preview = self._candidates[0].preview_request_budget(
            messages=messages,
            tools=tools,
            model=self._model(0, model),
            generation=generation,
            provider_context=context,
            stream=stream,
            tool_choice=tool_choice,
        )
        if preview is None or preview.route is None:
            return preview
        return replace(
            preview,
            route=replace(
                preview.route,
                purpose="source_summary",
                fallback_index=0,
            ),
        )

    async def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        kwargs['messages'] = messages
        return self._tag(0, await self._primary.chat(**self._kwargs(0, kwargs)))

    async def chat_with_context(
        self, *, provider_context: ProviderCallContext, **kwargs: Any,
    ) -> LLMResponse:
        return self._tag(0, await self._primary.chat_with_context(
            **self._kwargs(0, dict(kwargs, provider_context=provider_context))))

    async def chat_stream(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        kwargs['messages'] = messages
        kwargs.pop('on_stream_recover', None)
        return self._tag(0, await self._primary.chat_stream(**self._kwargs(0, kwargs)))

    async def chat_stream_with_context(
        self, *, provider_context: ProviderCallContext, **kwargs: Any,
    ) -> LLMResponse:
        if provider_context.single_attempt:
            return await self.chat_stream_once(
                provider_context=provider_context,
                **kwargs,
            )
        kwargs.pop('on_stream_recover', None)
        return self._tag(0, await self._primary.chat_stream_with_context(
            **self._kwargs(0, dict(kwargs, provider_context=provider_context))))

    async def _retry_with_fallback(
        self,
        call: Callable[[LLMProvider, dict[str, Any]], Awaitable[LLMResponse]],
        kwargs: dict[str, Any],
        original_messages: list[dict[str, Any]],
        *,
        retry_mode: str = 'standard',
        on_retry_wait: RetryEventCallback | None,
        on_retry_exhausted: RetryEventCallback | None,
        on_retry_status: RetryStatusCallback | None,
        has_streamed: list[bool] | None,
        on_stream_recover: Callable[[], Awaitable[None]] | None,
        persistent_retry_guard: Callable[[], bool] | None,
    ) -> LLMResponse:
        # Staging retries individual candidates, never the whole chain.
        return await super()._retry_with_fallback(
            call, kwargs, original_messages,
            retry_mode='standard',
            on_retry_wait=on_retry_wait,
            on_retry_exhausted=on_retry_exhausted,
            on_retry_status=on_retry_status,
            has_streamed=has_streamed,
            on_stream_recover=on_stream_recover,
            persistent_retry_guard=persistent_retry_guard,
        )

    _NON_RETRYABLE_429_TOKENS = frozenset({
        "insufficient_quota",
        "quota_exceeded",
        "quota_exhausted",
        "billing_hard_limit_reached",
        "insufficient_balance",
        "credit_balance_too_low",
        "billing_not_active",
        "payment_required",
    })
    # Semantic tokens that indicate a transient rate limit (should retry).
    _RETRYABLE_429_TOKENS = frozenset({
        "rate_limit_exceeded",
        "rate_limit_error",
        "too_many_requests",
        "request_limit_exceeded",
        "overloaded_error",
    })
    # Text markers for fallback classification when no structured tokens available.
    _QUOTA_EXHAUSTION_TEXT_MARKERS = (
        "insufficient_quota",
        "insufficient quota",
        "out of quota",
        "quota exceeded",
        "quota exhausted",
        "billing hard limit",
        "billing_hard_limit_reached",
        "billing limit",
        "billing not active",
        "insufficient balance",
        "credit balance too low",
        "payment required",
        "out of credits",
        "exceeded your current quota",
        "all api keys exhausted",
        "all configured api keys were rate-limited or out of quota",
    )
    _RATE_LIMIT_TEXT_MARKERS = (
        "rate limit",
        "rate_limit",
        "too many requests",
        "retry after",
        "try again in",
        "temporarily unavailable",
        "overloaded",
        "concurrency limit",
    )

    @classmethod
    def _is_quota_exhaustion(cls, content: str | None) -> bool:
        """True when error indicates permanent quota exhaustion (not transient rate limit)."""
        err = (content or "").lower()
        # Check for quota exhaustion markers first.
        has_quota_marker = any(marker in err for marker in cls._QUOTA_EXHAUSTION_TEXT_MARKERS)
        if not has_quota_marker:
            return False
        # "all configured api keys" is a definitive exhaustion signal even
        # though the message text also contains "rate-limited".
        if "all configured api keys" in err or "all api keys exhausted" in err:
            return True
        # For other messages, if rate limit markers are present, it's transient.
        if any(marker in err for marker in cls._RATE_LIMIT_TEXT_MARKERS):
            return False
        return True

    @classmethod
    def _is_quota_exhaustion_response(cls, response: LLMResponse) -> bool:
        """Structured check: is this response a permanent quota exhaustion?"""
        tokens = {t for t in (response.error_type, response.error_code) if t}
        if tokens:
            return any(t in cls._NON_RETRYABLE_429_TOKENS for t in tokens)
        return cls._is_quota_exhaustion(response.content)

    @classmethod
    def _is_rate_limit_response(cls, response: LLMResponse) -> bool:
        """True when the response indicates a transient rate limit (not quota exhaustion)."""
        if response.error_status_code == 429 and not cls._is_quota_exhaustion_response(response):
            return True
        content = (response.content or "").lower()
        has_rate_limit = any(marker in content for marker in cls._RATE_LIMIT_TEXT_MARKERS)
        has_quota = any(marker in content for marker in cls._QUOTA_EXHAUSTION_TEXT_MARKERS)
        return has_rate_limit and not has_quota

    @classmethod
    def _eligible(cls, response: LLMResponse) -> bool:
        return classify_provider_error(response).legacy_quota_fallbackable

    async def _try_with_fallback(
        self,
        call: Callable[[LLMProvider, dict[str, Any]], Awaitable[LLMResponse]],
        kwargs: dict[str, Any],
        has_streamed: list[bool] | None,
        on_stream_recover: Callable[[], Awaitable[None]] | None = None,
        on_fallback_attempt: Callable[[], Awaitable[None]] | None = None,
    ) -> LLMResponse:
        now = time.monotonic()
        ready = [slot for slot, expiry in enumerate(self._cooldowns) if expiry <= now]
        cooling = sorted((slot for slot, expiry in enumerate(self._cooldowns) if expiry > now),
                         key=lambda slot: (self._cooldowns[slot], slot))
        response: LLMResponse | None = None
        for position, slot in enumerate((*ready, *cooling)):
            if position and on_fallback_attempt:
                await on_fallback_attempt()
            response, _ = await self._call_provider(call, self._candidates[slot], self._kwargs(slot, kwargs))
            response = self._tag(slot, response)
            if response.finish_reason != 'error':
                self._cooldowns[slot] = 0.0
                if slot:
                    await self._notify_fallback_model(self._model(slot))
                return response
            if (has_streamed is not None and has_streamed[0]) or not self._eligible(response):
                return response
            self._cooldowns[slot] = max(self._cooldowns[slot], time.monotonic() + 300.0)
        # Construction supplies a primary plus fallbacks and equal-length finite
        # cooldowns, so the ready/cooling partition always traverses a candidate.
        assert response is not None
        return response
