"""Credential-isolated provider leaves sharing one key pool coordinator."""
from __future__ import annotations

import secrets
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal

from kohaku.events import RetryStatusEvent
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
from kohaku.providers.error_classification import rotation_cooldown_s
from kohaku.providers.key_pool import KeyPoolCoordinator
from kohaku.providers.native_compaction import NativeCompaction

if TYPE_CHECKING:
    from kohaku.providers.openai_responses.replay_route import ReplayTarget

_OWNER = '_nanobot_credential_owner'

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



def _rotation_cooldown(response: LLMResponse) -> float | None:
    return rotation_cooldown_s(response)


class PooledProvider(LLMProvider):
    """Keep each credential/client immutable; state remains owned by its leaf."""

    def __init__(self, leaves: list[LLMProvider], keys: list[str], rate_limit: int = 0) -> None:
        if not leaves or len(leaves) != len(keys):
            raise ValueError('Each key pool slot requires exactly one provider leaf')
        self._leaves: tuple[LLMProvider, ...] = tuple(leaves)
        generation = leaves[0].generation
        super().__init__(api_key=leaves[0].api_key, api_base=leaves[0].api_base,
                         provider_name=leaves[0].provider_name)
        self.generation = generation
        self.supports_native_tool_search = all(leaf.supports_native_tool_search for leaf in leaves)
        self._owners: tuple[str, ...] = tuple(secrets.token_hex(32) for _ in keys)
        self._pool: KeyPoolCoordinator = KeyPoolCoordinator(len(leaves), rate_limit)

    @property
    def anchor_provider(self) -> LLMProvider:
        return self._leaves[0]

    @property
    def generation(self) -> GenerationSettings:
        return self._leaves[0].generation

    @generation.setter
    def generation(self, value: GenerationSettings) -> None:
        for leaf in self._leaves:
            leaf.generation = value

    def get_default_model(self) -> str:
        return self._leaves[0].get_default_model()

    def reasoning_replay_target(self, model: str | None = None) -> ReplayTarget | None:
        """Delegate to the anchor leaf; every slot shares one route identity."""
        return self._leaves[0].reasoning_replay_target(model)

    def set_llm_call_observer(self, observer: LLMCallObserver | None) -> None:
        super().set_llm_call_observer(observer)
        for leaf in self._leaves:
            leaf.set_llm_call_observer(observer)

    def supports_native_compaction(self, model: str | None = None) -> bool:
        return any(leaf.supports_native_compaction(model) for leaf in self._leaves)

    def native_tool_search_for_model(self, model: str | None) -> bool:
        return all(leaf.native_tool_search_for_model(model) for leaf in self._leaves)

    @property
    def supports_source_summary(self) -> bool:
        """A pooled auxiliary call may use any slot, so every leaf must agree."""
        return all(leaf.supports_source_summary for leaf in self._leaves)

    @property
    def supports_prefix_summary(self) -> bool:
        """Mode 1 historical-prefix summaries require every pool leaf to agree."""
        return all(leaf.supports_prefix_summary for leaf in self._leaves)

    def _leaf_state(self, slot: int, state: ProviderConversationState | None,
                    model: str | None) -> ProviderConversationState | None:
        if state is None or state.payload.get(_OWNER) != self._owners[slot]:
            return None
        clean = replace(state, payload=deepcopy({key: value for key, value in state.payload.items() if key != _OWNER}),
                        pending_messages=deepcopy(state.pending_messages))
        return clean if self._leaves[slot].can_resume_conversation_state(clean, model) else None

    def can_resume_conversation_state(self, state: ProviderConversationState, model: str | None = None) -> bool:
        return any(self._leaf_state(slot, state, model) is not None for slot in range(len(self._leaves)))

    def _native_compaction_slot(self, compaction: NativeCompaction | None) -> int | None:
        """The credential slot that produced *compaction*, when this pool owns it."""
        if compaction is None or compaction.owner is None:
            return None
        for slot, owner in enumerate(self._owners):
            if compaction.owner == owner:
                return slot
        return None

    def _leaf_native_compaction(
        self, slot: int, compaction: NativeCompaction | None,
    ) -> NativeCompaction | None:
        """Hand the item to its owning slot only; any other slot gets an empty marker.

        The marker keeps the request's dependence on the item visible, so a leaf
        that cannot consume it rejects the request instead of sending it without
        the history the item stands in for.
        """
        if compaction is None:
            return None
        if self._native_compaction_slot(compaction) == slot:
            return compaction.with_owner(None)
        return replace(compaction, items=())

    def _select_slot(self, context: object) -> int:
        """First ready slot, or the owning slot for a request carrying a compaction item."""
        if isinstance(context, ProviderCallContext):
            owned = self._native_compaction_slot(context.native_compaction)
            if owned is not None:
                return owned
        return self._pool.request_order()[0]

    def accepts_native_compaction(
        self, compaction: NativeCompaction, model: str | None = None,
    ) -> bool:
        slot = self._native_compaction_slot(compaction)
        return slot is not None and self._leaves[slot].accepts_native_compaction(
            compaction.with_owner(None), model,
        )

    def _tag_response(self, slot: int, response: LLMResponse) -> LLMResponse:
        """Keep pool ownership while removing leaf-bound continuation metadata."""
        states: dict[str, Any] = {}
        for field in ('provider_state',):
            state = getattr(response, field)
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
        if response.local_usage_receipt is not None and (
            response.usage is None or response.finish_reason == "error"
        ):
            response = replace(response, local_usage_receipt=None)
        return replace(response, **states) if states else response

    async def _attempt(self, kwargs: dict[str, Any], *, stream: bool, observed: bool,
                       stopped: list[bool | Literal['exhausted']],
                       attempts: list[int] | None = None) -> LLMResponse:
        order = self._pool.request_order()
        call_kwargs = dict(kwargs)
        attempt_context = call_kwargs.get('provider_context')
        if isinstance(attempt_context, ProviderCallContext):
            owned = self._native_compaction_slot(attempt_context.native_compaction)
            if owned is not None:
                # The item only decrypts on the credential that produced it.
                order = [owned]
        delivered = False
        for name in ('on_content_delta', 'on_thinking_delta', 'on_tool_call_delta'):
            callback: Callable[..., Awaitable[None]] | None = call_kwargs.get(name)
            if callback is not None:
                async def track(*args: Any, _callback: Callable[..., Awaitable[None]] = callback,
                                **kw: Any) -> None:
                    nonlocal delivered
                    delivered = True
                    await _callback(*args, **kw)
                call_kwargs[name] = track
        slot: int | None = None
        response: LLMResponse | None = None
        for slot in order:
            leaf = self._leaves[slot]
            local = dict(call_kwargs)
            context = local.get('provider_context')
            if isinstance(context, ProviderCallContext):
                local['provider_context'] = replace(
                    context, conversation_state=self._leaf_state(slot, context.conversation_state, local.get('model')),
                    native_compaction=self._leaf_native_compaction(slot, context.native_compaction),
                    context_window_tokens=context.context_window_tokens if leaf.supports_native_compaction(local.get('model')) else None,
                )
            await self._pool.admit()
            if attempts is not None:
                attempts[0] += 1
            if observed:
                response = await (leaf._safe_chat_stream(**local) if stream else leaf._safe_chat(**local))
            else:
                contextual = isinstance(local.get('provider_context'), ProviderCallContext)
                call = (leaf.chat_stream_with_context if contextual else leaf.chat_stream) if stream else (
                    leaf.chat_with_context if contextual else leaf.chat)
                response = await call(**local)
            response = self._tag_response(slot, response)
            if response.finish_reason != 'error':
                self._pool.succeeded(slot)
                return response
            cooldown = _rotation_cooldown(response)
            if delivered:
                stopped[0] = True
                return response
            if cooldown is None:
                return response
            self._pool.failed(slot, cooldown)
        stopped[0] = "exhausted"
        # Nonempty leaves create matching finite cooldowns; request_order's
        # ready/cooling partition therefore visits at least one credential slot.
        assert slot is not None and response is not None
        return self._tag_response(slot, response)

    async def chat_once(self, **kwargs: Any) -> LLMResponse:
        """One paced credential attempt; do not rotate and repeat a summary."""
        local = dict(kwargs)
        context = local.get("provider_context")
        slot = self._select_slot(context)
        if isinstance(context, ProviderCallContext):
            local["provider_context"] = replace(
                context,
                conversation_state=self._leaf_state(
                    slot,
                    context.conversation_state,
                    local.get("model"),
                ),
                native_compaction=self._leaf_native_compaction(slot, context.native_compaction),
            )
        await self._pool.admit()
        response = await self._leaves[slot].chat_once(**local)
        if response.finish_reason != 'error':
            self._pool.succeeded(slot)
        else:
            cooldown = _rotation_cooldown(response)
            if cooldown is not None:
                self._pool.failed(slot, cooldown)
        return self._tag_response(slot, response)

    async def chat_stream_once(self, **kwargs: Any) -> LLMResponse:
        """Pace and call one selected pool leaf without rotation or retry."""
        local = dict(kwargs)
        context = local.get("provider_context")
        slot = self._select_slot(context)
        if isinstance(context, ProviderCallContext):
            local["provider_context"] = replace(
                context,
                conversation_state=self._leaf_state(
                    slot,
                    context.conversation_state,
                    local.get("model"),
                ),
                native_compaction=self._leaf_native_compaction(slot, context.native_compaction),
                context_window_tokens=(
                    context.context_window_tokens
                    if self._leaves[slot].supports_native_compaction(local.get("model"))
                    else None
                ),
            )
        await self._pool.admit()
        response = await self._leaves[slot].chat_stream_once(**local)
        if response.finish_reason != "error":
            self._pool.succeeded(slot)
        else:
            cooldown = _rotation_cooldown(response)
            if cooldown is not None:
                self._pool.failed(slot, cooldown)
        return self._tag_response(slot, response)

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
        previews: list[PreparedRequestBudgetPreview] = []
        for leaf in self._leaves:
            preview = leaf.preview_request_budget(
                messages=messages,
                tools=tools,
                model=model,
                generation=generation,
                provider_context=provider_context,
                stream=stream,
                tool_choice=tool_choice,
            )
            if preview is None:
                return None
            previews.append(preview)
        first = previews[0]
        if any(
            replace(
                preview.measurement, input_tokens=first.measurement.input_tokens,
                source=first.measurement.source,
            ) != first.measurement
            or preview.effective_body != first.effective_body
            for preview in previews[1:]
        ):
            return None
        return max(previews, key=lambda preview: preview.measurement.input_tokens)

    @staticmethod
    def _bind_positional_args(
        args: tuple[object, ...], kwargs: dict[str, Any], *, stream: bool,
    ) -> None:
        # Match the base call order without materializing omitted defaults.
        names = ('tools', 'model', 'max_tokens', 'temperature', 'reasoning_effort', 'tool_choice')
        if stream:
            names += ('on_content_delta', 'on_thinking_delta', 'on_tool_call_delta')
        method = 'chat_stream' if stream else 'chat'
        if len(args) > len(names):
            raise TypeError(f'{method}() accepts at most {len(names) + 1} positional arguments')
        for name in names[:len(args)]:
            if name in kwargs:
                raise TypeError(f"{method}() got multiple values for argument '{name}'")
        kwargs.update(zip(names, args))

    async def chat(
        self, messages: list[dict[str, Any]], *args: object, **kwargs: Any,
    ) -> LLMResponse:
        self._bind_positional_args(args, kwargs, stream=False)
        kwargs["messages"] = messages
        return await self._attempt(kwargs, stream=False, observed=False, stopped=[False])

    async def chat_with_context(self, *, provider_context: ProviderCallContext,
                                **kwargs: Any) -> LLMResponse:
        return await self.chat(provider_context=provider_context, **kwargs)

    async def chat_stream(
        self, messages: list[dict[str, Any]], *args: object, **kwargs: Any,
    ) -> LLMResponse:
        self._bind_positional_args(args, kwargs, stream=True)
        kwargs["messages"] = messages
        return await self._attempt(kwargs, stream=True, observed=False, stopped=[False])

    async def chat_stream_with_context(self, *, provider_context: ProviderCallContext,
                                       **kwargs: Any) -> LLMResponse:
        if provider_context.single_attempt:
            return await self.chat_stream_once(
                provider_context=provider_context,
                **kwargs,
            )
        return await self.chat_stream(provider_context=provider_context, **kwargs)

    async def _run_chat_with_retry(self, kw: dict[str, Any], original_messages: list[dict[str, Any]],
                                   *, stream: bool, retry_mode: str,
                                   on_retry_wait: RetryEventCallback | None,
                                   on_retry_exhausted: RetryEventCallback | None,
                                   on_retry_status: RetryStatusCallback | None,
                                   should_retry_guard: Callable[[], bool] | None = None,
                                   on_stream_recover: Callable[[], Awaitable[None]] | None = None) -> LLMResponse:
        stopped: list[bool | Literal['exhausted']] = [False]
        attempts: list[int] = [0]
        async def call(**kwargs: Any) -> LLMResponse:
            return await self._attempt(kwargs, stream=stream, observed=True, stopped=stopped, attempts=attempts)
        async def status(event: RetryStatusEvent) -> None:
            if stopped[0] != "exhausted" and on_retry_status:
                await on_retry_status(event)

        result = await self._run_with_retry(
            call, kw, original_messages, retry_mode=retry_mode, on_retry_wait=on_retry_wait,
            on_retry_exhausted=on_retry_exhausted, on_retry_status=status,
            should_retry_guard=lambda: not stopped[0] and (should_retry_guard is None or should_retry_guard()),
            on_stream_recover=on_stream_recover,
        )
        if stopped[0] == "exhausted":
            if on_retry_exhausted:
                await on_retry_exhausted("All configured provider credentials failed.")
            if on_retry_status:
                await on_retry_status(RetryStatusEvent(
                    state="exhausted", attempt=attempts[0], max_attempts=attempts[0],
                    error_kind=self.public_error_kind(result)))
        return result
