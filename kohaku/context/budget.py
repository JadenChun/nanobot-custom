"""Shared logical prompt metering and source compaction reserves."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from kohaku.providers.base import LLMProvider
from kohaku.providers.request_budget import DEFAULT_FINALIZED_REQUEST_SAFETY_BUFFER
from kohaku.utils.helpers import (
    anchored_response_input_tokens,
    count_text_tokens,
    estimate_message_tokens,
    estimate_prompt_tokens_chain,
    truncate_text_to_tokens,
)


@dataclass(frozen=True, slots=True)
class PromptUsageAnchor:
    """Provider-reported input token anchor for fast incremental delta metering."""

    provider_name: str
    model: str
    projection_epoch: int | None
    anchored_message_count: int
    anchored_prefix_digest: str
    prompt_tokens: int
    output_tokens: int
    reasoning_tokens: int | None = None


def prompt_prefix_digest(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
) -> str:
    """Compute a deterministic content digest over an anchored prefix and tools."""
    payload = json.dumps(
        {"messages": messages, "tools": tools or []},
        ensure_ascii=False,
        sort_keys=True,
        default=str,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8", errors="surrogatepass")).hexdigest()


class TokenMeter:
    """Measure model input and keep completion reserves in token units."""

    count_text = staticmethod(count_text_tokens)
    truncate_text = staticmethod(truncate_text_to_tokens)

    @staticmethod
    def estimate_messages_tokens(
        provider: object,
        model: str | None,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> tuple[int, str]:
        return estimate_prompt_tokens_chain(provider, model, messages, tools)

    @staticmethod
    def estimate_anchored_tokens(
        provider: object,
        model: str | None,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        anchor: PromptUsageAnchor | None = None,
        projection_epoch: int | None = None,
        fallback: Callable[
            [object, str | None, list[dict[str, Any]], list[dict[str, Any]] | None],
            tuple[int, str],
        ] | None = None,
    ) -> tuple[int, str]:
        """Measure prompt tokens using a valid provider usage anchor plus delta.

        The estimate is ``prompt_tokens`` of the anchored request, plus its reported
        ``output_tokens`` when the message right after the anchored prefix is the
        assistant response, plus a local estimate for every later message. Without a
        valid anchor the whole request is estimated locally.
        """
        fallback_fn = fallback or estimate_prompt_tokens_chain
        if callable(getattr(provider, "estimate_prompt_tokens", None)):
            return fallback_fn(provider, model, messages, tools)
        if anchor is not None:
            active_provider = (
                TokenMeter.unwrap_anchor_provider(provider).provider_name
                if isinstance(provider, LLMProvider)
                else str(getattr(provider, "provider_name", "") or "")
            )
            active_model = model or ""
            if (
                anchor.provider_name == active_provider
                and anchor.model == active_model
                and anchor.projection_epoch == projection_epoch
                and 0 < anchor.anchored_message_count <= len(messages)
                and prompt_prefix_digest(
                    messages[:anchor.anchored_message_count],
                    tools,
                ) == anchor.anchored_prefix_digest
            ):
                delta_messages = messages[anchor.anchored_message_count:]
                # The anchored request's own response becomes input to the next request.
                # Its reported output already covers that assistant message, so the
                # message is not estimated again. Only the part that is sent back
                # counts: reasoning is dropped unless a replay payload carries it, in
                # which case the payload is added once. Every later message gets a
                # local estimate.
                output_tokens = 0
                if (
                    delta_messages
                    and anchor.output_tokens > 0
                    and delta_messages[0].get("role") == "assistant"
                ):
                    output_tokens = anchored_response_input_tokens(
                        delta_messages[0],
                        output_tokens=anchor.output_tokens,
                        reasoning_tokens=anchor.reasoning_tokens,
                    )
                    delta_messages = delta_messages[1:]
                delta_tokens = sum(
                    estimate_message_tokens(msg) for msg in delta_messages
                )
                return (
                    max(1, anchor.prompt_tokens + output_tokens + delta_tokens),
                    "provider_usage_anchor_plus_delta",
                )
        return fallback_fn(provider, model, messages, tools)

    @staticmethod
    def unwrap_anchor_provider(provider: LLMProvider) -> LLMProvider:
        while True:
            leaf: object = getattr(provider, "anchor_provider", None)
            if not isinstance(leaf, LLMProvider):
                return provider
            provider = leaf

    @staticmethod
    def compute_summary_reserve(
        budget: int, max_tool_result_chars: int, generation_allowance: int, envelope_tokens: int,
    ) -> int:
        if budget <= 0:
            return 0
        max_tool_tokens = (
            max(0, max_tool_result_chars // 4) if type(max_tool_result_chars) is int else 0
        )
        growth = min(max_tool_tokens, max(1, budget // 8))
        reserve = envelope_tokens + generation_allowance + DEFAULT_FINALIZED_REQUEST_SAFETY_BUFFER
        return min(reserve + growth, budget - 1)
