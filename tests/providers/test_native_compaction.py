"""Transient provider-tagged compaction item for the archive/continuation call."""

from __future__ import annotations

from dataclasses import replace
from typing import Any
from unittest.mock import MagicMock

import pytest
from openai import AsyncOpenAI

from kohaku.providers.azure_openai_provider import AzureOpenAIProvider
from kohaku.providers.base import (
    GenerationSettings,
    LLMProvider,
    LLMResponse,
    ProviderCallContext,
)
from kohaku.providers.fallback_provider import FallbackProvider
from kohaku.providers.legacy_fallback_provider import LegacyFallbackProvider
from kohaku.providers.native_compaction import (
    NativeCompaction,
    extract_native_compaction,
)
from kohaku.providers.openai_compat_provider import OpenAICompatProvider
from kohaku.providers.openai_responses.parsing import parse_response_output
from kohaku.providers.registry import find_by_name
from kohaku.providers.request_budget import (
    LocalRequestUsageReceipt,
    LocalUsageAnchor,
    ProviderRequestLimits,
    ProviderRequestRejected,
)

ITEM = {"type": "compaction", "encrypted_content": "opaque"}
_TURN = [
    {"role": "system", "content": "be brief"},
    {"role": "user", "content": "archive this"},
]


def _nc(**kwargs: Any) -> NativeCompaction:
    values: dict[str, Any] = {"provider": "p", "model": "m", "items": (ITEM,)}
    values.update(kwargs)
    return NativeCompaction(**values)


# --- the value --------------------------------------------------------------


def test_extract_returns_the_latest_item_tagged_with_its_route() -> None:
    older = {"type": "compaction", "encrypted_content": "older"}
    found = extract_native_compaction(
        [{"type": "message"}, older, ITEM, "not-a-mapping"],
        provider="p",
        model="m",
        scope="prior_context",
    )
    assert found == _nc(scope="prior_context")
    assert found is not None and "opaque" not in repr(found)


@pytest.mark.parametrize("items", [[], [{"type": "message"}]])
def test_extract_finds_nothing_without_a_compaction_item(items: list[dict[str, Any]]) -> None:
    assert extract_native_compaction(items, provider="p", model="m") is None


def test_extract_requires_a_route_tag() -> None:
    assert extract_native_compaction([ITEM], provider="", model="m") is None
    assert extract_native_compaction([ITEM], provider="p", model="") is None


def test_matches_requires_provider_model_and_owner() -> None:
    item = _nc()
    assert item.matches(provider="p", model="m")
    assert not item.matches(provider="other", model="m")
    assert not item.matches(provider="p", model="other")
    owned = item.with_owner("slot-a")
    assert not owned.matches(provider="p", model="m")
    assert owned.matches(provider="p", model="m", owner="slot-a")
    assert not owned.matches(provider="p", model="m", owner="slot-b")
    assert not replace(item, items=()).matches(provider="p", model="m")


def test_input_items_are_isolated_copies() -> None:
    item = _nc()
    item.input_items()[0]["encrypted_content"] = "changed"
    assert item.items[0]["encrypted_content"] == "opaque"
    assert ITEM["encrypted_content"] == "opaque"


def test_parse_marks_native_compaction_with_the_response_route() -> None:
    result = parse_response_output(
        {
            "output": [ITEM, {"type": "message", "role": "assistant", "content": "ok"}],
            "status": "completed",
            "usage": {},
        },
        state_provider="openai:test",
        state_model="gpt-5.6",
        state_input_items=[{"role": "user", "content": "old"}],
    )
    assert result.native_compaction == NativeCompaction(
        provider="openai:test", model="gpt-5.6", items=(ITEM,),
    )
    assert result.provider_compaction_applied is True


# --- compat -----------------------------------------------------------------


def _compat(model: str = "gpt-6.2-sol", **kwargs: Any) -> OpenAICompatProvider:
    provider = OpenAICompatProvider(
        api_key="sk-test",
        api_base="https://proxy.example.test/v1",
        default_model=model,
        spec=find_by_name("openai"),
        api_type="responses",
        **kwargs,
    )
    provider.generation = GenerationSettings()
    return provider


def _compat_body(provider: OpenAICompatProvider, context: ProviderCallContext | None, **kw: Any):
    return provider._build_responses_body(
        list(_TURN), None, kw.get("model"), 64, 0.0, None, None, provider_context=context,
    )


def _route(provider: OpenAICompatProvider, model: str | None = None) -> NativeCompaction:
    # The tag capture stamps: state provider identity and the wire model.
    target = provider.reasoning_replay_target(model)
    assert target is not None
    return _nc(provider=target.provider, model=target.model)


def test_compat_prepends_the_item_to_the_request_input() -> None:
    provider = _compat()
    item = _route(provider)
    assert provider.accepts_native_compaction(item)
    body = _compat_body(provider, ProviderCallContext(native_compaction=item))
    assert body["input"][0] == ITEM
    assert body["input"][1:] == _compat_body(provider, None)["input"]


def test_compat_resolves_the_wire_model_for_the_tag() -> None:
    provider = _compat("cliproxy-sol", extra_body={"model": "gpt-6.2-sol"})
    item = _route(provider)
    assert item.model == "gpt-6.2-sol"
    assert provider.accepts_native_compaction(item, "any-alias")
    assert _compat_body(provider, ProviderCallContext(native_compaction=item))["input"][0] == ITEM


@pytest.mark.parametrize("field", ["provider", "model", "owner", "items"])
def test_compat_rejects_an_item_from_another_route(field: str) -> None:
    provider = _compat()
    item = _route(provider)
    mismatched = {
        "provider": replace(item, provider="openai:other"),
        "model": replace(item, model="gpt-other"),
        "owner": item.with_owner("slot"),
        "items": replace(item, items=()),
    }[field]
    assert not provider.accepts_native_compaction(mismatched)
    with pytest.raises(ProviderRequestRejected) as raised:
        _compat_body(provider, ProviderCallContext(native_compaction=mismatched))
    assert raised.value.reason == "native_compaction_route_mismatch"


def test_chat_completions_route_rejects_the_item_instead_of_dropping_it() -> None:
    provider = OpenAICompatProvider(
        api_key="k", api_base="http://manager.test/v1", default_model="m",
        spec=find_by_name("local_manager"),
    )
    with pytest.raises(ProviderRequestRejected) as raised:
        provider._prepare_chat_request(
            list(_TURN), None, "m", 16, 0.0, None, None, stream=False,
            provider_context=ProviderCallContext(native_compaction=_nc()),
        )
    assert raised.value.reason == "native_compaction_route_mismatch"


# --- azure ------------------------------------------------------------------


def _azure(deployment: str = "gpt-6.2-sol") -> AzureOpenAIProvider:
    return AzureOpenAIProvider(
        api_key="k", api_base="https://test.openai.azure.com", default_model=deployment,
    )


def test_azure_prepends_the_item_and_rejects_another_deployment() -> None:
    provider = _azure()
    item = _nc(provider=provider._responses_state_provider(), model="gpt-6.2-sol")
    assert provider.accepts_native_compaction(item)
    assert not provider.accepts_native_compaction(item, "other-deployment")
    args = (list(_TURN), None, None, 64, 0.0, None, None)
    body = provider._build_body(*args, provider_context=ProviderCallContext(native_compaction=item))
    assert body["input"][0] == ITEM
    with pytest.raises(ProviderRequestRejected) as raised:
        provider._build_body(
            list(_TURN), None, "other-deployment", 64, 0.0, None, None,
            provider_context=ProviderCallContext(native_compaction=item),
        )
    assert raised.value.reason == "native_compaction_route_mismatch"


def test_base_provider_accepts_nothing() -> None:
    assert LLMProvider.accepts_native_compaction(MagicMock(), _nc()) is False


# --- wrappers ---------------------------------------------------------------


class _Leaf(LLMProvider):
    def __init__(self, name: str) -> None:
        super().__init__(api_key=name, provider_name=name)
        self.seen: list[ProviderCallContext] = []

    def get_default_model(self) -> str:
        return "m"

    def accepts_native_compaction(self, compaction: NativeCompaction, model: str | None = None):
        return compaction.matches(provider=self.provider_name, model=model or "m")

    async def chat(self, **kwargs: Any) -> LLMResponse:
        return LLMResponse(content="ok")

    async def chat_with_context(self, *, provider_context: ProviderCallContext, **kwargs: Any):
        self.seen.append(provider_context)
        return LLMResponse(content="ok")


class _Preset:
    model = "m"
    context_window_tokens = None


def test_fallback_wrapper_answers_for_the_primary_leaf() -> None:
    primary, fallback = _Leaf("primary"), _Leaf("fallback")
    wrapper = FallbackProvider(primary, [_Preset()], lambda _preset: fallback)
    assert wrapper.accepts_native_compaction(_nc(provider="primary"))
    assert not wrapper.accepts_native_compaction(_nc(provider="fallback"))


def test_fallback_leaf_that_cannot_consume_the_item_gets_an_empty_marker() -> None:
    primary, fallback = _Leaf("primary"), _Leaf("fallback")
    wrapper = FallbackProvider(primary, [_Preset()], lambda _preset: fallback)
    context = ProviderCallContext(native_compaction=_nc(provider="primary"))
    sent = wrapper._fallback_call_context(_Preset(), fallback, context, "m")
    assert sent.native_compaction is not None and sent.native_compaction.items == ()
    assert wrapper._primary_call_context(context, "m").native_compaction == context.native_compaction


async def test_legacy_fallback_binds_the_item_to_its_producing_slot() -> None:
    primary, fallback = _Leaf("primary"), _Leaf("fallback")
    wrapper = LegacyFallbackProvider(primary, [_Preset()], lambda _preset: fallback)
    response = await wrapper.chat_with_context(
        messages=list(_TURN), provider_context=ProviderCallContext(),
    )
    assert response.native_compaction is None
    stamped = wrapper._tag(
        0, LLMResponse(content=None, native_compaction=_nc(provider="primary")),
    ).native_compaction
    assert stamped is not None and stamped.owner is not None
    assert wrapper.accepts_native_compaction(stamped)
    assert not wrapper.accepts_native_compaction(_nc(provider="primary"))
    await wrapper.chat_with_context(
        messages=list(_TURN), provider_context=ProviderCallContext(native_compaction=stamped),
    )
    assert primary.seen[-1].native_compaction == _nc(provider="primary")
    # The same item is never usable on the other slot.
    other = wrapper._kwargs(1, {
        "provider_context": ProviderCallContext(native_compaction=stamped),
        "messages": [],
    })["provider_context"]
    assert other.native_compaction is not None and other.native_compaction.items == ()


# --- reported output tokens in the usage anchor -----------------------------

MODEL = "Qwen3.8-27B-UD-Q6_K_XL"
_LIMITS = ProviderRequestLimits(
    total_tokens=100_000, completion_reserve_tokens=1, safety_buffer_tokens=0,
)


def _anchored_estimate(
    appended: list[dict[str, Any]],
    *,
    output_tokens: int,
    initial: list[dict[str, Any]] | None = None,
    reasoning_tokens: int | None = None,
) -> int:
    provider = OpenAICompatProvider(
        api_key="fixture-credential",
        api_base="http://manager.test/v1",
        default_model=MODEL,
        provider_name="local_manager",
        spec=find_by_name("local_manager"),
    )
    provider._client = AsyncOpenAI(api_key="fixture-credential", base_url="http://manager.test/v1")
    context = ProviderCallContext(request_limits=_LIMITS)
    prefix = initial or [{"role": "user", "content": "initial request"}]
    _kw, previous = provider._prepare_chat_request(
        prefix, None, MODEL, 1, 0.0, None, None, stream=False, provider_context=context,
    )
    receipt = provider._make_local_usage_receipt(previous, context)
    assert type(receipt) is LocalRequestUsageReceipt
    anchored = replace(context, local_usage_anchor=LocalUsageAnchor(
        receipt=receipt,
        prompt_tokens=5_000,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
    ))
    _kw, body = provider._prepare_chat_request(
        [*prefix, *appended], None, MODEL, 1, 0.0, None, None, stream=False,
        provider_context=anchored,
    )
    measured = provider._measure_local_body(
        body, transport="openai_chat_completions", model=MODEL, provider_context=anchored,
    )
    assert measured.source == "reported_anchor_plus_estimated_delta"
    return measured.input_tokens


_NEXT = {"role": "user", "content": "the next request"}
_SMALL_REPLY = {"role": "assistant", "content": "ok"}
_BIG_REPLY = {"role": "assistant", "content": "a reply " * 400}


def test_anchor_adds_reported_output_tokens_once_for_the_leading_reply() -> None:
    small = _anchored_estimate([_SMALL_REPLY, _NEXT], output_tokens=300)
    big = _anchored_estimate([_BIG_REPLY, _NEXT], output_tokens=300)
    # The reply is counted by its reported tokens, never estimated a second time.
    assert big == small
    assert 5_300 < big < 5_300 + 100


def test_anchor_without_output_tokens_keeps_the_estimated_reply() -> None:
    small = _anchored_estimate([_SMALL_REPLY, _NEXT], output_tokens=0)
    big = _anchored_estimate([_BIG_REPLY, _NEXT], output_tokens=0)
    assert big > small + 500


def test_anchor_does_not_add_output_tokens_when_no_reply_leads_the_delta() -> None:
    initial = [
        {"role": "user", "content": "initial request"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": "call-1", "type": "function",
                "function": {"name": "inspect", "arguments": "{}"},
            }],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": "result"},
    ]
    assert _anchored_estimate([_NEXT], output_tokens=300, initial=initial) == _anchored_estimate(
        [_NEXT], output_tokens=0, initial=initial,
    )


def test_anchor_drops_reported_reasoning_from_the_leading_reply() -> None:
    plain = _anchored_estimate([_SMALL_REPLY, _NEXT], output_tokens=300)
    reasoned = _anchored_estimate([_SMALL_REPLY, _NEXT], output_tokens=300, reasoning_tokens=200)
    big = _anchored_estimate([_BIG_REPLY, _NEXT], output_tokens=300, reasoning_tokens=200)

    # Chat Completions bodies never replay reasoning: 200 of the 300 reported
    # output tokens are removed, and the reply is still not estimated again.
    assert reasoned == plain - 200
    assert big == reasoned


def test_anchor_with_all_output_as_reasoning_adds_nothing_for_the_reply() -> None:
    everything = _anchored_estimate([_SMALL_REPLY, _NEXT], output_tokens=300, reasoning_tokens=300)
    clamped = _anchored_estimate([_SMALL_REPLY, _NEXT], output_tokens=300, reasoning_tokens=900)
    assert clamped == everything
    assert everything == _anchored_estimate([_SMALL_REPLY, _NEXT], output_tokens=300) - 300


def test_anchor_keeps_reported_output_when_reasoning_is_unreported() -> None:
    unreported = _anchored_estimate([_SMALL_REPLY, _NEXT], output_tokens=300, reasoning_tokens=None)
    zero = _anchored_estimate([_SMALL_REPLY, _NEXT], output_tokens=300, reasoning_tokens=0)
    assert unreported == zero
    assert 5_300 < unreported < 5_300 + 100


def test_chat_usage_reports_reasoning_from_completion_tokens_details() -> None:
    usage = OpenAICompatProvider._extract_usage({
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 40,
            "total_tokens": 140,
            "completion_tokens_details": {"reasoning_tokens": 25},
        },
    })
    assert usage is not None and usage.output_tokens == 40 and usage.reasoning_tokens == 25

    absent = OpenAICompatProvider._extract_usage({
        "usage": {"prompt_tokens": 100, "completion_tokens": 40},
    })
    assert absent is not None and absent.reasoning_tokens is None

    explicit_zero = OpenAICompatProvider._extract_usage({
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 40,
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
    })
    assert explicit_zero is not None and explicit_zero.reasoning_tokens == 0


def test_responses_usage_reports_reasoning_from_output_tokens_details() -> None:
    def parse(usage: dict[str, Any]):
        return parse_response_output(
            {
                "output": [{"type": "message", "role": "assistant", "content": "ok"}],
                "status": "completed",
                "usage": usage,
            },
        )

    reported = parse({
        "input_tokens": 100,
        "output_tokens": 40,
        "output_tokens_details": {"reasoning_tokens": 30},
    })
    assert reported.usage is not None and reported.usage.reasoning_tokens == 30

    absent = parse({"input_tokens": 100, "output_tokens": 40})
    assert absent.usage is not None and absent.usage.reasoning_tokens is None
