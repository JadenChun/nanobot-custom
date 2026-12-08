"""Provider-layer tests for in-turn encrypted reasoning replay (package A1).

Covers the route tag, capability and rejection matchers, the converter and the
bound-state delta, the persistence boundary, and the compat, Azure and Codex
round-trips. The payload contract itself lives in test_reasoning_replay_contract.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from kohaku.providers.base import (
    LLMProvider,
    LLMResponse,
    ProviderCallContext,
    ProviderConversationState,
)
from kohaku.providers.openai_responses import (
    ReplayTarget,
    capture_reasoning_replay,
    convert_messages,
    drop_reasoning_context_from_body,
    drop_replayed_reasoning_from_body,
    input_has_replayed_reasoning,
    is_reasoning_context_rejection,
    is_reasoning_replay_rejection,
    replay_target_for,
    supports_all_turns_reasoning_context,
)
from kohaku.providers.openai_responses.reasoning_replay import (
    REASONING_REPLAY_KEY,
    extract_reasoning_replay,
)
from kohaku.providers.openai_responses.replay_route import (
    apply_replay_fallback,
    context_rejection_in,
    replay_rejection_in,
)
from kohaku.providers.openai_responses.state import (
    build_responses_state,
    prepare_responses_input,
)

BLOB = "ZW5jcnlwdGVkLWJsb2I="
BLOB_2 = "c2Vjb25kLWJsb2I="
TARGET = ReplayTarget(provider="p", model="gpt-6.2-sol")


def _payload(blob: str = BLOB, *, provider: str = "p", model: str = "gpt-6.2-sol") -> dict[str, Any]:
    return {
        "provider": provider,
        "model": model,
        "items": [
            {
                "type": "reasoning",
                "id": "rs_1",
                "summary": [{"type": "summary_text", "text": "s"}],
                "encrypted_content": blob,
            }
        ],
    }


def _assistant(content: str = "", *, calls: bool = False, **extra: Any) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if calls:
        msg["tool_calls"] = [
            {
                "id": "call_1|fc_1",
                "type": "function",
                "function": {"name": "read", "arguments": "{}"},
            }
        ]
    msg.update(extra)
    return msg


def _reasoning_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [i for i in items if i.get("type") == "reasoning"]


# ---------------------------------------------------------------------------
# Capability
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("gpt-5.4", True),
        ("gpt-5.4-mini", True),
        ("gpt-5.6", True),
        ("gpt-6", True),
        ("gpt-6.2-sol", True),
        ("codex/gpt-6.2-sol", True),
        ("openai-codex/gpt-5.6-sol", True),
        ("openai/gpt-5.4-mini", True),
        ("GPT-5.5", True),
        ("gpt-5", False),
        ("gpt-5.3", False),
        ("gpt-5.3-codex", False),
        ("gpt-4.1", False),
        ("gpt-4o", False),
        ("o3", False),
        ("claude-opus-5-5", False),
        ("", False),
        (None, False),
    ],
)
def test_all_turns_capability_table(model: str | None, expected: bool) -> None:
    assert supports_all_turns_reasoning_context(model) is expected


# ---------------------------------------------------------------------------
# Replay target
# ---------------------------------------------------------------------------


def test_replay_target_off_for_source_summary_and_disabled() -> None:
    assert replay_target_for("p", "m", None) == ReplayTarget("p", "m")
    assert replay_target_for("p", "m", None, enabled=False) is None
    assert replay_target_for("", "m", None) is None
    assert replay_target_for("p", "", None) is None
    summary = ProviderCallContext(source_summary_mode="summarize")  # type: ignore[arg-type]
    assert replay_target_for("p", "m", summary) is None


# ---------------------------------------------------------------------------
# Rejection matchers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        '{"error": {"code": "invalid_encrypted_content", "message": "x"}}',
        "The encrypted content for item rs_1 could not be verified.",
        "Invalid encrypted_content: did not match the organization",
        "encrypted content failed to decrypt",
    ],
)
def test_replay_matcher_positives(text: str) -> None:
    assert replay_rejection_in(400, text) is True
    assert replay_rejection_in(422, text) is True


@pytest.mark.parametrize(
    ("status", "text"),
    [
        (500, "invalid_encrypted_content"),
        (429, "invalid_encrypted_content"),
        (None, "invalid_encrypted_content"),
        (400, "Unsupported value: include[0] param: include 'reasoning.encrypted_content'"),
        (400, "param: include - encrypted_content is not valid here"),
        (400, "context_management is not supported"),
        (400, "something unrelated"),
    ],
)
def test_replay_matcher_negatives(status: int | None, text: str) -> None:
    assert replay_rejection_in(status, text) is False


@pytest.mark.parametrize(
    "text",
    [
        "Unknown parameter: 'reasoning.context'.",
        "Unsupported field reasoning context",
        "reasoning.context: extra inputs are not permitted",
    ],
)
def test_context_matcher_positives(text: str) -> None:
    assert context_rejection_in(400, text) is True


@pytest.mark.parametrize(
    ("status", "text"),
    [
        (500, "Unknown parameter: 'reasoning.context'."),
        (429, "reasoning.context unsupported"),
        (400, "Unknown parameter: 'context_management'."),
        (400, "reasoning context window is fine"),
        (400, "Unsupported parameter: temperature"),
    ],
)
def test_context_matcher_negatives(status: int | None, text: str) -> None:
    assert context_rejection_in(status, text) is False


class _RejectError(Exception):
    def __init__(self, status: int, body: str) -> None:
        super().__init__(body)
        self.status_code = status
        self.body = body


def test_exception_matchers_honor_status_and_flags() -> None:
    assert is_reasoning_replay_rejection(_RejectError(400, "invalid_encrypted_content"))
    assert not is_reasoning_replay_rejection(_RejectError(503, "invalid_encrypted_content"))
    assert is_reasoning_context_rejection(_RejectError(400, "Unknown parameter: 'reasoning.context'"))

    flagged = Exception("opaque")
    flagged.reasoning_replay_rejected = True  # type: ignore[attr-defined]
    assert is_reasoning_replay_rejection(flagged)
    ctx = Exception("opaque")
    ctx.reasoning_context_rejected = True  # type: ignore[attr-defined]
    assert is_reasoning_context_rejection(ctx)
    assert not is_reasoning_context_rejection(Exception("opaque"))


def _body() -> dict[str, Any]:
    return {
        "model": "gpt-6.2-sol",
        "reasoning": {"effort": "high", "context": "all_turns"},
        "input": [
            {"role": "user", "content": "hi"},
            {"type": "reasoning", "summary": [], "encrypted_content": BLOB},
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "plain"}]},
        ],
    }


def test_body_helpers_drop_only_what_they_name() -> None:
    body = _body()
    assert input_has_replayed_reasoning(body["input"])
    assert drop_replayed_reasoning_from_body(body) is True
    assert len(body["input"]) == 2
    assert "encrypted_content" not in body["input"][1]
    assert drop_replayed_reasoning_from_body(body) is False

    assert drop_reasoning_context_from_body(body) is True
    assert body["reasoning"] == {"effort": "high"}
    assert drop_reasoning_context_from_body(body) is False
    bare: dict[str, Any] = {"reasoning": {"context": "all_turns"}}
    assert drop_reasoning_context_from_body(bare) is True
    assert "reasoning" not in bare


def test_apply_fallback_is_once_per_feature_and_context_first() -> None:
    body = _body()
    retried: set[str] = set()
    err = _RejectError(400, "Unknown parameter: 'reasoning.context'. invalid_encrypted_content")
    assert apply_replay_fallback(body, err, retried) == "reasoning_context"
    assert "context" not in body["reasoning"]
    assert input_has_replayed_reasoning(body["input"])
    retried.add("reasoning_context")
    assert apply_replay_fallback(body, err, retried) == "reasoning_replay"
    assert not input_has_replayed_reasoning(body["input"])
    retried.add("reasoning_replay")
    assert apply_replay_fallback(body, err, retried) is None
    assert apply_replay_fallback(_body(), _RejectError(500, "invalid_encrypted_content"), set()) is None


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------


def _output_items() -> list[dict[str, Any]]:
    return [
        {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": BLOB},
        {"type": "message", "role": "assistant", "content": []},
    ]


@pytest.mark.parametrize("finish", ["stop", "tool_calls", "function_call"])
def test_capture_on_replayable_finish(finish: str) -> None:
    payload = capture_reasoning_replay(_output_items(), target=TARGET, finish_reason=finish)
    assert payload is not None
    assert payload["provider"] == "p"
    assert payload["model"] == "gpt-6.2-sol"
    assert payload["items"][0]["encrypted_content"] == BLOB


@pytest.mark.parametrize("finish", ["length", "error", "content_filter"])
def test_capture_skips_unfinished_responses(finish: str) -> None:
    assert capture_reasoning_replay(_output_items(), target=TARGET, finish_reason=finish) is None


def test_capture_skips_without_target_or_when_incomplete() -> None:
    assert capture_reasoning_replay(_output_items(), target=None, finish_reason="stop") is None
    assert (
        capture_reasoning_replay(
            _output_items(), target=TARGET, finish_reason="stop", completed=False
        )
        is None
    )
    assert capture_reasoning_replay([], target=TARGET, finish_reason="stop") is None


# ---------------------------------------------------------------------------
# Converter
# ---------------------------------------------------------------------------


def test_convert_emits_reasoning_before_text_and_calls_without_id() -> None:
    msgs = [
        {"role": "user", "content": "go"},
        _assistant("thinking out loud", calls=True, **{REASONING_REPLAY_KEY: _payload()}),
    ]
    _, items = convert_messages(msgs, replay_target=TARGET)
    reasoning = _reasoning_items(items)
    assert len(reasoning) == 1
    assert reasoning[0]["encrypted_content"] == BLOB
    assert "id" not in reasoning[0]
    index = items.index(reasoning[0])
    assert index == 1
    assert items[index + 1].get("type") == "message" or items[index + 1].get("role") == "assistant"
    assert items[-1]["type"] == "function_call"


def test_convert_drops_on_tag_mismatch_or_no_target() -> None:
    msgs = [{"role": "user", "content": "go"}, _assistant("a", **{REASONING_REPLAY_KEY: _payload()})]
    assert _reasoning_items(convert_messages(msgs)[1]) == []
    assert _reasoning_items(convert_messages(msgs, replay_target=None)[1]) == []
    other_model = ReplayTarget(provider="p", model="gpt-5.4")
    assert _reasoning_items(convert_messages(msgs, replay_target=other_model)[1]) == []
    other_route = ReplayTarget(provider="q", model="gpt-6.2-sol")
    assert _reasoning_items(convert_messages(msgs, replay_target=other_route)[1]) == []


def test_convert_never_emits_reasoning_alone() -> None:
    msgs = [
        {"role": "user", "content": "go"},
        _assistant("", **{REASONING_REPLAY_KEY: _payload()}),
        {"role": "user", "content": "again"},
    ]
    _, items = convert_messages(msgs, replay_target=TARGET)
    assert _reasoning_items(items) == []


def test_convert_ignores_malformed_payload() -> None:
    msgs = [
        {"role": "user", "content": "go"},
        _assistant("a", **{REASONING_REPLAY_KEY: {"provider": "p"}}),
    ]
    _, items = convert_messages(msgs, replay_target=TARGET)
    assert _reasoning_items(items) == []


def test_convert_does_not_mutate_input() -> None:
    msgs = [{"role": "user", "content": "go"}, _assistant("a", **{REASONING_REPLAY_KEY: _payload()})]
    before = copy.deepcopy(msgs)
    convert_messages(msgs, replay_target=TARGET)
    assert msgs == before


# ---------------------------------------------------------------------------
# Bound-state delta
# ---------------------------------------------------------------------------


def _bound_state(provider: str = "p", model: str = "gpt-6.2-sol") -> ProviderConversationState:
    return build_responses_state(
        provider=provider,
        model=model,
        input_items=[{"role": "user", "content": [{"type": "input_text", "text": "go"}]}],
        output_items=[
            {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": BLOB},
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "a"}],
            },
        ],
    )


def test_bound_state_delta_never_repeats_reasoning_the_state_holds() -> None:
    state = _bound_state().with_pending_messages(
        [
            _assistant("a", **{REASONING_REPLAY_KEY: _payload(BLOB)}),
            {"role": "user", "content": "next"},
        ]
    )
    _, items, replayed = prepare_responses_input(
        [{"role": "user", "content": "go"}],
        state=state,
        provider="p",
        model="gpt-6.2-sol",
        replay_reasoning=True,
    )
    assert replayed is True
    blobs = [i["encrypted_content"] for i in _reasoning_items(items)]
    assert blobs == [BLOB]


def test_bound_state_delta_keeps_new_reasoning() -> None:
    state = _bound_state().with_pending_messages(
        [
            {"role": "user", "content": "next"},
            _assistant("b", **{REASONING_REPLAY_KEY: _payload(BLOB_2)}),
        ]
    )
    _, items, replayed = prepare_responses_input(
        [{"role": "user", "content": "go"}],
        state=state,
        provider="p",
        model="gpt-6.2-sol",
        replay_reasoning=True,
    )
    assert replayed is True
    assert [i["encrypted_content"] for i in _reasoning_items(items)] == [BLOB, BLOB_2]


def test_unbound_transcript_replays_reasoning_only_when_enabled() -> None:
    msgs = [{"role": "user", "content": "go"}, _assistant("a", **{REASONING_REPLAY_KEY: _payload()})]
    _, off, replayed_off = prepare_responses_input(
        msgs, state=None, provider="p", model="gpt-6.2-sol"
    )
    _, on, replayed_on = prepare_responses_input(
        msgs, state=None, provider="p", model="gpt-6.2-sol", replay_reasoning=True
    )
    assert replayed_off is replayed_on is False
    assert _reasoning_items(off) == []
    assert [i["encrypted_content"] for i in _reasoning_items(on)] == [BLOB]


# ---------------------------------------------------------------------------
# Persistence boundary and role alternation
# ---------------------------------------------------------------------------


def test_to_private_record_strips_payload_but_memory_keeps_it() -> None:
    state = _bound_state().with_pending_messages(
        [_assistant("a", **{REASONING_REPLAY_KEY: _payload()}), {"role": "user", "content": "n"}]
    )
    record = state.to_private_record()
    assert all(REASONING_REPLAY_KEY not in m for m in record["pending_messages"])
    assert [m["role"] for m in record["pending_messages"]] == ["assistant", "user"]
    assert REASONING_REPLAY_KEY in state.pending_messages[0]


def test_alternation_merges_same_tag_payloads_in_order() -> None:
    msgs = [
        {"role": "user", "content": "go"},
        _assistant("one", **{REASONING_REPLAY_KEY: _payload(BLOB)}),
        _assistant("two", **{REASONING_REPLAY_KEY: _payload(BLOB_2)}),
        {"role": "user", "content": "next"},
    ]
    merged = LLMProvider._enforce_role_alternation(msgs)
    assistants = [m for m in merged if m["role"] == "assistant"]
    assert len(assistants) == 1
    items = assistants[0][REASONING_REPLAY_KEY]["items"]
    assert [i["encrypted_content"] for i in items] == [BLOB, BLOB_2]
    assert len(msgs[1][REASONING_REPLAY_KEY]["items"]) == 1


@pytest.mark.parametrize(
    "second",
    [
        {REASONING_REPLAY_KEY: _payload(BLOB_2, model="gpt-5.4")},
        {REASONING_REPLAY_KEY: _payload(BLOB_2, provider="q")},
        {},
    ],
)
def test_alternation_drops_payload_when_tags_differ_or_one_sided(second: dict[str, Any]) -> None:
    msgs = [
        {"role": "user", "content": "go"},
        _assistant("one", **{REASONING_REPLAY_KEY: _payload(BLOB)}),
        _assistant("two", **second),
        {"role": "user", "content": "next"},
    ]
    merged = LLMProvider._enforce_role_alternation(msgs)
    assistants = [m for m in merged if m["role"] == "assistant"]
    assert len(assistants) == 1
    assert REASONING_REPLAY_KEY not in assistants[0]


def test_alternation_trailing_assistant_recovered_as_user_has_no_payload() -> None:
    msgs = [
        {"role": "system", "content": "s"},
        _assistant("only", **{REASONING_REPLAY_KEY: _payload()}),
    ]
    out = LLMProvider._enforce_role_alternation(msgs)
    assert out
    assert all(REASONING_REPLAY_KEY not in m for m in out)


def test_alternation_keeps_payload_on_untouched_assistant() -> None:
    msgs = [
        {"role": "user", "content": "go"},
        _assistant("one", **{REASONING_REPLAY_KEY: _payload()}),
        {"role": "user", "content": "next"},
    ]
    out = LLMProvider._enforce_role_alternation(msgs)
    assert REASONING_REPLAY_KEY in out[1]


def test_extract_roundtrip_matches_capture() -> None:
    direct = extract_reasoning_replay(_output_items(), provider="p", model="gpt-6.2-sol")
    assert direct == capture_reasoning_replay(_output_items(), target=TARGET, finish_reason="stop")


def test_llm_response_defaults_without_payload() -> None:
    assert LLMResponse(content="x").reasoning_replay is None
