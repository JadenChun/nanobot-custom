"""Contract tests for the shared reasoning replay payload helpers."""

from __future__ import annotations

from kohaku.providers.openai_responses.reasoning_replay import (
    REASONING_REPLAY_KEY,
    estimate_reasoning_replay_tokens,
    extract_reasoning_replay,
    has_reasoning_replay,
    reasoning_input_items,
    reasoning_replay_matches,
    reasoning_replay_of,
    strip_reasoning_replay,
)


def _output() -> list[object]:
    return [
        {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "s"}],
         "encrypted_content": "QUJDRA=="},
        {"type": "reasoning", "id": "rs_2", "summary": []},  # no blob: not replayable
        {"type": "message", "role": "assistant", "content": []},
        {"type": "function_call", "call_id": "c", "name": "n", "arguments": "{}"},
    ]


def test_extract_keeps_only_encrypted_reasoning_items() -> None:
    payload = extract_reasoning_replay(_output(), provider="openai", model="gpt-6.2-sol")
    assert payload == {
        "provider": "openai",
        "model": "gpt-6.2-sol",
        "items": [{"type": "reasoning", "id": "rs_1",
                   "summary": [{"type": "summary_text", "text": "s"}],
                   "encrypted_content": "QUJDRA=="}],
    }


def test_extract_returns_none_without_replayable_items() -> None:
    assert extract_reasoning_replay([{"type": "reasoning"}], provider="p", model="m") is None
    assert extract_reasoning_replay(_output(), provider="", model="m") is None


def test_input_items_omit_server_ids() -> None:
    payload = extract_reasoning_replay(_output(), provider="p", model="m")
    assert payload is not None
    items = reasoning_input_items(payload)
    assert items == [{"type": "reasoning", "summary": [{"type": "summary_text", "text": "s"}],
                      "encrypted_content": "QUJDRA=="}]
    assert "id" in payload["items"][0]  # payload itself is not mutated


def test_matching_requires_provider_and_model() -> None:
    payload = extract_reasoning_replay(_output(), provider="p", model="m")
    assert payload is not None
    assert reasoning_replay_matches(payload, provider="p", model="m")
    assert not reasoning_replay_matches(payload, provider="p", model="other")
    assert not reasoning_replay_matches(payload, provider="other", model="m")


def test_payload_accessor_rejects_malformed_values() -> None:
    assert reasoning_replay_of({REASONING_REPLAY_KEY: "x"}) is None
    assert reasoning_replay_of({REASONING_REPLAY_KEY: {"provider": "p"}}) is None
    good = {"provider": "p", "model": "m", "items": []}
    assert reasoning_replay_of({REASONING_REPLAY_KEY: good}) is good


def test_strip_does_not_mutate_and_keeps_untagged_messages() -> None:
    plain = {"role": "user", "content": "hi"}
    tagged = {"role": "assistant", "content": "", REASONING_REPLAY_KEY: {"items": []}}
    messages = [plain, tagged]
    stripped = strip_reasoning_replay(messages)
    assert has_reasoning_replay(messages)
    assert not has_reasoning_replay(stripped)
    assert stripped[0] is plain
    assert REASONING_REPLAY_KEY in tagged
    assert strip_reasoning_replay([plain])[0] is plain


def test_token_estimate_uses_decoded_length() -> None:
    payload = {"items": [{"type": "reasoning", "encrypted_content": "A" * 4000}]}
    assert estimate_reasoning_replay_tokens(payload) == 750
