"""Routing runtime context must not change earlier request bytes (C3).

Builds turn N's final request and turn N+1's first request through the real
ContextBuilder, the loop's persist-time detach and the model-history replay
projection, converts both with the shared Responses converter, and compares the
shared prefix item by item.

Routing time/channel and the channel format hint use persist_compact retention:
they are stored in history metadata and replayed verbatim, so each turn's time stays
anchored to its own message. Heavy turn_only/ephemeral_body blocks are not replayed.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from kohaku.agent.context import ContextBuilder, TranscriptInput
from kohaku.providers.openai_responses import convert_messages
from kohaku.runtime_context import (
    RUNTIME_CONTEXT_HISTORY_META,
    RuntimeContextBlock,
    detach_runtime_context,
    merge_runtime_history_markers,
    model_history_message,
    public_history_message,
    routing_runtime_context,
)


def _builder(tmp_path: Path) -> ContextBuilder:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return ContextBuilder(workspace)


def _routing(monkeypatch: pytest.MonkeyPatch, hour: str) -> RuntimeContextBlock:
    monkeypatch.setattr("kohaku.runtime_context.coarse_current_time", lambda _tz: hour)
    return routing_runtime_context("telegram", "42", "UTC")


def _turn_n_final(
    builder: ContextBuilder, blocks: Sequence[RuntimeContextBlock]
) -> list[dict[str, Any]]:
    """The runner's message list when turn N ends: user, tool round trip, answer."""
    messages = builder.build_transcript(
        TranscriptInput(history=[], current_message="read the file", runtime_context_blocks=blocks)
    )
    messages.extend([
        {
            "role": "assistant",
            "content": "reading",
            "tool_calls": [{
                "id": "call_1|fc_1",
                "type": "function",
                "function": {"name": "read", "arguments": '{"path": "a.txt"}'},
            }],
        },
        {"role": "tool", "tool_call_id": "call_1|fc_1", "content": "contents"},
        {"role": "assistant", "content": "done"},
    ])
    return messages


def _persist_and_replay(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mirror the loop's persist-time detach, then the model-history projection."""
    replayed: list[dict[str, Any]] = []
    for message in messages[1:]:  # the system prompt is rebuilt every turn
        entry = {key: value for key, value in message.items() if key != "_meta"}
        marker = (message.get("_meta") or {}).get("runtime_context")
        if message.get("role") == "user" and isinstance(marker, dict):
            detached = detach_runtime_context(message["content"], marker)
            assert detached is not None
            entry["content"] = detached[0]
            if retained := merge_runtime_history_markers(marker):
                entry[RUNTIME_CONTEXT_HISTORY_META] = retained
        replayed.append(model_history_message(entry))
    return replayed


def _serialize(item: Any) -> str:
    return json.dumps(item, ensure_ascii=False)


def _assert_prefix_identical(first: list[dict[str, Any]], second: list[dict[str, Any]]) -> None:
    instructions_a, items_a = convert_messages(first)
    instructions_b, items_b = convert_messages(second)
    assert instructions_a == instructions_b
    for index, item in enumerate(items_a):
        assert _serialize(item) == _serialize(items_b[index]), (
            f"request item {index} changed between turns:\n"
            f"turn N:   {_serialize(item)}\nturn N+1: {_serialize(items_b[index])}"
        )


@pytest.mark.parametrize("next_hour", ["2026-12-08 10:00", "2026-12-08 11:00"])
def test_previous_turn_prefix_is_byte_identical_on_the_next_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, next_hour: str
) -> None:
    builder = _builder(tmp_path)
    first = _turn_n_final(builder, [_routing(monkeypatch, "2026-12-08 10:00")])
    history = _persist_and_replay(first)
    second = builder.build_transcript(
        TranscriptInput(
            history=history,
            current_message="now the next",
            runtime_context_blocks=[_routing(monkeypatch, next_hour)],
        )
    )
    _assert_prefix_identical(first, second)


def test_prefix_is_stable_across_tool_iterations_inside_one_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = _builder(tmp_path)
    full = _turn_n_final(builder, [_routing(monkeypatch, "2026-12-08 10:00")])
    _assert_prefix_identical(full[:2], full[:4])


def _persisted_user_entry(
    blocks: Sequence[RuntimeContextBlock], builder: ContextBuilder
) -> dict[str, Any]:
    """The user message as the loop persists it: detached content plus history marker."""
    messages = builder.build_transcript(
        TranscriptInput(history=[], current_message="read the file", runtime_context_blocks=blocks)
    )
    message = messages[-1]
    marker = message["_meta"]["runtime_context"]
    detached = detach_runtime_context(message["content"], marker)
    assert detached is not None
    entry = {key: value for key, value in message.items() if key != "_meta"}
    entry["content"] = detached[0]
    if retained := merge_runtime_history_markers(marker):
        entry[RUNTIME_CONTEXT_HISTORY_META] = retained
    return entry


def test_heavy_turn_only_blocks_are_still_not_replayed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    skill_body = "SKILL-BODY " + "x" * 5000
    goal_prompt = "GOAL-PROMPT " + "y" * 5000
    blocks = [
        _routing(monkeypatch, "2026-12-08 10:00"),
        RuntimeContextBlock("skill", skill_body, "ephemeral_body", "[Used skill: demo]"),
        RuntimeContextBlock("goal", goal_prompt, "turn_only"),
    ]
    builder = _builder(tmp_path)
    sent = builder.build_transcript(
        TranscriptInput(history=[], current_message="read the file", runtime_context_blocks=blocks)
    )
    assert skill_body in sent[-1]["content"] and goal_prompt in sent[-1]["content"]

    replayed = model_history_message(_persisted_user_entry(blocks, builder))
    content = replayed["content"]
    assert "Current Time: 2026-12-08 10:00" in content  # routing is retained verbatim
    assert "[Used skill: demo]" in content  # the breadcrumb, not the body
    assert "SKILL-BODY" not in content
    assert "GOAL-PROMPT" not in content
    assert len(content) < 600


def test_persisted_routing_never_reaches_public_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = _builder(tmp_path)
    block = _routing(monkeypatch, "2026-12-08 10:00")
    entry = _persisted_user_entry([block], builder)

    # Stored content is the user's text only; routing lives in history metadata.
    assert entry["content"] == "read the file"
    assert "Current Time" in json.dumps(entry[RUNTIME_CONTEXT_HISTORY_META])

    public = public_history_message(entry)
    assert public["content"] == "read the file"
    assert RUNTIME_CONTEXT_HISTORY_META not in public
    assert "Runtime Context" not in json.dumps(public)
    assert "Chat ID" not in json.dumps(public)

    # The model projection does carry it.
    assert block.content in model_history_message(entry)["content"]

    # The in-flight message (before persist) is stripped exactly as before.
    sent = builder.build_transcript(
        TranscriptInput(history=[], current_message="read the file", runtime_context_blocks=[block])
    )[-1]
    in_flight = {k: v for k, v in sent.items() if k != "_meta"}
    in_flight[RUNTIME_CONTEXT_HISTORY_META] = sent["_meta"]["runtime_context"]
    assert public_history_message(in_flight)["content"] == "read the file"
