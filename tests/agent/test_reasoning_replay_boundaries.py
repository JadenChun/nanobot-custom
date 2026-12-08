"""Reasoning replay stays in memory: carried within a turn, counted, never persisted/exposed."""

from __future__ import annotations

import json
from copy import deepcopy
from unittest.mock import AsyncMock, MagicMock

import pytest

from kohaku.agent.hook import AgentHook
from kohaku.agent.runner import AgentRunner, AgentRunSpec
from kohaku.agent.tools.base import Tool
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.agent.trace import sanitize_trace
from kohaku.agent.turn import TurnContext
from kohaku.context.compaction_flatten import (
    FlattenLevel,
    flatten_source_evidence,
    render_flattened_source_summary_messages,
)
from kohaku.providers.base import (
    GenerationSettings,
    LLMProvider,
    LLMResponse,
    LLMUsage,
    ToolCallRequest,
)
from kohaku.providers.openai_responses.reasoning_replay import (
    REASONING_REPLAY_KEY,
    estimate_reasoning_replay_tokens,
)
from kohaku.session.execution_owner import acquire_execution
from kohaku.session.manager import JsonlSessionStore, Session
from kohaku.session.source_projection import source_nodes
from kohaku.session.source_request import SourceTranscript
from kohaku.session.turn_writer import SourceTurnWriter
from kohaku.utils.helpers import (
    _estimate_prompt_tokens_with_source,
    build_assistant_message,
    estimate_message_tokens,
    strip_checkpoint_reasoning_replay,
)
from kohaku.utils.llm_runtime import LLMRuntime
from tests.agent.runner_helpers import make_run_spec

SECRET = "ENCRYPTED-REASONING-BLOB-" + "A" * 4000


def _payload(secret: str = SECRET) -> dict:
    return {
        "provider": "openai_codex",
        "model": "gpt-6.1-sol",
        "items": [{"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": secret}],
    }


# -- build_assistant_message -------------------------------------------------


def test_build_assistant_message_attaches_well_formed_payload():
    payload = _payload()
    msg = build_assistant_message("hi", reasoning_replay=payload)
    assert msg[REASONING_REPLAY_KEY] == payload
    assert msg["role"] == "assistant" and msg["content"] == "hi"


@pytest.mark.parametrize(
    "bad",
    [None, {}, {"provider": "p"}, {"provider": "p", "model": "m", "items": "x"}, {"model": "m", "items": []}],
)
def test_build_assistant_message_ignores_missing_or_malformed_payload(bad):
    assert REASONING_REPLAY_KEY not in build_assistant_message("hi", reasoning_replay=bad)


def test_build_assistant_message_default_has_no_key():
    assert REASONING_REPLAY_KEY not in build_assistant_message("hi", tool_calls=[{"id": "1"}])


# -- token estimates ---------------------------------------------------------


def test_message_estimate_counts_replay_payload():
    plain = build_assistant_message("hi")
    carrying = build_assistant_message("hi", reasoning_replay=_payload())
    extra = estimate_reasoning_replay_tokens(_payload())
    assert extra > 500
    assert estimate_message_tokens(carrying) - estimate_message_tokens(plain) == extra


def test_prompt_estimate_counts_replay_payload_per_message():
    user = {"role": "user", "content": "go"}
    plain = [user, build_assistant_message("hi")]
    carrying = [user, build_assistant_message("hi", reasoning_replay=_payload())]
    base, source = _estimate_prompt_tokens_with_source(plain)
    more, source_more = _estimate_prompt_tokens_with_source(carrying)
    assert source == source_more
    assert more - base == estimate_reasoning_replay_tokens(_payload())


def test_malformed_payload_is_not_counted():
    message = {"role": "assistant", "content": "hi", REASONING_REPLAY_KEY: {"items": 3}}
    assert estimate_message_tokens(message) == estimate_message_tokens({"role": "assistant", "content": "hi"})


# -- runner: carried within the turn, absent from everything leaving it ------


class _Capture(AgentHook):
    def __init__(self) -> None:
        self.run_contexts: list[list[dict]] = []

    async def after_run(self, context) -> None:
        self.run_contexts.append(deepcopy(context.messages))

    async def on_finally(self, context) -> None:
        self.run_contexts.append(deepcopy(context.messages))


async def test_runner_carries_payload_to_next_call_but_not_into_result(tmp_path):
    provider = MagicMock()
    seen: list[list[dict]] = []

    async def chat_with_retry(*, messages, **kwargs):
        seen.append(deepcopy(messages))
        if len(seen) == 1:
            return LLMResponse(
                content="working",
                tool_calls=[ToolCallRequest(id="call_1", name="list_dir", arguments={"path": "."})],
                usage=LLMUsage.reported(input_tokens=5, output_tokens=3),
                reasoning_replay=_payload(),
            )
        return LLMResponse(content="done", tool_calls=[], usage=None, reasoning_replay=_payload("SECOND"))

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(return_value="ok")
    checkpoints: list[dict] = []

    async def on_checkpoint(payload: dict) -> None:
        checkpoints.append(deepcopy(payload))

    hook = _Capture()
    result = await AgentRunner().run(make_run_spec(
        provider,
        initial_messages=[{"role": "user", "content": "do task"}],
        tools=tools,
        model="test-model",
        max_iterations=3,
        workspace=tmp_path,
        session_key="test:replay",
        max_tool_result_chars=2048,
        checkpoint_callback=on_checkpoint,
        hook=hook,
    ))

    assert result.final_content == "done"
    assert len(seen) == 2
    # The second request in the same turn carries the first step's payload.
    second_assistant = next(m for m in seen[1] if m.get("role") == "assistant")
    assert second_assistant[REASONING_REPLAY_KEY] == _payload()
    # First request had nothing to replay.
    assert all(REASONING_REPLAY_KEY not in m for m in seen[0])

    # Nothing leaving the runner carries it: result, checkpoints, hook contexts.
    assert checkpoints
    assert "ENCRYPTED-REASONING-BLOB" not in json.dumps(checkpoints, default=str)
    assert REASONING_REPLAY_KEY not in json.dumps(result.messages, default=str)
    assert SECRET not in json.dumps(hook.run_contexts, default=str)
    assert "SECOND" not in json.dumps(result.messages, default=str)
    # Visible content survives the strip.
    assert [m["role"] for m in result.messages] == ["user", "assistant", "tool", "assistant"]


def test_strip_checkpoint_reasoning_replay_is_nested_and_non_mutating():
    assistant = build_assistant_message("x", reasoning_replay=_payload())
    payload = {"phase": "awaiting_tools", "assistant_message": assistant, "completed_tool_results": [assistant]}
    cleaned = strip_checkpoint_reasoning_replay(payload)
    assert REASONING_REPLAY_KEY not in json.dumps(cleaned)
    assert cleaned["phase"] == "awaiting_tools"
    assert REASONING_REPLAY_KEY in payload["assistant_message"]  # input untouched
    clean_input = {"phase": "p", "assistant_message": {"role": "assistant", "content": ""}}
    assert strip_checkpoint_reasoning_replay(clean_input) == clean_input


# -- legacy persistence ------------------------------------------------------


def test_legacy_save_turn_drops_payload():
    from kohaku.agent.loop import AgentLoop

    loop = AgentLoop.__new__(AgentLoop)
    loop.max_tool_result_chars = 2048
    session = Session(key="test:legacy")
    messages = [
        {"role": "user", "content": "go"},
        build_assistant_message("answer", reasoning_replay=_payload()),
    ]
    loop._save_turn(session, messages, skip=0)
    assert [m["role"] for m in session.messages] == ["user", "assistant"]
    assert all(REASONING_REPLAY_KEY not in m for m in session.messages)
    assert REASONING_REPLAY_KEY in messages[1]  # caller's list untouched


def test_legacy_runtime_checkpoint_drops_payload():
    from kohaku.agent.loop import AgentLoop

    loop = AgentLoop.__new__(AgentLoop)
    loop.sessions = MagicMock()
    session = Session(key="test:ckpt")
    loop._set_runtime_checkpoint(session, {
        "phase": "awaiting_tools",
        "assistant_message": build_assistant_message("x", reasoning_replay=_payload()),
    })
    assert SECRET not in json.dumps(session.metadata)
    assert session.metadata["runtime_checkpoint"]["assistant_message"]["content"] == "x"


def test_render_legacy_bytes_strips_payload_without_mutating_session():
    session = Session(key="test:render")
    session.messages = [
        {"role": "user", "content": "go"},
        build_assistant_message("answer", reasoning_replay=_payload()),
    ]
    data = JsonlSessionStore.render_legacy_bytes(session)
    assert SECRET.encode() not in data
    assert REASONING_REPLAY_KEY.encode() not in data
    assert b"answer" in data
    assert REASONING_REPLAY_KEY in session.messages[1]


def test_get_history_allowlist_cannot_leak_payload():
    session = Session(key="test:history")
    session.messages = [
        {"role": "user", "content": "go"},
        build_assistant_message("answer", reasoning_replay=_payload()),
    ]
    history = session.get_history()
    assert [m["role"] for m in history] == ["user", "assistant"]
    assert SECRET not in json.dumps(history)
    assert all(REASONING_REPLAY_KEY not in m for m in session.get_model_history())


# -- canonical persistence ---------------------------------------------------


def _files_by_location(store, tmp_path):
    """Every file under the workspace and the sessions root, split by sidecar or not."""
    from pathlib import Path

    files = {p for root in (tmp_path, store.sessions_dir) for p in Path(root).rglob("*") if p.is_file()}
    assert any(p.suffix == ".jsonl" for p in files)  # the scan really covers the sessions root
    sidecar = [p for p in files if ".provider-records" in p.parts]
    other = [p for p in files if ".provider-records" not in p.parts]
    return sidecar, other


@pytest.fixture
def store(tmp_path):
    backend = JsonlSessionStore(tmp_path)
    session = Session("test:replay-canonical")
    backend.save(session)
    backend.source.upgrade_source_session(
        session.key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    return backend


async def test_turn_writer_never_persists_payload(store, tmp_path):
    async with acquire_execution(store, "test:replay-canonical", run_id="run-1") as owner:
        writer = SourceTurnWriter(store.source, owner, run_id="run-1")
        writer.append_message({"role": "user", "content": "go"})
        final = writer.append_message(
            build_assistant_message("plain", reasoning_replay=_payload())
        )
        batch = writer.begin_tool_batch(build_assistant_message(
            "calling",
            tool_calls=[{"id": "c1", "type": "function", "function": {"name": "t", "arguments": "{}"}}],
            reasoning_replay=_payload("BATCH-SECRET"),
        ))
        events = owner.read_snapshot().events
    assert REASONING_REPLAY_KEY not in final and REASONING_REPLAY_KEY not in batch
    assert all(REASONING_REPLAY_KEY not in event for event in events)
    sidecar, other = _files_by_location(store, tmp_path)
    on_disk = "".join(p.read_text(errors="replace") for p in other)
    assert "ENCRYPTED-REASONING-BLOB" not in on_disk
    assert "BATCH-SECRET" not in on_disk
    assert REASONING_REPLAY_KEY not in on_disk
    assert sidecar == []  # append_message / begin_tool_batch alone never store reasoning


# -- other exposure / summary boundaries --------------------------------------


def test_trace_allowlist_does_not_expose_payload():
    trace = sanitize_trace([
        {"role": "user", "content": "go"},
        build_assistant_message("answer", reasoning_replay=_payload()),
    ])
    assert SECRET not in json.dumps(trace)
    assert all(set(entry) <= {"role", "content", "tool_calls"} for entry in trace)


def test_compaction_flatten_never_renders_payload():
    nodes = [
        {"role": "user", "content": "first question"},
        build_assistant_message("first answer", reasoning_replay=_payload()),
        {"role": "user", "content": "second question"},
    ]
    rendered, _ = flatten_source_evidence(nodes, None, max_chars_budget=4000)
    assert "ENCRYPTED-REASONING-BLOB" not in rendered
    messages, _ = render_flattened_source_summary_messages(nodes, None, level=FlattenLevel.USER_ONLY)
    assert "ENCRYPTED-REASONING-BLOB" not in json.dumps(messages)
    assert all(REASONING_REPLAY_KEY not in m for m in messages)


# -- runner in canonical source mode ----------------------------------------


class _EchoTool(Tool):
    @property
    def name(self) -> str:
        return "echo"

    @property
    def description(self) -> str:
        return "echo"

    @property
    def parameters(self) -> dict:
        return {"type": "object", "properties": {}}

    async def execute(self, **kwargs) -> str:
        return "echoed"


async def test_source_mode_second_call_has_payload_but_canonical_events_do_not(store, tmp_path):
    seen: list[list[dict]] = []

    class ReplayProvider(LLMProvider):
        def __init__(self) -> None:
            super().__init__(provider_name="fixture")

        def get_default_model(self) -> str:
            return "fixture"

        async def chat(self, messages, **kwargs):
            seen.append(deepcopy(messages))
            if len(seen) == 1:
                return LLMResponse(
                    content="",
                    tool_calls=[ToolCallRequest(id="call_1", name="echo", arguments={})],
                    reasoning_replay=_payload(),
                )
            return LLMResponse(content="done", reasoning_replay=_payload("SECOND-SECRET"))

        chat_stream = chat

        async def chat_with_context(self, *, provider_context, **kwargs):
            return await self.chat(**kwargs)

        async def chat_stream_with_context(self, *, provider_context, **kwargs):
            return await self.chat(**kwargs)

    provider = ReplayProvider()
    registry = ToolRegistry()
    registry.register(_EchoTool())
    async with acquire_execution(store, "test:replay-canonical", run_id="run-src") as owner:
        writer = SourceTurnWriter(store.source, owner, run_id="run-src")
        writer.append_message({"role": "user", "content": "go"})
        snapshot = owner.read_snapshot()
        result = await AgentRunner().run(AgentRunSpec(
            initial_messages=None,
            tools=registry,
            runtime=LLMRuntime(provider, "fixture", GenerationSettings(max_tokens=256), 128_000),
            max_iterations=4,
            max_tool_result_chars=2048,
            workspace=tmp_path,
            session_key=owner.key,
            turn_context=TurnContext(run_id="run-src", session_key=owner.key, execution_owner=owner),
            source_writer=writer,
            source_transcript=SourceTranscript(source_nodes(snapshot.events)),
            source_initial_eligible_ids=frozenset(),
        ))
        events = owner.read_snapshot().events

    assert result.final_content == "done"
    assert len(seen) == 2
    # The ledger's deep-copied source message still carries the payload for step 2.
    second_assistant = next(m for m in seen[1] if m.get("role") == "assistant")
    assert second_assistant[REASONING_REPLAY_KEY] == _payload()
    assert all(REASONING_REPLAY_KEY not in m for m in seen[0])
    # ...while canonical events, the result, and the files on disk never see it.
    assert [e["role"] for e in events] == ["user", "assistant", "tool", "assistant"]
    assert all(REASONING_REPLAY_KEY not in e for e in events)
    assert REASONING_REPLAY_KEY not in json.dumps(result.messages, default=str)
    sidecar, other = _files_by_location(store, tmp_path)
    on_disk = "".join(p.read_text(errors="replace") for p in other)
    assert "ENCRYPTED-REASONING-BLOB" not in on_disk and "SECOND-SECRET" not in on_disk
    assert REASONING_REPLAY_KEY not in on_disk
    # The one place the blob may live is the private sidecar, and it does live there.
    assert [p.parent.name for p in sidecar] == [".provider-records"]
    sidecar_text = sidecar[0].read_text()
    assert "ENCRYPTED-REASONING-BLOB" in sidecar_text and "SECOND-SECRET" in sidecar_text
