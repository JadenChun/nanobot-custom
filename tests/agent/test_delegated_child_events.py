"""Regression coverage for A3-5 AC5.4 typed child events."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from kohaku.agent.child_sessions import ChildAdmission
from kohaku.agent.loop import AgentLoop
from kohaku.agent.tools.context import (
    RequestContext,
    bind_request_context,
    reset_request_context,
)
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.agent.turn import DeliveryTarget, TurnRequest
from kohaku.bus.outbound_events import (
    DelegatedChildEvent,
    DelegatedChildStreamEvent,
    ProgressEvent,
    StreamDeltaEvent,
    StreamEndEvent,
)
from kohaku.providers.base import LLMResponse, ToolCallRequest
from kohaku.session.source_store import SourceState
from tests.agent.test_migration_engine import ScriptedProvider
from tests.agent.test_migration_source_engine import upgrade

pytest_plugins = ("tests.agent.test_migration_source_engine",)


def _state(key: str, incarnation: str, generation: int) -> SourceState:
    return SourceState(
        store_identity="store-a",
        session_key=key,
        incarnation=incarnation,
        revision=3,
        generation=generation,
        checkpoint_id="checkpoint-a",
        checkpoint_fingerprint="fingerprint-a",
    )


def _make_admission() -> ChildAdmission:
    return ChildAdmission(
        child_id="child-a",
        session_key="delegated:child-a",
        parent_key="websocket:parent",
        parent_incarnation="inc-1",
        root_key="websocket:parent",
        profile="delegated",
        depth=1,
        attempt_id="parent-run-a",
        assignment_digest="digest",
        policy_facts={},
        runtime_generation=0,
        assignment="Plan the   fixture\nwork",
        task_label="Plan the fixture work",
        task_label_truncated=False,
        result_summary="The fixture is complete.",
        result_summary_truncated=False,
        source_state=_state("delegated:child-a", "inc-child", 2),
        parent_source_state=_state("websocket:parent", "inc-1", 1),
        root_source_state=_state("websocket:parent", "inc-1", 1),
        run_sequence=2,
        state_sequence=4,
        current_run_id="child-run-a",
        holds_capacity=False,
        pending_approval_id="approval-a",
        blocked_run_id="child-run-a",
        state="completed",
        outcome="completed",
    )


@pytest.mark.asyncio
async def test_child_admission_emits_active_and_completed_events(engine_config):
    provider = ScriptedProvider([
        LLMResponse(content=None, tool_calls=[ToolCallRequest(
            id="plan-child",
            name="plan_task",
            arguments={"objective": "fixture plan"},
        )]),
        LLMResponse(content="done"),
        LLMResponse(content="parent completed"),
    ])
    loop = AgentLoop.from_config(
        engine_config,
        tool_registry=ToolRegistry(),
        provider=provider,
    )
    parent_key = "websocket:parent"
    upgrade(loop, parent_key)
    manager = loop._fork_dependencies.foreground_manager
    sink = AsyncMock()
    manager.set_child_event_sink(sink)
    try:
        result = await loop.execute_turn(TurnRequest(
            content="Plan the fixture work.",
            session_key=parent_key,
            route=DeliveryTarget(channel="websocket", chat_id="parent"),
        ))

        assert result.error is None, result.error
        assert sink.await_count >= 2
        admissions = [call.args[0] for call in sink.await_args_list]
        assert admissions[0].state == "active"
        assert admissions[-1].state == "completed"
        for admission in admissions:
            assert admission.session_key.startswith("delegated:")
            assert admission.profile == "delegated"
    finally:
        await loop.aclose()


@pytest.mark.asyncio
async def test_parent_publisher_projects_child_reference():
    admission = _make_admission()
    loop = AgentLoop.__new__(AgentLoop)
    loop.bus = SimpleNamespace(publish_outbound=AsyncMock())

    request_context = RequestContext(
        channel="websocket",
        chat_id="chat-a",
        session_key="websocket:chat-a",
        metadata={"webui_turn_id": "turn-a"},
    )
    token = bind_request_context(request_context)
    try:
        await loop._publish_delegated_child(admission)
    finally:
        reset_request_context(token)

    loop.bus.publish_outbound.assert_awaited_once()
    outbound = loop.bus.publish_outbound.await_args.args[0]
    assert outbound.channel == "websocket"
    assert outbound.chat_id == "chat-a"
    assert isinstance(outbound.event, DelegatedChildEvent)

    event = outbound.event
    assert event.parent_session_key == admission.parent_key
    assert event.child_session_key == admission.session_key
    assert event.child_id == admission.child_id
    assert event.profile == admission.profile
    assert event.state == admission.state
    assert event.outcome == admission.outcome
    assert event.runtime_generation == admission.runtime_generation
    assert event.turn_id == "turn-a"
    assert event.task_label == "Plan the fixture work"
    assert event.task_label_truncated is False
    assert event.result_summary == "The fixture is complete."
    assert event.result_summary_truncated is False
    assert event.parent_run_id == "parent-run-a"
    assert event.child_run_id == "child-run-a"
    assert event.parent_store_identity == "store-a"
    assert event.parent_incarnation == "inc-1"
    assert event.parent_generation == 1
    assert event.root_key == "websocket:parent"
    assert event.root_incarnation == "inc-1"
    assert event.child_incarnation == "inc-child"
    assert event.child_generation == 2
    assert event.run_sequence == 2
    assert event.state_sequence == 4
    assert event.control_epoch == 0
    assert event.holds_capacity is False
    assert event.can_stop is False
    assert event.owned_work is False
    assert event.pending_approval_id == "approval-a"
    assert event.blocked_run_id == "child-run-a"


@pytest.mark.asyncio
async def test_child_live_output_is_relayed_to_the_root_chat_only_as_display_frames():
    admission = _make_admission()
    loop = AgentLoop.__new__(AgentLoop)
    loop.bus = SimpleNamespace(publish_event=AsyncMock())
    request = SimpleNamespace(admission=admission, run_id="child-run-a")

    token = bind_request_context(RequestContext(
        channel="websocket",
        chat_id="parent",
        session_key="websocket:parent",
    ))
    try:
        sink = loop._delegated_child_live_events(request)  # pyright: ignore[reportArgumentType]
    finally:
        reset_request_context(token)
    assert sink is not None and sink.publish is not None
    assert sink.accepts(StreamDeltaEvent) and sink.accepts(ProgressEvent)
    assert not sink.accepts(DelegatedChildEvent)

    await sink.publish(ProgressEvent(content="thinking", reasoning_delta=True))
    await sink.publish(ProgressEvent(reasoning_end=True))
    await sink.publish(StreamDeltaEvent(content="Hel"))
    await sink.publish(StreamDeltaEvent(content=""))
    await sink.publish(StreamEndEvent())
    tool_event = {"phase": "start", "call_id": "c1", "name": "read_file"}
    await sink.publish(ProgressEvent(content="Read a.ts", tool_hint=True, tool_events=[tool_event]))
    await sink.publish(ProgressEvent(content="loose narration"))

    calls = loop.bus.publish_event.await_args_list
    frames = [call.args[0] for call in calls]
    assert [frame.kind for frame in frames] == [
        "reasoning_delta", "reasoning_end", "delta", "stream_end", "progress",
    ]
    assert all(isinstance(frame, DelegatedChildStreamEvent) for frame in frames)
    assert all(call.kwargs == {"channel": "websocket", "chat_id": "parent"} for call in calls)
    assert frames[0].content == "thinking"
    assert frames[2].content == "Hel"
    assert frames[4].tool_hint is True and frames[4].tool_events == [tool_event]
    assert {frame.child_session_key for frame in frames} == {admission.session_key}
    assert {frame.child_run_id for frame in frames} == {"child-run-a"}


@pytest.mark.asyncio
async def test_child_live_output_is_not_relayed_outside_the_webui():
    loop = AgentLoop.__new__(AgentLoop)
    loop.bus = SimpleNamespace(publish_event=AsyncMock())
    request = SimpleNamespace(admission=_make_admission(), run_id="child-run-a")

    token = bind_request_context(RequestContext(
        channel="telegram",
        chat_id="123",
        session_key="telegram:123",
    ))
    try:
        assert loop._delegated_child_live_events(request) is None  # pyright: ignore[reportArgumentType]
    finally:
        reset_request_context(token)
    assert loop._delegated_child_live_events(request) is None  # pyright: ignore[reportArgumentType]

