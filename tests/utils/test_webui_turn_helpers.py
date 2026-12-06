"""Tests for WebSocket turn timing strip bookkeeping."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from kohaku.agent.tools.context import RequestContext, request_context
from kohaku.agent.tools.exec_session import ExecSessionManager
from kohaku.agent.tools.shell import ExecTool
from kohaku.agent.turn_delivery import TurnDeliveryFactory
from kohaku.bus.events import InboundMessage
from kohaku.bus.outbound_events import (
    GoalStatusEvent,
    MessageAdmittedEvent,
    ProcessStateEvent,
    RetryStatusEvent,
    TurnEndEvent,
    TurnModelUpdatedEvent,
    UserInputEvent,
)
from kohaku.bus.queue import MessageBus
from kohaku.bus.runtime_events import (
    InjectionCommitted,
    ProcessStateChanged,
    RuntimeEventContext,
    SessionTurnStarted,
    TurnRuntimeAdmitted,
    UserInputAccepted,
    UserInputCommitted,
)
from kohaku.cli.gateway_runtime import _ProcessBusObserver
from kohaku.providers.base import GenerationSettings
from kohaku.session import webui_turns as wth
from kohaku.session.manager import SessionManager
from kohaku.session.session_handles import session_handle_for_name
from kohaku.session.session_messages import SESSION_MESSAGE_METADATA_KEY
from kohaku.utils.llm_runtime import LLMRuntime
from kohaku.webui.metadata import WEBSOCKET_TURN_OWNER_METADATA_KEY
from kohaku.webui.session_projection import WebUISessionProjection
from tests.tools.test_exec_session_tools import _session_id, _waiting_shell_command


@pytest.fixture(autouse=True)
def _clear_turn_wall_clock() -> None:
    wth._WEBSOCKET_ACTIVE_TURNS.clear()
    wth._WEBSOCKET_TURN_WALL_STARTED_AT.clear()
    wth._WEBSOCKET_TURN_IDS.clear()
    wth._WEBSOCKET_TURN_OWNERS.clear()
    yield
    wth._WEBSOCKET_ACTIVE_TURNS.clear()
    wth._WEBSOCKET_TURN_WALL_STARTED_AT.clear()
    wth._WEBSOCKET_TURN_IDS.clear()
    wth._WEBSOCKET_TURN_OWNERS.clear()


@pytest.mark.asyncio
async def test_managed_process_states_route_to_the_owning_websocket_chat(tmp_path):
    bus = MessageBus()
    coordinator = wth.WebuiTurnCoordinator(bus, SessionManager(tmp_path), lambda _awaitable: None)
    observations = []
    bus.subscribe(observations.append, ProcessStateChanged)
    manager = ExecSessionManager(observer=_ProcessBusObserver(bus))
    tool = ExecTool(working_dir=str(tmp_path), session_manager=manager)
    with coordinator.connected():
        try:
            ids = {}
            for channel, chat_id in (("websocket", "a"), ("websocket", "b"), ("telegram", "c")):
                with request_context(RequestContext(channel, chat_id, session_key=f"{channel}:{chat_id}")):
                    started = await tool.execute(command=_waiting_shell_command("ready"), yield_time_ms=0)
                    ids[chat_id] = _session_id(started)
            assert await manager.terminate_by_owner("websocket:a") == 1
            await asyncio.sleep(0)
            await bus.drain()
            messages = [await bus.consume_outbound() for _ in range(bus.outbound_size)]
            assert all(isinstance(message.event, ProcessStateEvent) for message in messages)
            assert [(message.channel, message.chat_id, message.event.process["process_id"],
                     message.event.process["state"]) for message in messages] == [
                ("websocket", "a", ids["a"], "running"),
                ("websocket", "b", ids["b"], "running"),
                ("websocket", "a", ids["a"], "terminated"),
            ]
            assert (await manager.list_snapshots("websocket:b"))[0].state == "running"
            assert any(event.process.process_id == ids["c"] for event in observations)
        finally:
            await manager.close_all()
            await asyncio.sleep(0)
            await bus.drain()


@pytest.mark.asyncio
async def test_publish_turn_run_status_running_records_wall_clock() -> None:
    bus = MessageBus()
    bus.publish_outbound = AsyncMock()
    msg = InboundMessage(
        channel="websocket",
        sender_id="u",
        chat_id="chat-a",
        content="hi",
        metadata={"webui_turn_id": "turn-a"},
    )

    await wth.publish_turn_run_status(bus, msg, "running")

    assert "chat-a" in wth._WEBSOCKET_TURN_WALL_STARTED_AT
    t0 = wth.websocket_turn_wall_started_at("chat-a")
    assert isinstance(t0, float)
    assert wth.websocket_turn_id("chat-a") == "turn-a"
    call = bus.publish_outbound.await_args[0][0]
    assert call.chat_id == "chat-a"
    assert isinstance(call.event, GoalStatusEvent)
    assert call.event.started_at == t0


@pytest.mark.asyncio
async def test_publish_turn_run_status_reuses_explicit_wall_clock() -> None:
    bus = MessageBus()
    bus.publish_outbound = AsyncMock()
    msg = InboundMessage(channel="websocket", sender_id="u", chat_id="chat-a", content="hi")

    await wth.publish_turn_run_status(bus, msg, "running", started_at=1234.5)

    assert wth.websocket_turn_wall_started_at("chat-a") == 1234.5
    call = bus.publish_outbound.await_args[0][0]
    assert isinstance(call.event, GoalStatusEvent)
    assert call.event.started_at == 1234.5


@pytest.mark.asyncio
async def test_publish_turn_run_status_idle_retains_registry_until_delivery() -> None:
    bus = MessageBus()
    bus.publish_outbound = AsyncMock()
    msg = InboundMessage(
        channel="websocket",
        sender_id="u",
        chat_id="chat-b",
        content="hi",
        metadata={"webui_turn_id": "turn-b"},
    )

    await wth.publish_turn_run_status(bus, msg, "running")
    assert wth.websocket_turn_wall_started_at("chat-b") is not None
    assert wth.websocket_turn_id("chat-b") == "turn-b"

    await wth.publish_turn_run_status(bus, msg, "idle")
    assert wth.websocket_turn_wall_started_at("chat-b") is not None
    assert wth.websocket_turn_id("chat-b") == "turn-b"


def test_clear_websocket_turn_only_clears_matching_owner() -> None:
    wth._WEBSOCKET_TURN_WALL_STARTED_AT["chat-b"] = 1234.5
    wth._WEBSOCKET_TURN_IDS["chat-b"] = "turn-new"
    wth._WEBSOCKET_TURN_OWNERS["chat-b"] = "owner-new"

    assert wth.clear_websocket_turn_if_current("chat-b", "owner-old") is False
    assert wth.websocket_turn_wall_started_at("chat-b") == 1234.5
    assert wth.websocket_turn_id("chat-b") == "turn-new"

    assert wth.clear_websocket_turn_if_current("chat-b", "owner-new") is True
    assert wth.websocket_turn_wall_started_at("chat-b") is None
    assert wth.websocket_turn_id("chat-b") is None


@pytest.mark.asyncio
async def test_ownerless_turns_receive_distinct_internal_owners() -> None:
    bus = MessageBus()
    bus.publish_outbound = AsyncMock()
    first = InboundMessage(
        channel="websocket",
        sender_id="u",
        chat_id="chat-ownerless",
        content="first",
    )
    second = InboundMessage(
        channel="websocket",
        sender_id="u",
        chat_id="chat-ownerless",
        content="second",
    )

    await wth.publish_turn_run_status(bus, first, "running")
    first_owner = first.metadata[WEBSOCKET_TURN_OWNER_METADATA_KEY]
    await wth.publish_turn_run_status(bus, second, "running")
    second_owner = second.metadata[WEBSOCKET_TURN_OWNER_METADATA_KEY]

    assert first_owner != second_owner
    assert wth.clear_websocket_turn_if_current("chat-ownerless", first_owner) is True
    assert wth._WEBSOCKET_TURN_OWNERS["chat-ownerless"] == second_owner
    assert wth.websocket_turn_wall_started_at("chat-ownerless") is not None
    assert wth.clear_websocket_turn_if_current("chat-ownerless", second_owner) is True


@pytest.mark.asyncio
async def test_publish_turn_run_status_non_websocket_noop_registry() -> None:
    bus = MessageBus()
    bus.publish_outbound = AsyncMock()
    msg = InboundMessage(channel="telegram", sender_id="u", chat_id="1", content="hi")

    await wth.publish_turn_run_status(bus, msg, "running")

    assert wth._WEBSOCKET_TURN_WALL_STARTED_AT == {}
    assert wth._WEBSOCKET_TURN_IDS == {}


@pytest.mark.asyncio
async def test_fallback_model_is_scoped_to_its_websocket_chat() -> None:
    bus = MessageBus()
    bus.publish_outbound = AsyncMock()
    observer = wth.build_webui_fallback_model_observer(bus)

    runtime = LLMRuntime(
        provider=MagicMock(),
        model="openai/gpt-4.1",
        generation=GenerationSettings(),
        context_window_tokens=16_000,
        model_preset="Deep Research",
    )
    with request_context(
        RequestContext(
            channel="websocket",
            chat_id="chat-model",
            runtime=runtime,
            metadata={"webui": True},
        )
    ):
        await observer("deepseek/deepseek-chat")

    outbound = bus.publish_outbound.await_args.args[0]
    assert outbound.channel == "websocket"
    assert outbound.chat_id == "chat-model"
    assert outbound.metadata == {"webui": True}
    assert isinstance(outbound.event, TurnModelUpdatedEvent)
    assert outbound.event.model == "deepseek/deepseek-chat"
    assert outbound.event.model_preset == "Deep Research"


@pytest.mark.asyncio
async def test_coordinator_connections_end_on_scope_exit_and_can_reconnect(tmp_path):
    from kohaku.bus.runtime_events import RuntimeModelChanged

    bus = MessageBus()
    bus.publish_outbound = AsyncMock()
    coordinator = wth.WebuiTurnCoordinator(
        bus=bus, sessions=SessionManager(tmp_path),
        schedule_background=lambda coro: coro.close(),
    )
    event = RuntimeModelChanged("model", None)
    with pytest.raises(RuntimeError, match="shutdown"):
        with coordinator.connected():
            await bus.publish(event)
            raise RuntimeError("shutdown")
    bus.publish_outbound.assert_awaited_once()
    await bus.publish(event)
    bus.publish_outbound.assert_awaited_once()
    with coordinator.connected():
        bus.publish_nowait(event)
        await bus.drain()
    assert bus.publish_outbound.await_count == 2


async def test_admitted_runtime_publishes_chat_scoped_model_and_preset(tmp_path) -> None:
    bus = MessageBus()
    bus.publish_outbound = AsyncMock()
    coordinator = wth.WebuiTurnCoordinator(
        bus=bus,
        sessions=SessionManager(tmp_path),
        schedule_background=lambda coro: coro.close(),
    )
    coordinator.subscribe()
    runtime = LLMRuntime(
        provider=MagicMock(),
        model="openai-codex/gpt-5.6",
        generation=GenerationSettings(),
        context_window_tokens=262_144,
        model_preset="Codex",
    )

    await bus.publish(
        TurnRuntimeAdmitted(
            context=RuntimeEventContext(
                channel="websocket",
                chat_id="chat-model",
                session_key="websocket:chat-model",
                metadata={"webui": True},
            ),
            runtime=runtime,
        )
    )

    outbound = bus.publish_outbound.await_args.args[0]
    assert outbound.channel == "websocket"
    assert outbound.chat_id == "chat-model"
    assert isinstance(outbound.event, TurnModelUpdatedEvent)
    assert outbound.event.model == "openai-codex/gpt-5.6"
    assert outbound.event.model_preset == "Codex"


@pytest.mark.asyncio
@pytest.mark.parametrize(("states", "terminal_kind", "expected_kind", "attempts"), [
    (("exhausted",), None, "connection", 4),
    (("waiting", "recovered"), None, None, None),
    (("waiting",), "billing", "billing", None),
    (("exhausted", "cleared"), "billing", "billing", None),
])
async def test_turn_retry_cause_survives_only_actual_exhaustion(
    tmp_path, states, terminal_kind, expected_kind, attempts,
) -> None:
    bus = MessageBus()
    coordinator = wth.WebuiTurnCoordinator(
        bus=bus, sessions=SessionManager(tmp_path),
        schedule_background=lambda coro: coro.close(),
    )
    with coordinator.connected():
        msg = InboundMessage(
            channel="websocket", sender_id="user", chat_id="chat-retry", content="hello",
            metadata={"webui": True, "webui_turn_id": "turn-1"},
        )
        delivery = TurnDeliveryFactory(bus).create(msg, msg.session_key)
        for state in states:
            await delivery.events.emit(RetryStatusEvent(
                state=state, attempt=4, max_attempts=4, error_kind="connection",
            ))
        delivery.record_stop_reason("error", failure_error_kind=terminal_kind)
        await delivery.complete(None, publish_completion=True)

    outbounds = [bus.outbound.get_nowait() for _ in range(bus.outbound_size)]
    retry_events = [out.event for out in outbounds if isinstance(out.event, RetryStatusEvent)]
    assert [event.state for event in retry_events] == list(states)
    completed = next(out.event for out in outbounds if isinstance(out.event, TurnEndEvent))
    assert completed.failure_error_kind == expected_kind
    assert completed.failure_attempts == attempts


@pytest.mark.asyncio
async def test_session_input_is_projected_by_the_webui_coordinator(
    tmp_path,
    monkeypatch,
) -> None:
    bus = MessageBus()
    bus.publish_outbound = AsyncMock()
    sessions = SessionManager(tmp_path)
    target_session = sessions.get_or_create("websocket:target")
    target_session.metadata["webui"] = True
    sessions.save(target_session)
    source = session_handle_for_name("websocket:source", "luma")
    envelope = {
        "message_id": "message-1",
        "created_at_ms": 123,
        "expect_reply": False,
        "source_handle": source.name,
        "source_session_key": "websocket:source",
        "target_session_key": "websocket:target",
    }
    append_input = MagicMock()
    monkeypatch.setattr(wth, "append_session_message_input", append_input)
    coordinator = wth.WebuiTurnCoordinator(
        bus=bus,
        sessions=sessions,
        schedule_background=lambda coro: coro.close(),
    )
    coordinator.subscribe()

    await bus.publish(UserInputAccepted(
        context=RuntimeEventContext(
            channel="system",
            chat_id="websocket:target",
            session_key="websocket:target",
            metadata={SESSION_MESSAGE_METADATA_KEY: envelope},
        ),
        content="Review this",
    ))

    append_input.assert_called_once()
    outbound = bus.publish_outbound.await_args.args[0]
    assert outbound.channel == "websocket"
    assert outbound.chat_id == "target"
    assert isinstance(outbound.event, UserInputEvent)
    assert outbound.event.content == "Review this"
    assert outbound.event.provenance["session_message"]["session"] == {
        "id": source.id,
        "name": source.name,
    }


@pytest.mark.asyncio
async def test_session_turn_started_only_marks_the_webui_session(tmp_path) -> None:
    bus = MessageBus()
    bus.publish_outbound = AsyncMock()
    coordinator = wth.WebuiTurnCoordinator(
        bus=bus,
        sessions=SessionManager(tmp_path),
        schedule_background=lambda coro: coro.close(),
    )
    coordinator.subscribe()

    await bus.publish(SessionTurnStarted(
        context=RuntimeEventContext(
            channel="websocket",
            chat_id="chat-a",
            session_key="websocket:chat-a",
            metadata={"webui": True, "webui_turn_id": "turn-a"},
        ),
    ))

    bus.publish_outbound.assert_not_awaited()
    session = coordinator.sessions.get_or_create("websocket:chat-a")
    assert session.metadata["webui"] is True


@pytest.mark.asyncio
async def test_user_input_committed_projects_owner_admission_receipt(tmp_path) -> None:
    bus = MessageBus()
    bus.publish_outbound = AsyncMock()
    coordinator = wth.WebuiTurnCoordinator(
        bus=bus,
        sessions=SessionManager(tmp_path),
        schedule_background=lambda coro: coro.close(),
    )
    coordinator.subscribe()

    await bus.publish(UserInputCommitted(
        context=RuntimeEventContext(
            channel="websocket",
            chat_id="chat-a",
            session_key="websocket:chat-a",
            metadata={"webui": True, "webui_turn_id": "turn-a"},
        ),
    ))

    outbound = bus.publish_outbound.await_args.args[0]
    assert isinstance(outbound.event, MessageAdmittedEvent)
    assert outbound.event.turn_id == "turn-a"
    assert outbound.event.attempt_id == "turn-a"
    assert outbound.event.session_key == "websocket:chat-a"
    assert outbound.event.session_incarnation
    assert outbound.event.starts_turn is True


@pytest.mark.asyncio
async def test_user_input_committed_ignores_non_browser_or_unnamed_attempts(tmp_path) -> None:
    bus = MessageBus()
    bus.publish_outbound = AsyncMock()
    coordinator = wth.WebuiTurnCoordinator(
        bus=bus,
        sessions=SessionManager(tmp_path),
        schedule_background=lambda coro: coro.close(),
    )
    coordinator.subscribe()

    for context in (
        RuntimeEventContext(
            channel="telegram",
            chat_id="chat-a",
            session_key="telegram:chat-a",
            metadata={"webui": True, "webui_turn_id": "turn-a"},
        ),
        RuntimeEventContext(
            channel="websocket",
            chat_id="chat-a",
            session_key="websocket:chat-a",
            metadata={"webui": True},
        ),
        RuntimeEventContext(
            channel="websocket",
            chat_id="chat-a",
            session_key="websocket:chat-a",
            metadata={"webui_turn_id": "turn-a"},
        ),
    ):
        await bus.publish(UserInputCommitted(context=context))

    bus.publish_outbound.assert_not_awaited()


@pytest.mark.asyncio
async def test_injection_committed_publishes_receipt_for_the_steer_turn(tmp_path) -> None:
    """A committed steer acknowledges its own turn and keeps the running turn."""
    bus = MessageBus()
    bus.publish_outbound = AsyncMock()
    coordinator = wth.WebuiTurnCoordinator(
        bus=bus,
        sessions=SessionManager(tmp_path),
        schedule_background=lambda coro: coro.close(),
    )
    coordinator.subscribe()

    await bus.publish(InjectionCommitted(
        context=RuntimeEventContext(
            channel="websocket",
            chat_id="chat-a",
            session_key="websocket:chat-a",
            metadata={"webui": True, "webui_turn_id": "turn-steer"},
        ),
    ))

    outbound = bus.publish_outbound.await_args.args[0]
    assert outbound.channel == "websocket"
    assert outbound.chat_id == "chat-a"
    assert isinstance(outbound.event, MessageAdmittedEvent)
    assert outbound.event.turn_id == "turn-steer"
    assert outbound.event.attempt_id == "turn-steer"
    assert outbound.event.session_key == "websocket:chat-a"
    assert outbound.event.session_incarnation
    assert outbound.event.starts_turn is False


@pytest.mark.asyncio
async def test_injection_committed_ignores_non_browser_and_unnamed_turns(tmp_path) -> None:
    """Only browser guidance with a turn identity produces a receipt."""
    bus = MessageBus()
    bus.publish_outbound = AsyncMock()
    coordinator = wth.WebuiTurnCoordinator(
        bus=bus,
        sessions=SessionManager(tmp_path),
        schedule_background=lambda coro: coro.close(),
    )
    coordinator.subscribe()

    for context in (
        RuntimeEventContext(
            channel="telegram",
            chat_id="chat-a",
            session_key="websocket:chat-a",
            metadata={"webui": True, "webui_turn_id": "turn-steer"},
        ),
        RuntimeEventContext(
            channel="websocket",
            chat_id="chat-a",
            session_key="websocket:chat-a",
            metadata={"webui": True},
        ),
    ):
        await bus.publish(InjectionCommitted(context=context))

    bus.publish_outbound.assert_not_awaited()


@pytest.mark.asyncio
async def test_fallback_model_ignores_non_websocket_requests() -> None:
    bus = MessageBus()
    bus.publish_outbound = AsyncMock()
    observer = wth.build_webui_fallback_model_observer(bus)

    with request_context(RequestContext(channel="telegram", chat_id="chat-model")):
        await observer("fallback")

    bus.publish_outbound.assert_not_awaited()


@pytest.mark.asyncio
async def test_reconnect_hydration_preserves_stopping_status(tmp_path) -> None:
    bus = MessageBus()
    bus.publish_outbound = AsyncMock()
    msg = InboundMessage(
        channel="websocket",
        sender_id="u",
        chat_id="chat-stop",
        content="hi",
        metadata={"webui_turn_id": "turn-stop"},
    )
    await wth.publish_turn_run_status(bus, msg, "running")
    projection = WebUISessionProjection(SessionManager(tmp_path))

    wth.mark_websocket_turn_stopping("chat-stop", True)
    stopping = projection.hydration_events("websocket:chat-stop", "chat-stop")
    goal_status = next(event for event in stopping if event["event"] == "goal_status")
    assert goal_status["status"] == "stopping"

    wth.mark_websocket_turn_stopping("chat-stop", False)
    resumed = projection.hydration_events("websocket:chat-stop", "chat-stop")
    goal_status = next(event for event in resumed if event["event"] == "goal_status")
    assert goal_status["status"] == "running"

    wth.clear_websocket_turns("chat-stop")
    assert wth.websocket_turn_stopping("chat-stop") is False
