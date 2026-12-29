"""Post-append WebUI admission receipts for the live turn owners."""

import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import quote

import pytest
from websockets.datastructures import Headers
from websockets.http11 import Request

from kohaku.agent.loop import AgentLoop, TurnContext, TurnKind
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.agent.turn import DeliveryTarget, TurnRequest
from kohaku.agent.turn_delivery import TurnDeliveryFactory
from kohaku.bus.events import InboundMessage, OutboundMessage
from kohaku.bus.outbound_events import MessageAdmittedEvent
from kohaku.bus.queue import MessageBus
from kohaku.bus.runtime_events import UserInputCommitted
from kohaku.channels.websocket.runtime import WebSocketChannel
from kohaku.channels.websocket.tests.test_websocket_channel import (
    _authenticate_local_webui_connection,
    _basic_handler,
    _sent_ws_payloads,
)
from kohaku.command.builtin import USER_SHELL_COMMAND
from kohaku.providers.base import LLMResponse
from kohaku.session.input_attempt import fingerprint
from kohaku.session.manager import SessionManager, SessionPolicy
from kohaku.session.webui_turns import WebuiTurnCoordinator
from tests.agent import test_migration_engine as engine_fixtures
from tests.agent.test_migration_engine import ScriptedProvider
from tests.agent.test_migration_source_engine import upgrade
from tests.session.test_execution_auto_recovery import add_unresolved_call, fence

engine_config = engine_fixtures.engine_config


async def test_unresolvable_filesystem_effect_refuses_the_next_browser_send_with_its_turn_id(
    engine_config, monkeypatch,
):
    monkeypatch.setattr("kohaku.agent.tools.sandbox.managed_bwrap_available", lambda: False)
    chat_id = "chat-recovery"
    key = f"websocket:{chat_id}"
    provider = ScriptedProvider([])
    loop = AgentLoop.from_config(engine_config, tool_registry=ToolRegistry(), provider=provider)
    backend = upgrade(loop, key)
    add_unresolved_call(backend, key, tool="write_file")
    snap = backend.source.load_source_snapshot(key)
    backend.source.append_source_events(
        key,
        snap.state,
        [
            {
                "role": "tool",
                "tool_call_id": "call-comfy",
                "name": "write_file",
                "content": "interrupted write",
                "_event_id": "ev-dirty-write",
                "_execution_id": "exec-comfy",
                "_run_id": "run-comfy",
                "_dispatched": True,
                "_outcome_status": "error",
            }
        ],
    )
    before = backend.source.load_source_snapshot(key).events
    channel = WebSocketChannel(
        {"enabled": True, "allowFrom": ["*"], "host": "127.0.0.1"},
        loop.bus,
        gateway=_basic_handler(
            loop.bus, session_manager=loop.sessions, workspace_path=engine_config.workspace_path,
        ),
    )
    conn = AsyncMock()
    _authenticate_local_webui_connection(channel, conn)
    channel._attach(conn, chat_id)
    try:
        await channel._dispatch_envelope(conn, "webui-client", {
            "type": "message", "chat_id": chat_id, "turn_id": "attempt-after-exec",
            "content": "Continue the preview.", "webui": True,
        })
        assert loop.bus.inbound_size == 1
        await loop._dispatch(await loop.bus.consume_inbound())
        while loop.bus.outbound_size:
            await channel.send(await loop.bus.consume_outbound())

        frames = _sent_ws_payloads(conn)
        assert [frame for frame in frames if frame["event"] == "error"] == [{
            "event": "error", "chat_id": chat_id, "turn_id": "attempt-after-exec",
            "detail": "not_admitted", "reason": "session_recovery_required",
        }]
        assert not any(frame["event"] == "message_admitted" for frame in frames)
        assert provider.calls == []
        assert backend.source.load_source_snapshot(key).events == before

        await channel._cleanup_connection(conn)
        reconnected = AsyncMock()
        _authenticate_local_webui_connection(channel, reconnected)
        await channel._dispatch_envelope(reconnected, "webui-client", {
            "type": "attach", "chat_id": chat_id,
        })
        channel.gateway.tokens.api_tokens["thread-reader"] = time.monotonic() + 30
        request = Request(
            f"/api/sessions/{quote(key, safe='')}/webui-thread",
            Headers([("Authorization", "Bearer thread-reader")]),
        )
        response = await channel.gateway.http.dispatch(reconnected, request)
        assert response.status_code == 200
        assert json.loads(response.body)["active_turn_id"] is None
        assert not any(
            frame["event"] == "goal_status" and frame.get("status") == "running"
            for frame in _sent_ws_payloads(reconnected)
        )
    finally:
        try:
            await channel.stop()
        finally:
            await loop.aclose()


async def test_interrupted_tool_call_settles_cleanly_on_explicit_browser_send(
    engine_config, monkeypatch,
):
    monkeypatch.setattr("kohaku.agent.tools.sandbox.managed_bwrap_available", lambda: False)
    chat_id = "chat-recovery-continue"
    key = f"websocket:{chat_id}"
    provider = ScriptedProvider([LLMResponse(content="Checked and continuing.")])
    loop = AgentLoop.from_config(engine_config, tool_registry=ToolRegistry(), provider=provider)
    backend = upgrade(loop, key)
    add_unresolved_call(backend, key, tool="mcp_comfy_generate_image")
    channel = WebSocketChannel(
        {"enabled": True, "allowFrom": ["*"], "host": "127.0.0.1"},
        loop.bus,
        gateway=_basic_handler(
            loop.bus, session_manager=loop.sessions, workspace_path=engine_config.workspace_path,
        ),
    )
    conn = AsyncMock()
    _authenticate_local_webui_connection(channel, conn)
    channel._attach(conn, chat_id)
    try:
        await channel._dispatch_envelope(conn, "webui-client", {
            "type": "message", "chat_id": chat_id, "turn_id": "attempt-continue-1",
            "content": "Continue from the rendered image.", "webui": True,
        })
        assert loop.bus.inbound_size == 1
        await loop._dispatch(await loop.bus.consume_inbound())
        while loop.bus.outbound_size:
            await channel.send(await loop.bus.consume_outbound())

        frames = _sent_ws_payloads(conn)
        assert [frame for frame in frames if frame["event"] == "error"] == []
        assert len(provider.calls) == 1
        reloaded = backend.source.load_source_snapshot(key)
        assert "execution_recovery_required" not in reloaded.header["metadata"]
        tool_events = [ev for ev in reloaded.events if ev.get("role") == "tool"]
        assert len(tool_events) == 1
        assert tool_events[0]["_outcome_status"] == "interrupted"
        assert reloaded.events[-1]["role"] == "assistant"
        assert reloaded.events[-1]["content"] == "Checked and continuing."
    finally:
        try:
            await channel.stop()
        finally:
            await loop.aclose()


async def test_interrupted_tool_call_settles_cleanly_on_negotiated_input_attempt_send(
    engine_config, monkeypatch,
):
    monkeypatch.setattr("kohaku.agent.tools.sandbox.managed_bwrap_available", lambda: False)
    chat_id = "chat-recovery-input-attempt"
    key = f"websocket:{chat_id}"
    provider = ScriptedProvider([LLMResponse(content="Settled and continuing.")])
    loop = AgentLoop.from_config(engine_config, tool_registry=ToolRegistry(), provider=provider)
    backend = upgrade(loop, key)
    add_unresolved_call(backend, key, tool="exec")
    fence(backend, key)
    snap = backend.source.load_source_snapshot(key)
    snap.header["metadata"]["last_settled_turn"] = {
        "schema_version": 1,
        "store_identity": snap.state.store_identity,
        "session_key": key,
        "incarnation": snap.state.incarnation,
        "generation": snap.state.generation,
        "turn_id": "turn-interrupted-1",
        "run_id": "run-interrupted-1",
        "source_revision": snap.state.revision,
        "event_count": len(snap.events),
        "settled_at": "2026-12-28T15:13:19.883400+00:00",
        "disposition": "interrupted",
    }
    backend.source._write(snap.header, snap.events)
    channel = WebSocketChannel(
        {"enabled": True, "allowFrom": ["*"], "host": "127.0.0.1"},
        loop.bus,
        gateway=_basic_handler(
            loop.bus, session_manager=loop.sessions, workspace_path=engine_config.workspace_path,
        ),
    )
    conn = AsyncMock()
    _authenticate_local_webui_connection(channel, conn)
    try:
        await channel._dispatch_envelope(conn, "webui-client", {
            "type": "attach", "chat_id": chat_id,
        })
        attached = next(
            frame for frame in _sent_ws_payloads(conn) if frame["event"] == "attached"
        )
        cap = attached["input_attempt_source"]
        text = "Continue after stopping the test."
        await channel._dispatch_envelope(conn, "webui-client", {
            "type": "message",
            "chat_id": chat_id,
            "turn_id": "attempt-continue-negotiated-1",
            "content": text,
            "webui": True,
            "request_settings_version": 1,
            "request_intent": "new",
            "input_attempt": {
                "version": 1,
                "source": cap["source"],
                "source_token": cap["source_token"],
                "fingerprint": fingerprint(text),
            },
        })
        assert loop.bus.inbound_size == 1
        await loop._dispatch(await loop.bus.consume_inbound())
        while loop.bus.outbound_size:
            await channel.send(await loop.bus.consume_outbound())

        frames = _sent_ws_payloads(conn)
        assert [frame for frame in frames if frame["event"] == "error"] == []
        recovered = [
            frame for frame in frames
            if frame["event"] == "recovery_state" and frame.get("status") == "recovered"
        ]
        assert len(recovered) == 1
        assert recovered[0]["recovery_id"] == "canonical:run-interrupted-1"
        assert len(provider.calls) == 1
        reloaded = backend.source.load_source_snapshot(key)
        assert "execution_recovery_required" not in reloaded.header["metadata"]
        tool_events = [ev for ev in reloaded.events if ev.get("role") == "tool"]
        assert len(tool_events) == 1
        assert tool_events[0]["name"] == "exec"
        assert tool_events[0]["_outcome_status"] == "interrupted"
        assert reloaded.events[-1]["role"] == "assistant"
        assert reloaded.events[-1]["content"] == "Settled and continuing."
    finally:
        try:
            await channel.stop()
        finally:
            await loop.aclose()


async def test_negotiated_input_attempt_retry_joins_without_settling_interrupted_turn(
    engine_config, monkeypatch,
):
    monkeypatch.setattr("kohaku.agent.tools.sandbox.managed_bwrap_available", lambda: False)
    chat_id = "chat-recovery-retry-join"
    key = f"websocket:{chat_id}"
    provider = ScriptedProvider([LLMResponse(content="Initial reply.")])
    loop = AgentLoop.from_config(engine_config, tool_registry=ToolRegistry(), provider=provider)
    backend = upgrade(loop, key)
    coordinator = WebuiTurnCoordinator(
        bus=loop.bus,
        sessions=loop.sessions,
        schedule_background=lambda coro: coro.close(),
    )
    disconnect = coordinator.subscribe()
    channel = WebSocketChannel(
        {"enabled": True, "allowFrom": ["*"], "host": "127.0.0.1"},
        loop.bus,
        gateway=_basic_handler(
            loop.bus, session_manager=loop.sessions, workspace_path=engine_config.workspace_path,
        ),
    )
    conn = AsyncMock()
    _authenticate_local_webui_connection(channel, conn)
    try:
        await channel._dispatch_envelope(conn, "webui-client", {
            "type": "attach", "chat_id": chat_id,
        })
        attached = next(
            frame for frame in _sent_ws_payloads(conn) if frame["event"] == "attached"
        )
        cap = attached["input_attempt_source"]
        text = "Run the first message."
        envelope = {
            "type": "message",
            "chat_id": chat_id,
            "turn_id": "attempt-retry-1",
            "content": text,
            "webui": True,
            "request_settings_version": 1,
            "request_intent": "new",
            "input_attempt": {
                "version": 1,
                "source": cap["source"],
                "source_token": cap["source_token"],
                "fingerprint": fingerprint(text),
            },
        }
        await channel._dispatch_envelope(conn, "webui-client", envelope)
        assert loop.bus.inbound_size == 1
        await loop._dispatch(await loop.bus.consume_inbound())
        while loop.bus.outbound_size:
            await channel.send(await loop.bus.consume_outbound())
        assert len(provider.calls) == 1
        provider.calls.clear()

        add_unresolved_call(backend, key, tool="exec")
        fence(backend, key)
        before_events = backend.source.load_source_snapshot(key).events

        await channel._dispatch_envelope(conn, "webui-client", envelope)
        assert loop.bus.inbound_size == 1
        await loop._dispatch(await loop.bus.consume_inbound())
        while loop.bus.outbound_size:
            await channel.send(await loop.bus.consume_outbound())

        frames = _sent_ws_payloads(conn)
        assert [frame for frame in frames if frame["event"] == "error"] == []
        assert provider.calls == []
        reloaded = backend.source.load_source_snapshot(key)
        assert reloaded.header["metadata"].get("execution_recovery_required") is True
        assert reloaded.events == before_events
    finally:
        disconnect()
        try:
            await channel.stop()
        finally:
            await loop.aclose()


@pytest.mark.parametrize("source_mode", [False, True], ids=["legacy", "source"])
@pytest.mark.parametrize("attachment_only", [False, True], ids=["text", "attachment-only"])
async def test_browser_receipt_follows_real_user_append_before_model(
    engine_config, source_mode: bool, attachment_only: bool,
):
    key = "websocket:receipt-source" if source_mode else "websocket:receipt-legacy"
    chat_id = key.split(":", 1)[1]

    class ObservingProvider(ScriptedProvider):
        admissions: list[bool]
        admissions_at_model: list[tuple[bool, ...]]

        async def chat(self, messages, tools=None, model=None, **kwargs):
            self.admissions_at_model.append(tuple(self.admissions))
            return await super().chat(messages, tools, model, **kwargs)

    provider = ObservingProvider([LLMResponse(content="done")])
    provider.admissions = []
    provider.admissions_at_model = []
    content = "" if attachment_only else "hello"
    media: list[str] = []
    if attachment_only:
        image_path = engine_config.workspace_path / "receipt-only.png"
        image_path.write_bytes(
            b"\x89PNG\r\n\x1a\n"
            b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89"
            b"\x00\x00\x00\nIDATx\x9cc\x00\x00\x00\x02\x00\x01"
            b"\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        media = [str(image_path)]
    loop = AgentLoop.from_config(engine_config, tool_registry=ToolRegistry(), provider=provider)
    if source_mode:
        source_backend = upgrade(loop, key)
    else:
        source_backend = None
    coordinator = WebuiTurnCoordinator(
        bus=loop.bus,
        sessions=loop.sessions,
        schedule_background=lambda coro: coro.close(),
    )
    handled_commits: list[UserInputCommitted] = []
    original_commit_handler = coordinator._handle_user_input_committed

    async def observe_commit(event: UserInputCommitted) -> None:
        handled_commits.append(event)
        await original_commit_handler(event)

    coordinator._handle_user_input_committed = observe_commit
    disconnect = coordinator.subscribe()

    original_publish_outbound = loop.bus.publish_outbound

    async def observe_outbound(message):
        if isinstance(message.event, MessageAdmittedEvent):
            if source_backend is None:
                session = loop.sessions.get_or_create(key)
                was_committed = any(
                    row.get("role") == "user" and row.get("content") == content
                    for row in session.messages
                )
            else:
                snapshot = source_backend.source.load_source_snapshot(key)
                was_committed = any(
                    row.get("role") == "user" and row.get("content") == content
                    for row in snapshot.events
                )
            provider.admissions.append(was_committed)
        await original_publish_outbound(message)

    loop.bus.publish_outbound = observe_outbound
    committed_events: list[UserInputCommitted] = []
    loop.bus.subscribe(committed_events.append, UserInputCommitted)
    try:
        result = await loop.execute_turn(TurnRequest(
            content=content,
            media=media,
            session_key=key,
            source="gateway",
            route=DeliveryTarget(channel="websocket", chat_id=chat_id),
            metadata={"webui": True, "webui_turn_id": "attempt-1"},
        ))

        assert result.content == "done"
        assert len(committed_events) == 1
        assert committed_events[0].context.channel == "websocket"
        assert committed_events[0].context.metadata.get("webui") is True
        assert committed_events[0].context.metadata["webui_turn_id"] == "attempt-1"
        assert len(handled_commits) == 1
        assert provider.admissions == [True]
        assert provider.admissions_at_model == [(True,)]
        assert loop.bus.outbound_size >= 1
    finally:
        disconnect()
        await loop.aclose()


@pytest.mark.parametrize("source_mode", [False, True], ids=["legacy", "source"])
async def test_shortcut_command_receipt_precedes_assistant_reply(
    engine_config, source_mode: bool,
):
    key = "websocket:command-source" if source_mode else "websocket:command-legacy"
    chat_id = key.split(":", 1)[1]
    provider = ScriptedProvider([])
    loop = AgentLoop.from_config(engine_config, tool_registry=ToolRegistry(), provider=provider)
    source_backend = upgrade(loop, key) if source_mode else None
    coordinator = WebuiTurnCoordinator(
        bus=loop.bus,
        sessions=loop.sessions,
        schedule_background=lambda coro: coro.close(),
    )
    handled_commits: list[UserInputCommitted] = []
    original_commit_handler = coordinator._handle_user_input_committed

    async def observe_commit(event: UserInputCommitted) -> None:
        handled_commits.append(event)
        await original_commit_handler(event)

    coordinator._handle_user_input_committed = observe_commit
    disconnect = coordinator.subscribe()
    observed_rows: list[list[str]] = []
    original_publish_outbound = loop.bus.publish_outbound

    async def observe_outbound(message):
        if isinstance(message.event, MessageAdmittedEvent):
            if source_backend is None:
                rows = loop.sessions.get_or_create(key).messages
            else:
                rows = source_backend.source.load_source_snapshot(key).events
            observed_rows.append([str(row.get("role")) for row in rows])
        await original_publish_outbound(message)

    loop.bus.publish_outbound = observe_outbound
    try:
        result = await loop.execute_turn(TurnRequest(
            content="/help",
            session_key=key,
            source="gateway",
            route=DeliveryTarget(channel="websocket", chat_id=chat_id),
            metadata={"webui": True, "webui_turn_id": "attempt-help"},
        ))

        assert result.stop_reason == "command"
        assert len(handled_commits) == 1
        assert observed_rows == [["user"]]
        assert not provider.calls
    finally:
        disconnect()
        await loop.aclose()


@pytest.mark.parametrize("source_mode", [False, True], ids=["legacy", "source"])
async def test_append_failure_does_not_publish_commit_receipt(
    engine_config, monkeypatch, source_mode: bool,
):
    key = "websocket:receipt-failure"
    provider = ScriptedProvider([LLMResponse(content="unreachable")])
    loop = AgentLoop.from_config(engine_config, tool_registry=ToolRegistry(), provider=provider)
    source_backend = upgrade(loop, key) if source_mode else None
    coordinator = WebuiTurnCoordinator(
        bus=loop.bus,
        sessions=loop.sessions,
        schedule_background=lambda coro: coro.close(),
    )
    handled_commits: list[UserInputCommitted] = []
    original_commit_handler = coordinator._handle_user_input_committed

    async def observe_commit(event: UserInputCommitted) -> None:
        handled_commits.append(event)
        await original_commit_handler(event)

    coordinator._handle_user_input_committed = observe_commit
    disconnect = coordinator.subscribe()
    seen: list[MessageAdmittedEvent] = []
    original_publish_outbound = loop.bus.publish_outbound

    async def observe_outbound(message):
        if isinstance(message.event, MessageAdmittedEvent):
            seen.append(message.event)
        await original_publish_outbound(message)

    loop.bus.publish_outbound = observe_outbound
    original_append = loop.sessions.save
    committed_events: list[UserInputCommitted] = []
    loop.bus.subscribe(committed_events.append, UserInputCommitted)

    def fail_save(session):
        if any(row.get("role") == "user" and row.get("content") == "hello" for row in session.messages):
            raise OSError("fixture append failure")
        original_append(session)

    if source_backend is None:
        monkeypatch.setattr(loop.sessions, "save", fail_save)
    else:
        source_type = type(source_backend.source)
        original_source_append = source_type.append_source_events

        def fail_source_append(store, source_key, expected, events, **kwargs):
            if any(
                event.get("role") == "user" and event.get("content") == "hello"
                for event in events
            ):
                raise OSError("fixture append failure")
            return original_source_append(store, source_key, expected, events, **kwargs)

        monkeypatch.setattr(source_type, "append_source_events", fail_source_append)
    try:
        result = await loop.execute_turn(TurnRequest(
                content="hello",
                session_key=key,
                source="gateway",
                route=DeliveryTarget(channel="websocket", chat_id="receipt-failure"),
                metadata={"webui": True, "webui_turn_id": "attempt-fail"},
        ))
        assert result.error == "fixture append failure"
        assert seen == []
        assert committed_events == []
        assert not handled_commits
        assert not provider.calls
    finally:
        disconnect()
        await loop.aclose()


async def test_source_shell_receipt_precedes_shell_dispatch(engine_config):
    key = "websocket:source-shell-receipt"
    chat_id = key.split(":", 1)[1]
    provider = ScriptedProvider([])
    loop = AgentLoop.from_config(engine_config, tool_registry=ToolRegistry(), provider=provider)
    source_backend = upgrade(loop, key)
    coordinator = WebuiTurnCoordinator(
        bus=loop.bus,
        sessions=loop.sessions,
        schedule_background=lambda coro: coro.close(),
    )
    disconnect = coordinator.subscribe()
    observed_rows: list[list[str]] = []
    original_publish_outbound = loop.bus.publish_outbound

    async def observe_outbound(message):
        if isinstance(message.event, MessageAdmittedEvent):
            rows = source_backend.source.load_source_snapshot(key).events
            observed_rows.append([str(row.get("role")) for row in rows])
        await original_publish_outbound(message)

    loop.bus.publish_outbound = observe_outbound

    async def shell_dispatch(_context):
        assert observed_rows == [["user"]]
        return OutboundMessage(channel="websocket", chat_id=chat_id, content="shell complete")

    loop.commands.dispatch = AsyncMock(side_effect=shell_dispatch)
    try:
        result = await loop.execute_turn(TurnRequest(
            content=f"{USER_SHELL_COMMAND} echo harmless",
            session_key=key,
            source="gateway",
            route=DeliveryTarget(channel="websocket", chat_id=chat_id),
            metadata={"webui": True, "webui_turn_id": "attempt-shell"},
        ))

        assert result.stop_reason == "command"
        assert observed_rows == [["user"]]
        loop.commands.dispatch.assert_awaited_once()
        assert [row["role"] for row in source_backend.source.load_source_snapshot(key).events] == [
            "user", "assistant",
        ]
        assert not provider.calls
    finally:
        disconnect()
        await loop.aclose()


async def test_temporary_session_receives_receipt_after_lifetime_append(engine_config):
    key = "websocket:temporary-receipt"
    chat_id = key.split(":", 1)[1]
    provider = ScriptedProvider([LLMResponse(content="done")])
    loop = AgentLoop.from_config(engine_config, tool_registry=ToolRegistry(), provider=provider)
    session = loop.sessions.get_or_create(key)
    session.policy = SessionPolicy(persist=False)
    coordinator = WebuiTurnCoordinator(
        bus=loop.bus,
        sessions=loop.sessions,
        schedule_background=lambda coro: coro.close(),
    )
    disconnect = coordinator.subscribe()
    admission_state: list[bool] = []
    original_publish_outbound = loop.bus.publish_outbound

    async def observe_outbound(message):
        if isinstance(message.event, MessageAdmittedEvent):
            admission_state.append(any(
                row.get("role") == "user" and row.get("content") == "temporary input"
                for row in session.messages
            ))
        await original_publish_outbound(message)

    loop.bus.publish_outbound = observe_outbound
    try:
        result = await loop.execute_turn(TurnRequest(
            content="temporary input",
            session_key=key,
            source="gateway",
            route=DeliveryTarget(channel="websocket", chat_id=chat_id),
            metadata={"webui": True, "webui_turn_id": "attempt-temporary"},
        ))

        assert result.content == "done"
        assert admission_state == [True]
        assert session.policy.persist is False
    finally:
        disconnect()
        await loop.aclose()


@pytest.mark.parametrize(
    ("source_mode", "command", "expect_receipt"),
    [
        (False, "/new", False),
        (False, "/compact", False),
        (True, "/new", False),
        (True, "/compact", True),
    ],
    ids=["legacy-new", "legacy-compact", "source-new", "source-compact"],
)
async def test_new_and_compact_ack_only_an_input_their_owner_appends(
    engine_config, source_mode: bool, command: str, expect_receipt: bool,
):
    key = "websocket:new-compact-source" if source_mode else "websocket:new-compact-legacy"
    chat_id = key.split(":", 1)[1]
    provider = ScriptedProvider([])
    loop = AgentLoop.from_config(engine_config, tool_registry=ToolRegistry(), provider=provider)
    source_backend = upgrade(loop, key) if source_mode else None
    coordinator = WebuiTurnCoordinator(
        bus=loop.bus,
        sessions=loop.sessions,
        schedule_background=lambda coro: coro.close(),
    )
    disconnect = coordinator.subscribe()
    receipts: list[MessageAdmittedEvent] = []
    original_publish_outbound = loop.bus.publish_outbound

    async def observe_outbound(message):
        if isinstance(message.event, MessageAdmittedEvent):
            receipts.append(message.event)
        await original_publish_outbound(message)

    loop.bus.publish_outbound = observe_outbound
    if not source_mode:
        loop.commands.dispatch = AsyncMock(return_value=OutboundMessage(
            channel="websocket", chat_id=chat_id, content="command result",
        ))
    try:
        result = await loop.execute_turn(TurnRequest(
            content=command,
            session_key=key,
            source="gateway",
            route=DeliveryTarget(channel="websocket", chat_id=chat_id),
            metadata={"webui": True, "webui_turn_id": "attempt-command"},
        ))

        assert result.stop_reason == "command"
        assert len(receipts) == int(expect_receipt)
        if source_mode:
            rows = source_backend.source.load_source_snapshot(key).events
            assert [row["role"] for row in rows] == (
                ["user"] if command == "/compact" else []
            )
        else:
            rows = loop.sessions.get_or_create(key).messages
            assert not any(row.get("role") == "user" for row in rows)
        assert not provider.calls
    finally:
        disconnect()
        await loop.aclose()


async def test_false_legacy_input_append_result_does_not_publish_receipt(tmp_path):
    key = "websocket:empty-input"
    bus = MessageBus()
    seen: list[UserInputCommitted] = []
    bus.subscribe(seen.append, UserInputCommitted)
    session_manager = SessionManager(tmp_path / "sessions")
    session = session_manager.get_or_create(key)
    loop = object.__new__(AgentLoop)
    loop.sessions = session_manager
    loop._request_context_for_turn = lambda _ctx: None
    loop._resolve_runtime_context_for_turn = AsyncMock(return_value=[])
    delivery = TurnDeliveryFactory(bus).create(
        InboundMessage(
            sender_id="user",
            channel="websocket",
            chat_id="empty-input",
            content="",
            metadata={"webui": True, "webui_turn_id": "attempt-empty"},
        ),
        key,
    )
    ctx = TurnContext(
        msg=delivery.input_message,
        session_key=key,
        turn_id="run-empty",
        runtime=SimpleNamespace(),
        kind=TurnKind.USER,
        delivery=delivery,
        session=session,
    )

    await loop._build_turn(ctx)

    assert ctx.input_persisted_early is False
    assert seen == []
    assert session.messages == []


@pytest.mark.parametrize("source_mode", [False, True], ids=["legacy", "source"])
async def test_runtime_context_failure_precedes_any_input_commit(
    engine_config, source_mode: bool,
):
    key = "websocket:context-failure-source" if source_mode else "websocket:context-failure-legacy"
    chat_id = key.split(":", 1)[1]
    provider = ScriptedProvider([LLMResponse(content="unreachable")])
    loop = AgentLoop.from_config(engine_config, tool_registry=ToolRegistry(), provider=provider)
    source_backend = upgrade(loop, key) if source_mode else None
    coordinator = WebuiTurnCoordinator(
        bus=loop.bus,
        sessions=loop.sessions,
        schedule_background=lambda coro: coro.close(),
    )
    disconnect = coordinator.subscribe()
    committed: list[UserInputCommitted] = []
    receipts: list[MessageAdmittedEvent] = []
    loop.bus.subscribe(committed.append, UserInputCommitted)
    original_publish_outbound = loop.bus.publish_outbound

    async def observe_outbound(message):
        if isinstance(message.event, MessageAdmittedEvent):
            receipts.append(message.event)
        await original_publish_outbound(message)

    loop.bus.publish_outbound = observe_outbound
    loop._resolve_runtime_context_for_turn = AsyncMock(
        side_effect=RuntimeError("fixture context failure"),
    )
    try:
        result = await loop.execute_turn(TurnRequest(
            content="hello",
            session_key=key,
            source="gateway",
            route=DeliveryTarget(channel="websocket", chat_id=chat_id),
            metadata={"webui": True, "webui_turn_id": "attempt-context-failure"},
        ))

        assert result.error == "fixture context failure"
        assert committed == []
        assert receipts == []
        if source_backend is None:
            assert not any(
                row.get("role") == "user" and row.get("content") == "hello"
                for row in loop.sessions.get_or_create(key).messages
            )
        else:
            assert not source_backend.source.load_source_snapshot(key).events
        assert not provider.calls
    finally:
        disconnect()
        await loop.aclose()
