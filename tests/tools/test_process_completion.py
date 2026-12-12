"""A process wakes the same assistant once; uncertain work never replays."""

import asyncio
import json
import re
import sqlite3
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from kohaku.agent.tools import exec_session
from kohaku.agent.tools.context import RequestContext, request_context
from kohaku.agent.tools.exec_session import ExecCompletion, ExecSessionManager
from kohaku.agent.tools.shell import ExecTool
from kohaku.bus.events import OutboundMessage
from kohaku.process_completion import ProcessCompletionRuntime
from kohaku.security.workspace_access import build_workspace_scope
from kohaku.session.manager import SessionManager
from tests.tools.test_exec_session_tools import _python_command


class Assistant:
    def __init__(self, workspace):
        self.sessions = SessionManager(workspace)
        session = self.sessions.get_or_create("telegram:42")
        session.add_message("user", "Run project A's check")
        self.sessions.save(session, fsync=True)
        self.messages = []
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.release.set()

    async def submit_local_trigger_turn(self, msg):
        self.messages.append(msg)
        self.entered.set()
        await self.release.wait()
        return OutboundMessage(channel=msg.channel, chat_id=msg.chat_id, content="continued")


def setup(tmp_path, *, observer=None, idle_timeout=1800):
    project = tmp_path / "project-a"
    project.mkdir()
    assistant = Assistant(tmp_path / "agent")
    source = assistant.sessions._jsonl_store.source
    session = assistant.sessions.get_cached("telegram:42")
    snapshot = source.upgrade_source_session(session.key, expected_revision=session.revision,
        expected_generation=session.generation, expected_incarnation=session.incarnation)
    runtime = ProcessCompletionRuntime(tmp_path / "runtime", assistant, observer=observer)
    runtime.start()
    manager = ExecSessionManager(observer=observer, idle_timeout=idle_timeout)
    manager.install_completion_sink(runtime)
    tool = ExecTool(working_dir=str(project), timeout=3, session_manager=manager)
    origin = RequestContext(channel="telegram", chat_id="42", session_key="telegram:42",
                            original_user_text="Run project A's check", turn_id="source-turn-a",
                            metadata={"message_thread_id": 7}, workspace=project,
                            workspace_scope=build_workspace_scope(project, "restricted"),
                            source_state=snapshot.state)
    return project, assistant, runtime, manager, tool, origin


async def settled(runtime, identity, state):
    async with asyncio.timeout(5):
        while runtime.get(identity).state != state:
            await asyncio.sleep(0.01)


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_code", [0, 7])
async def test_process_exit_continues_original_owner_route_and_project_once(tmp_path, exit_code):
    project, assistant, runtime, manager, tool, origin = setup(tmp_path)
    script = "from pathlib import Path; import time,sys; "
    script += "\nwhile not Path('release').exists(): time.sleep(.01)\n"
    script += f"print('finished A'); sys.exit({exit_code})"
    try:
        with request_context(origin):
            initial = await tool.execute(command=_python_command(script), notify_on_exit=True, yield_time_ms=0)
        identity = re.search(r"session_id: ([a-f0-9]+)", initial).group(1)
        assert not assistant.messages
        (project / "release").touch()
        await settled(runtime, identity, "done")
        record = runtime.get(identity)
        assert record.exit_code == exit_code and "finished A" in record.output
        message = assistant.messages[0]
        assert message.session_key == origin.session_key
        assert message.channel == "telegram" and message.chat_id == "42"
        assert message.metadata["message_thread_id"] == 7
        assert message.workspace_scope.project_path == project
        assert "source-turn-a" in message.content and str(project) in message.content
        assert '"source_state"' not in message.content
        runtime.finished(identity, ExecCompletion("duplicate", exit_code))
        await asyncio.sleep(0)
        assert len(assistant.messages) == 1
        assert runtime.result(identity, "another-owner") is None
    finally:
        await manager.close_all()
        await runtime.aclose()


@pytest.mark.asyncio
async def test_completion_waits_for_assistant_and_interruption_is_not_replayed(tmp_path):
    _project, assistant, runtime, manager, _tool, origin = setup(tmp_path)
    assistant.release.clear()
    runtime.started("manual-job", "a command", str(origin.workspace), origin)
    runtime.finished("manual-job", ExecCompletion("result", 0))
    await asyncio.wait_for(assistant.entered.wait(), 2)
    assert runtime.get("manual-job").state == "dispatching"
    await runtime.aclose()
    assert runtime.get("manual-job").state == "unknown"
    reopened = ProcessCompletionRuntime(tmp_path / "runtime", assistant)
    reopened.start()
    await asyncio.sleep(0)
    assert len(assistant.messages) == 1
    assert reopened.get("manual-job").state == "unknown"
    await reopened.aclose()
    await manager.close_all()


@pytest.mark.asyncio
async def test_restart_preserves_unsubmitted_completion_and_marks_process_survival_unknown(tmp_path):
    _project, assistant, runtime, manager, _tool, origin = setup(tmp_path)
    runtime.started("finished", "a command", str(origin.workspace), origin)
    runtime.finished("finished", ExecCompletion("finished before restart", 0))
    runtime.started("interrupted", "another command", str(origin.workspace), origin)
    await runtime.aclose()  # ready task has not entered the assistant
    reopened = ProcessCompletionRuntime(tmp_path / "runtime", assistant)
    reopened.start()
    await settled(reopened, "finished", "done")
    assert reopened.get("interrupted").state == "unknown"
    assert reopened.result("interrupted", origin.session_key, source_state=origin.source_state).state == "unknown"
    assert len(assistant.messages) == 1
    await reopened.aclose()
    await manager.close_all()


@pytest.mark.asyncio
async def test_cancelled_process_does_not_wake_another_turn(tmp_path):
    _project, assistant, runtime, manager, tool, origin = setup(tmp_path)
    try:
        with request_context(origin):
            initial = await tool.execute(command=_python_command("import time; time.sleep(30)"),
                                         notify_on_exit=True, yield_time_ms=0)
        identity = re.search(r"session_id: ([a-f0-9]+)", initial).group(1)
        assert await manager.terminate_by_owner(origin.session_key) == 1
        await settled(runtime, identity, "cancelled")
        assert not assistant.messages
    finally:
        await manager.close_all()
        await runtime.aclose()


@pytest.mark.asyncio
async def test_monitored_shell_survives_idle_and_foreground_deadlines_and_can_be_stopped(tmp_path, monkeypatch):
    observed = []
    clock = SimpleNamespace(offset=0)
    monkeypatch.setattr(exec_session, "time", SimpleNamespace(
        monotonic=lambda: time.monotonic() + clock.offset, time=time.time,
    ))
    observer = SimpleNamespace(notify=observed.append)
    project, assistant, runtime, manager, tool, origin = setup(
        tmp_path, observer=observer, idle_timeout=30,
    )
    command = _python_command(
        "from pathlib import Path; import time\n"
        "while not Path('release').exists(): time.sleep(.01)\n"
        "print('finished')"
    )
    try:
        with request_context(origin):
            first = await tool.execute(command=command, notify_on_exit=True, yield_time_ms=0, summary="Wait for release")
            second = await tool.execute(command=command, notify_on_exit=True, yield_time_ms=0)
        first_id, second_id = (re.search(r"session_id: ([a-f0-9]+)", result).group(1) for result in (first, second))
        clock.offset = 601
        active = await manager.list(owner_session_key=origin.session_key)
        assert len(active) == 2
        assert all(shell.remaining_s > 0 for shell in active)
        stopped = await manager.terminate_owned(origin.session_key, first_id)
        assert (stopped.state, stopped.continuation_state, stopped.continuation_reason) == (
            "terminated", "cancelled", "user_terminated",
        )
        assert [(item.process_id, item.state) for item in await manager.list_snapshots(origin.session_key)] == [
            (second_id, "running"),
        ]
        (project / "release").touch()
        await settled(runtime, second_id, "done")
        assert len(assistant.messages) == 1
        rows = await runtime.alist_for_session(origin.session_key)
        assert {row.id: (row.summary, row.state) for row in rows} == {
            first_id: ("Wait for release", "cancelled"), second_id: (None, "done"),
        }
        assert await runtime.alist_for_session("telegram:another") == []
        assert [(row.state, row.continuation_state) for row in observed if row.process_id == first_id] == [
            ("running", "waiting"), ("terminated", "waiting"), ("terminated", "cancelled"),
        ]
        assert [(row.state, row.continuation_state) for row in observed if row.process_id == second_id] == [
            ("running", "waiting"), ("exited", "waiting"), ("exited", "ready"),
            ("exited", "dispatching"), ("exited", "done"),
        ]
    finally:
        await manager.close_all()
        await runtime.aclose()


@pytest.mark.asyncio
async def test_inline_completion_has_no_second_model_turn_and_temporary_work_is_rejected(tmp_path):
    _project, assistant, runtime, manager, tool, origin = setup(tmp_path)
    try:
        with request_context(origin):
            initial = await tool.execute(command="echo done", notify_on_exit=True, yield_time_ms=1000)
        assert "Exit code: 0" in initial and not assistant.messages
        with request_context(replace(origin, persistent_session=False)):
            refused = await tool.execute(command="echo should-not-run", notify_on_exit=True)
        assert refused.is_error and "temporary" in refused
    finally:
        await manager.close_all()
        await runtime.aclose()


@pytest.mark.asyncio
async def test_no_process_is_started_without_completion_owner(tmp_path):
    tool = ExecTool(working_dir=str(tmp_path), session_manager=ExecSessionManager())
    refused = await tool.execute(command="echo should-not-run", notify_on_exit=True)
    assert refused.is_error and "enabled gateway" in refused


@pytest.mark.asyncio
async def test_originless_start_refuses_before_creating_a_record(tmp_path):
    _project, _assistant, runtime, manager, _tool, origin = setup(tmp_path)
    try:
        with pytest.raises(ValueError, match="source"):
            runtime.started("originless", "command", str(origin.workspace), replace(origin, source_state=None))
        assert not runtime.records()
    finally:
        await runtime.aclose()
        await manager.close_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["waiting", "ready"])
async def test_old_json_without_origin_is_inspectable_and_not_replayed(tmp_path, state):
    _project, assistant, runtime, manager, _tool, origin = setup(tmp_path)
    runtime.started("old", "command", str(origin.workspace), origin)
    await runtime.aclose()
    with sqlite3.connect(runtime.path) as db:
        data = json.loads(db.execute("SELECT data FROM processes WHERE id='old'").fetchone()[0])
        data.pop("source_state", None)
        data.pop("summary", None)
        data["state"] = state
        # The bytes deliberately differ from Pydantic's default serialization.
        db.execute("UPDATE processes SET data=? WHERE id='old'", (json.dumps(data, indent=2),))
    reopened = ProcessCompletionRuntime(tmp_path / "runtime", assistant)
    try:
        reopened.start()
        await settled(reopened, "old", "unknown" if state == "waiting" else "cancelled")
        assert (await reopened.alist_for_session(origin.session_key))[0].summary is None
        assert reopened.result("old", origin.session_key, source_state=origin.source_state) is None
        assert not assistant.messages
    finally:
        await reopened.aclose()
        await manager.close_all()


@pytest.mark.asyncio
async def test_reused_session_key_cannot_receive_completion_or_read_retained_result(tmp_path):
    _project, assistant, runtime, manager, _tool, origin = setup(tmp_path)
    try:
        runtime.started("stale", "command", str(origin.workspace), origin)
        assistant.sessions.reset_session(origin.session_key)
        runtime.finished("stale", ExecCompletion("private old result", 0))
        await settled(runtime, "stale", "cancelled")
        assert runtime.get("stale").reason == "source_changed"
        current = assistant.sessions.read_existing_canonical_source(origin.session_key)[1].state
        assert runtime.result("stale", origin.session_key, source_state=current) is None
        assert not assistant.messages
    finally:
        await runtime.aclose()
        await manager.close_all()


@pytest.mark.asyncio
async def test_websocket_process_continuation_is_stoppable_and_steerable(tmp_path):
    from unittest.mock import MagicMock

    from kohaku.agent.loop import AgentLoop
    from kohaku.agent.run_control import RunStopTarget
    from kohaku.bus.queue import MessageBus
    from kohaku.providers.base import LLMResponse, ToolCallRequest
    from kohaku.session.webui_turns import (
        WebuiTurnCoordinator,
        WebuiTurnRoutePolicy,
        clear_websocket_turns,
    )

    project = tmp_path / "project-ws"
    project.mkdir()
    chat_id = "chat-proc-ctrl"
    session_key = f"websocket:{chat_id}"
    bus = MessageBus()
    entered_steer = asyncio.Event()
    release_steer = asyncio.Event()
    entered_stop = asyncio.Event()
    release_stop = asyncio.Event()
    seen_user_texts: list[str] = []
    phase = {"name": "steer"}
    steer_calls = {"n": 0}

    provider = MagicMock()
    provider.get_default_model.return_value = "test-model"

    async def chat_with_retry(*, messages, **kwargs):
        if phase["name"] == "steer":
            steer_calls["n"] += 1
            if steer_calls["n"] == 1:
                entered_steer.set()
                await release_steer.wait()
                return LLMResponse(
                    content="",
                    tool_calls=[ToolCallRequest(id="tc-1", name="noop_tool", arguments={})],
                    usage=None,
                )
            for msg in messages:
                if msg.get("role") == "user" and isinstance(msg.get("content"), str):
                    seen_user_texts.append(msg["content"])
            return LLMResponse(content="steered reply", tool_calls=[], usage=None)
        entered_stop.set()
        await release_stop.wait()
        return LLMResponse(content="should not complete", tool_calls=[], usage=None)

    provider.chat_with_retry = chat_with_retry
    provider.chat_stream_with_retry = chat_with_retry
    loop = AgentLoop(bus=bus, provider=provider, workspace=tmp_path / "agent", model="test-model")
    loop.turn_delivery_factory.route_policy = WebuiTurnRoutePolicy(loop.sessions)
    webui_coordinator = WebuiTurnCoordinator(
        bus=bus,
        sessions=loop.sessions,
        schedule_background=lambda coro: asyncio.create_task(coro),
    )
    disconnect_webui = webui_coordinator.subscribe()

    from kohaku.agent.tools.base import Tool

    class _NoopTool(Tool):
        name = "noop_tool"
        description = "noop"
        parameters = {"type": "object", "properties": {}}

        async def execute(self, **_kwargs):
            return "ok"

    loop.tools.register(_NoopTool())

    session = loop.sessions.get_or_create(session_key)
    session.metadata["webui"] = True
    session.add_message("user", "Start background check")
    loop.sessions.save(session, fsync=True)
    source = loop.sessions._jsonl_store.source
    snapshot = source.upgrade_source_session(
        session.key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    runtime = ProcessCompletionRuntime(tmp_path / "runtime", loop)
    runtime.start()
    loop.install_process_completion_sink(runtime)
    origin = RequestContext(
        channel="websocket",
        chat_id=chat_id,
        session_key=session_key,
        original_user_text="Start background check",
        turn_id="origin-turn-1",
        metadata={"live_turn_controls": True, "webui": True, "_wants_stream": True},
        workspace=project,
        workspace_scope=build_workspace_scope(project, "restricted", source_channel="websocket"),
        source_state=snapshot.state,
    )

    run_task = asyncio.create_task(loop.run())
    try:
        # 1) Steer a running WebSocket process continuation turn.
        runtime.started("proc-steer", "echo ok", str(project), origin, summary="Check release")
        runtime.finished("proc-steer", ExecCompletion("ok", 0))
        await asyncio.wait_for(entered_steer.wait(), timeout=5)

        state = loop.run_state_for_key(session_key)
        assert state is not None
        assert state["can_stop"] is True
        assert state["can_steer"] is True
        assert isinstance(state["turn_id"], str) and state["turn_id"].startswith("process:proc-steer:")

        target = RunStopTarget(
            chat_id=chat_id,
            source_incarnation=str(state["source_incarnation"]),
            turn_id=str(state["turn_id"]),
            run_id=str(state["run_id"]),
        )
        assert await loop.steer_run_target(target, "Pivot to checking logs instead") is True
        release_steer.set()
        await settled(runtime, "proc-steer", "done")
        assert any("Pivot to checking logs instead" in text for text in seen_user_texts)

        # 2) Stop a running WebSocket process continuation turn.
        phase["name"] = "stop"
        current_source = loop.sessions.read_existing_canonical_source(session_key)[1].state
        origin_stop = replace(origin, source_state=current_source)
        runtime.started("proc-stop", "echo ok", str(project), origin_stop, summary="Long job")
        runtime.finished("proc-stop", ExecCompletion("done", 0))
        await asyncio.wait_for(entered_stop.wait(), timeout=5)

        stop_state = loop.run_state_for_key(session_key)
        assert stop_state is not None
        assert stop_state["can_stop"] is True
        assert stop_state["can_steer"] is True
        stop_target = RunStopTarget(
            chat_id=chat_id,
            source_incarnation=str(stop_state["source_incarnation"]),
            turn_id=str(stop_state["turn_id"]),
            run_id=str(stop_state["run_id"]),
        )
        assert await loop.stop_run_target(stop_target) is True
        await settled(runtime, "proc-stop", "cancelled")
        assert runtime.get("proc-stop").reason == "owner_cancelled"
    finally:
        release_steer.set()
        release_stop.set()
        disconnect_webui()
        loop.stop()
        run_task.cancel()
        await asyncio.gather(run_task, return_exceptions=True)
        await runtime.aclose()
        clear_websocket_turns(chat_id)


@pytest.mark.asyncio
async def test_stop_cancels_deferred_process_continuation_instead_of_auto_resuming(tmp_path):
    from unittest.mock import MagicMock

    from kohaku.agent.loop import AgentLoop
    from kohaku.agent.run_control import RunStopTarget
    from kohaku.bus.events import InboundMessage
    from kohaku.bus.queue import MessageBus
    from kohaku.providers.base import LLMResponse
    from kohaku.session.webui_turns import (
        WebuiTurnCoordinator,
        WebuiTurnRoutePolicy,
        clear_websocket_turns,
        register_queued_websocket_turn_if_idle,
    )
    from kohaku.webui.metadata import (
        WEBSOCKET_TURN_OWNER_METADATA_KEY,
        WEBUI_TURN_METADATA_KEY,
    )

    project = tmp_path / "project-defer"
    project.mkdir()
    chat_id = "chat-stop-deferred"
    session_key = f"websocket:{chat_id}"
    bus = MessageBus()
    user_turn_entered = asyncio.Event()
    user_turn_release = asyncio.Event()
    provider_calls = 0

    provider = MagicMock()
    provider.get_default_model.return_value = "test-model"

    async def chat_with_retry(*, messages, **kwargs):
        nonlocal provider_calls
        provider_calls += 1
        user_turn_entered.set()
        await user_turn_release.wait()
        return LLMResponse(content="finished", tool_calls=[], usage=None)

    provider.chat_with_retry = chat_with_retry
    provider.chat_stream_with_retry = chat_with_retry
    loop = AgentLoop(bus=bus, provider=provider, workspace=tmp_path / "agent", model="test-model")
    loop.turn_delivery_factory.route_policy = WebuiTurnRoutePolicy(loop.sessions)
    webui_coordinator = WebuiTurnCoordinator(
        bus=bus,
        sessions=loop.sessions,
        schedule_background=lambda coro: asyncio.create_task(coro),
    )
    disconnect_webui = webui_coordinator.subscribe()

    session = loop.sessions.get_or_create(session_key)
    session.metadata["webui"] = True
    session.add_message("user", "Initial setup")
    loop.sessions.save(session, fsync=True)
    source = loop.sessions._jsonl_store.source
    snapshot = source.upgrade_source_session(
        session.key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    runtime = ProcessCompletionRuntime(tmp_path / "runtime", loop)
    runtime.start()
    loop.install_process_completion_sink(runtime)
    origin = RequestContext(
        channel="websocket",
        chat_id=chat_id,
        session_key=session_key,
        original_user_text="Initial setup",
        turn_id="origin-turn-1",
        metadata={"live_turn_controls": True, "webui": True, "_wants_stream": True},
        workspace=project,
        workspace_scope=build_workspace_scope(project, "restricted", source_channel="websocket"),
        source_state=snapshot.state,
    )

    run_task = asyncio.create_task(loop.run())
    try:
        owner = register_queued_websocket_turn_if_idle(chat_id, "user-turn-1")
        await bus.publish_inbound(InboundMessage(
            channel="websocket",
            sender_id="webui",
            chat_id=chat_id,
            content="Run long foreground turn",
            metadata={
                "webui": True,
                "_wants_stream": True,
                "live_turn_controls": True,
                WEBUI_TURN_METADATA_KEY: "user-turn-1",
                WEBSOCKET_TURN_OWNER_METADATA_KEY: owner,
            },
        ))
        await asyncio.wait_for(user_turn_entered.wait(), timeout=5)

        # Background process completes while the foreground turn is active -> deferred.
        runtime.started("proc-deferred", "echo done", str(project), origin, summary="Strata download")
        runtime.finished("proc-deferred", ExecCompletion("downloaded", 0))
        async with asyncio.timeout(5):
            while not loop._deferred_automation_turns.get(session_key):
                await asyncio.sleep(0.01)

        state = loop.run_state_for_key(session_key)
        assert state is not None and state["can_stop"] is True
        target = RunStopTarget(
            chat_id=chat_id,
            source_incarnation=str(state["source_incarnation"]),
            turn_id=str(state["turn_id"]),
            run_id=str(state["run_id"]),
        )
        assert await loop.stop_run_target(target) is True

        await settled(runtime, "proc-deferred", "cancelled")
        assert runtime.get("proc-deferred").reason == "owner_cancelled"
        # Wait briefly to ensure no second turn auto-launches after Stop.
        await asyncio.sleep(0.1)
        assert provider_calls == 1
        assert loop.run_state_for_key(session_key) is None
    finally:
        user_turn_release.set()
        disconnect_webui()
        loop.stop()
        run_task.cancel()
        await asyncio.gather(run_task, return_exceptions=True)
        await runtime.aclose()
        clear_websocket_turns(chat_id)


@pytest.mark.asyncio
async def test_foreground_exec_session_until_exit_consumes_notified_process_without_duplicate_wakeup(tmp_path):
    from kohaku.agent.tools.exec_session import ExecSessionTool

    project, assistant, runtime, manager, tool, origin = setup(tmp_path)
    session_tool = ExecSessionTool(manager=manager)
    script = (
        "from pathlib import Path; import time\n"
        "while not Path('release').exists(): time.sleep(0.01)\n"
        "print('fg-consumed')"
    )
    try:
        with request_context(origin):
            initial = await tool.execute(
                command=_python_command(script),
                notify_on_exit=True,
                yield_time_ms=0,
                summary="Foreground awaited job",
            )
            identity = re.search(r"session_id: ([a-f0-9]+)", initial).group(1)
            poll_task = asyncio.create_task(
                session_tool.execute(session_id=identity, until_exit=True, timeout_ms=5000)
            )
            await asyncio.sleep(0.05)
            (project / "release").touch()
            polled = await poll_task

        assert "fg-consumed" in polled
        assert "Exit code: 0" in polled
        await settled(runtime, identity, "done")
        record = runtime.get(identity)
        assert record.reason == "consumed_by_foreground"
        await asyncio.sleep(0.05)
        assert assistant.messages == []
    finally:
        await manager.close_all()
        await runtime.aclose()


@pytest.mark.asyncio
async def test_inline_completed_exec_emits_no_observer_events_and_is_hidden_from_session_processes(tmp_path):
    from kohaku.webui.session_processes import SessionProcesses

    observed = []
    observer = SimpleNamespace(notify=observed.append)
    _project, assistant, runtime, manager, tool, origin = setup(tmp_path, observer=observer)
    try:
        with request_context(origin):
            initial = await tool.execute(
                command="echo fast-inline",
                notify_on_exit=True,
                yield_time_ms=5000,
                summary="Should stay inline",
            )
        assert "fast-inline" in initial
        assert "Exit code: 0" in initial
        assert "session_id:" not in initial
        assert observed == []
        assert assistant.messages == []
        records = await runtime.alist_for_session(origin.session_key)
        assert len(records) == 1
        assert records[0].state == "done"
        assert records[0].reason == "returned_to_foreground"
        session_processes = SessionProcesses(manager)
        session_processes.completions = runtime
        processes = await session_processes.list(origin.session_key)
        assert processes == []
    finally:
        await manager.close_all()
        await runtime.aclose()


@pytest.mark.asyncio
async def test_busy_same_scope_turn_injects_process_completion_in_turn_without_second_turn(tmp_path):
    from unittest.mock import MagicMock

    from kohaku.agent.loop import AgentLoop
    from kohaku.bus.events import InboundMessage
    from kohaku.bus.queue import MessageBus
    from kohaku.providers.base import LLMResponse
    from kohaku.session.webui_turns import (
        WebuiTurnCoordinator,
        WebuiTurnRoutePolicy,
        clear_websocket_turns,
        register_queued_websocket_turn_if_idle,
    )
    from kohaku.webui.metadata import (
        WEBSOCKET_TURN_OWNER_METADATA_KEY,
        WEBUI_TURN_METADATA_KEY,
    )

    project = tmp_path / "agent"
    project.mkdir()
    chat_id = "chat-in-turn-inject"
    session_key = f"websocket:{chat_id}"
    bus = MessageBus()
    first_call_entered = asyncio.Event()
    first_call_release = asyncio.Event()
    seen_messages: list[list[dict[str, object]]] = []

    provider = MagicMock()
    provider.get_default_model.return_value = "test-model"

    async def chat_with_retry(*, messages, **kwargs):
        seen_messages.append(list(messages))
        if len(seen_messages) == 1:
            first_call_entered.set()
            await first_call_release.wait()
            return LLMResponse(content="initial reply", tool_calls=[], usage=None)
        return LLMResponse(content="saw process completion", tool_calls=[], usage=None)

    provider.chat_with_retry = chat_with_retry
    provider.chat_stream_with_retry = chat_with_retry
    loop = AgentLoop(
        bus=bus,
        provider=provider,
        workspace=project,
        model="test-model",
        restrict_to_workspace=True,
    )
    loop.turn_delivery_factory.route_policy = WebuiTurnRoutePolicy(loop.sessions)
    webui_coordinator = WebuiTurnCoordinator(
        bus=bus,
        sessions=loop.sessions,
        schedule_background=lambda coro: asyncio.create_task(coro),
    )
    disconnect_webui = webui_coordinator.subscribe()

    session = loop.sessions.get_or_create(session_key)
    session.metadata["webui"] = True
    session.add_message("user", "Initial setup")
    loop.sessions.save(session, fsync=True)
    source = loop.sessions._jsonl_store.source
    snapshot = source.upgrade_source_session(
        session.key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    runtime = ProcessCompletionRuntime(tmp_path / "runtime", loop)
    runtime.start()
    loop.install_process_completion_sink(runtime)
    origin = RequestContext(
        channel="websocket",
        chat_id=chat_id,
        session_key=session_key,
        original_user_text="Initial setup",
        turn_id="origin-turn-inject",
        metadata={"live_turn_controls": True, "webui": True, "_wants_stream": True},
        workspace=project,
        workspace_scope=build_workspace_scope(project, "restricted", source_channel="websocket"),
        source_state=snapshot.state,
    )

    run_task = asyncio.create_task(loop.run())
    try:
        owner = register_queued_websocket_turn_if_idle(chat_id, "user-turn-inject")
        await bus.publish_inbound(InboundMessage(
            channel="websocket",
            sender_id="webui",
            chat_id=chat_id,
            content="Keep working while build finishes",
            metadata={
                "webui": True,
                "_wants_stream": True,
                "live_turn_controls": True,
                WEBUI_TURN_METADATA_KEY: "user-turn-inject",
                WEBSOCKET_TURN_OWNER_METADATA_KEY: owner,
            },
        ))
        await asyncio.wait_for(first_call_entered.wait(), timeout=5)

        runtime.started("proc-injected", "pytest", str(project), origin, summary="Run pytest")
        runtime.finished("proc-injected", ExecCompletion("all green", 0))
        async with asyncio.timeout(5):
            while loop._pending_queues.get(session_key) is None or loop._pending_queues[session_key].empty():
                await asyncio.sleep(0.01)

        # Injected into the active turn's queue rather than deferred for a second turn.
        assert not loop._deferred_automation_turns.get(session_key)
        first_call_release.set()

        await settled(runtime, "proc-injected", "done")
        async with asyncio.timeout(5):
            while loop.run_state_for_key(session_key) is not None:
                await asyncio.sleep(0.01)

        assert len(seen_messages) == 2
        assert any(
            "proc-injected" in str(item.get("content", ""))
            for item in seen_messages[1]
        )
    finally:
        first_call_release.set()
        disconnect_webui()
        loop.stop()
        run_task.cancel()
        await asyncio.gather(run_task, return_exceptions=True)
        await runtime.aclose()
        clear_websocket_turns(chat_id)


@pytest.mark.asyncio
async def test_stop_cancels_in_turn_injected_process_completion(tmp_path):
    from unittest.mock import MagicMock

    from kohaku.agent.loop import AgentLoop
    from kohaku.agent.run_control import RunStopTarget
    from kohaku.bus.events import InboundMessage
    from kohaku.bus.queue import MessageBus
    from kohaku.providers.base import LLMResponse
    from kohaku.session.webui_turns import (
        WebuiTurnCoordinator,
        WebuiTurnRoutePolicy,
        clear_websocket_turns,
        register_queued_websocket_turn_if_idle,
    )
    from kohaku.webui.metadata import (
        WEBSOCKET_TURN_OWNER_METADATA_KEY,
        WEBUI_TURN_METADATA_KEY,
    )

    project = tmp_path / "agent"
    project.mkdir()
    chat_id = "chat-stop-injected"
    session_key = f"websocket:{chat_id}"
    bus = MessageBus()
    turn_entered = asyncio.Event()
    turn_release = asyncio.Event()
    provider_calls = 0

    provider = MagicMock()
    provider.get_default_model.return_value = "test-model"

    async def chat_with_retry(*, messages, **kwargs):
        nonlocal provider_calls
        provider_calls += 1
        turn_entered.set()
        await turn_release.wait()
        return LLMResponse(content="finished", tool_calls=[], usage=None)

    provider.chat_with_retry = chat_with_retry
    provider.chat_stream_with_retry = chat_with_retry
    loop = AgentLoop(
        bus=bus,
        provider=provider,
        workspace=project,
        model="test-model",
        restrict_to_workspace=True,
    )
    loop.turn_delivery_factory.route_policy = WebuiTurnRoutePolicy(loop.sessions)
    webui_coordinator = WebuiTurnCoordinator(
        bus=bus,
        sessions=loop.sessions,
        schedule_background=lambda coro: asyncio.create_task(coro),
    )
    disconnect_webui = webui_coordinator.subscribe()

    session = loop.sessions.get_or_create(session_key)
    session.metadata["webui"] = True
    session.add_message("user", "Initial setup")
    loop.sessions.save(session, fsync=True)
    source = loop.sessions._jsonl_store.source
    snapshot = source.upgrade_source_session(
        session.key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    runtime = ProcessCompletionRuntime(tmp_path / "runtime", loop)
    runtime.start()
    loop.install_process_completion_sink(runtime)
    origin = RequestContext(
        channel="websocket",
        chat_id=chat_id,
        session_key=session_key,
        original_user_text="Initial setup",
        turn_id="origin-turn-stop-inject",
        metadata={"live_turn_controls": True, "webui": True, "_wants_stream": True},
        workspace=project,
        workspace_scope=build_workspace_scope(project, "restricted", source_channel="websocket"),
        source_state=snapshot.state,
    )

    run_task = asyncio.create_task(loop.run())
    try:
        owner = register_queued_websocket_turn_if_idle(chat_id, "user-turn-stop-inject")
        await bus.publish_inbound(InboundMessage(
            channel="websocket",
            sender_id="webui",
            chat_id=chat_id,
            content="Long turn",
            metadata={
                "webui": True,
                "_wants_stream": True,
                "live_turn_controls": True,
                WEBUI_TURN_METADATA_KEY: "user-turn-stop-inject",
                WEBSOCKET_TURN_OWNER_METADATA_KEY: owner,
            },
        ))
        await asyncio.wait_for(turn_entered.wait(), timeout=5)

        runtime.started("proc-injected-stop", "echo done", str(project), origin, summary="Build")
        runtime.finished("proc-injected-stop", ExecCompletion("done", 0))
        async with asyncio.timeout(5):
            while loop._pending_queues.get(session_key) is None or loop._pending_queues[session_key].empty():
                await asyncio.sleep(0.01)

        state = loop.run_state_for_key(session_key)
        assert state is not None and state["can_stop"] is True
        target = RunStopTarget(
            chat_id=chat_id,
            source_incarnation=str(state["source_incarnation"]),
            turn_id=str(state["turn_id"]),
            run_id=str(state["run_id"]),
        )
        assert await loop.stop_run_target(target) is True

        await settled(runtime, "proc-injected-stop", "cancelled")
        assert runtime.get("proc-injected-stop").reason == "owner_cancelled"
        await asyncio.sleep(0.1)
        assert provider_calls == 1
        assert loop.run_state_for_key(session_key) is None
    finally:
        turn_release.set()
        disconnect_webui()
        loop.stop()
        run_task.cancel()
        await asyncio.gather(run_task, return_exceptions=True)
        await runtime.aclose()
        clear_websocket_turns(chat_id)


@pytest.mark.asyncio
async def test_foreground_exec_session_post_exit_read_consumes_pending_ready_record(tmp_path):
    from kohaku.agent.tools.exec_session import ExecSessionTool

    project, assistant, runtime, manager, tool, origin = setup(tmp_path)
    session_tool = ExecSessionTool(manager=manager)
    # Pause assistant dispatch so we can observe aconsume_for_foreground on a ready/pending record.
    cancelled_calls: list[tuple[str, str, str]] = []

    def cancel_deferred_process_turn(session_key: str, process_id: str, *, reason: str = "consumed_by_foreground") -> bool:
        cancelled_calls.append((session_key, process_id, reason))
        return True

    assistant.cancel_deferred_process_turn = cancel_deferred_process_turn
    assistant.release.clear()
    try:
        runtime.started("proc-post-exit", "echo done", str(project), origin, summary="Post-exit race")
        runtime.finished("proc-post-exit", ExecCompletion("race-output", 0))
        await asyncio.wait_for(assistant.entered.wait(), timeout=5)
        assert runtime.get("proc-post-exit").state == "dispatching"
        with request_context(origin):
            polled = await session_tool.execute(session_id="proc-post-exit", timeout_ms=1000)
        assert "race-output" in polled
        assert "Exit code: 0" in polled
        assert cancelled_calls == [(origin.session_key, "proc-post-exit", "consumed_by_foreground")]
    finally:
        assistant.release.set()
        await manager.close_all()
        await runtime.aclose()
