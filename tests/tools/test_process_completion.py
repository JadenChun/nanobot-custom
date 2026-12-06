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
