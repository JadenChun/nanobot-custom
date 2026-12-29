from __future__ import annotations

import asyncio
import base64
import re
import shlex
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from kohaku.agent.loop import AgentLoop
from kohaku.agent.tools.context import RequestContext, bind_request_context, reset_request_context
from kohaku.agent.tools.exec_session import (
    MAX_OUTPUT_CHARS,
    ExecSessionManager,
    ExecSessionTool,
    ListExecSessionsTool,
    _BoundedOutputBuffer,
    _ExecSession,
    _SessionPoll,
    _truncate_output,
)
from kohaku.agent.tools.registry import is_tool_error_result
from kohaku.agent.tools.shell import ExecProcessStopped, ExecTool


def _python_command(code: str) -> str:
    if sys.platform == "win32":
        return f"{subprocess.list2cmdline([sys.executable])} -u -c {subprocess.list2cmdline([code])}"
    return f"{shlex.quote(sys.executable)} -u -c {shlex.quote(code)}"


def _waiting_shell_command(initial: str, *, delayed: str | None = None) -> str:
    """Print deterministic output, optionally gated by stdin, then keep waiting.

    Long-lived Python children keep inherited pipes open after their parent
    shell is terminated on Windows. These tests exercise exec-session control,
    not process-tree semantics, so keep the waiter in the managed shell.
    """
    if sys.platform == "win32":
        def quote(value: str) -> str:
            return "'" + value.replace("'", "''") + "'"

        parts = [f"Write-Output {quote(initial)}"]
        if delayed is not None:
            parts.extend(("$null = [Console]::In.ReadLine()", f"Write-Output {quote(delayed)}"))
        parts.append("$null = [Console]::In.ReadLine()")
        return "; ".join(parts)

    parts = [f"printf '%s\\n' {shlex.quote(initial)}"]
    if delayed is not None:
        parts.extend(("IFS= read -r _", f"printf '%s\\n' {shlex.quote(delayed)}"))
    parts.append("IFS= read -r _")
    return "; ".join(parts)


def _session_id(output: str) -> str:
    match = re.search(r"session_id:\s*([0-9a-f]+)", output)
    assert match, output
    return match.group(1)


async def _poll_if_running(
    initial: str,
    tool: ExecSessionTool,
    *,
    timeout_ms: int = 2000,
) -> tuple[str, str]:
    if "session_id:" not in initial:
        return initial, initial
    final = await tool.execute(
        session_id=_session_id(initial),
        input="",
        timeout_ms=timeout_ms,
    )
    return f"{initial}\n{final}", final


def test_exec_keeps_one_shot_behavior_without_yield_time_ms(tmp_path):
    async def run() -> str:
        tool = ExecTool(working_dir=str(tmp_path), timeout=5)
        return await tool.execute(command="echo hello")

    result = asyncio.run(run())

    assert "hello" in result
    assert "Exit code: 0" in result
    assert "session_id:" not in result


def test_exec_accepts_command_aliases(tmp_path):
    async def run() -> str:
        tool = ExecTool(working_dir="/")
        return await tool.execute(
            cmd=_python_command("import os; print(os.getcwd())"),
            workdir=str(tmp_path),
        )

    result = asyncio.run(run())

    assert str(tmp_path) in result
    assert "Exit code: 0" in result


@pytest.mark.asyncio
async def test_process_tail_preserves_agent_output_and_owner_isolation(tmp_path):
    class Observer:
        def __init__(self):
            self.snapshots = []

        def notify(self, snapshot):
            self.snapshots.append(snapshot)

    observer = Observer()
    manager = ExecSessionManager(observer=observer)
    tool = ExecTool(working_dir=str(tmp_path), session_manager=manager)
    try:
        ids = []
        for owner in ("websocket:a", "websocket:b"):
            token = bind_request_context(RequestContext("websocket", owner[-1], session_key=owner))
            try:
                result = await tool.execute(
                    command=_waiting_shell_command("abcdefgh"), yield_time_ms=0, summary="Write test output"
                )
                ids.append(_session_id(result))
            finally:
                reset_request_context(token)
        first, second = ids
        async with asyncio.timeout(5):
            while not (await manager.peek_output("websocket:a", first)).output:
                await asyncio.sleep(0.01)
        snapshots = await manager.list_snapshots("websocket:a")
        assert [(row.process_id, row.summary) for row in snapshots] == [(first, "Write test output")]
        for _ in range(2):
            tail = await manager.peek_output("websocket:a", first, max_chars=4)
            assert tail.output == "fgh\n"
            assert tail.truncated
        poll = await manager.write(
            session_id=first, chars=None, close_stdin=False, terminate=False, yield_time_ms=0,
            max_output_chars=1000, owner_session_key="websocket:a",
        )
        assert poll.output == "abcdefgh\n"
        assert (await manager.peek_output("websocket:a", first, max_chars=4)).output == "fgh\n"
        assert await manager.peek_output("websocket:a", second) is None
        assert await manager.terminate_owned("websocket:a", second) is None
        assert [(item.process_id, item.state) for item in observer.snapshots] == [
            (first, "running"), (second, "running"),
        ]
        assert await manager.terminate_by_owner("websocket:a") == 1
        assert (await manager.list_snapshots("websocket:b"))[0].state == "running"
        assert await manager.close_all() == 1
        assert [(item.process_id, item.state) for item in observer.snapshots] == [
            (first, "running"), (second, "running"),
            (first, "terminated"), (second, "terminated"),
        ]
    finally:
        await manager.close_all()


def test_exec_returns_completed_session_output_when_yield_time_ms_is_used(tmp_path):
    async def run() -> tuple[str, str]:
        manager = ExecSessionManager()
        tool = ExecTool(working_dir=str(tmp_path), timeout=5, session_manager=manager)
        stdin_tool = ExecSessionTool(manager=manager)

        initial = await tool.execute(command="echo hello", yield_time_ms=1000)
        return await _poll_if_running(initial, stdin_tool)

    result, final = asyncio.run(run())

    assert "hello" in result
    assert "Exit code: 0" in final
    assert "session_id:" not in final


def test_exec_session_yield_returns_when_process_finishes_early(tmp_path):
    async def run() -> tuple[str, str, float]:
        manager = ExecSessionManager()
        tool = ExecTool(working_dir=str(tmp_path), timeout=5, session_manager=manager)
        stdin_tool = ExecSessionTool(manager=manager)
        command = _python_command("import time; time.sleep(0.1); print('done')")
        started = time.monotonic()
        initial = await tool.execute(command=command, yield_time_ms=1200)
        result, final = await _poll_if_running(initial, stdin_tool)
        return result, final, time.monotonic() - started

    result, final, elapsed = asyncio.run(run())

    assert "done" in result
    assert "Exit code: 0" in final
    assert "session_id:" not in final
    assert elapsed < 4.0


def test_bounded_output_buffer_keeps_head_tail_and_exact_drop_count():
    buffer = _BoundedOutputBuffer(10)

    buffer.append("012345")
    buffer.append("6789ABCDEF")

    assert buffer.retained_chars == 10
    assert buffer.drain() == ("01234BCDEF", 6)
    assert buffer.retained_chars == 0


def test_exec_session_bounds_unpolled_stdout_and_stderr(tmp_path):
    async def run() -> tuple[int, int, str, int]:
        manager = ExecSessionManager()
        tool = ExecTool(working_dir=str(tmp_path), timeout=5, session_manager=manager)
        command = _python_command(
            "import sys,time; time.sleep(0.05); "
            "sys.stdout.write('OUT_HEAD' + 'o' * 200000 + 'OUT_TAIL'); "
            "sys.stderr.write('ERR_HEAD' + 'e' * 200000 + 'ERR_TAIL')"
        )

        initial = await tool.execute(
            command=command,
            yield_time_ms=0,
            max_output_chars=1000,
        )
        sid = _session_id(initial)
        session = manager._sessions[sid]
        await asyncio.wait_for(session.process.wait(), timeout=15)
        await asyncio.wait_for(
            asyncio.gather(session._stdout_task, session._stderr_task),
            timeout=15,
        )
        retained_stdout = session._stdout.retained_chars
        retained_stderr = session._stderr.retained_chars
        poll = await manager.write(
            session_id=sid,
            chars=None,
            close_stdin=False,
            terminate=False,
            yield_time_ms=0,
            max_output_chars=1000,
        )
        return retained_stdout, retained_stderr, poll.output, poll.truncated_chars

    retained_stdout, retained_stderr, output, truncated_chars = asyncio.run(run())

    assert retained_stdout == 50000
    assert retained_stderr == 50000
    assert output.startswith("OUT_HEAD")
    assert output.endswith("ERR_TAIL")
    assert truncated_chars > 390000


def test_exec_session_wait_for_keeps_aggregate_within_output_budget():
    async def run() -> str:
        manager = SimpleNamespace(
            write=AsyncMock(side_effect=[
                _SessionPoll(output="HEAD" + "a" * 5996, done=False, exit_code=None),
                _SessionPoll(output="b" * 6000, done=False, exit_code=None),
                _SessionPoll(output="c" * 5994 + "TARGET", done=False, exit_code=None),
            ])
        )
        tool = ExecSessionTool(manager=manager)
        return await tool._wait(
            session_id="session",
            input=None,
            close_stdin=False,
            wait_for="TARGET",
            until_exit=False,
            timeout_ms=1000,
        )

    result = asyncio.run(run())

    assert result.startswith("HEAD")
    assert "Wait target not observed" not in result
    assert "(8,000 chars truncated from output)" in result
    assert len(result) < 10100


def test_exec_session_wait_for_searches_before_response_truncation():
    async def run() -> tuple[str, list[int]]:
        output = "A" * 15000 + "TARGET" + "B" * 15000
        observed_limits: list[int] = []

        async def write(
            *,
            session_id: str,
            chars: str | None,
            close_stdin: bool,
            terminate: bool,
            yield_time_ms: int,
            max_output_chars: int,
            owner_session_key: str | None,
        ) -> _SessionPoll:
            del session_id, chars, close_stdin, terminate, yield_time_ms, owner_session_key
            observed_limits.append(max_output_chars)
            visible, truncated = _truncate_output(output, max_output_chars)
            return _SessionPoll(
                output=visible,
                done=True,
                exit_code=0,
                truncated_chars=truncated,
            )

        manager = SimpleNamespace(write=AsyncMock(side_effect=write))
        tool = ExecSessionTool(manager=manager)
        result = await tool._wait(
            session_id="session",
            input=None,
            close_stdin=False,
            wait_for="TARGET",
            until_exit=False,
            timeout_ms=1000,
        )
        return result, observed_limits

    result, observed_limits = asyncio.run(run())

    assert observed_limits == [MAX_OUTPUT_CHARS]
    assert "Wait target not observed" not in result
    assert "(20,006 chars truncated from output)" in result
    assert len(result) < 10100


def test_exec_one_shot_accepts_max_output_tokens_alias(tmp_path):
    async def run() -> str:
        tool = ExecTool(working_dir=str(tmp_path), timeout=5)
        command = _python_command("print('A' * 2000)")
        return await tool.execute(command=command, max_output_tokens=1000)

    result = asyncio.run(run())

    assert "chars truncated" in result
    assert "Exit code: 0" in result


def test_exec_accepts_supported_shell_parameter(tmp_path):
    async def run() -> str:
        tool = ExecTool(working_dir=str(tmp_path), timeout=5)
        return await tool.execute(command="echo shell-ok", shell="sh", login=False)

    if sys.platform == "win32":
        return
    result = asyncio.run(run())

    assert "shell-ok" in result
    assert "Exit code: 0" in result


def test_exec_rejects_unsupported_shell(tmp_path):
    async def run() -> str:
        tool = ExecTool(working_dir=str(tmp_path), timeout=5)
        return await tool.execute(command="echo no", shell="python")

    if sys.platform == "win32":
        return
    result = asyncio.run(run())

    assert "unsupported shell" in result


def test_exec_can_continue_with_stdin(tmp_path):
    async def run() -> tuple[str, str, str]:
        manager = ExecSessionManager()
        exec_tool = ExecTool(working_dir=str(tmp_path), timeout=5, session_manager=manager)
        stdin_tool = ExecSessionTool(manager=manager)
        command = _python_command(
            "import sys; print('ready', flush=True); "
            "line=sys.stdin.readline(); print('got:' + line.strip(), flush=True)"
        )

        try:
            initial = await exec_tool.execute(command=command, yield_time_ms=500)
            sid = _session_id(initial)
            result = await stdin_tool.execute(session_id=sid, input="ping\n", timeout_ms=1000)
            observed, final = await _poll_if_running(result, stdin_tool)
            return initial, observed, final
        finally:
            await manager.close_all()

    initial, result, final = asyncio.run(run())
    assert "ready" in initial + result
    assert "Process running" in initial
    assert "Elapsed:" in initial
    assert "got:ping" in result
    assert "Exit code: 0" in final
    assert "Elapsed:" in result


def test_exec_session_can_close_stdin(tmp_path):
    async def run() -> tuple[str, str]:
        manager = ExecSessionManager()
        exec_tool = ExecTool(working_dir=str(tmp_path), timeout=5, session_manager=manager)
        stdin_tool = ExecSessionTool(manager=manager)
        command = _python_command(
            "import sys; print('ready', flush=True); "
            "data=sys.stdin.read(); print('got:' + data, flush=True)"
        )

        initial = await exec_tool.execute(command=command, yield_time_ms=1500)
        sid = _session_id(initial)
        result = await stdin_tool.execute(
            session_id=sid,
            input="payload",
            close_stdin=True,
            timeout_ms=1500,
        )
        return initial, result

    initial, result = asyncio.run(run())
    assert "ready" in initial + result
    assert "got:payload" in result
    assert "Stdin closed." in result
    assert "Exit code: 0" in result


def test_exec_session_can_terminate_session(tmp_path):
    async def run() -> tuple[str, str]:
        manager = ExecSessionManager()
        exec_tool = ExecTool(working_dir=str(tmp_path), timeout=30, session_manager=manager)
        stdin_tool = ExecSessionTool(manager=manager)
        command = _waiting_shell_command("ready")

        initial = await exec_tool.execute(command=command, yield_time_ms=100)
        sid = _session_id(initial)
        waited = await stdin_tool.execute(
            session_id=sid,
            wait_for="ready",
            timeout_ms=10000,
        )
        result = await stdin_tool.execute(
            session_id=sid,
            terminate=True,
        )
        return initial + waited, result

    initial, result = asyncio.run(run())
    assert "ready" in initial
    assert "Session terminated." in result
    assert "Exit code:" in result


def test_exec_session_preserves_completed_session_output_until_polled(tmp_path):
    async def run() -> tuple[str, str]:
        manager = ExecSessionManager()
        exec_tool = ExecTool(working_dir=str(tmp_path), timeout=5, session_manager=manager)
        stdin_tool = ExecSessionTool(manager=manager)
        command = _python_command(
            "import time; print('ready', flush=True); "
            "time.sleep(0.1); print('done', flush=True)"
        )

        initial = await exec_tool.execute(command=command, yield_time_ms=50)
        sid = _session_id(initial)
        await asyncio.wait_for(manager._sessions[sid].process.wait(), timeout=2)
        final = await stdin_tool.execute(session_id=sid, input="", timeout_ms=0)
        return initial, final

    initial, final = asyncio.run(run())

    assert "ready" in initial + final
    assert "done" in final
    assert "Exit code: 0" in final


def test_exec_session_poll_after_deadline_keeps_completed_success(tmp_path):
    async def run() -> tuple[str, str]:
        manager = ExecSessionManager()
        exec_tool = ExecTool(working_dir=str(tmp_path), timeout=1, session_manager=manager)
        session_tool = ExecSessionTool(manager=manager)

        initial = await exec_tool.execute(command="echo hi", yield_time_ms=0)
        sid = _session_id(initial)
        await asyncio.sleep(1.3)
        final = await session_tool.execute(session_id=sid, input="", timeout_ms=0)
        return initial, final

    initial, final = asyncio.run(run())

    assert "Process running" in initial
    assert "hi" in final
    assert "Exit code: 0" in final
    assert "timed out" not in final.lower()


def test_exec_session_until_exit_waits_for_silent_process(tmp_path):
    async def run() -> tuple[str, str]:
        manager = ExecSessionManager()
        exec_tool = ExecTool(working_dir=str(tmp_path), timeout=5, session_manager=manager)
        session_tool = ExecSessionTool(manager=manager)
        command = _python_command("import time; time.sleep(0.2); print('done', flush=True)")

        initial = await exec_tool.execute(command=command, yield_time_ms=0)
        final = await session_tool.execute(
            session_id=_session_id(initial),
            until_exit=True,
            timeout_ms=2000,
        )
        return initial, final

    initial, final = asyncio.run(run())

    assert "Process running" in initial
    assert "done" in final
    assert "Exit code: 0" in final
    assert "Process running" not in final


def test_exec_session_until_exit_aggregates_output_and_reports_nonzero_exit(tmp_path):
    async def run() -> tuple[str, str]:
        manager = ExecSessionManager()
        exec_tool = ExecTool(working_dir=str(tmp_path), timeout=5, session_manager=manager)
        session_tool = ExecSessionTool(manager=manager)
        command = _python_command(
            "import sys,time; print('first', flush=True); time.sleep(0.1); "
            "print('second', flush=True); time.sleep(0.1); sys.exit(7)"
        )

        initial = await exec_tool.execute(command=command, yield_time_ms=0)
        final = await session_tool.execute(
            session_id=_session_id(initial),
            until_exit=True,
            timeout_ms=2000,
        )
        return initial, final

    initial, final = asyncio.run(run())

    output = initial + final
    assert "first" in output
    assert "second" in output
    assert "Exit code: 7" in final


def test_exec_session_until_exit_timeout_keeps_session_active(tmp_path):
    async def run() -> tuple[str, str, str]:
        manager = ExecSessionManager()
        exec_tool = ExecTool(working_dir=str(tmp_path), timeout=5, session_manager=manager)
        session_tool = ExecSessionTool(manager=manager)
        initial = await exec_tool.execute(
            command=_python_command("import time; time.sleep(0.3); print('done', flush=True)"),
            yield_time_ms=0,
        )
        sid = _session_id(initial)
        timed_wait = await session_tool.execute(
            session_id=sid,
            until_exit=True,
            timeout_ms=20,
        )
        final = await session_tool.execute(
            session_id=sid,
            until_exit=True,
            timeout_ms=2000,
        )
        return initial, timed_wait, final

    initial, timed_wait, final = asyncio.run(run())

    assert "Process running" in initial
    assert "Process running" in timed_wait
    assert "Wait timed out after 0.02s; session remains active." in timed_wait
    assert "done" in final
    assert "Exit code: 0" in final


def test_exec_session_until_exit_can_be_cancelled_without_losing_session(tmp_path):
    async def run() -> tuple[str, str]:
        manager = ExecSessionManager()
        exec_tool = ExecTool(working_dir=str(tmp_path), timeout=5, session_manager=manager)
        session_tool = ExecSessionTool(manager=manager)
        list_tool = ListExecSessionsTool(manager=manager)
        initial = await exec_tool.execute(
            command=_python_command("import time; time.sleep(5)"),
            yield_time_ms=0,
        )
        sid = _session_id(initial)
        wait_task = asyncio.create_task(
            session_tool.execute(
                session_id=sid,
                until_exit=True,
                timeout_ms=2000,
            )
        )
        await asyncio.sleep(0.05)
        wait_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await wait_task
        listing = await list_tool.execute()
        cleanup = await session_tool.execute(session_id=sid, terminate=True)
        return listing, cleanup

    listing, cleanup = asyncio.run(run())

    assert "running" in listing
    assert "Session terminated." in cleanup


def test_exec_session_rejects_conflicting_wait_conditions():
    async def run() -> str:
        return await ExecSessionTool().execute(
            session_id="unused",
            wait_for="ready",
            until_exit=True,
        )

    result = asyncio.run(run())

    assert result == "Error: wait_for and until_exit are mutually exclusive."
    assert is_tool_error_result(result)


def test_exec_session_rejects_terminate_with_other_actions():
    async def run() -> str:
        return await ExecSessionTool().execute(
            session_id="unused",
            input="quit\n",
            terminate=True,
        )

    result = asyncio.run(run())

    assert result == "Error: terminate must be used alone."
    assert is_tool_error_result(result)


def test_exec_session_can_wait_for_expected_output(tmp_path):
    async def run() -> tuple[str, str, str]:
        manager = ExecSessionManager()
        exec_tool = ExecTool(working_dir=str(tmp_path), timeout=5, session_manager=manager)
        stdin_tool = ExecSessionTool(manager=manager)
        command = _waiting_shell_command("booting", delayed="ready")

        initial = await exec_tool.execute(command=command, yield_time_ms=100)
        sid = _session_id(initial)
        waited = await stdin_tool.execute(
            session_id=sid,
            input="\n",
            wait_for="ready",
            timeout_ms=1000,
        )
        cleanup = await stdin_tool.execute(session_id=sid, terminate=True)
        return initial, waited, cleanup

    initial, waited, cleanup = asyncio.run(run())

    assert "Process running" in initial
    assert "booting" in initial + waited
    assert "ready" in waited
    assert "Wait target not observed" not in waited
    assert "Session terminated." in cleanup


def test_exec_session_wait_for_reports_timeout_without_killing_session(tmp_path):
    async def run() -> tuple[str, str, str, str]:
        manager = ExecSessionManager()
        exec_tool = ExecTool(working_dir=str(tmp_path), timeout=5, session_manager=manager)
        stdin_tool = ExecSessionTool(manager=manager)
        command = _waiting_shell_command("booting", delayed="ready")

        initial = await exec_tool.execute(command=command, yield_time_ms=0)
        sid = _session_id(initial)
        # Synchronize on an stdin-gated marker before exercising the immediate timeout below.
        ready = await stdin_tool.execute(
            session_id=sid,
            input="\n",
            wait_for="ready",
            timeout_ms=10000,
        )
        waited = await stdin_tool.execute(
            session_id=sid,
            wait_for="never-ready",
            timeout_ms=0,
        )
        cleanup = await stdin_tool.execute(session_id=sid, terminate=True)
        return initial, ready, waited, cleanup

    initial, ready, waited, cleanup = asyncio.run(run())

    assert "Process running" in initial
    assert "booting" in initial + ready
    assert "ready" in ready
    assert "Process running" in waited
    assert "Wait target not observed: 'never-ready'" in waited
    assert "Session terminated." in cleanup


def test_exec_session_mode_reuses_exec_safety_guard(tmp_path):
    manager = ExecSessionManager()
    tool = ExecTool(
        working_dir=str(tmp_path),
        deny_patterns=[r"echo\s+blocked"],
        restrict_to_workspace=True,
        session_manager=manager,
    )

    result = asyncio.run(tool.execute(command="echo blocked", yield_time_ms=0))

    assert "blocked by deny pattern" in result


def test_exec_session_reports_missing_session(tmp_path):
    manager = ExecSessionManager()
    tool = ExecSessionTool(manager=manager)

    result = asyncio.run(tool.execute(session_id="missing\nExit code: 0", input=""))

    assert result == "Error: exec session not found: 'missing\\nExit code: 0'"
    assert is_tool_error_result(result)


def test_list_exec_sessions_reports_running_commands(tmp_path):
    async def run() -> tuple[str, str, str]:
        manager = ExecSessionManager()
        exec_tool = ExecTool(working_dir=str(tmp_path), timeout=5, session_manager=manager)
        list_tool = ListExecSessionsTool(manager=manager)
        stdin_tool = ExecSessionTool(manager=manager)
        command = _waiting_shell_command("ready")

        initial = await exec_tool.execute(command=command, yield_time_ms=500)
        sid = _session_id(initial)
        listing = await list_tool.execute()
        cleanup = await stdin_tool.execute(session_id=sid, terminate=True)
        return sid, listing, cleanup

    sid, listing, cleanup = asyncio.run(run())

    assert sid in listing
    assert "running" in listing
    assert "elapsed=" in listing
    assert "remaining=" in listing
    assert str(tmp_path) in listing
    assert "Session terminated." in cleanup


def test_exec_sessions_are_scoped_to_request_session_key(tmp_path):
    async def run() -> tuple[str, str, str, str, str, str]:
        manager = ExecSessionManager()
        exec_tool = ExecTool(working_dir=str(tmp_path), timeout=5, session_manager=manager)
        list_tool = ListExecSessionsTool(manager=manager)
        stdin_tool = ExecSessionTool(manager=manager)
        command = _python_command(
            "import time; print('ready', flush=True); time.sleep(5)"
        )

        token_a = bind_request_context(
            RequestContext(channel="cli", chat_id="a", session_key="cli:a")
        )
        try:
            initial = await exec_tool.execute(command=command, yield_time_ms=100)
            sid = _session_id(initial)
            owner_listing = await list_tool.execute()
        finally:
            reset_request_context(token_a)

        unbound_listing = await list_tool.execute()

        token_b = bind_request_context(
            RequestContext(channel="cli", chat_id="b", session_key="cli:b")
        )
        try:
            other_listing = await list_tool.execute()
            other_write = await stdin_tool.execute(session_id=sid, timeout_ms=0)
        finally:
            reset_request_context(token_b)

        token_a = bind_request_context(
            RequestContext(channel="cli", chat_id="a", session_key="cli:a")
        )
        try:
            cleanup = await stdin_tool.execute(session_id=sid, terminate=True)
        finally:
            reset_request_context(token_a)

        return sid, owner_listing, unbound_listing, other_listing, other_write, cleanup

    sid, owner_listing, unbound_listing, other_listing, other_write, cleanup = asyncio.run(run())

    assert sid in owner_listing
    assert unbound_listing == "No active exec sessions."
    assert other_listing == "No active exec sessions."
    assert other_write == f"Error: exec session not found: {sid!r}"
    assert "Session terminated." in cleanup


def test_list_exec_sessions_reports_empty_state():
    result = asyncio.run(ListExecSessionsTool(manager=ExecSessionManager()).execute())

    assert result == "No active exec sessions."


def test_exec_session_manager_close_all_terminates_active_sessions(tmp_path):
    async def run() -> None:
        manager = ExecSessionManager()
        tool = ExecTool(working_dir=str(tmp_path), timeout=30, session_manager=manager)
        initial = await tool.execute(
            command=_waiting_shell_command("ready"),
            yield_time_ms=100,
        )
        sid = _session_id(initial)
        process = manager._sessions[sid].process
        assert process.returncode is None

        closed = await manager.close_all()

        assert closed == 1
        assert process.returncode is not None
        assert manager._sessions == {}
        assert await manager.close_all() == 0

    asyncio.run(run())


def test_exec_session_manager_shutdown_terminates_child_processes(tmp_path):
    async def run() -> None:
        marker = tmp_path / "orphaned-child.txt"
        child_code = (
            "import pathlib,time; time.sleep(2); "
            f"pathlib.Path({str(marker)!r}).write_text('alive')"
        )
        child_payload = base64.b64encode(child_code.encode()).decode()
        parent_code = (
            "import base64,subprocess,sys,time; "
            f"child=base64.b64decode('{child_payload}').decode(); "
            "subprocess.Popen([sys.executable, '-c', child]); "
            "print('ready', flush=True); time.sleep(4)"
        )
        manager = ExecSessionManager()
        tool = ExecTool(working_dir=str(tmp_path), timeout=30, session_manager=manager)
        stdin_tool = ExecSessionTool(manager=manager)
        initial = await tool.execute(command=_python_command(parent_code), yield_time_ms=500)
        observed = current = initial
        deadline = time.monotonic() + 5
        while "ready" not in observed and "session_id:" in current:
            assert time.monotonic() < deadline, observed
            await asyncio.sleep(0.05)
            current = await stdin_tool.execute(
                session_id=_session_id(initial),
                input="",
                timeout_ms=0,
            )
            observed += f"\n{current}"
        assert "ready" in observed
        assert "Process running" in current

        await manager.close_all()
        await asyncio.sleep(2.3)

        assert not marker.exists()

    asyncio.run(run())


def test_exec_session_manager_rejects_new_sessions_after_shutdown(tmp_path):
    async def run() -> str:
        manager = ExecSessionManager()
        await manager.close_all()
        tool = ExecTool(working_dir=str(tmp_path), timeout=5, session_manager=manager)
        return await tool.execute(command="echo should-not-run", yield_time_ms=0)

    result = asyncio.run(run())

    assert result == "Error executing command: exec session manager is closed"


def test_exec_session_manager_retains_and_aggregates_failed_cleanup():
    async def run() -> None:
        manager = ExecSessionManager()
        first = SimpleNamespace(
            session_id="first",
            kill=AsyncMock(side_effect=OSError("first failed")),
            request_stop=Mock(), settle=AsyncMock(return_value=True), ended_at_ms=None,
        )
        second = SimpleNamespace(
            session_id="second",
            kill=AsyncMock(side_effect=RuntimeError("second failed")),
            request_stop=Mock(), settle=AsyncMock(return_value=True), ended_at_ms=None,
        )
        manager._sessions = {first.session_id: first, second.session_id: second}

        with pytest.raises(ExceptionGroup) as exc_info:
            await manager.close_all()

        assert len(exc_info.value.exceptions) == 2
        assert manager._sessions == {first.session_id: first, second.session_id: second}
        first.kill.assert_awaited_once()
        second.kill.assert_awaited_once()

        first.kill.side_effect = None
        second.kill.side_effect = None
        assert await manager.close_all() == 2
        assert manager._sessions == {}

    asyncio.run(run())


def test_exec_session_manager_preserves_single_cleanup_error():
    async def run() -> None:
        manager = ExecSessionManager()
        session = SimpleNamespace(
            session_id="failed",
            kill=AsyncMock(side_effect=OSError("cleanup failed")),
            request_stop=Mock(), settle=AsyncMock(return_value=True), ended_at_ms=None,
        )
        manager._sessions = {session.session_id: session}

        with pytest.raises(OSError, match="cleanup failed"):
            await manager.close_all()

        assert manager._sessions == {session.session_id: session}

    asyncio.run(run())


def test_agent_loop_shutdown_closes_exec_sessions(tmp_path):
    async def run() -> None:
        manager = ExecSessionManager()
        tool = ExecTool(working_dir=str(tmp_path), timeout=30, session_manager=manager)
        initial = await tool.execute(
            command=_waiting_shell_command("ready"),
            yield_time_ms=100,
        )
        sid = _session_id(initial)
        process = manager._sessions[sid].process

        loop = object.__new__(AgentLoop)
        loop._background_tasks = set()
        loop._exec_session_manager = manager
        loop.subagents = SimpleNamespace(close=AsyncMock())

        await loop.aclose()
        close_task = loop._close_task
        assert close_task is not None and close_task.done()
        loop.subagents.close.assert_awaited_once()
        await loop.aclose()

        assert process.returncode is not None
        assert manager._sessions == {}
        # Repeated close joins the completed shared teardown; it must not
        # invoke owned cleanup again (the accepted Stage 1 lifecycle contract).
        assert loop._close_task is close_task
        loop.subagents.close.assert_awaited_once()

    asyncio.run(run())


def test_agent_loop_shutdown_attempts_all_cleanup_after_errors():
    async def run() -> None:
        loop = object.__new__(AgentLoop)
        loop._background_tasks = set()
        loop.subagents = SimpleNamespace(
            close=AsyncMock(side_effect=RuntimeError("subagent cleanup failed")),
        )
        loop._exec_session_manager = SimpleNamespace(
            close_all=AsyncMock(side_effect=OSError("exec cleanup failed")),
        )
        with pytest.raises(BaseExceptionGroup) as exc_info:
            await loop.aclose()

        assert len(exc_info.value.exceptions) == 2
        loop.subagents.close.assert_awaited_once()
        loop._exec_session_manager.close_all.assert_awaited_once()

    asyncio.run(run())


def test_terminate_by_owner_kills_matching_sessions(tmp_path):
    async def run() -> None:
        manager = ExecSessionManager()
        tool = ExecTool(working_dir=str(tmp_path), timeout=30, session_manager=manager)

        token_a = bind_request_context(
            RequestContext(channel="cli", chat_id="a", session_key="cli:a")
        )
        try:
            initial_a = await tool.execute(
                command=_waiting_shell_command("a_ready"),
                yield_time_ms=100,
            )
        finally:
            reset_request_context(token_a)
        sid_a = _session_id(initial_a)

        token_b = bind_request_context(
            RequestContext(channel="cli", chat_id="b", session_key="cli:b")
        )
        try:
            initial_b = await tool.execute(
                command=_waiting_shell_command("b_ready"),
                yield_time_ms=100,
            )
        finally:
            reset_request_context(token_b)
        sid_b = _session_id(initial_b)

        proc_a = manager._sessions[sid_a].process
        proc_b = manager._sessions[sid_b].process
        assert proc_a.returncode is None
        assert proc_b.returncode is None

        killed = await manager.terminate_by_owner("cli:a")

        assert killed == 1
        assert proc_a.returncode is not None
        assert proc_b.returncode is None
        assert sid_a not in manager._sessions
        assert sid_b in manager._sessions

        await manager.close_all()

    asyncio.run(run())


def test_terminate_by_owner_returns_zero_for_no_match(tmp_path):
    async def run() -> None:
        manager = ExecSessionManager()
        killed = await manager.terminate_by_owner("nonexistent")
        assert killed == 0
        assert manager._sessions == {}

    asyncio.run(run())


def test_terminate_by_owner_retains_failed_sessions():
    async def run() -> None:
        manager = ExecSessionManager()
        session = SimpleNamespace(
            session_id="failed",
            owner_session_key="cli:a",
            backgrounded_reported=False,
            kill=AsyncMock(side_effect=OSError("termination failed")),
            request_stop=Mock(), settle=AsyncMock(return_value=True), ended_at_ms=None,
        )
        manager._sessions[session.session_id] = session

        with pytest.raises(OSError, match="termination failed"):
            await manager.terminate_by_owner("cli:a")

        assert manager._sessions == {session.session_id: session}
        session.kill.assert_awaited_once()

        session.kill.side_effect = None
        assert await manager.terminate_by_owner("cli:a") == 1
        assert manager._sessions == {}

    asyncio.run(run())


def test_stale_cleanup_retains_session_when_kill_fails():
    async def run() -> None:
        manager = ExecSessionManager(idle_timeout=1)
        session = SimpleNamespace(
            session_id="stale-failed",
            owner_session_key="cli:a",
            backgrounded_reported=False,
            last_activity_at=time.monotonic() - 10,
            notify_on_exit=False,
            kill=AsyncMock(side_effect=OSError("termination failed")),
            request_stop=Mock(), settle=AsyncMock(return_value=True), ended_at_ms=None,
        )
        manager._sessions[session.session_id] = session

        with pytest.raises(OSError, match="termination failed"):
            await manager.list(owner_session_key="cli:a")

        assert manager._sessions == {session.session_id: session}
        session.kill.assert_awaited_once()

        session.kill.side_effect = None
        assert await manager.list(owner_session_key="cli:a") == []
        assert manager._sessions == {}

    asyncio.run(run())


def test_terminate_by_owner_skips_sessions_without_owner_key(tmp_path):
    async def run() -> None:
        manager = ExecSessionManager()
        tool = ExecTool(working_dir=str(tmp_path), timeout=30, session_manager=manager)

        # Spawn without owner (no request context)
        initial = await tool.execute(
            command=_waiting_shell_command("ready"),
            yield_time_ms=100,
        )
        sid = _session_id(initial)
        proc = manager._sessions[sid].process
        assert proc.returncode is None

        killed = await manager.terminate_by_owner("cli:a")

        assert killed == 0
        assert proc.returncode is None
        assert sid in manager._sessions

        await manager.close_all()

    asyncio.run(run())


def test_agent_loop_shutdown_preserves_single_cleanup_error():
    async def run() -> None:
        loop = object.__new__(AgentLoop)
        loop._background_tasks = set()
        loop.subagents = SimpleNamespace(
            close=AsyncMock(side_effect=RuntimeError("subagent cleanup failed")),
        )
        loop._exec_session_manager = SimpleNamespace(close_all=AsyncMock())
        with pytest.raises(RuntimeError, match="subagent cleanup failed"):
            await loop.aclose()

        loop._exec_session_manager.close_all.assert_awaited_once()

    asyncio.run(run())


@pytest.mark.asyncio
async def test_yielded_session_reaches_deadline_without_a_later_poll(tmp_path):
    manager = ExecSessionManager(max_sessions=2)
    try:
        session_id, poll = await manager.start(
            command=f"{sys.executable} -c 'import time; time.sleep(30)'",
            cwd=str(tmp_path),
            env={},
            timeout=1,
            shell_program=None,
            login=False,
            yield_time_ms=0,
            max_output_chars=1000,
        )
        assert not poll.done

        await asyncio.sleep(1.6)

        session = manager._sessions[session_id]
        assert session.process.returncode is not None
        assert session._timed_out is True

        final = await manager.write(
            session_id=session_id,
            chars=None,
            close_stdin=False,
            terminate=False,
            yield_time_ms=0,
            max_output_chars=1000,
        )
        assert final.done
        assert final.timed_out
    finally:
        await manager.close_all()


@pytest.mark.asyncio
async def test_concurrent_terminate_settles_once(tmp_path):
    manager = ExecSessionManager(max_sessions=2)
    try:
        session_id, poll = await manager.start(
            command=f"{sys.executable} -c 'import time; time.sleep(30)'",
            cwd=str(tmp_path),
            env={},
            timeout=0,
            shell_program=None,
            login=False,
            yield_time_ms=0,
            max_output_chars=1000,
        )
        assert not poll.done

        polls = await asyncio.gather(
            manager.write(
                session_id=session_id,
                chars=None,
                close_stdin=False,
                terminate=True,
                yield_time_ms=0,
                max_output_chars=1000,
            ),
            manager.write(
                session_id=session_id,
                chars=None,
                close_stdin=False,
                terminate=True,
                yield_time_ms=0,
                max_output_chars=1000,
            ),
        )

        assert all(item.done for item in polls)
    finally:
        await manager.close_all()


@pytest.mark.asyncio
async def test_failed_kill_leaves_session_inspectable(tmp_path):
    manager = ExecSessionManager(max_sessions=2)
    session = None
    original_kill = None
    process = None
    try:
        session_id, poll = await manager.start(
            command=f"{sys.executable} -c 'import time; time.sleep(30)'",
            cwd=str(tmp_path),
            env={},
            timeout=0,
            shell_program=None,
            login=False,
            yield_time_ms=0,
            max_output_chars=1000,
        )
        assert not poll.done

        session = manager._sessions[session_id]
        process = session.process
        original_kill = session.kill

        async def fail_kill() -> None:
            raise RuntimeError("kill failed")

        session.kill = fail_kill

        with pytest.raises(RuntimeError, match="kill failed"):
            await manager.write(
                session_id=session_id,
                chars=None,
                close_stdin=False,
                terminate=True,
                yield_time_ms=0,
                max_output_chars=1000,
            )

        assert session_id in manager._sessions
    finally:
        if session is not None and original_kill is not None:
            session.kill = original_kill
        try:
            await manager.close_all()
        finally:
            if process is not None and process.returncode is None:
                process.kill()
                await process.wait()


@pytest.mark.asyncio
async def test_auto_background_on_timeout_promotes_slow_command_and_keeps_fast_inline(tmp_path):
    observed = []
    observer = SimpleNamespace(notify=observed.append)
    manager = ExecSessionManager(observer=observer)
    tool = ExecTool(
        working_dir=str(tmp_path),
        timeout=1,
        session_manager=manager,
        auto_background_on_timeout=True,
    )
    session_tool = ExecSessionTool(manager=manager)
    ctx = RequestContext("websocket", "c1", session_key="websocket:c1")
    try:
        token = bind_request_context(ctx)
        try:
            fast = await tool.execute(command="echo quick-inline")
            assert "quick-inline" in fast
            assert "Exit code: 0" in fast
            assert "session_id:" not in fast
            assert observed == []
            assert await manager.list_snapshots("websocket:c1") == []

            slow = await tool.execute(
                command=_python_command("import time; print('still-going', flush=True); time.sleep(10)"),
                summary="Long build",
            )
            assert "session_id:" in slow
            assert "still running after 1s and moved to a managed background session" in slow
            sid = _session_id(slow)
            assert [(snap.process_id, snap.state) for snap in observed] == [(sid, "running")]
            snapshots = await manager.list_snapshots("websocket:c1")
            assert [(snap.process_id, snap.summary, snap.notify_on_exit) for snap in snapshots] == [
                (sid, "Long build", False),
            ]
            stopped = await session_tool.execute(session_id=sid, terminate=True)
            assert "terminated" in stopped.lower()

            observed_count = len(observed)
            hard_timed_out = await tool.execute(
                command=_python_command("import time; time.sleep(10)"),
                timeout=1,
            )
            assert "timed out after 1 seconds" in hard_timed_out
            assert "session_id:" not in hard_timed_out
            assert len(observed) == observed_count
        finally:
            reset_request_context(token)
    finally:
        await manager.close_all()


@pytest.mark.asyncio
async def test_settled_non_notified_background_process_stays_inspectable_with_output_and_owner_isolation(tmp_path):
    from kohaku.webui.session_processes import SessionProcesses

    manager = ExecSessionManager()
    tool = ExecTool(
        working_dir=str(tmp_path),
        timeout=1,
        session_manager=manager,
        auto_background_on_timeout=True,
    )
    session_tool = ExecSessionTool(manager=manager)
    session_processes = SessionProcesses(manager)
    ctx = RequestContext("websocket", "c1", session_key="websocket:c1")
    try:
        token = bind_request_context(ctx)
        try:
            slow = await tool.execute(
                command=_python_command("import time; time.sleep(1.2); print('settled-tail-line', flush=True)"),
                summary="Promoted check",
            )
            sid = _session_id(slow)
            polled = await session_tool.execute(session_id=sid, until_exit=True, timeout_ms=5000)
            assert "settled-tail-line" in polled
            assert "Exit code: 0" in polled
        finally:
            reset_request_context(token)

        assert await manager.list_snapshots("websocket:c1") == []
        listed = await session_processes.list("websocket:c1")
        assert [(row.process_id, row.state, row.exit_code, row.summary) for row in listed] == [
            (sid, "exited", 0, "Promoted check"),
        ]
        output = await session_processes.output("websocket:c1", sid, 16_000)
        assert output is not None
        assert "settled-tail-line" in output.output
        assert output.state == "exited"

        assert await session_processes.list("websocket:other") == []
        assert await session_processes.output("websocket:other", sid, 16_000) is None

        # Clearing settled history on session reset drops only that owner's retained records.
        loop = object.__new__(AgentLoop)
        loop._file_state_store = SimpleNamespace(discard=Mock())
        loop._exec_session_manager = manager
        loop.discard_session_file_state("websocket:other")
        assert len(await session_processes.list("websocket:c1")) == 1
        loop.discard_session_file_state("websocket:c1")
        assert await session_processes.list("websocket:c1") == []
        assert await session_processes.output("websocket:c1", sid, 16_000) is None
    finally:
        await manager.close_all()


def _start_options(tmp_path, command: str, owner: str) -> dict[str, object]:
    return {
        "command": command, "cwd": str(tmp_path), "env": {}, "timeout": 30,
        "shell_program": None, "login": False, "yield_time_ms": 0,
        "max_output_chars": 1000, "owner_session_key": owner,
    }


@pytest.mark.asyncio
async def test_a_slow_launch_does_not_hold_up_other_sessions(tmp_path, monkeypatch):
    manager = ExecSessionManager()
    launching = asyncio.Event()
    release = asyncio.Event()
    try:
        session_id, _ = await manager.start(
            **_start_options(tmp_path, _waiting_shell_command("ready"), "chat:a"))
        spawn = manager._spawn

        async def slow_spawn(*args, **kwargs):
            launching.set()
            await release.wait()
            return await spawn(*args, **kwargs)

        monkeypatch.setattr(manager, "_spawn", slow_spawn)
        launch = asyncio.create_task(manager.start(
            **_start_options(tmp_path, _waiting_shell_command("late"), "chat:b")))
        await asyncio.wait_for(launching.wait(), timeout=5)

        async with asyncio.timeout(5):
            assert await manager.peek_output("chat:a", session_id) is not None
            assert len(await manager.list(owner_session_key="chat:a")) == 1
            assert len(await manager.list_snapshots("chat:a")) == 1
            poll = await manager.write(
                session_id=session_id, chars=None, close_stdin=False, terminate=True,
                yield_time_ms=0, max_output_chars=1000, owner_session_key="chat:a",
            )
        assert poll.done and not launch.done()

        release.set()
        late_id, _ = await asyncio.wait_for(launch, timeout=10)
        assert late_id in manager._sessions
    finally:
        release.set()
        await manager.close_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["owner", "shutdown"])
async def test_stopping_waits_for_a_launch_and_ends_it(tmp_path, monkeypatch, stop):
    manager = ExecSessionManager()
    launching = asyncio.Event()
    release = asyncio.Event()
    spawned = []
    spawn = manager._spawn

    async def slow_spawn(*args, **kwargs):
        launching.set()
        await release.wait()
        spawned.append(await spawn(*args, **kwargs))
        return spawned[0]

    monkeypatch.setattr(manager, "_spawn", slow_spawn)
    try:
        launch = asyncio.create_task(manager.start(
            **_start_options(tmp_path, _waiting_shell_command("late"), "chat:a")))
        await asyncio.wait_for(launching.wait(), timeout=5)
        stopping = asyncio.create_task(
            manager.terminate_by_owner("chat:a") if stop == "owner" else manager.close_all())
        await asyncio.sleep(0.05)
        assert not stopping.done()

        release.set()
        assert await asyncio.wait_for(stopping, timeout=15) == 1
        await asyncio.wait_for(asyncio.gather(launch, return_exceptions=True), timeout=10)
        assert spawned[0].returncode is not None
        assert manager._sessions == {}
    finally:
        release.set()
        await manager.close_all()


@pytest.mark.asyncio
async def test_exec_yield_time_ms_cancellation_raises_exec_process_stopped_when_quiescent(tmp_path):
    manager = ExecSessionManager()
    exec_tool = ExecTool(working_dir=str(tmp_path), timeout=5, session_manager=manager)
    task = asyncio.create_task(
        exec_tool.execute(
            command=_python_command("import time; time.sleep(5)"),
            yield_time_ms=5000,
        )
    )
    try:
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(ExecProcessStopped):
            await task
        assert manager._sessions == {}
    finally:
        await manager.close_all()


@pytest.mark.asyncio
async def test_exec_yield_time_ms_cancellation_stays_plain_cancelled_when_kill_unsettled(
    tmp_path, monkeypatch,
):
    manager = ExecSessionManager()
    exec_tool = ExecTool(working_dir=str(tmp_path), timeout=5, session_manager=manager)
    real_kill = _ExecSession.kill

    async def failing_kill(self):
        raise RuntimeError("owned process tree did not settle")

    monkeypatch.setattr(_ExecSession, "kill", failing_kill)
    task = asyncio.create_task(
        exec_tool.execute(
            command=_python_command("import time; time.sleep(5)"),
            yield_time_ms=5000,
        )
    )
    try:
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await task
        assert not isinstance(exc_info.value, ExecProcessStopped)
        assert len(manager._sessions) == 1
    finally:
        monkeypatch.setattr(_ExecSession, "kill", real_kill)
        await manager.close_all()
