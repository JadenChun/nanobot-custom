"""Session support for long-running exec workflows."""

from __future__ import annotations

import asyncio
import functools
import time
import uuid
from collections import OrderedDict, deque
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from loguru import logger

from kohaku.agent.tools.base import Tool, ToolResult, tool_parameters
from kohaku.agent.tools.context import (
    RequestContext,
    ToolContext,
    current_request_context,
    current_request_session_key,
)
from kohaku.agent.tools.native_process import NativeProcessHandle
from kohaku.agent.tools.schema import (
    BooleanSchema,
    IntegerSchema,
    StringSchema,
    tool_parameters_schema,
)
from kohaku.agent.tools.seatbelt_profile import SeatbeltConfinement
from kohaku.security.folder_grants import FolderGrantSnapshot
from kohaku.security.native_admission import NativeProcessReservation

if TYPE_CHECKING:
    from kohaku.context_repo.policy import ResourceAccessPolicy
    from kohaku.security.desktop_permissions import (
        DesktopPermissionOwner,
        WorkspacePermissionReference,
    )
    from kohaku.session.source_store import SourceState

DEFAULT_YIELD_MS = 1000
MAX_YIELD_MS = 30_000
DEFAULT_WAIT_FOR_MS = 10_000
DEFAULT_UNTIL_EXIT_MS = 600_000
MAX_WAIT_FOR_MS = 600_000
DEFAULT_MAX_OUTPUT_CHARS = 10_000
MAX_OUTPUT_CHARS = 50_000
OUTPUT_DRAIN_GRACE_S = 0.1
DEFAULT_BACKGROUND_TIMEOUT = 4 * 60 * 60
DEFAULT_PROCESS_OUTPUT_CHARS = 16_000
MAX_SETTLED_PROCESSES_PER_OWNER = 20
MAX_SETTLED_PROCESS_OWNERS = 100

ProcessState = Literal["running", "exited", "timed_out", "terminated", "unknown"]
ContinuationState = Literal["waiting", "ready", "dispatching", "done", "cancelled", "unknown"]


@dataclass(frozen=True)
class ProcessSnapshot:
    process_id: str
    session_key: str
    channel: str
    chat_id: str
    command: str
    summary: str | None
    cwd: str
    state: ProcessState
    started_at_ms: int
    ended_at_ms: int | None
    exit_code: int | None
    notify_on_exit: bool
    continuation_state: ContinuationState | None
    continuation_reason: str | None
    has_output: bool


@dataclass(frozen=True)
class ProcessOutputSnapshot:
    process_id: str
    output: str
    truncated: bool
    state: ProcessState


@dataclass(frozen=True)
class _SettledProcessRecord:
    snapshot: ProcessSnapshot
    output: str
    truncated: bool


class ProcessObserver(Protocol):
    def notify(self, snapshot: ProcessSnapshot) -> None: ...


def notify_process_observer(observer: ProcessObserver | None, snapshot: ProcessSnapshot) -> None:
    if observer is not None:
        try:
            observer.notify(snapshot)
        except Exception:
            logger.exception("Could not report state of process {}", snapshot.process_id)


@dataclass(frozen=True)
class ExecCompletion:
    output: str
    exit_code: int | None
    timed_out: bool = False
    terminated: bool = False
    state: Literal["completed", "cancelled", "unknown"] = "completed"
    ended_at_ms: int | None = None
    output_truncated: bool = False


@runtime_checkable
class _SessionContinuationCanceller(Protocol):
    async def acancel_pending_for_session(
        self, session_key: str, *, reason: str = "owner_cancelled",
    ) -> int: ...


@runtime_checkable
class _ForegroundContinuationConsumer(Protocol):
    async def aconsume_for_foreground(
        self, session_id: str, owner_session_key: str | None,
    ) -> bool: ...


class ExecCompletionSink(Protocol):
    def started(self, session_id: str, command: str, cwd: str, origin: RequestContext, *,
                summary: str | None = None, started_at_ms: int | None = None) -> None: ...
    def inline_completed(
        self, session_id: str, result: ExecCompletion | None = None, *,
        reason: str = "returned_to_foreground",
    ) -> None: ...
    def finished(self, session_id: str, result: ExecCompletion) -> None: ...
    def cancelled(self, session_id: str, reason: str, result: ExecCompletion | None = None) -> None: ...
    def result(self, session_id: str, owner_session_key: str | None, *,
               source_state: SourceState | None = None) -> ExecCompletion | None: ...
    async def aresult(self, session_id: str, owner_session_key: str | None, *,
                      source_state: SourceState | None = None) -> ExecCompletion | None: ...


@dataclass(slots=True)
class _SessionPoll:
    output: str
    done: bool
    exit_code: int | None
    elapsed_s: float = 0.0
    timed_out: bool = False
    terminated: bool = False
    stdin_closed: bool = False
    truncated_chars: int = 0
    completion_state: str | None = None


@dataclass(slots=True)
class ExecSessionInfo:
    session_id: str
    command: str
    cwd: str
    elapsed_s: float
    idle_s: float
    remaining_s: float
    returncode: int | None
    owner_session_key: str | None = None


class _BoundedOutputBuffer:
    """Keep the first and most recent characters within a fixed budget."""

    def __init__(self, max_chars: int) -> None:
        self.max_chars = max_chars
        self._content = ""
        self._tail: deque[str] = deque()
        self._tail_chars = 0
        self._total_chars = 0
        self._truncated = False
        self._recent: deque[str] = deque()
        self._recent_chars = 0
        self._lifetime_chars = 0

    @property
    def has_output(self) -> bool:
        return self._total_chars > 0

    @property
    def has_retained_output(self) -> bool:
        return self._recent_chars > 0

    @property
    def retained_chars(self) -> int:
        return len(self._content) + self._tail_chars

    def append(self, text: str) -> None:
        if not text:
            return
        self._lifetime_chars += len(text)
        self._recent.append(text)
        self._recent_chars = self._trim_tail(
            self._recent, self._recent_chars + len(text), self.max_chars
        )
        self._total_chars += len(text)
        if not self._truncated:
            combined = self._content + text
            if len(combined) <= self.max_chars:
                self._content = combined
                return
            head_chars = self.max_chars // 2
            tail_chars = self.max_chars - head_chars
            self._content = combined[:head_chars]
            self._tail.append(combined[-tail_chars:])
            self._tail_chars = tail_chars
            self._truncated = True
            return

        tail_chars = self.max_chars - len(self._content)
        self._tail.append(text)
        self._tail_chars = self._trim_tail(self._tail, self._tail_chars + len(text), tail_chars)

    @staticmethod
    def _trim_tail(tail: deque[str], chars: int, limit: int) -> int:
        while chars > limit:
            excess = chars - limit
            first = tail[0]
            if len(first) <= excess:
                tail.popleft()
                chars -= len(first)
            else:
                tail[0] = first[excess:]
                chars -= excess
        return chars

    def peek_tail(self, max_chars: int) -> tuple[str, int]:
        count = max(0, min(max_chars, self._recent_chars))
        output = "".join(self._recent)[-count:] if count else ""
        return output, self._lifetime_chars - count

    def drain(self) -> tuple[str, int]:
        output = self._content + "".join(self._tail)
        truncated_chars = self._total_chars - len(output)
        self._content = ""
        self._tail.clear()
        self._tail_chars = 0
        self._total_chars = 0
        self._truncated = False
        return output, truncated_chars


class _ExecSession:
    def __init__(
        self,
        *,
        session_id: str,
        process: asyncio.subprocess.Process | NativeProcessHandle,
        command: str,
        cwd: str,
        timeout: int | None,
        owner_session_key: str | None = None,
        summary: str | None = None,
        origin: RequestContext | None = None,
        started_at_ms: int | None = None,
        notify_on_exit: bool = False,
        observer: ProcessObserver | None = None,
        process_tree: bool = False,
        resource_policy: ResourceAccessPolicy | None = None,
        allow_folder_grants: bool = False,
        grant_snapshot: FolderGrantSnapshot | None = None,
        permission_owner: DesktopPermissionOwner | None = None,
        permission_reference: WorkspacePermissionReference | None = None,
    ) -> None:
        self.session_id = session_id
        self.process = process
        self.command = command
        self.summary = summary
        self.cwd = cwd
        self.owner_session_key = owner_session_key
        channel, _, chat_id = (owner_session_key or "").partition(":")
        self.channel = origin.channel if origin is not None else channel
        self.chat_id = origin.chat_id if origin is not None else chat_id
        self.notify_on_exit = notify_on_exit
        self.stop_reason: str | None = None
        self._observer = observer
        self._process_tree = process_tree
        self._resource_policy = resource_policy
        self._allow_folder_grants = allow_folder_grants
        self._grant_snapshot = grant_snapshot
        self._permission_owner = permission_owner
        self._permission_reference = permission_reference
        self.started_at = time.monotonic()
        self.started_at_ms = started_at_ms if started_at_ms is not None else int(time.time() * 1000)
        self.ended_at_ms: int | None = None
        # timeout None/0 means no limit; an infinite deadline is never reached.
        self.deadline = time.monotonic() + timeout if timeout else float("inf")
        self.last_activity_at = self.started_at
        self._stdout = _BoundedOutputBuffer(MAX_OUTPUT_CHARS)
        self._stderr = _BoundedOutputBuffer(MAX_OUTPUT_CHARS)
        self._lock = asyncio.Lock()
        self._settlement_lock = asyncio.Lock()
        self._timed_out = False
        self._backgrounded_reported = False
        self._foreground_pollers = 0
        self._foreground_consumed = False
        self._foreground_poll_done = asyncio.Event()
        self._foreground_poll_done.set()
        self._termination_task: asyncio.Task[None] | None = None
        self._termination_lock = asyncio.Lock()
        self._stdout_task = asyncio.create_task(self._read_stream(process.stdout, self._stdout))
        self._stderr_task = asyncio.create_task(self._read_stream(process.stderr, self._stderr))
        self._deadline_task = (
            asyncio.create_task(self._expire_at_deadline())
            if self.deadline != float("inf")
            else None
        )

    async def _expire_at_deadline(self) -> None:
        remaining = self.deadline - time.monotonic()
        if remaining > 0:
            await asyncio.sleep(remaining)
        if await self._tree_quiescent():
            self._cancel_deadline()
            return
        try:
            await self.expire()
        except Exception:
            logger.exception(
                "Exec session {} deadline termination failed; owned process remains",
                self.session_id,
            )

    def _cancel_deadline(self) -> None:
        task = self._deadline_task
        if task is None or task is asyncio.current_task() or task.done():
            return
        task.cancel()
    def validate_input_access(self) -> None:
        permission_owner = self._permission_owner
        permission_reference = self._permission_reference
        if permission_owner is not None and permission_reference is not None:
            if not permission_owner.with_current_reference(permission_reference, lambda: None):
                raise PermissionError("workspace permission changed after this process started")
        policy = self._resource_policy
        if policy is None:
            return
        current = policy.folder_grants.snapshot() if policy.folder_grants is not None else None
        if current != self._grant_snapshot:
            raise PermissionError("folder access changed after this process started")
        policy.validate_path(
            Path(self.cwd),
            "exec",
            managed=True,
            allow_folder_grants=self._allow_folder_grants,
        )

    async def _read_stream(
        self,
        stream: asyncio.StreamReader | None,
        buffer: _BoundedOutputBuffer,
    ) -> None:
        if stream is None:
            return
        while True:
            chunk = await stream.read(4096)
            if not chunk:
                break
            text = chunk.decode("utf-8", errors="replace")
            async with self._lock:
                buffer.append(text)
                self.last_activity_at = time.monotonic()

    def snapshot(self) -> ProcessSnapshot:
        state: ProcessState = "running"
        if self.ended_at_ms is not None:
            state = "terminated" if self.stop_reason else "timed_out" if self._timed_out else "exited"
        return ProcessSnapshot(
            process_id=self.session_id, session_key=self.owner_session_key or "",
            channel=self.channel, chat_id=self.chat_id, command=self.command, summary=self.summary,
            cwd=self.cwd, state=state, started_at_ms=self.started_at_ms, ended_at_ms=self.ended_at_ms,
            exit_code=self.process.returncode if self.ended_at_ms is not None else None,
            notify_on_exit=self.notify_on_exit,
            continuation_state="waiting" if self.notify_on_exit else None,
            continuation_reason=None,
            has_output=self._stdout.has_retained_output or self._stderr.has_retained_output,
        )

    @property
    def backgrounded_reported(self) -> bool:
        return self._backgrounded_reported

    @property
    def foreground_consumed(self) -> bool:
        return self._foreground_consumed

    def mark_backgrounded(self) -> None:
        if self._backgrounded_reported:
            return
        self._backgrounded_reported = True
        self.report_state()

    def begin_foreground_poll(self) -> None:
        self._foreground_pollers += 1
        self._foreground_poll_done.clear()

    def end_foreground_poll(self, *, consumed: bool) -> None:
        if consumed:
            self._foreground_consumed = True
        self._foreground_pollers = max(0, self._foreground_pollers - 1)
        if self._foreground_pollers == 0:
            self._foreground_poll_done.set()

    async def wait_foreground_pollers(self) -> None:
        if self._foreground_pollers > 0:
            await self._foreground_poll_done.wait()

    def report_state(self) -> None:
        if self._observer is not None:
            notify_process_observer(self._observer, self.snapshot())

    def peek_output(self, max_chars: int) -> ProcessOutputSnapshot:
        max_chars = max(0, min(MAX_OUTPUT_CHARS, max_chars))
        stdout, stdout_omitted = self._stdout.peek_tail(max_chars)
        stderr, stderr_omitted = self._stderr.peek_tail(max_chars)
        output = "\n".join(part for part in (stdout, f"STDERR:\n{stderr}" if stderr else "") if part)
        truncated = bool(stdout_omitted or stderr_omitted or len(output) > max_chars)
        return ProcessOutputSnapshot(
            self.session_id, output[-max_chars:] if max_chars else "", truncated, self.snapshot().state
        )

    async def settle(self) -> bool:
        async with self._settlement_lock:
            if self.ended_at_ms is not None:
                return True
            if not await self._tree_quiescent():
                return False
            self._cancel_deadline()
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(
                    asyncio.gather(self._stdout_task, self._stderr_task),
                    timeout=2.0,
                )
            # Safety-net reap after normal exit.
            from kohaku.agent.tools.shell import (  # pyright: ignore[reportPrivateUsage]
                ExecTool,
                _reap_pid,  # pyright: ignore[reportPrivateUsage]
            )
            ExecTool._release_process_tree(self.process)  # pyright: ignore[reportPrivateUsage]
            _reap_pid(self.process.pid)  # pyright: ignore[reportPrivateUsage]
            self.ended_at_ms = int(time.time() * 1000)
            if self._backgrounded_reported:
                self.report_state()
            return True

    def request_stop(self, reason: str) -> None:
        if self.ended_at_ms is None and not self._timed_out and self.stop_reason is None:
            self.stop_reason = reason

    async def write(self, chars: str) -> str | None:
        if self.process.returncode is not None:
            return "session has already exited"
        stdin = self.process.stdin
        if stdin is None:
            return "session stdin is not available"
        try:
            payload = chars.encode("utf-8")
            permission_owner = self._permission_owner
            permission_reference = self._permission_reference
            if permission_owner is not None and permission_reference is not None:
                if not permission_owner.with_current_reference(
                    permission_reference,
                    lambda: stdin.write(payload),
                ):
                    return "workspace permission changed after this process started"
            else:
                stdin.write(payload)
            await stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            return "session stdin is closed"
        return None

    async def close_stdin(self) -> str | None:
        if self.process.returncode is not None:
            return "session has already exited"
        if self.process.stdin is None:
            return "session stdin is not available"
        self.process.stdin.close()
        with suppress(BrokenPipeError, ConnectionResetError):
            await self.process.stdin.wait_closed()
        return None

    async def _tree_quiescent(self, timeout: float = 0.0) -> bool:
        if isinstance(self.process, NativeProcessHandle):
            if timeout <= 0:
                return self.process.quiescence_proven()
            return await self.process.wait_quiescent(timeout)
        if not self._process_tree:
            return self.process.returncode is not None
        from kohaku.agent.tools.shell import ExecTool

        return await ExecTool.process_tree_quiescent(self.process, timeout=timeout)

    async def wait_settled(self, timeout: float | None = None) -> bool:
        """Wait for root exit and whole-tree quiescence within one bound."""
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        if self.process.returncode is None:
            try:
                await asyncio.wait_for(self.process.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                return False
        if isinstance(self.process, NativeProcessHandle):
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            return await self.process.wait_quiescent(remaining)
        while True:
            if await self._tree_quiescent():
                return True
            if deadline is not None and time.monotonic() >= deadline:
                return False
            await asyncio.sleep(0.02)

    async def poll(
        self,
        yield_time_ms: int,
        max_output_chars: int,
        *,
        wait_seconds: float | None = None,
        terminated: bool = False,
        stdin_closed: bool = False,
    ) -> _SessionPoll:
        self.last_activity_at = time.monotonic()
        wait_s = 0.0
        wait_started = time.monotonic()
        if wait_seconds is not None and wait_seconds > 0:
            remaining_s = self.deadline - time.monotonic()
            wait_s = 0 if remaining_s <= 0 else min(wait_seconds, remaining_s)
        elif yield_time_ms > 0:
            wait_s = min(yield_time_ms, MAX_YIELD_MS) / 1000
            remaining_s = self.deadline - time.monotonic()
            wait_s = 0 if remaining_s <= 0 else min(wait_s, remaining_s)
        if wait_s > 0 and self.process.returncode is None:
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self.process.wait(), timeout=wait_s)

        if (
            wait_s > 0
            and self.process.returncode is not None
            and not await self._tree_quiescent()
        ):
            remaining = max(0.0, wait_s - (time.monotonic() - wait_started))
            if remaining > 0:
                await self._tree_quiescent(timeout=remaining)

        deadline_reached = time.monotonic() >= self.deadline
        if deadline_reached and not await self._tree_quiescent():
            try:
                await self.expire()
            except Exception:
                logger.exception(
                    "Exec session {} deadline termination failed; owned process remains",
                    self.session_id,
                )

        quiescent = await self.settle()
        if not quiescent and yield_time_ms > 0:
            await self._wait_for_buffered_output()

        async with self._lock:
            stdout, stdout_truncated = self._stdout.drain()
            stderr, stderr_truncated = self._stderr.drain()

        output_parts = [stdout] if stdout else []
        if stderr:
            output_parts.append(f"STDERR:\n{stderr}")
        output = "\n".join(output_parts)
        output, response_truncated = _truncate_output(output, max_output_chars)
        return _SessionPoll(
            output=output,
            done=quiescent,
            exit_code=self.process.returncode,
            elapsed_s=max(0.0, time.monotonic() - self.started_at),
            timed_out=self._timed_out,
            terminated=terminated,
            stdin_closed=stdin_closed,
            truncated_chars=stdout_truncated + stderr_truncated + response_truncated,
        )

    async def kill(self) -> None:
        async with self._termination_lock:
            task = self._termination_task
            if task is None or (
                task.done() and (task.cancelled() or task.exception() is not None)
            ):
                task = asyncio.create_task(self._terminate_once())
                self._termination_task = task
        await asyncio.shield(task)
        self._cancel_deadline()

    async def _terminate_once(self) -> None:
        from kohaku.agent.tools.shell import ExecTool

        try:
            if isinstance(self.process, NativeProcessHandle):
                await self.process.kill_process_tree()
                if not await self._tree_quiescent(timeout=2.0):
                    raise RuntimeError("native process tree did not settle")
            elif self._process_tree:
                await ExecTool.kill_process_tree(self.process)
                if not await self._tree_quiescent(timeout=2.0):
                    raise RuntimeError("owned process tree did not settle")
            else:
                await ExecTool._kill_process(self.process)  # pyright: ignore[reportPrivateUsage]
        finally:
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(
                    asyncio.gather(
                        self._stdout_task,
                        self._stderr_task,
                        return_exceptions=True,
                    ),
                    timeout=2.0,
                )

    async def expire(self) -> None:
        if self.stop_reason is None:
            self._timed_out = True
        await self.kill()

    async def _wait_for_buffered_output(self) -> None:
        deadline = time.monotonic() + OUTPUT_DRAIN_GRACE_S
        while time.monotonic() < deadline:
            async with self._lock:
                if self._stdout.has_output or self._stderr.has_output:
                    return
            await asyncio.sleep(0.01)


class ExecSessionManager:
    def __init__(
        self, *, max_sessions: int = 8, idle_timeout: float = 1800,
        background_timeout: int = DEFAULT_BACKGROUND_TIMEOUT,
        observer: ProcessObserver | None = None,
    ) -> None:
        self.max_sessions = max_sessions
        self.idle_timeout = idle_timeout
        self.background_timeout = background_timeout
        self._observer = observer
        self._sessions: dict[str, _ExecSession] = {}
        self._settled_history: OrderedDict[str, OrderedDict[str, _SettledProcessRecord]] = OrderedDict()
        self._lock = asyncio.Lock()
        # Held for a whole launch. Taken before _lock by anything that must also see
        # a process still starting; reads take only _lock, so they never wait for one.
        self._launch_lock = asyncio.Lock()
        self._closed = False
        self._completion_sink: ExecCompletionSink | None = None
        self._monitors: dict[str, asyncio.Task[None]] = {}

    @property
    def has_capacity(self) -> bool:
        return not self._closed and len(self._sessions) < self.max_sessions

    def install_completion_sink(self, sink: ExecCompletionSink) -> None:
        if self._closed or self._completion_sink is not None:
            raise RuntimeError("process completion sink requires an open, unregistered manager")
        self._completion_sink = sink

    async def start(
        self,
        *,
        command: str,
        cwd: str,
        logical_cwd: str | None = None,
        env: dict[str, str],
        timeout: int | None,
        shell_program: str | None,
        login: bool,
        yield_time_ms: int,
        max_output_chars: int,
        owner_session_key: str | None = None,
        summary: str | None = None,
        display_command: str | None = None,
        notify_on_exit: bool = False,
        origin: RequestContext | None = None,
        native_admission: NativeProcessReservation | None = None,
        confinement: SeatbeltConfinement | None = None,
        resource_policy: ResourceAccessPolicy | None = None,
        allow_folder_grants: bool = False,
        grant_snapshot: FolderGrantSnapshot | None = None,
        foreground_wait_s: float | None = None,
        stdin_devnull: bool = False,
    ) -> tuple[str, _SessionPoll]:
        ownership_transferred = False
        spawn_attempted = False
        effective_logical_cwd = logical_cwd or cwd
        shown_command = display_command or command
        try:
            async with self._launch_lock:
                async with self._lock:
                    if self._closed:
                        raise RuntimeError("exec session manager is closed")
                    await self._cleanup_locked()
                    for identity, task in tuple(self._monitors.items()):
                        if task.done():
                            task.result()
                            self._monitors.pop(identity)
                    if len(self._sessions) >= self.max_sessions:
                        raise RuntimeError(f"maximum exec sessions reached ({self.max_sessions})")
                session_id = uuid.uuid4().hex[:12]
                started_at_ms = int(time.time() * 1000)
                sink = self._completion_sink if notify_on_exit else None
                if notify_on_exit:
                    if sink is None or origin is None or not owner_session_key or origin.session_key != owner_session_key:
                        raise ValueError("background continuation requires an enabled gateway and an owned request")
                    await asyncio.to_thread(
                        sink.started,
                        session_id,
                        shown_command,
                        effective_logical_cwd,
                        origin,
                        summary=summary,
                        started_at_ms=started_at_ms,
                    )
                try:
                    spawn = (
                        self._spawn if confinement is None
                        else functools.partial(self._spawn, confinement=confinement)
                    )
                    spawn_attempted = True
                    process = await spawn(
                        command,
                        cwd,
                        env,
                        shell_program,
                        login,
                        stdin_devnull=stdin_devnull,
                        native_admission=native_admission,
                    )
                except BaseException:
                    if sink is not None:
                        await asyncio.to_thread(sink.cancelled, session_id, "spawn_failed")
                    raise
                session = _ExecSession(
                    session_id=session_id,
                    process=process,
                    command=shown_command,
                    cwd=effective_logical_cwd,
                    timeout=self.background_timeout if timeout is None else timeout,
                    owner_session_key=owner_session_key,
                    summary=summary,
                    origin=origin,
                    started_at_ms=started_at_ms,
                    notify_on_exit=notify_on_exit,
                    observer=self._observer,
                    process_tree=True,
                    resource_policy=resource_policy,
                    allow_folder_grants=allow_folder_grants,
                    grant_snapshot=grant_snapshot,
                    permission_owner=(native_admission.permission_owner if native_admission else None),
                    permission_reference=(native_admission.permission_reference if native_admission else None),
                )
                ownership_transferred = True
                # No await since the spawn returned, so cancellation cannot orphan it.
                self._sessions[session_id] = session
                initial: asyncio.Future[_SessionPoll | None] = asyncio.get_running_loop().create_future()
                monitor = asyncio.create_task(self._watch_completion(session, sink, initial))
                self._monitors[session_id] = monitor
                monitor.add_done_callback(self._monitor_done)
        except BaseException as exc:
            if native_admission is not None and not ownership_transferred:
                native_admission.cancel_if_unlaunched()
            if isinstance(exc, asyncio.CancelledError) and not spawn_attempted:
                from kohaku.agent.tools.shell import ExecProcessStopped

                raise ExecProcessStopped() from exc
            raise

        session.begin_foreground_poll()
        poll: _SessionPoll | None = None
        try:
            poll = await session.poll(
                yield_time_ms,
                max_output_chars,
                wait_seconds=foreground_wait_s,
            )
        except BaseException as exc:
            session.end_foreground_poll(consumed=False)
            initial.set_result(None)
            session.request_stop("initial_turn_interrupted")
            try:
                await session.kill()
                await asyncio.shield(monitor)
            except BaseException as cleanup_exc:
                if isinstance(exc, asyncio.CancelledError):
                    raise asyncio.CancelledError(
                        "process tree did not settle"
                    ) from cleanup_exc
                raise
            async with self._lock:
                self._sessions.pop(session_id, None)
            if isinstance(exc, asyncio.CancelledError):
                from kohaku.agent.tools.shell import ExecProcessStopped

                raise ExecProcessStopped() from exc
            raise
        session.end_foreground_poll(consumed=poll.done)
        if not poll.done:
            session.mark_backgrounded()
        initial.set_result(poll)
        if poll.done:
            await asyncio.shield(monitor)
        return session_id, poll

    @staticmethod
    def _monitor_done(task: asyncio.Task[None]) -> None:
        if not task.cancelled() and task.exception() is not None:
            logger.error("Process completion could not settle; retained job requires inspection: {}", type(task.exception()).__name__)

    async def _watch_completion(
        self, session: _ExecSession, sink: ExecCompletionSink | None,
        initial: asyncio.Future[_SessionPoll | None],
    ) -> None:
        poll = await initial
        inline = poll is not None and poll.done
        remaining = session.deadline - time.monotonic()
        settled = inline or session.ended_at_ms is not None or await session.wait_settled(
            remaining if remaining != float("inf") else None
        )
        if not settled:
            await session.expire()
            settled = await session.wait_settled(0)
        if not settled or not await session.settle():
            raise RuntimeError("exec session tree did not settle")
        await session.wait_foreground_pollers()
        if sink is not None:
            snapshot = session.snapshot()
            output = session.peek_output(MAX_OUTPUT_CHARS)
            result = ExecCompletion(
                output.output, snapshot.exit_code, snapshot.state == "timed_out",
                snapshot.state == "terminated", ended_at_ms=snapshot.ended_at_ms,
                output_truncated=output.truncated,
            )
            if session.stop_reason is not None:
                await asyncio.to_thread(sink.cancelled, session.session_id, session.stop_reason, result)
            elif inline:
                await asyncio.to_thread(
                    sink.inline_completed, session.session_id, result,
                    reason="returned_to_foreground",
                )
            elif session.foreground_consumed:
                await asyncio.to_thread(
                    sink.inline_completed, session.session_id, result,
                    reason="consumed_by_foreground",
                )
            else:
                await asyncio.to_thread(sink.finished, session.session_id, result)
        if sink is not None or inline:
            async with self._lock:
                self._sessions.pop(session.session_id, None)

    async def write(
        self,
        *,
        session_id: str,
        chars: str | None,
        close_stdin: bool,
        terminate: bool,
        yield_time_ms: int,
        max_output_chars: int,
        owner_session_key: str | None = None,
    ) -> _SessionPoll:
        async with self._lock:
            await self._cleanup_locked()
            session = self._sessions.get(session_id)
        if session is None:
            if self._completion_sink is not None and not (chars or close_stdin or terminate):
                request = current_request_context()
                completed = await self._completion_sink.aresult(session_id, owner_session_key,
                    source_state=request.source_state if request is not None else None)
                if completed is not None:
                    if isinstance(self._completion_sink, _ForegroundContinuationConsumer):
                        await self._completion_sink.aconsume_for_foreground(
                            session_id, owner_session_key,
                        )
                    return _SessionPoll(completed.output, True, completed.exit_code, timed_out=completed.timed_out,
                                        terminated=completed.terminated, completion_state=completed.state)
            raise KeyError(session_id)
        if session.owner_session_key and session.owner_session_key != owner_session_key:
            raise KeyError(session_id)

        if chars:
            self._validate_managed_session_input(session)
            error = await session.write(chars)
            if error:
                raise RuntimeError(error)
        stdin_closed = False
        if close_stdin:
            self._validate_managed_session_input(session)
            error = await session.close_stdin()
            if error:
                raise RuntimeError(error)
            stdin_closed = True
        if terminate:
            session.request_stop("terminated")
            await session.kill()
        session.begin_foreground_poll()
        consumed = False
        try:
            poll = await session.poll(
                yield_time_ms,
                max_output_chars,
                terminated=terminate,
                stdin_closed=stdin_closed,
            )
            consumed = poll.done and not terminate
        finally:
            session.end_foreground_poll(consumed=consumed)
        if poll.done:
            monitor = self._monitors.get(session_id)
            if session.notify_on_exit and monitor is not None:
                await asyncio.shield(monitor)
            async with self._lock:
                self._record_settled_locked(session)
                self._sessions.pop(session_id, None)
        return poll

    @staticmethod
    def _validate_managed_session_input(session: _ExecSession) -> None:
        try:
            session.validate_input_access()
        except (OSError, PermissionError, RuntimeError, ValueError) as exc:
            raise RuntimeError(f"process input is blocked by current workspace access: {exc}") from exc

    async def active_writer_roots(self) -> tuple[tuple[str | None, str], ...]:
        """Gateway-only inventory across owners, without commands or output."""
        async with self._launch_lock, self._lock:
            return tuple(
                (session.owner_session_key, session.cwd)
                for session in self._sessions.values()
                if session.process.returncode is None
            )

    async def list(self, *, owner_session_key: str | None = None) -> list[ExecSessionInfo]:
        async with self._lock:
            await self._cleanup_locked()
            now = time.monotonic()
            return [
                ExecSessionInfo(
                    session_id=session_id,
                    command=session.command,
                    cwd=session.cwd,
                    elapsed_s=max(0.0, now - session.started_at),
                    idle_s=max(0.0, now - session.last_activity_at),
                    remaining_s=max(0.0, session.deadline - now),
                    returncode=session.process.returncode,
                    owner_session_key=session.owner_session_key,
                )
                for session_id, session in sorted(self._sessions.items())
                if session.owner_session_key == owner_session_key
            ]

    def _record_settled_locked(self, session: _ExecSession) -> None:
        if (
            not session.backgrounded_reported
            or session.notify_on_exit
            or not session.owner_session_key
        ):
            return
        owner = session.owner_session_key
        bucket = self._settled_history.get(owner)
        if bucket is None:
            bucket = OrderedDict[str, _SettledProcessRecord]()
            self._settled_history[owner] = bucket
        else:
            self._settled_history.move_to_end(owner)
        tail = session.peek_output(DEFAULT_PROCESS_OUTPUT_CHARS)
        bucket[session.session_id] = _SettledProcessRecord(
            snapshot=session.snapshot(),
            output=tail.output,
            truncated=tail.truncated,
        )
        bucket.move_to_end(session.session_id)
        while len(bucket) > MAX_SETTLED_PROCESSES_PER_OWNER:
            bucket.popitem(last=False)
        while len(self._settled_history) > MAX_SETTLED_PROCESS_OWNERS:
            self._settled_history.popitem(last=False)

    async def list_snapshots(self, owner_session_key: str) -> list[ProcessSnapshot]:
        async with self._lock:
            return [
                session.snapshot() for session in self._sessions.values()
                if session.owner_session_key == owner_session_key and session.backgrounded_reported
            ]

    async def list_settled_snapshots(self, owner_session_key: str) -> list[ProcessSnapshot]:
        async with self._lock:
            bucket = self._settled_history.get(owner_session_key)
            if not bucket:
                return []
            return [entry.snapshot for entry in bucket.values()]

    def clear_settled_history(self, owner_session_key: str) -> None:
        """Drop retained non-notified background snapshots for a reset or removed session."""
        self._settled_history.pop(owner_session_key, None)

    async def peek_output(
        self, owner_session_key: str, session_id: str, *, max_chars: int = DEFAULT_PROCESS_OUTPUT_CHARS,
    ) -> ProcessOutputSnapshot | None:
        async with self._lock:
            session = self._sessions.get(session_id)
            if session is not None and session.owner_session_key == owner_session_key:
                return session.peek_output(max_chars)
            bucket = self._settled_history.get(owner_session_key)
            if bucket is not None:
                settled = bucket.get(session_id)
                if settled is not None:
                    limit = max(0, min(max_chars, MAX_OUTPUT_CHARS))
                    return ProcessOutputSnapshot(
                        process_id=session_id,
                        output=settled.output[-limit:] if limit else "",
                        truncated=settled.truncated or len(settled.output) > limit,
                        state=settled.snapshot.state,
                    )
            return None

    async def terminate_owned(
        self, owner_session_key: str, session_id: str, *, reason: str = "user_terminated",
    ) -> ProcessSnapshot | None:
        async with self._lock:
            session = self._sessions.get(session_id)
            if session is None or session.owner_session_key != owner_session_key:
                return None
            session.request_stop(reason)
        await self._stop_session(session)
        async with self._lock:
            self._record_settled_locked(session)
            self._sessions.pop(session_id, None)
        snapshot = session.snapshot()
        if session.notify_on_exit and session.stop_reason is not None:
            return replace(snapshot, continuation_state="cancelled", continuation_reason=session.stop_reason)
        return snapshot

    async def _stop_session(self, session: _ExecSession) -> None:
        if session.ended_at_ms is None:
            await session.kill()
            await session.settle()
        monitor = self._monitors.get(session.session_id)
        if monitor is not None:
            await asyncio.shield(monitor)

    async def close_all(self) -> int:
        """Terminate and remove all active sessions during shutdown."""
        async with self._launch_lock, self._lock:
            self._closed = True
            sessions: list[_ExecSession] = list(self._sessions.values())
            for session in sessions:
                session.request_stop("runtime_shutdown")
            self._sessions.clear()
            self._settled_history.clear()
        results: list[None | BaseException] = list(await asyncio.gather(
            *(self._stop_session(session) for session in sessions),
            return_exceptions=True,
        ))
        failures: list[tuple[_ExecSession, BaseException]] = [
            (session, result)
            for session, result in zip(sessions, results, strict=True)
            if isinstance(result, BaseException)
        ]
        if failures:
            async with self._lock:
                for session, _ in failures:
                    self._sessions[session.session_id] = session
            if len(failures) == 1:
                raise failures[0][1]
            raise BaseExceptionGroup(
                "failed to close exec sessions",
                [result for _, result in failures],
            )
        monitors = list(self._monitors.values())
        self._monitors.clear()
        await asyncio.gather(*monitors)
        return len(sessions)

    async def terminate_by_owner(self, owner_session_key: str) -> int:
        """Terminate all sessions owned by owner_session_key. Returns count."""
        async with self._launch_lock, self._lock:
            victims: list[_ExecSession] = []
            for sid, s in list(self._sessions.items()):
                if s.owner_session_key == owner_session_key:
                    s.request_stop("owner_cancelled")
                    victims.append(self._sessions.pop(sid))
        results: list[None | BaseException] = list(await asyncio.gather(
            *(self._stop_session(s) for s in victims),
            return_exceptions=True,
        ))
        failures: list[tuple[_ExecSession, BaseException]] = [
            (session, result)
            for session, result in zip(victims, results, strict=True)
            if isinstance(result, BaseException)
        ]
        if failures:
            async with self._lock:
                for session, _ in failures:
                    self._sessions[session.session_id] = session
            if len(failures) == 1:
                raise failures[0][1]
            raise BaseExceptionGroup(
                "failed to terminate exec sessions by owner",
                [result for _, result in failures],
            )
        async with self._lock:
            for victim in victims:
                self._record_settled_locked(victim)
        return len(victims)

    async def cancel_pending_continuations(
        self, owner_session_key: str, *, reason: str = "owner_cancelled",
    ) -> int:
        """Cancel ready process continuations owned by *owner_session_key*."""
        sink = self._completion_sink
        if not isinstance(sink, _SessionContinuationCanceller):
            return 0
        return await sink.acancel_pending_for_session(owner_session_key, reason=reason)

    async def _cleanup_locked(self) -> None:
        now = time.monotonic()
        stale = [
            session_id
            for session_id, session in self._sessions.items()
            if not session.notify_on_exit and now - session.last_activity_at > self.idle_timeout
        ]
        for session_id in stale:
            session = self._sessions[session_id]
            session.request_stop("idle_timeout")
            try:
                if session.ended_at_ms is None:
                    await session.kill()
                    await session.settle()
            except Exception:
                logger.exception(
                    "Exec session {} idle cleanup failed; owned process remains",
                    session_id,
                )
                raise
            self._record_settled_locked(session)
            self._sessions.pop(session_id, None)

    async def _spawn(
        self,
        command: str,
        cwd: str,
        env: dict[str, str],
        shell_program: str | None,
        login: bool,
        *,
        stdin_devnull: bool = False,
        native_admission: NativeProcessReservation | None = None,
        confinement: SeatbeltConfinement | None = None,
    ) -> asyncio.subprocess.Process | NativeProcessHandle:
        from kohaku.agent.tools.shell import ExecTool

        spawn = (
            ExecTool._spawn if confinement is None  # pyright: ignore[reportPrivateUsage]
            else functools.partial(
                ExecTool._spawn, confinement=confinement,  # pyright: ignore[reportPrivateUsage]
            )
        )
        return await spawn(
            command, cwd, env, shell_program, login,
            stdin=asyncio.subprocess.DEVNULL if stdin_devnull else asyncio.subprocess.PIPE,
            process_tree=True,
            native_admission=native_admission,
        )


DEFAULT_EXEC_SESSION_MANAGER = ExecSessionManager()


def clamp_session_int(value: int | None, default: int, minimum: int, maximum: int) -> int:
    if value is None:
        return default
    return min(max(value, minimum), maximum)


def _truncate_output(output: str, max_output_chars: int) -> tuple[str, int]:
    if len(output) <= max_output_chars:
        return output, 0
    head_chars = max_output_chars // 2
    tail_chars = max_output_chars - head_chars
    omitted = len(output) - max_output_chars
    return output[:head_chars] + output[-tail_chars:], omitted


def format_session_poll(session_id: str, poll: _SessionPoll) -> str:
    parts = [poll.output] if poll.output else []
    if poll.truncated_chars:
        parts.append(f"({poll.truncated_chars:,} chars truncated from output)")
    if poll.timed_out:
        parts.append("Error: Command timed out; session was terminated.")
    if poll.terminated and not poll.timed_out:
        parts.append("Session terminated.")
    if poll.stdin_closed:
        parts.append("Stdin closed.")
    if poll.completion_state == "unknown":
        parts.append("Process outcome unknown after interruption; inspect retained effects before retrying.")
    elif poll.done:
        parts.append(f"Exit code: {poll.exit_code}")
    else:
        parts.append(f"Process running. session_id: {session_id}")
    parts.append(f"Elapsed: {poll.elapsed_s:.1f}s")
    return "\n".join(parts) if parts else "(no output yet)"


@tool_parameters(
    tool_parameters_schema(
        session_id=StringSchema("Session ID returned by exec."),
        input=StringSchema(
            "Text to send to stdin; omit to poll output.",
            nullable=True,
        ),
        close_stdin=BooleanSchema(
            description="Close stdin after sending input.",
            default=False,
        ),
        terminate=BooleanSchema(
            description="Terminate the session; use alone.",
            default=False,
        ),
        wait_for=StringSchema(
            "Return when this text appears in output.",
            min_length=1,
            nullable=True,
        ),
        until_exit=BooleanSchema(
            description="Wait for the process to exit.",
            default=False,
        ),
        timeout_ms=IntegerSchema(
            description="Maximum wait: 1s normally, 10s for wait_for, 10m for until_exit.",
            minimum=0,
            maximum=MAX_WAIT_FOR_MS,
            nullable=True,
        ),
        required=["session_id"],
    )
)
class ExecSessionTool(Tool):
    exposure = "deferred"
    namespace = "processes"
    search_keywords = ("background process", "interactive", "poll output", "stdin", "tty", "session")
    """Interact with or wait for a running exec session."""

    _scopes = {"core", "subagent"}
    config_key = "exec"

    @classmethod
    def config_cls(cls):
        from kohaku.agent.tools.shell import ExecToolConfig

        return ExecToolConfig

    @classmethod
    def enabled(cls, ctx: ToolContext) -> bool:
        return ctx.config.exec.enable

    def __init__(
        self,
        *,
        manager: ExecSessionManager | None = None,
    ) -> None:
        self._manager = manager or DEFAULT_EXEC_SESSION_MANAGER

    @classmethod
    def create(cls, ctx: ToolContext) -> Tool:
        return cls(manager=ctx.exec_session_manager)

    @property
    def exclusive(self) -> bool:
        return True

    @property
    def name(self) -> str:
        return "exec_session"

    @property
    def description(self) -> str:
        return "Manage a session returned by exec."

    async def execute(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        session_id: str,
        input: str | None = None,
        close_stdin: bool = False,
        terminate: bool = False,
        wait_for: str | None = None,
        until_exit: bool = False,
        timeout_ms: int | None = None,
        **kwargs: Any,
    ) -> str:
        try:
            if wait_for == "":
                return ToolResult.error("Error: wait_for must not be empty.")
            if wait_for is not None and until_exit:
                return ToolResult.error(
                    "Error: wait_for and until_exit are mutually exclusive."
                )
            if terminate:
                if any(
                    (
                        input is not None,
                        close_stdin,
                        wait_for is not None,
                        until_exit,
                        timeout_ms is not None,
                    )
                ):
                    return ToolResult.error("Error: terminate must be used alone.")
                poll = await self._manager.write(
                    session_id=session_id,
                    chars=None,
                    close_stdin=False,
                    terminate=True,
                    yield_time_ms=0,
                    max_output_chars=DEFAULT_MAX_OUTPUT_CHARS,
                    owner_session_key=current_request_session_key(),
                )
                result = format_session_poll(session_id, poll)
                return ToolResult.error(result) if poll.timed_out else result

            default_timeout_ms = (
                DEFAULT_UNTIL_EXIT_MS
                if until_exit
                else DEFAULT_WAIT_FOR_MS
                if wait_for is not None
                else DEFAULT_YIELD_MS
            )
            return await self._wait(
                session_id=session_id,
                input=input,
                close_stdin=close_stdin,
                wait_for=wait_for,
                until_exit=until_exit,
                timeout_ms=clamp_session_int(
                    timeout_ms,
                    default_timeout_ms,
                    0,
                    MAX_WAIT_FOR_MS,
                ),
            )
        except KeyError:
            return ToolResult.error(f"Error: exec session not found: {session_id!r}")
        except Exception as exc:
            return ToolResult.error(f"Error managing exec session: {exc}")

    async def _wait(
        self,
        *,
        session_id: str,
        input: str | None,
        close_stdin: bool,
        wait_for: str | None,
        until_exit: bool,
        timeout_ms: int,
    ) -> str:
        deadline = time.monotonic() + (timeout_ms / 1000)
        aggregate = _BoundedOutputBuffer(DEFAULT_MAX_OUTPUT_CHARS)
        upstream_truncated = 0
        search_overlap = ""
        first = True
        matched = False

        while True:
            remaining_ms = max(0, int((deadline - time.monotonic()) * 1000))
            step_ms = min(MAX_YIELD_MS if until_exit else 500, remaining_ms)
            poll = await self._manager.write(
                session_id=session_id,
                chars=input if first else None,
                close_stdin=close_stdin if first else False,
                terminate=False,
                yield_time_ms=step_ms,
                max_output_chars=MAX_OUTPUT_CHARS,
                owner_session_key=current_request_session_key(),
            )
            first = False
            upstream_truncated += poll.truncated_chars
            if poll.output:
                aggregate.append(poll.output)
                if wait_for is not None:
                    searchable = search_overlap + poll.output
                    matched = wait_for in searchable
                    overlap_chars = len(wait_for) - 1
                    search_overlap = searchable[-overlap_chars:] if overlap_chars else ""

            expired = time.monotonic() >= deadline
            has_activity = wait_for is None and not until_exit and bool(poll.output)
            if poll.done or matched or has_activity or expired:
                poll.output, aggregate_truncated = aggregate.drain()
                poll.truncated_chars = upstream_truncated + aggregate_truncated
                result = format_session_poll(session_id, poll)
                if wait_for is not None and not matched:
                    result += f"\nWait target not observed: {wait_for!r}"
                elif until_exit and not poll.done:
                    result += (
                        f"\nWait timed out after {timeout_ms / 1000:g}s; "
                        "session remains active."
                    )
                return ToolResult.error(result) if poll.timed_out else result


@tool_parameters(tool_parameters_schema())
class ListExecSessionsTool(Tool):
    exposure = "deferred"
    namespace = "processes"
    search_keywords = ("list processes", "background jobs")
    """List active exec sessions."""

    _scopes = {"core", "subagent"}
    config_key = "exec"

    @classmethod
    def config_cls(cls):
        from kohaku.agent.tools.shell import ExecToolConfig

        return ExecToolConfig

    @classmethod
    def enabled(cls, ctx: ToolContext) -> bool:
        return ctx.config.exec.enable

    def __init__(
        self,
        *,
        manager: ExecSessionManager | None = None,
    ) -> None:
        self._manager = manager or DEFAULT_EXEC_SESSION_MANAGER

    @classmethod
    def create(cls, ctx: ToolContext) -> Tool:
        return cls(manager=ctx.exec_session_manager)

    @property
    def name(self) -> str:
        return "list_exec_sessions"

    @property
    def description(self) -> str:
        return "List active exec sessions."

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, **kwargs: Any) -> str:
        try:
            sessions = await self._manager.list(
                owner_session_key=current_request_session_key(),
            )
            if not sessions:
                return "No active exec sessions."
            lines: list[str] = []
            for info in sessions:
                command = " ".join(info.command.split())
                if len(command) > 120:
                    command = command[:119] + "..."
                status = "exited" if info.returncode is not None else "running"
                lines.append(
                    f"{info.session_id} | {status} | elapsed={info.elapsed_s:.1f}s "
                    f"| idle={info.idle_s:.1f}s | remaining={info.remaining_s:.1f}s "
                    f"| cwd={info.cwd} | {command}"
                )
            return "\n".join(lines)
        except Exception as exc:
            return ToolResult.error(f"Error listing exec sessions: {exc}")
