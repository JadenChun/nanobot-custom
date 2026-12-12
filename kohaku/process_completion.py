"""Durable process completion to the existing assistant's session-turn queue."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import json
import queue
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Protocol

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from kohaku.agent.automation_turns import (
    AutomationTurnError,
    LocalTriggerAssistant,
    ProcessContinuationCancelledError,
    submit_process_completion_turn,
)
from kohaku.agent.tools.context import RequestContext
from kohaku.agent.tools.exec_session import (
    ContinuationState,
    ExecCompletion,
    ProcessObserver,
    ProcessSnapshot,
    ProcessState,
    notify_process_observer,
)
from kohaku.security.desktop_permissions import WorkspaceFullAccessReference
from kohaku.security.workspace_access import WorkspaceAccessMode, build_workspace_scope
from kohaku.session.manager import SessionManager
from kohaku.session.source_store import SourceOriginMismatchError, SourceState
from kohaku.triggers.local_session_turns import LOCAL_TRIGGER_META
from kohaku.webui.metadata import WEBUI_TURN_METADATA_KEY

_INSPECTION_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
    max_workers=1, thread_name_prefix="process-completion-inspection"
)


class ProcessAssistant(LocalTriggerAssistant, Protocol):
    sessions: SessionManager


class ProcessRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    state: ContinuationState = "waiting"
    started_at_ms: int
    ended_at_ms: int | None = None
    session_key: str
    channel: str
    chat_id: str
    instruction: str = Field(max_length=64000)
    instruction_ref: str | None = None
    command: str = Field(max_length=16000)
    summary: str | None = None
    cwd: str
    project_path: str
    access_mode: WorkspaceAccessMode
    reply_metadata: dict[str, Any] = Field(default_factory=dict)
    output: str = ""
    output_truncated: bool = False
    exit_code: int | None = None
    timed_out: bool = False
    terminated: bool = False
    reason: str | None = None
    source_state: SourceState | None = None
    _stored_json: str | None = PrivateAttr(default=None)

    @classmethod
    def from_stored_json(cls, raw: str) -> ProcessRecord:
        record = cls.model_validate_json(raw)
        record._stored_json = raw
        return record

    @property
    def original_json(self) -> str:
        """Original journal bytes, excluded from persisted/public record fields."""
        if self._stored_json is None:
            raise ValueError("process transition requires its original stored bytes")
        return self._stored_json

    def snapshot(self) -> ProcessSnapshot:
        state: ProcessState
        if self.state == "waiting":
            state = "running"
        elif self.terminated or self.reason in {
            "terminated", "owner_cancelled", "runtime_shutdown", "user_terminated", "initial_turn_interrupted",
        }:
            state = "terminated"
        elif self.timed_out:
            state = "timed_out"
        elif (self.ended_at_ms is not None or self.exit_code is not None
              or self.state in ("ready", "dispatching", "done")):
            state = "exited"
        else:
            state = "unknown"
        return ProcessSnapshot(
            process_id=self.id, session_key=self.session_key, channel=self.channel, chat_id=self.chat_id,
            command=self.command, summary=self.summary, cwd=self.cwd, state=state,
            started_at_ms=self.started_at_ms, ended_at_ms=self.ended_at_ms, exit_code=self.exit_code,
            notify_on_exit=True, continuation_state=self.state, continuation_reason=self.reason,
            has_output=bool(self.output),
        )


class _PersistenceLane:
    """One bounded ordered SQLite writer for one process owner."""

    def __init__(self, path: Path, *, max_pending: int = 64) -> None:
        self.path = path
        self._queue: queue.Queue[tuple[Callable[[sqlite3.Connection], Any], concurrent.futures.Future[Any]] | None] = queue.Queue(maxsize=max_pending)
        self._closed = False
        ready: concurrent.futures.Future[None] = concurrent.futures.Future()
        self._thread = threading.Thread(
            target=self._run,
            args=(ready,),
            name="process-completion-journal",
            daemon=True,
        )
        self._thread.start()
        try:
            ready.result(timeout=10)
        except concurrent.futures.TimeoutError as exc:
            self._queue.put_nowait(None)
            raise RuntimeError("process completion journal did not open") from exc

    def run(self, operation: Callable[[sqlite3.Connection], Any]) -> Any:
        if self._closed:
            raise RuntimeError("process completion journal is closed")
        future: concurrent.futures.Future[Any] = concurrent.futures.Future()
        self._queue.put((operation, future))
        try:
            return future.result(timeout=10)
        except concurrent.futures.TimeoutError as exc:
            raise RuntimeError("process completion journal did not settle") from exc

    def _run(self, ready: concurrent.futures.Future[None]) -> None:
        try:
            with contextlib.closing(sqlite3.connect(self.path)) as db:
                db.execute("PRAGMA synchronous=FULL")
                with db:
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS processes (id TEXT PRIMARY KEY, data TEXT NOT NULL)"
                    )
                ready.set_result(None)
                while True:
                    item = self._queue.get()
                    if item is None:
                        return
                    operation, future = item
                    try:
                        with db:
                            result = operation(db)
                    except BaseException as exc:
                        future.set_exception(exc)
                    else:
                        future.set_result(result)
        except BaseException as exc:
            if ready.done():
                raise
            ready.set_exception(exc)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._queue.put(None)
        self._thread.join(timeout=5)
        if self._thread.is_alive():
            raise RuntimeError("process completion journal did not stop")


class ProcessCompletionRuntime:
    """Journal first, then submit once through canonical assistant ownership.

    A crash with an active process or admitted continuation is unknown. It is
    retained for inspection and never treated as permission to replay effects.
    """

    def __init__(
        self, root: Path, assistant: ProcessAssistant, *, observer: ProcessObserver | None = None,
    ):
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = root / "processes.sqlite3"
        self.assistant = assistant
        self._observer = observer
        self._started = False
        self._closed = False
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._lane = _PersistenceLane(self.path)
        try:
            self._loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = None
        self._loop_thread_id = threading.get_ident() if self._loop is not None else None

    def _read(self, operation: Callable[[sqlite3.Connection], Any]) -> Any:
        try:
            return self._lane.run(operation)
        except RuntimeError:
            # Closed runtimes keep their durable read surface inspectable. The
            # connection is opened and read on the inspection thread so that no
            # SQLite work runs on the event-loop thread.
            if threading.get_ident() == self._loop_thread_id:
                return _INSPECTION_EXECUTOR.submit(self._durable_read, operation).result(timeout=10)
            return self._durable_read(operation)

    def _durable_read(self, operation: Callable[[sqlite3.Connection], Any]) -> Any:
        db = sqlite3.connect(self.path)
        try:
            return operation(db)
        finally:
            db.close()

    def records(self) -> list[ProcessRecord]:
        rows = self._read(lambda db: db.execute("SELECT data FROM processes").fetchall())
        return [self._parse_record(row[0]) for row in rows]

    def list_for_session(self, session_key: str, *, limit: int = 50) -> list[ProcessRecord]:
        def select(db: sqlite3.Connection) -> list[tuple[str]]:
            return db.execute(
                """SELECT data FROM processes
                   WHERE json_extract(data, '$.session_key') = ?
                   ORDER BY json_extract(data, '$.started_at_ms') DESC, id DESC LIMIT ?""",
                (session_key, max(0, limit)),
            ).fetchall()

        return [self._parse_record(raw) for (raw,) in self._read(select)]

    async def alist_for_session(self, session_key: str, *, limit: int = 50) -> list[ProcessRecord]:
        return await asyncio.to_thread(self.list_for_session, session_key, limit=limit)

    @staticmethod
    def _parse_record(raw: str) -> ProcessRecord:
        return ProcessRecord.from_stored_json(raw)

    def get(self, identity: str) -> ProcessRecord:
        row = self._read(
            lambda db: db.execute(
                "SELECT data FROM processes WHERE id=?", (identity,)
            ).fetchone()
        )
        if row is None:
            raise ValueError("unknown background process")
        record = self._parse_record(row[0])
        if record.id != identity:
            raise ValueError("process journal identity mismatch")
        return record

    def _save(self, record: ProcessRecord, *, expected: str | None) -> None:
        raw = record.model_dump_json()
        def operation(db: sqlite3.Connection) -> None:
            db.execute("BEGIN IMMEDIATE")
            if expected is None:
                if db.execute("SELECT count(*) FROM processes").fetchone()[0] >= 4096:
                    raise ValueError(
                        "process journal is full; review retained records before starting more work"
                    )
                db.execute(
                    "INSERT INTO processes(id,data) VALUES (?,?)",
                    (record.id, raw),
                )
            else:
                result = db.execute(
                    "UPDATE processes SET data=? WHERE id=? AND data=?",
                    (raw, record.id, expected),
                )
                if result.rowcount != 1:
                    raise ValueError("process continuation state changed")

        self._lane.run(operation)

    def _transition(
        self,
        record: ProcessRecord,
        state: ContinuationState,
        notify: bool = True,
        /,
        **updates: object,
    ) -> None:
        replacement = ProcessRecord.model_validate({**record.model_dump(), **updates, "state": state})
        self._save(replacement, expected=record.original_json)
        if notify and self._observer is not None:
            notify_process_observer(self._observer, replacement.snapshot())

    def started(
        self, session_id: str, command: str, cwd: str, origin: RequestContext, *,
        summary: str | None = None, started_at_ms: int | None = None,
    ) -> None:
        if self._closed or not self._started or not origin.session_key or origin.workspace_scope is None:
            raise ValueError("background completion requires a running gateway and a captured workspace scope")
        if not origin.persistent_session:
            raise ValueError("durable background continuation is unavailable for temporary conversations")
        if not isinstance(origin.source_state, SourceState) or origin.source_state.session_key != origin.session_key:
            raise ValueError("background completion requires an admitted canonical source")
        scope = origin.workspace_scope
        reply_metadata = {
            name: origin.metadata[name]
            for name in ("message_id", "message_thread_id", "thread_id")
            if name in origin.metadata
        }
        live_controls = origin.metadata.get("live_turn_controls")
        if live_controls is True or live_controls == "approval":
            reply_metadata["live_turn_controls"] = live_controls
        for flag in ("webui", "_wants_stream"):
            if origin.metadata.get(flag) is True:
                reply_metadata[flag] = True
        record = ProcessRecord(
            id=session_id, started_at_ms=started_at_ms if started_at_ms is not None else int(time.time() * 1000),
            session_key=origin.session_key, summary=summary,
            channel=origin.channel, chat_id=origin.chat_id, command=command, cwd=cwd,
            project_path=str(scope.project_path), access_mode=scope.access_mode,
            instruction=origin.original_user_text or "", instruction_ref=origin.turn_id,
            reply_metadata=reply_metadata,
            source_state=origin.source_state,
        )
        self._save(record, expected=None)
        # The manager publishes the start after a successful spawn.
        if started_at_ms is None and self._observer is not None:
            notify_process_observer(self._observer, record.snapshot())

    @staticmethod
    def _completion_fields(result: ExecCompletion) -> dict[str, object]:
        return {
            "output": result.output,
            "output_truncated": result.output_truncated,
            "exit_code": result.exit_code,
            "ended_at_ms": result.ended_at_ms if result.ended_at_ms is not None else int(time.time() * 1000),
            "timed_out": result.timed_out,
            "terminated": result.terminated,
        }

    def inline_completed(
        self,
        session_id: str,
        result: ExecCompletion | None = None,
        *,
        reason: str = "returned_to_foreground",
    ) -> None:
        record = self.get(session_id)
        # Commands that finished inline before yielding were never surfaced as
        # background processes, so skip UI observer noise for them.
        self._transition(
            record,
            "done",
            reason != "returned_to_foreground",
            reason=reason,
            **(self._completion_fields(result) if result is not None else {}),
        )

    def _consume_ready_record(self, session_id: str, owner_session_key: str | None) -> tuple[bool, bool]:
        try:
            record = self.get(session_id)
        except ValueError:
            return False, False
        if record.session_key != owner_session_key:
            return False, False
        if record.state == "ready":
            try:
                self._transition(record, "done", reason="consumed_by_foreground")
            except ValueError:
                return False, True
            return True, False
        return False, record.state == "dispatching"

    async def aconsume_for_foreground(
        self, session_id: str, owner_session_key: str | None,
    ) -> bool:
        """Mark a completed process as consumed by an in-turn foreground poll."""
        if not owner_session_key:
            return False
        consumed_ready, dispatching = await asyncio.to_thread(
            self._consume_ready_record, session_id, owner_session_key,
        )
        if consumed_ready:
            task = self._tasks.get(session_id)
            if task is not None and not task.done():
                task.cancel()
            return True
        if dispatching:
            cancel_deferred = getattr(self.assistant, "cancel_deferred_process_turn", None)
            if callable(cancel_deferred):
                return bool(
                    cancel_deferred(
                        owner_session_key,
                        session_id,
                        reason="consumed_by_foreground",
                    )
                )
        return False

    def finished(self, session_id: str, result: ExecCompletion) -> None:
        record = self.get(session_id)
        if record.state != "waiting":
            return  # One event per process; duplicates never enqueue a turn.
        self._transition(record, "unknown" if self._closed else "ready", **self._completion_fields(result))
        if not self._closed:
            self._schedule(session_id)

    def _cancel_ready_records_for_session(
        self, session_key: str, *, reason: str = "owner_cancelled",
    ) -> list[str]:
        cancelled_ids: list[str] = []
        for record in self.list_for_session(session_key, limit=4096):
            if record.state != "ready":
                continue
            try:
                self._transition(record, "cancelled", reason=reason)
            except ValueError:
                continue
            cancelled_ids.append(record.id)
        return cancelled_ids

    async def acancel_pending_for_session(
        self, session_key: str, *, reason: str = "owner_cancelled",
    ) -> int:
        """Cancel queued ready continuations for *session_key* without cancelling active turns."""
        cancelled_ids = await asyncio.to_thread(
            self._cancel_ready_records_for_session, session_key, reason=reason,
        )
        for identity in cancelled_ids:
            task = self._tasks.get(identity)
            if task is not None and not task.done():
                task.cancel()
        return len(cancelled_ids)

    def cancelled(self, session_id: str, reason: str, result: ExecCompletion | None = None) -> None:
        record = self.get(session_id)
        if record.state == "waiting":
            self._transition(record, "cancelled", reason=reason,
                             **(self._completion_fields(result) if result is not None else {}))

    def result(self, session_id: str, owner_session_key: str | None, *,
               source_state: SourceState | None = None) -> ExecCompletion | None:
        try:
            record = self.get(session_id)
        except ValueError:
            return None
        if (record.session_key != owner_session_key or record.state == "waiting"
                or record.source_state is None or source_state is None
                or not record.source_state.same_origin(source_state)):
            return None
        current = self.assistant.sessions.read_existing_canonical_source(record.session_key)
        if current is None or not current[1].state.same_origin(source_state):
            return None
        state = "unknown" if record.state == "unknown" else "cancelled" if record.state == "cancelled" else "completed"
        return ExecCompletion(record.output, record.exit_code, record.timed_out, record.state == "cancelled", state)

    async def aresult(self, session_id: str, owner_session_key: str | None, *,
                      source_state: SourceState | None = None) -> ExecCompletion | None:
        """Await a retained-result read without blocking the event loop."""
        return await asyncio.to_thread(
            self.result, session_id, owner_session_key, source_state=source_state
        )

    def start(self) -> None:
        if self._closed or self._started:
            raise RuntimeError("process continuation runtime cannot start twice")
        if self._loop is None:
            self._loop = asyncio.get_running_loop()
            self._loop_thread_id = threading.get_ident()
        for record in self.records():
            if record.state in ("waiting", "dispatching"):
                self._transition(record, "unknown", reason="runtime_interrupted")
        self._started = True
        for record in self.records():
            if record.state == "ready":
                self._schedule(record.id)

    async def astart(self) -> None:
        """Run startup recovery off the event loop and return when it is durable."""
        if self._closed or self._started:
            raise RuntimeError("process continuation runtime cannot start twice")
        if self._loop is None:
            self._loop = asyncio.get_running_loop()
            self._loop_thread_id = threading.get_ident()
        await asyncio.to_thread(self.start)

    def _schedule(self, identity: str) -> None:
        loop = self._loop
        if (
            loop is not None
            and loop.is_running()
            and self._loop_thread_id is not None
            and threading.get_ident() != self._loop_thread_id
        ):
            loop.call_soon_threadsafe(self._schedule_on_loop, identity)
            return
        self._schedule_on_loop(identity)

    def _schedule_on_loop(self, identity: str) -> None:
        if identity not in self._tasks:
            task = asyncio.create_task(self._continue(identity))
            self._tasks[identity] = task
            task.add_done_callback(lambda done: self._task_done(identity, done))

    def _task_done(self, identity: str, task: asyncio.Task[None]) -> None:
        self._tasks.pop(identity, None)
        if not task.cancelled() and task.exception() is not None:
            logger.error("Background continuation {} requires inspection: {}", identity, type(task.exception()).__name__)

    async def _continue(self, identity: str) -> None:
        record = await asyncio.to_thread(self.get, identity)
        if record.state != "ready":
            return
        current = self.assistant.sessions.read_existing_canonical_source(record.session_key)
        if (record.source_state is None or current is None
                or not current[1].state.same_origin(record.source_state)):
            await asyncio.to_thread(
                self._transition,
                record,
                "cancelled",
                reason="source_changed" if record.source_state is not None else "source_origin_missing",
            )
            return
        await asyncio.to_thread(self._transition, record, "dispatching")
        try:
            effective_access_mode: WorkspaceAccessMode = record.access_mode
            full_reference: WorkspaceFullAccessReference | None = None
            if record.channel == "websocket" and record.access_mode == "full":
                restore = getattr(self.assistant, "restore_process_continuation_full_access", None)
                if callable(restore):
                    restored = restore(record.session_key, record.source_state)
                    if isinstance(restored, WorkspaceFullAccessReference):
                        full_reference = restored
                if full_reference is None:
                    effective_access_mode = "restricted"
            metadata = {
                **record.reply_metadata,
                "injected_event": "process_completion",
                "process_id": identity,
                LOCAL_TRIGGER_META: {
                    "trigger_id": f"process:{identity}",
                    "trigger_name": "Background process completion",
                    "delivery_id": f"process:{identity}",
                    "persist_content": f"Background process {identity} completed.",
                },
            }
            if record.channel == "websocket":
                safe_id = re.sub(r"[^A-Za-z0-9._-]", "-", identity)[:48] or "job"
                metadata.pop(WEBUI_TURN_METADATA_KEY, None)
                metadata[WEBUI_TURN_METADATA_KEY] = f"process:{safe_id}:{uuid.uuid4().hex}"
                metadata.setdefault("webui", True)
                metadata.setdefault("_wants_stream", True)
            details = record.model_dump(exclude={"state", "session_key", "channel", "chat_id", "reply_metadata", "source_state"})
            await submit_process_completion_turn(
                self.assistant, channel=record.channel, chat_id=record.chat_id,
                session_key=record.session_key, metadata=metadata, full_reference=full_reference,
                workspace_scope=build_workspace_scope(
                    record.project_path,
                    effective_access_mode,
                    source_channel=record.channel,
                ),
                source_state=record.source_state,
                content=("A background process from this conversation finished. Continue its original task "
                         "using the retained project and process directory. The conversation may now be on "
                         "another project. Inspect this result; do not rerun the completed command.\n" + json.dumps(details)),
            )
            await asyncio.to_thread(
                self._transition,
                await asyncio.to_thread(self.get, identity),
                "done",
            )
        except BaseException as exc:
            current = await asyncio.to_thread(self.get, identity)
            if current.state == "dispatching":
                stale_origin = (isinstance(exc, SourceOriginMismatchError)
                                or isinstance(exc, AutomationTurnError)
                                and isinstance(exc.__cause__, SourceOriginMismatchError))
                owner_cancelled = isinstance(exc, ProcessContinuationCancelledError)
                consumed_in_turn = owner_cancelled and str(exc) == "consumed_by_foreground"
                next_state: ContinuationState = (
                    "done" if consumed_in_turn
                    else "cancelled" if (stale_origin or owner_cancelled)
                    else "unknown"
                )
                next_reason = (
                    "source_changed" if stale_origin
                    else "consumed_by_foreground" if consumed_in_turn
                    else "owner_cancelled" if owner_cancelled
                    else "continuation_interrupted"
                )
                await asyncio.to_thread(
                    self._transition,
                    current,
                    next_state,
                    reason=next_reason,
                )
                if stale_origin or owner_cancelled:
                    return
            raise

    async def aclose(self) -> None:
        self._closed = True
        tasks = list(self._tasks.values())
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()
        self._lane.close()
