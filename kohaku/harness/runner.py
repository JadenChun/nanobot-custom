"""Run an external turn under the session owner's source writer."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
from collections import deque
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast

from loguru import logger

from kohaku.agent.hook import AgentHookContext, AgentRunHookContext
from kohaku.agent.tools.execution import KnownToolResult
from kohaku.bus.outbound_events import FileEditEvent
from kohaku.harness.backend import (
    ExternalApprovalAction,
    ExternalApprovalRegistry,
    ExternalEvent,
    ExternalHarnessProcess,
    ExternalQueryFinished,
    ExternalReasoning,
    ExternalSessionStarted,
    ExternalSteerAvailable,
    ExternalText,
    ExternalToolBatchReady,
    ExternalToolCall,
    ExternalToolIntent,
    ExternalToolResult,
    ExternalTurnOutcome,
    ExternalTurnRequest,
    HarnessCapabilityError,
    RequestApproval,
    SessionHarnessBackend,
    StreamingSteerProcess,
)
from kohaku.harness.registry import (
    CLAUDE_SDK_SPEC,
    get_harness_spec,
    normalize_external_tool_call,
)
from kohaku.harness.registry import (
    KOHAKU_MCP_TOOL_PREFIX as KOHAKU_MCP_TOOL_PREFIX,
)

if TYPE_CHECKING:
    from kohaku.session.turn_writer import (
        SourceToolExecutionIdentity,
        SourceToolIntentBinding,
    )

_T = TypeVar("_T")
_OwnerSpawnRequest = tuple[
    Callable[[], Awaitable[object]],
    contextvars.Context | None,
    asyncio.Future[asyncio.Task[object]],
]

CLAUDE_TOOL_NAMES: dict[str, str] = dict(CLAUDE_SDK_SPEC.native_to_canonical)
_CONTINUATION_PROMPT = (
    "[Internal continuation {round}/{limit}] Your previous turn reached its turn budget. "
    "Continue the same assignment from where you stopped. Do not restart or repeat "
    "completed work. When the assignment is finished, give your final report."
)
_HANDOFF_PROMPT = (
    "[Internal handoff] The turn budget for this assignment is exhausted and tools are "
    "unavailable now. Write a concise handoff: what is complete (files changed, checks "
    "run and their results), what remains, and the exact next step to continue."
)


def normalize_tool_call(call: ExternalToolCall, harness: str | None = None) -> ExternalToolCall:
    return normalize_external_tool_call(call, harness)


@dataclass(slots=True)
class _Session:
    incarnation: str
    workspace: Path
    session_id: str | None
    process: ExternalHarnessProcess | None = None
    launch_key: tuple[object, ...] | None = None
    idle_timer: asyncio.TimerHandle | None = None
    closing: asyncio.Task[None] | None = None
    active: asyncio.Task[object] | None = None
    active_turn: _Turn | None = None
    done: asyncio.Future[None] | None = None
    stopping: bool = False

    def close_process(self) -> asyncio.Task[None] | None:
        if self.idle_timer is not None:
            self.idle_timer.cancel()
            self.idle_timer = None
        if self.process is not None:
            # Do not copy anyio task-local cancel scopes from a turn that has
            # just been cancelled into SDK teardown. Idle cleanup runs outside
            # the turn owner and must have an independent context.
            self.closing = asyncio.create_task(
                self.process.close(), context=contextvars.Context(),
            )
            self.process = None
        return self.closing

    async def close_process_inline(self) -> None:
        """Join process shutdown in the caller so Stop keeps its outcome."""
        if self.idle_timer is not None:
            self.idle_timer.cancel()
            self.idle_timer = None
        await self.wait_closed()
        if self.process is not None:
            process = self.process
            self.process = None
            await process.close()

    async def wait_closed(self) -> None:
        if (closing := self.closing) is not None:
            try:
                await asyncio.shield(closing)
            finally:
                if closing.done() and self.closing is closing:
                    self.closing = None


class ExternalHarnessRunner:
    """Keep one SDK process per admitted session and close it when idle."""

    def __init__(
        self,
        backend: SessionHarnessBackend | Mapping[str, SessionHarnessBackend],
        *,
        approvals: ExternalApprovalRegistry | None = None,
        idle_timeout: float = 300,
    ) -> None:
        if isinstance(backend, Mapping):
            self._backends: dict[str, SessionHarnessBackend] = dict(backend)
            self._default_backend: SessionHarnessBackend | None = None
        else:
            self._backends = {"claude_sdk": backend}
            self._default_backend = backend
        self.approvals = approvals if approvals is not None else ExternalApprovalRegistry()
        self._idle_timeout = idle_timeout
        self._sessions: dict[str, _Session] = {}
        self._closed = False

    def _backend_for(self, harness: str | None) -> SessionHarnessBackend:
        if harness is not None and harness in self._backends:
            return self._backends[harness]
        if self._default_backend is not None:
            return self._default_backend
        raise HarnessCapabilityError(f"External harness {harness!r} is unavailable.")

    async def run(self, request: ExternalTurnRequest) -> ExternalTurnOutcome:
        if self._closed:
            raise RuntimeError("The external harness runner is closed.")
        writer = request.writer
        if writer.run_id != request.run_id or writer.owner.key != request.session_key:
            raise ValueError("The source writer belongs to a different run or session.")
        writer.owner.validate_dispatch()
        if not request.is_authorized():
            raise PermissionError("The session has no current permission to run.")
        if request.binding.backend != "external" or request.binding.harness is None:
            raise ValueError("The session requires an external harness binding.")
        workspace = request.workspace.resolve(strict=True)
        if not workspace.is_dir():
            raise ValueError("The harness workspace must be a directory.")
        if request.binding.locked_workspace is not None and (
            Path(request.binding.locked_workspace).resolve() != workspace
        ):
            raise ValueError("The harness workspace is locked.")
        binding = replace(request.binding, locked_workspace=str(workspace))
        request = replace(request, workspace=workspace, binding=binding)
        session = self._sessions.get(request.session_key)
        incarnation = writer.committed_state.incarnation
        if session is None:
            session = _Session(incarnation, workspace, binding.external_session_id)
            self._sessions[request.session_key] = session
        if session.active is not None:
            raise RuntimeError("The session already has an active external turn.")

        if (
            request.persist_session_binding
            and session.incarnation == incarnation
            and session.workspace != workspace
        ):
            raise ValueError("The harness workspace is locked.")

        task = asyncio.current_task()
        assert task is not None
        session.active = task
        session.stopping = False
        done: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        session.done = done
        turn = _Turn(request)
        session.active_turn = turn
        reusable = False

        async def approve(
            call: ExternalToolCall, reason: str, allow_save: bool,
        ) -> ExternalApprovalAction:
            try:
                normalized = normalize_tool_call(call, binding.harness)
                if request.auto_review is not None:
                    if not request.is_authorized():
                        return "deny"
                    try:
                        review = await request.auto_review(normalized, reason)
                    except Exception as exc:
                        logger.warning(
                            "Sandbox auto-review failed for session={}: {}",
                            request.session_key,
                            exc,
                        )
                    else:
                        if not request.is_authorized():
                            return "deny"
                        if review.decision == "approve":
                            logger.info(
                                "Sandbox auto-review approved external escalation for session={} summary={!r} reason={!r}",
                                request.session_key,
                                reason,
                                review.reason,
                            )
                            return "approve"
                        logger.info(
                            "Sandbox auto-review deferred external escalation to user for session={} stage={} summary={!r} reason={!r}",
                            request.session_key,
                            review.stage,
                            reason,
                            review.reason,
                        )
                return await self.approvals.request(request, normalized, reason, allow_save)
            except asyncio.CancelledError:
                turn.record_unapproved_call(call.id)
                raise

        try:
            if request.on_bridged_hooks_ready is not None:
                turn.start_owner_bridge()
                request.on_bridged_hooks_ready(turn)
            if session.incarnation != incarnation:
                await session.close_process_inline()
                session.incarnation = incarnation
                session.workspace = workspace
                session.session_id = binding.external_session_id
            if not request.persist_session_binding and (
                session.workspace != workspace
                or session.session_id != binding.external_session_id
            ):
                await session.close_process_inline()
                session.workspace = workspace
                session.session_id = binding.external_session_id
            if session.idle_timer is not None:
                session.idle_timer.cancel()
                session.idle_timer = None
            launch_key = (
                workspace, request.runtime, request.usage_source, request.policy, request.private_roots,
                binding.harness, binding.runtime_generation,
                request.model_transport,
                tuple(tool.name for tool in request.bridged_tools),
            )
            if session.launch_key != launch_key:
                await session.close_process_inline()
            await session.wait_closed()
            if not request.is_authorized():
                raise PermissionError("The session has no current permission to run.")
            if session.process is None:
                fork = session.session_id is None and request.prior_external_session_id is not None
                backend = self._backend_for(binding.harness)
                session.process = await backend.start(
                    request, resume=session.session_id or request.prior_external_session_id,
                    fork_session=fork,
                )
                session.launch_key = launch_key
            turn.persist_binding(session.session_id)
            await request.hook.before_run(turn.run_context)
            process = session.process
            next_request = request
            while True:
                await turn.consume(session, process.run(next_request, approve))
                if session.stopping or not request.is_authorized():
                    break
                if turn.status == "exhausted":
                    if (
                        not turn.slice_progress
                        or turn.continuation_rounds >= request.max_continuations
                        or session.session_id is None
                    ):
                        break
                    # The budget ran out while work was still advancing. Resume
                    # the same external session with a fresh budget slice.
                    turn.continuation_rounds += 1
                    turn.slice_progress = False
                    await turn.commit_query_segment()
                    logger.info(
                        "External turn budget reached for session={}; continuing ({}/{})",
                        request.session_key, turn.continuation_rounds, request.max_continuations,
                    )
                    process = await self._relaunch(session, request)
                    session.launch_key = launch_key
                    turn.status = "failed"
                    next_request = replace(request, image_paths=(), prompt=_CONTINUATION_PROMPT.format(
                        round=turn.continuation_rounds, limit=request.max_continuations,
                    ))
                    continue
                if turn.status != "completed":
                    break
                prompts = turn.unsent_guidance + await turn.drain_guidance(terminal=not turn.unsent_guidance)
                turn.unsent_guidance.clear()
                if not prompts:
                    break
                turn.status = "failed"
                next_request = replace(request, image_paths=(), prompt="\n\n".join(prompts))
            if turn.status == "exhausted" and not session.stopping and request.is_authorized():
                await self._write_handoff(session, turn, request, approve)
            await turn.close_owner_bridge()
            outcome = await turn.finish(session.session_id)
            reusable = (
                request.retain_process and outcome.status == "completed" and session.session_id is not None
            )
            return outcome
        except asyncio.CancelledError:
            session.stopping = True
            turn.status = "cancelled"
            for call_id in self.approvals.pending_tool_calls(request.run_id):
                turn.record_unapproved_call(call_id)
            raise
        except Exception as exc:
            if session.stopping:
                turn.status = "cancelled"
                turn.error = None
                for call_id in self.approvals.pending_tool_calls(request.run_id):
                    turn.record_unapproved_call(call_id)
                logger.warning(
                    "External harness failed after Stop: {}", type(exc).__name__,
                )
                raise asyncio.CancelledError() from exc
            turn.status = "failed"
            turn.run_context.exception = exc
            if isinstance(exc, HarnessCapabilityError):
                turn.error = str(exc)
            raise
        finally:
            self.approvals.cancel_for_run(request.run_id)
            try:
                await turn.close_owner_bridge()
                if not reusable:
                    try:
                        await session.close_process_inline()
                    except Exception as exc:
                        if not session.stopping:
                            raise
                        logger.warning(
                            "External harness cleanup failed after Stop: {}",
                            type(exc).__name__,
                        )
                if not turn.settled and not writer.failed:
                    try:
                        await turn.finish(session.session_id)
                    except Exception as exc:
                        if not session.stopping:
                            raise
                        logger.warning(
                            "External harness finalization failed after Stop: {}",
                            type(exc).__name__,
                        )
            finally:
                await turn.close_owner_bridge()
                session.active = None
                session.active_turn = None
                done.set_result(None)
                if not request.retain_process:
                    self._sessions.pop(request.session_key, None)
                if reusable and session.process is not None:
                    session.idle_timer = asyncio.get_running_loop().call_later(
                        self._idle_timeout, session.close_process,
                    )

    async def _relaunch(
        self, session: _Session, request: ExternalTurnRequest,
    ) -> ExternalHarnessProcess:
        """Restart the process on the same external session with a fresh turn budget."""
        await session.close_process_inline()
        session.launch_key = None
        backend = self._backend_for(request.binding.harness)
        session.process = await backend.start(
            request, resume=session.session_id, fork_session=False,
        )
        return session.process

    async def _write_handoff(
        self, session: _Session, turn: _Turn, request: ExternalTurnRequest,
        approve: RequestApproval,
    ) -> None:
        """Ask the exhausted session for a tool-free progress handoff.

        The handoff is best effort: the turn stays exhausted (resumable) whether
        or not the summary succeeds.
        """
        if session.session_id is None:
            return
        reason = turn.error
        await turn.commit_query_segment()
        start = len(turn.text)
        handoff_request = replace(
            request,
            prompt=_HANDOFF_PROMPT,
            image_paths=(),
            max_turns=1,
            policy=replace(request.policy, allowed_tools=frozenset()),
            bridged_tools=(),
            execute_bridged_tool=None,
        )
        try:
            process = await self._relaunch(session, handoff_request)
            await turn.consume(session, process.run(handoff_request, approve))
        except Exception as exc:
            if session.stopping:
                raise
            logger.warning(
                "External handoff failed for session={}: {}", request.session_key, type(exc).__name__,
            )
        if session.stopping:
            return
        handoff = "".join(turn.text[start:]).strip()
        turn.handoff = handoff or None
        turn.status = "exhausted"
        turn.error = reason

    def has_active_session(self, session_key: str) -> bool:
        session = self._sessions.get(session_key)
        return session is not None and session.active is not None

    def notify_steer(self, session_key: str) -> None:
        session = self._sessions.get(session_key)
        if session is not None and not session.stopping and isinstance(session.process, StreamingSteerProcess):
            session.process.notify_steer()

    async def stop(self, session_key: str) -> None:
        self.approvals.cancel_for_session(session_key)
        session = self._sessions.get(session_key)
        if session is None:
            return
        if session.active is not None:
            if session.active is asyncio.current_task():
                raise RuntimeError("Stop must run outside the active turn.")
            if not session.stopping:
                session.stopping = True
                if session.active_turn is not None:
                    session.active_turn.cancel_bridged_tasks()
                session.active.cancel()
            if session.done is not None:
                await asyncio.shield(session.done)
        else:
            session.close_process()
            await session.wait_closed()

    async def shutdown(self) -> None:
        self._closed = True
        await asyncio.gather(*(self.stop(key) for key in self._sessions))
        self._sessions.clear()


@dataclass(slots=True)
class _Turn:
    request: ExternalTurnRequest
    context: AgentHookContext = field(init=False)
    run_context: AgentRunHookContext = field(default_factory=lambda: AgentRunHookContext([]))
    text: list[str] = field(default_factory=list)
    segment: list[str] = field(default_factory=list)
    queued_calls: dict[str, ExternalToolCall] = field(default_factory=dict)
    active_calls: dict[str, tuple[int, ExternalToolCall]] = field(default_factory=dict)
    results: dict[str, ExternalToolResult] = field(default_factory=dict)
    edits: list[dict[str, object]] = field(default_factory=list)
    commands: list[tuple[str, str]] = field(default_factory=list)
    status: Literal["completed", "failed", "cancelled", "exhausted"] = "failed"
    error: str | None = None
    reasoning: bool = False
    unsent_guidance: list[str] = field(default_factory=list)
    query_text_start: int = 0
    settled: bool = False
    # A slice made progress when at least one tool call succeeded in it.
    slice_progress: bool = False
    continuation_rounds: int = 0
    handoff: str | None = None
    batch_identities: dict[str, SourceToolExecutionIdentity] = field(default_factory=dict)
    batch_intents: dict[str, SourceToolIntentBinding] = field(default_factory=dict)
    claimed_bridged_calls: set[str] = field(default_factory=set)
    bridged_artifacts: dict[
        str, tuple[tuple[dict[str, object], ...], tuple[dict[str, object], ...]]
    ] = field(default_factory=dict)
    unmatched_bridged_artifacts: dict[
        str, deque[tuple[tuple[dict[str, object], ...], tuple[dict[str, object], ...]]]
    ] = field(default_factory=dict)
    intent_arrived: asyncio.Event = field(default_factory=asyncio.Event)
    batch_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _owner_bridge_queue: asyncio.Queue[_OwnerSpawnRequest] | None = None
    _owner_bridge_task: asyncio.Task[None] | None = None
    _owner_bridge_closed: bool = False
    _bridged_tasks: set[asyncio.Task[object]] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.context = AgentHookContext(1, [], session_key=self.request.session_key)

    def start_owner_bridge(self) -> None:
        """Start a root-registered task dispatcher for out-of-band bridged calls."""
        if self._owner_bridge_task is not None:
            return
        self._owner_bridge_queue = asyncio.Queue()
        self._owner_bridge_closed = False
        task = asyncio.create_task(self._run_owner_bridge())
        self._owner_bridge_task = task
        track = getattr(self.request.writer.owner, "track_task", None)
        if callable(track):
            try:
                track(cast(asyncio.Task[object], task))
            except BaseException:
                task.cancel()
                self._owner_bridge_task = None
                self._owner_bridge_queue = None
                self._owner_bridge_closed = True
                raise

    async def _run_owner_bridge(self) -> None:
        queue = self._owner_bridge_queue
        if queue is None:
            return
        while True:
            try:
                factory, ctx, future = await queue.get()
            except asyncio.CancelledError:
                return
            if future.done():
                continue

            async def _run(fn: Callable[[], Awaitable[object]] = factory) -> object:
                return await fn()

            child: asyncio.Task[object] = (
                asyncio.create_task(_run(), context=ctx)
                if ctx is not None
                else asyncio.create_task(_run())
            )
            track = getattr(self.request.writer.owner, "track_task", None)
            if callable(track):
                try:
                    track(child)
                except BaseException as exc:
                    child.cancel()
                    with contextlib.suppress(BaseException):
                        await child
                    if not future.done():
                        future.set_exception(exc)
                    if isinstance(exc, asyncio.CancelledError):
                        return
                    continue
            self._bridged_tasks.add(child)
            child.add_done_callback(self._bridged_tasks.discard)
            if future.done():
                child.cancel()
            else:
                future.set_result(child)

    def cancel_bridged_tasks(self) -> None:
        """Eagerly cancel pending and running bridged tasks without clearing tracking."""
        self._owner_bridge_closed = True
        queue = self._owner_bridge_queue
        if queue is not None:
            while True:
                try:
                    _factory, _ctx, future = queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if not future.done():
                    future.set_exception(RuntimeError("The external turn has ended."))
        if self._owner_bridge_task is not None and not self._owner_bridge_task.done():
            self._owner_bridge_task.cancel()
        for task in list(self._bridged_tasks):
            if not task.done():
                task.cancel()

    async def close_owner_bridge(self) -> None:
        """Stop accepting bridged tasks and drain all tracked children before exit."""
        self._owner_bridge_closed = True
        queue = self._owner_bridge_queue
        self._owner_bridge_queue = None
        bridge_task = self._owner_bridge_task
        self._owner_bridge_task = None
        interrupted = False
        if bridge_task is not None:
            bridge_task.cancel()
            while not bridge_task.done():
                try:
                    await asyncio.shield(bridge_task)
                except asyncio.CancelledError:
                    if not bridge_task.cancelled():
                        interrupted = True
                except BaseException:
                    break
        if queue is not None:
            while True:
                try:
                    _factory, _ctx, future = queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if not future.done():
                    future.set_exception(RuntimeError("The external turn has ended."))
        while pending := [task for task in self._bridged_tasks if not task.done()]:
            for task in pending:
                task.cancel()
            joined = asyncio.gather(*pending, return_exceptions=True)
            while not joined.done():
                try:
                    await asyncio.shield(joined)
                except asyncio.CancelledError:
                    interrupted = True
        self._bridged_tasks.clear()
        if interrupted:
            raise asyncio.CancelledError()

    async def run_bridged_task(
        self,
        factory: Callable[[], Awaitable[_T]],
        *,
        context: contextvars.Context | None = None,
    ) -> _T:
        """Execute a coroutine factory inside an ``ExecutionOwner``-tracked task."""
        if self._owner_bridge_closed:
            raise RuntimeError("The external turn has ended.")
        queue = self._owner_bridge_queue
        if queue is None:
            async def _run_direct() -> _T:
                return await factory()

            task: asyncio.Task[_T] = (
                asyncio.create_task(_run_direct(), context=context)
                if context is not None
                else asyncio.create_task(_run_direct())
            )
            try:
                return await task
            except asyncio.CancelledError:
                task.cancel()
                with contextlib.suppress(BaseException):
                    await task
                raise
        loop = asyncio.get_running_loop()
        future: asyncio.Future[asyncio.Task[object]] = loop.create_future()
        queue.put_nowait((factory, context, future))
        try:
            spawned = await future
        except asyncio.CancelledError:
            if future.done() and not future.cancelled() and future.exception() is None:
                late_task = future.result()
                late_task.cancel()
                with contextlib.suppress(BaseException):
                    await late_task
            raise
        try:
            return cast(_T, await spawned)
        except asyncio.CancelledError:
            spawned.cancel()
            with contextlib.suppress(BaseException):
                await spawned
            raise

    @property
    def _display_name(self) -> str:
        spec = get_harness_spec(self.request.binding.harness)
        return spec.display_name if spec is not None else "External harness"

    def _find_unclaimed_call(
        self,
        candidates: Mapping[str, ExternalToolCall],
        tool_name: str,
        arguments: dict[str, object],
    ) -> str | None:
        fallback: str | None = None
        for call_id, call in candidates.items():
            if call_id in self.claimed_bridged_calls or call.name != tool_name:
                continue
            if call.arguments == arguments:
                return call_id
            if fallback is None:
                fallback = call_id
        return fallback

    async def prepare_bridged_call(
        self,
        tool_name: str,
        arguments: dict[str, object],
    ) -> tuple[str | None, SourceToolExecutionIdentity | None, SourceToolIntentBinding | None]:
        return await self.run_bridged_task(
            lambda: self._prepare_bridged_call_registered(tool_name, arguments),
        )

    async def _prepare_bridged_call_registered(
        self,
        tool_name: str,
        arguments: dict[str, object],
    ) -> tuple[str | None, SourceToolExecutionIdentity | None, SourceToolIntentBinding | None]:
        deadline = asyncio.get_running_loop().time() + 0.2
        while True:
            async with self.batch_lock:
                active_map = {call_id: call for call_id, (_ord, call) in self.active_calls.items()}
                matched = self._find_unclaimed_call(active_map, tool_name, arguments)
                if matched is not None:
                    self.claimed_bridged_calls.add(matched)
                    return matched, self.batch_identities.get(matched), self.batch_intents.get(matched)
                if self.active_calls:
                    break
                matched_queued = self._find_unclaimed_call(self.queued_calls, tool_name, arguments)
                if matched_queued is not None:
                    await self._write_batch_locked()
                    active_map = {call_id: call for call_id, (_ord, call) in self.active_calls.items()}
                    matched = self._find_unclaimed_call(active_map, tool_name, arguments)
                    if matched is not None:
                        self.claimed_bridged_calls.add(matched)
                        return matched, self.batch_identities.get(matched), self.batch_intents.get(matched)
                    break
                self.intent_arrived.clear()
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                break
            try:
                await asyncio.wait_for(self.intent_arrived.wait(), timeout=remaining)
            except asyncio.TimeoutError:
                break
        return None, self.request.writer.mint_bridged_execution_identity(tool_name), None

    def record_bridged_artifacts(
        self,
        call_id: str | None,
        tool_name: str,
        media_artifacts: tuple[dict[str, object], ...],
        session_artifacts: tuple[dict[str, object], ...],
    ) -> None:
        if not media_artifacts and not session_artifacts:
            return
        payload = (media_artifacts, session_artifacts)
        if call_id is not None:
            self.bridged_artifacts[call_id] = payload
        else:
            self.unmatched_bridged_artifacts.setdefault(tool_name, deque()).append(payload)

    def persist_binding(self, session_id: str | None) -> None:
        if not self.request.persist_session_binding:
            if session_id is not None and self.request.on_session_id is not None:
                self.request.on_session_id(session_id)
            return
        binding = replace(self.request.binding, external_session_id=session_id)
        writer = self.request.writer
        payload = binding.payload()
        if writer.owner.read_snapshot().header["metadata"].get("harness_binding") != payload:
            writer.store.update_metadata(self.request.session_key, {"harness_binding": payload})

    async def drain_guidance(self, *, terminal: bool = False) -> list[str]:
        drain = self.request.drain_steer
        if drain is None or self.active_calls or self.queued_calls:
            return []
        if self.segment and self.status != "completed":
            return []
        return await drain(self.commit_query_segment, terminal)

    async def commit_query_segment(self) -> None:
        await self.end_reasoning()
        if self.segment:
            entry = self.request.writer.append_message({
                "role": "assistant", "content": "".join(self.segment),
            })
            await self.end_segment(entry["_event_id"], resuming=True)
        self.query_text_start = len(self.text)

    async def consume(self, session: _Session, events: AsyncGenerator[ExternalEvent, None]) -> None:
        async with aclosing(events):
            try:
                async for event in events:
                    if isinstance(event, ExternalSessionStarted):
                        if event.session_id != session.session_id:
                            self.persist_binding(event.session_id)
                            session.session_id = event.session_id
                            if self.request.on_session_id is not None:
                                self.request.on_session_id(event.session_id)
                    elif isinstance(event, ExternalText):
                        await self.add_text(event.text)
                    elif isinstance(event, ExternalReasoning):
                        if event.text is None:
                            await self.end_reasoning()
                        else:
                            self.reasoning = True
                            self.context.streamed_reasoning = True
                            await self.request.hook.emit_reasoning(event.text)
                    elif isinstance(event, ExternalToolIntent):
                        await self.tool_intent(event.call)
                    elif isinstance(event, ExternalToolResult):
                        if event.call_id in self.active_calls or event.call_id in self.queued_calls:
                            self.results[event.call_id] = event
                            await self.flush_tools()
                    elif isinstance(event, ExternalToolBatchReady):
                        if self.queued_calls and not self.active_calls:
                            await self.write_batch()
                    elif isinstance(event, ExternalQueryFinished):
                        if not (self.active_calls or self.queued_calls):
                            await self.commit_query_segment()
                    elif not isinstance(event, ExternalSteerAvailable):
                        if event.final_text and len(self.text) == self.query_text_start:
                            await self.add_text(event.final_text)
                        self.error = event.error
                        if session.stopping:
                            self.error = None
                            self.status = "cancelled"
                        elif event.cancelled:
                            self.status = "cancelled"
                        elif event.exhausted and not (self.active_calls or self.queued_calls):
                            self.status = "exhausted"
                        elif event.error is None and not (self.active_calls or self.queued_calls):
                            self.status = "completed"
                        else:
                            self.error = event.error or f"{self._display_name} did not report every tool result."
                        return
                    if (
                        isinstance(event, (ExternalSessionStarted, ExternalToolResult, ExternalSteerAvailable))
                        and isinstance(session.process, StreamingSteerProcess)
                        and not session.stopping and self.request.is_authorized()
                    ):
                        prompts = await self.drain_guidance()
                        if prompts and not await session.process.send_steer("\n\n".join(prompts)):
                            self.unsent_guidance.extend(prompts)
            except asyncio.CancelledError:
                self.cancel_bridged_tasks()
                raise
        if session.stopping:
            self.status = "cancelled"
            self.error = None
        else:
            self.error = f"{self._display_name} closed the stream before the turn finished."

    async def add_text(self, text: str) -> None:
        await self.end_reasoning()
        self.text.append(text)
        self.segment.append(text)
        self.context.streamed_content = True
        await self.request.hook.on_stream(self.context, text)

    async def end_reasoning(self) -> None:
        if self.reasoning:
            self.reasoning = False
            await self.request.hook.emit_reasoning_end()

    async def tool_intent(self, intent: ExternalToolCall) -> None:
        await self.end_reasoning()
        call = normalize_tool_call(intent, self.request.binding.harness)
        self.queued_calls[call.id] = call
        self.intent_arrived.set()
        if call.name not in self.run_context.tools_used:
            self.run_context.tools_used.append(call.name)
        await self.request.hook.on_provider_tool_event(self.context, {
            "phase": "start", "call_id": call.id, "name": call.name, "arguments": call.arguments,
        })

    async def write_batch(self) -> None:
        async with self.batch_lock:
            await self._write_batch_locked()

    async def _write_batch_locked(self) -> None:
        if self.active_calls or not self.queued_calls:
            return
        calls = list(self.queued_calls.values())
        entry = self.request.writer.begin_tool_batch({
            "role": "assistant",
            "content": "".join(self.segment) or None,
            "tool_calls": [
                {"id": call.id, "type": "function", "function": {
                    "name": call.name, "arguments": json.dumps(call.arguments),
                }}
                for call in calls
            ],
        })
        self.active_calls = {call.id: (index, call) for index, call in enumerate(calls)}
        for call in calls:
            self.queued_calls.pop(call.id, None)
        self.batch_identities.clear()
        self.batch_intents.clear()
        event_id = str(entry["_event_id"])
        for ident in self.request.writer.bind_tool_executions(event_id) or ():
            if ident is not None:
                self.batch_identities[ident.tool_call_id] = ident
        for intent in self.request.writer.bind_tool_intents(event_id) or ():
            if intent is not None:
                self.batch_intents[intent.tool_call_id] = intent
        self.intent_arrived.set()
        await self.end_segment(event_id, resuming=True)

    def record_unapproved_call(self, call_id: str) -> None:
        if call_id in self.active_calls or call_id in self.queued_calls:
            self.results[call_id] = ExternalToolResult(
                call_id, "The turn stopped before approval.", is_error=True, dispatched=False,
            )

    async def flush_tools(self) -> None:
        # SourceTurnWriter accepts results for one batch at a time. Buffer SDK
        # results that arrive for a later batch while the current batch settles.
        async with self.batch_lock:
            while self.results:
                if not self.active_calls:
                    if not self.queued_calls:
                        return
                    await self._write_batch_locked()
                ready = self.results.keys() & self.active_calls.keys()
                if not ready:
                    return
                for call_id in tuple(self.results):
                    if call_id not in ready:
                        continue
                    result = self.results.pop(call_id)
                    ordinal, call = self.active_calls.pop(call_id)
                    status = "error" if result.is_error else "ok"
                    if not result.is_error and result.dispatched:
                        self.slice_progress = True
                    command = call.arguments.get("command")
                    if call.name == "exec" and isinstance(command, str):
                        self.commands.append((command, status if result.dispatched else "not_run"))
                    captured = self.bridged_artifacts.pop(call.id, None)
                    if captured is None and (pending := self.unmatched_bridged_artifacts.get(call.name)):
                        captured = pending.popleft()
                    media_items: list[dict[str, object]] = list(result.media_artifacts)
                    session_items: list[dict[str, object]] = list(result.session_artifacts)
                    if captured is not None:
                        media_items.extend(captured[0])
                        session_items.extend(captured[1])
                    result_event: dict[str, Any] = {"status": status}
                    if media_items:
                        result_event["media_artifacts"] = media_items
                    if status == "ok" and session_items:
                        result_event["session_artifacts"] = session_items
                    await self.request.writer.record_tool_result(KnownToolResult(
                        ordinal, call.id, call.name, result.content, result.content,
                        result_event, result.dispatched,
                        filesystem_effects=() if result.read_only_failure else None,
                    ))
                    phase = "error" if result.is_error else "end"
                    tool_event: dict[str, Any] = {
                        "phase": phase, "call_id": call_id, "name": call.name,
                        "arguments": call.arguments,
                        "error" if result.is_error else "result": result.content,
                    }
                    if media_items:
                        tool_event["media_artifacts"] = media_items
                    if status == "ok" and session_items:
                        tool_event["session_artifacts"] = session_items
                    await self.request.hook.on_provider_tool_event(self.context, tool_event)
                    if result.file_edit is not None:
                        self.edits.append(result.file_edit)
                        if self.request.events.accepts(FileEditEvent):
                            await self.request.events.emit(FileEditEvent(file_edit_events=[result.file_edit]))

    async def end_segment(self, event_id: str, *, resuming: bool) -> None:
        self.context.source_event_id = event_id
        if self.segment:
            self.segment.clear()
            await self.request.hook.on_stream_end(self.context, resuming=resuming)

    async def finish(self, session_id: str | None) -> ExternalTurnOutcome:
        self.settled = True
        hook = self.request.hook
        try:
            await self.end_reasoning()
            await self.flush_tools()
            if self.queued_calls and not self.active_calls:
                # Leave unresolved intents for source recovery after interruption.
                await self.write_batch()
            if self.results:
                await self.flush_tools()
            entry = self.request.writer.append_message({
                "role": "assistant", "content": "".join(self.segment) or self.error or "",
                "_external_outcome": self.status, "_external_error": self.error,
                "fileEdits": self.edits,
            })
            await self.end_segment(entry["_event_id"], resuming=False)
            content = "".join(self.text)
            self.run_context.final_content = content
            self.run_context.error = self.error
            self.run_context.stop_reason = self.status
            if self.status == "failed":
                await hook.on_error(self.run_context)
            else:
                await hook.after_run(self.run_context)
            return ExternalTurnOutcome(
                replace(self.request.binding, external_session_id=session_id),
                content, self.status, self.error,
                tuple(self.run_context.tools_used), tuple(self.edits), tuple(self.commands),
                continuation_rounds=self.continuation_rounds,
                handoff=self.handoff,
            )
        finally:
            await hook.on_finally(self.run_context)
