"""Coalesced, content-free bus invalidation for Projects overview subscribers."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
from collections.abc import Awaitable, Callable, Sequence
from typing import Literal

from loguru import logger

from kohaku.bus.outbound_events import (
    ExternalApprovalEvent,
    RunStateEvent,
    SessionUpdatedEvent,
    TurnEndEvent,
)
from kohaku.bus.queue import MessageBus
from kohaku.bus.runtime_events import (
    GoalStateChanged,
    InjectionCommitted,
    PlanStateChanged,
    RuntimeModelChanged,
    SessionTurnPersisted,
    SessionTurnStarted,
    TurnCompleted,
    TurnRunStatusChanged,
    TurnRuntimeAdmitted,
    UserInputCommitted,
)
from kohaku.events import AgentEvent
from kohaku.projects.store import WorkStore

InvalidationReason = Literal[
    "run_state",
    "direction",
    "plan",
    "approval",
    "settlement",
    "work",
    "access",
]

InvalidateEmitter = Callable[[InvalidationReason, list[str] | None], Awaitable[None] | None]

_REASON_PRIORITY: dict[InvalidationReason, int] = {
    "work": 7,
    "access": 6,
    "approval": 5,
    "settlement": 4,
    "run_state": 3,
    "plan": 2,
    "direction": 1,
}


class ProjectsInvalidationCoordinator:
    """Coalesce runtime, access, and work events into content-free ``projects_invalidated`` hints.

    All bus and projector observers are strictly synchronous and never await
    ``WorkStore`` I/O or network sends on the Stop or turn critical paths.
    """

    def __init__(
        self,
        *,
        bus: MessageBus | None = None,
        work_store: WorkStore | None = None,
        emitter: InvalidateEmitter | None = None,
        coalesce_delay_s: float = 0.05,
    ) -> None:
        self._bus = bus
        self._work_store = work_store
        self._emitter = emitter
        self._coalesce_delay_s = max(0.0, coalesce_delay_s)

        self._unsubscribes: list[Callable[[], None]] = []
        self._pending_reason: InvalidationReason | None = None
        self._pending_session_keys: set[str] = set()
        self._pending_project_ids: set[str] = set()
        self._pending_global = False
        self._timer: asyncio.TimerHandle | None = None
        self._flush_task: asyncio.Task[None] | None = None
        self._closed = False
        self._last_run_state: dict[
            str, tuple[str | None, str | None, str | None, int | None]
        ] = {}

    def set_emitter(self, emitter: InvalidateEmitter | None) -> None:
        """Install or replace the WebSocket broadcast callback."""
        self._emitter = emitter

    def start(self) -> Callable[[], None]:
        """Subscribe to local ``MessageBus`` events and return an idempotent stop callback."""
        if self._bus is not None and not self._unsubscribes:
            self._unsubscribes.extend(
                [
                    self._bus.subscribe(self._on_session_turn_started, SessionTurnStarted),
                    self._bus.subscribe(self._on_run_status_changed, TurnRunStatusChanged),
                    self._bus.subscribe(self._on_plan_state_changed, PlanStateChanged),
                    self._bus.subscribe(self._on_goal_state_changed, GoalStateChanged),
                    self._bus.subscribe(self._on_turn_completed, TurnCompleted),
                    self._bus.subscribe(self._on_turn_persisted, SessionTurnPersisted),
                    self._bus.subscribe(self._on_turn_runtime_admitted, TurnRuntimeAdmitted),
                    self._bus.subscribe(self._on_runtime_model_changed, RuntimeModelChanged),
                    self._bus.subscribe(self._on_user_input_committed, UserInputCommitted),
                    self._bus.subscribe(self._on_injection_committed, InjectionCommitted),
                ]
            )
        return self.close

    def close(self) -> None:
        """Unsubscribe and cancel any pending coalescing timer or flush task."""
        self._closed = True
        for unsubscribe in reversed(self._unsubscribes):
            with contextlib.suppress(Exception):
                unsubscribe()
        self._unsubscribes.clear()
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self._flush_task is not None and not self._flush_task.done():
            self._flush_task.cancel()
        self._flush_task = None
        self._pending_reason = None
        self._pending_session_keys.clear()
        self._pending_project_ids.clear()
        self._pending_global = False

    def observe_outbound(self, session_key: str, event: AgentEvent) -> None:
        """Synchronously observe outbound WebUI events without blocking."""
        if not session_key:
            return
        if isinstance(event, RunStateEvent):
            reason = self._classify_run_state_reason(session_key, event)
            if reason is not None:
                self._enqueue(reason=reason, session_key=session_key)
            return
        if isinstance(event, ExternalApprovalEvent):
            self._enqueue(reason="approval", session_key=session_key)
            return
        if isinstance(event, SessionUpdatedEvent):
            self._enqueue(reason="access", session_key=session_key)
            return
        if isinstance(event, TurnEndEvent):
            self._enqueue(reason="settlement", session_key=session_key)

    def notify_work_changed(
        self,
        *,
        project_id: str | None = None,
        session_key: str | None = None,
    ) -> None:
        """Schedule a ``work`` invalidation after a work-store or link change."""
        self._enqueue(
            reason="work",
            project_ids=(project_id,) if project_id else None,
            session_key=session_key,
            global_refresh=project_id is None and session_key is None,
        )

    def notify_access_changed(
        self,
        *,
        project_id: str | None = None,
        session_key: str | None = None,
    ) -> None:
        """Schedule an ``access`` invalidation after folder/permission changes."""
        self._enqueue(
            reason="access",
            project_ids=(project_id,) if project_id else None,
            session_key=session_key,
            global_refresh=project_id is None and session_key is None,
        )

    def _classify_run_state_reason(
        self, session_key: str, event: RunStateEvent
    ) -> InvalidationReason | None:
        raw = event.run_state
        if raw is None:
            previous = self._last_run_state.pop(session_key, None)
            return "run_state" if previous is not None else "run_state"
        current = (
            raw.get("state"),
            raw.get("run_id"),
            raw.get("working_direction"),
            raw.get("direction_sequence"),
        )
        previous = self._last_run_state.get(session_key)
        self._last_run_state[session_key] = current
        if current[0] == "waiting_approval":
            return "approval"
        if previous is not None and previous[0] == current[0] and previous[1] == current[1]:
            if previous[2] != current[2] or previous[3] != current[3]:
                return "direction"
        return "run_state"

    def _on_session_turn_started(self, event: SessionTurnStarted) -> None:
        if event.context.session_key:
            self._enqueue(reason="run_state", session_key=event.context.session_key)

    def _on_run_status_changed(self, event: TurnRunStatusChanged) -> None:
        if event.context.session_key:
            reason: InvalidationReason = (
                "approval" if event.status == "waiting_approval" else "run_state"
            )
            self._enqueue(reason=reason, session_key=event.context.session_key)

    def _on_plan_state_changed(self, event: PlanStateChanged) -> None:
        if event.context.session_key:
            self._enqueue(reason="plan", session_key=event.context.session_key)

    def _on_goal_state_changed(self, event: GoalStateChanged) -> None:
        if event.context.session_key:
            self._enqueue(reason="plan", session_key=event.context.session_key)

    def _on_turn_completed(self, event: TurnCompleted) -> None:
        if event.context.session_key:
            self._enqueue(reason="settlement", session_key=event.context.session_key)

    def _on_turn_persisted(self, event: SessionTurnPersisted) -> None:
        if event.context.session_key:
            self._enqueue(reason="settlement", session_key=event.context.session_key)

    def _on_turn_runtime_admitted(self, event: TurnRuntimeAdmitted) -> None:
        if event.context.session_key:
            self._enqueue(reason="run_state", session_key=event.context.session_key)

    def _on_runtime_model_changed(self, _event: RuntimeModelChanged) -> None:
        self._enqueue(reason="work", global_refresh=True)

    def _on_user_input_committed(self, event: UserInputCommitted) -> None:
        if event.context.session_key:
            self._enqueue(reason="work", session_key=event.context.session_key)

    def _on_injection_committed(self, event: InjectionCommitted) -> None:
        if event.context.session_key:
            self._enqueue(reason="work", session_key=event.context.session_key)

    def _enqueue(
        self,
        *,
        reason: InvalidationReason,
        session_key: str | None = None,
        project_ids: Sequence[str] | None = None,
        global_refresh: bool = False,
    ) -> None:
        if self._closed:
            return
        if (
            self._pending_reason is None
            or _REASON_PRIORITY[reason] > _REASON_PRIORITY[self._pending_reason]
        ):
            self._pending_reason = reason
        if session_key:
            self._pending_session_keys.add(session_key)
        if project_ids:
            self._pending_project_ids.update(pid for pid in project_ids if pid)
        if global_refresh:
            self._pending_global = True

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        if self._timer is None and (self._flush_task is None or self._flush_task.done()):
            self._timer = loop.call_later(self._coalesce_delay_s, self._start_flush)

    def _start_flush(self) -> None:
        self._timer = None
        if self._closed:
            return
        if self._flush_task is not None and not self._flush_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._flush_task = loop.create_task(self._flush_loop(), name="projects-invalidator")

    async def _flush_loop(self) -> None:
        try:
            while not self._closed and self._pending_reason is not None:
                reason = self._pending_reason
                session_keys = tuple(self._pending_session_keys)
                explicit_ids = set(self._pending_project_ids)
                is_global = self._pending_global

                self._pending_reason = None
                self._pending_session_keys.clear()
                self._pending_project_ids.clear()
                self._pending_global = False

                target_ids = await self._resolve_target_project_ids(
                    session_keys=session_keys,
                    explicit_ids=explicit_ids,
                    is_global=is_global,
                )
                if target_ids == []:
                    continue
                if self._emitter is None:
                    continue
                try:
                    result = self._emitter(reason, target_ids)
                    if inspect.isawaitable(result):
                        await result
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.debug("projects_invalidated broadcast failed", exc_info=True)
        except asyncio.CancelledError:
            pass
        finally:
            self._flush_task = None
            if (
                not self._closed
                and self._pending_reason is not None
                and self._timer is None
            ):
                with contextlib.suppress(RuntimeError):
                    self._timer = asyncio.get_running_loop().call_later(
                        self._coalesce_delay_s, self._start_flush
                    )

    async def _resolve_target_project_ids(
        self,
        *,
        session_keys: Sequence[str],
        explicit_ids: set[str],
        is_global: bool,
    ) -> list[str] | None:
        if is_global:
            return None
        resolved = set(explicit_ids)
        if session_keys and self._work_store is not None:
            session_set = set(session_keys)
            try:
                assignments = await self._work_store.list_assignments(active_only=True)
            except Exception:
                # Degrade gracefully when WorkStore is unavailable without blocking Stop/chat.
                assignments = []
            for assignment in assignments:
                if assignment.origin.session_key in session_set:
                    if assignment.project_id is None:
                        return None  # Other chats refresh through the global overview.
                    resolved.add(assignment.project_id)
        if not resolved:
            return []
        return sorted(resolved)

    async def flush_now(self) -> None:
        """Await any pending coalesced invalidation flush (for deterministic tests)."""
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
            self._start_flush()
        if self._flush_task is not None:
            await self._flush_task


__all__ = [
    "InvalidateEmitter",
    "InvalidationReason",
    "ProjectsInvalidationCoordinator",
]
