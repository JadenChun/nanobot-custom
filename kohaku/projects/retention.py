"""Delivered-card retention, automatic session archiving and session deletion cleanup.

Replay payloads, operation receipts and memory exclusions are never pruned. A
runtime registers each owned WorkStore independently; observer fan-out lets every
registered store clean up its links without adding Projects imports to sessions.
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from threading import Lock
from typing import TypeVar

from loguru import logger
from pydantic import TypeAdapter

from kohaku.config.schema import SuperAgentConfig, SuperAgentRetentionConfig
from kohaku.projects.memory_guard import ProjectMemoryGuard
from kohaku.projects.models import utc_now
from kohaku.projects.mutations import ProjectsMutationError, ProjectsMutationService
from kohaku.projects.presentations import PresentationItem
from kohaku.projects.projection import ProjectsReadProjection, SessionAssignmentRowPayload
from kohaku.projects.store import RevisionConflictError, WorkStore
from kohaku.session.manager import SessionManager
from kohaku.session.routed_queue import DestinationRoutedQueue

_T = TypeVar("_T")
_ITEMS = TypeAdapter(list[PresentationItem])

# A failed, interrupted or unreadable run still needs the owner, so it is never put away.
_FINISHED = frozenset({"covered", "unconfirmed", "stopped", "none"})


@dataclass(frozen=True)
class RetentionCounts:
    presentations_deleted: int = 0
    presentations_kept_unresolved: int = 0


def _unresolved_item(conn: sqlite3.Connection, item: PresentationItem) -> bool:
    """Missing action evidence is unresolved, even when its display card expired."""
    project_id = item.project_id
    if item.item_type == "question":
        row = conn.execute(
            "SELECT project_id, payload_json FROM work_entries WHERE id=? AND kind='question'",
            (item.item_id,),
        ).fetchone()
        if row is None:
            return True
        if conn.execute(
            "SELECT COALESCE(json_extract(?, '$.question_status'), 'open') != 'resolved'",
            (row["payload_json"],),
        ).fetchone()[0]:
            return True
        project_id = str(row["project_id"])
    elif item.item_type == "proposal":
        # Suggestions have no resolved flag. Only a closed dispatch claim proves
        # that the suggestion is no longer awaiting an owner decision.
        rows = conn.execute(
            "SELECT project_id, claim_state FROM dispatch_attempts WHERE step_id=?",
            (item.item_id,),
        ).fetchall()
        if not rows or any(row["claim_state"] != "released" for row in rows):
            return True
        project_id = str(rows[0]["project_id"])
    elif item.item_type == "assignment":
        row = conn.execute(
            "SELECT project_id, active FROM assignments WHERE id=?", (item.item_id,),
        ).fetchone()
        if row is None or row["active"]:
            return True
        project_id = str(row["project_id"])
    elif item.item_type == "project":
        project_id = item.item_id
    elif project_id is None and item.item_type in ("outcome", "decision"):
        table = "outcomes" if item.item_type == "outcome" else "work_entries"
        row = conn.execute(f"SELECT project_id FROM {table} WHERE id=?", (item.item_id,)).fetchone()
        if row is not None:
            project_id = str(row["project_id"])

    if project_id is None:
        return False
    # Aggregate cards may be the owner's only reference to an unresolved action.
    # Keep the whole card whenever that project still has unresolved work. Active
    # claims without conclusive receipt reconciliation are intentionally retained.
    return conn.execute(
        """SELECT
            EXISTS(SELECT 1 FROM outcomes WHERE project_id=? AND held=1)
            OR EXISTS(SELECT 1 FROM work_entries WHERE project_id=? AND kind='question'
                AND COALESCE(json_extract(payload_json, '$.question_status'), 'open') != 'resolved')
            OR EXISTS(SELECT 1 FROM dispatch_attempts WHERE project_id=? AND claim_state='active')
            OR EXISTS(SELECT 1 FROM launch_reservations WHERE project_id=?
                AND state NOT IN ('linked','abandoned'))""",
        (project_id, project_id, project_id, project_id),
    ).fetchone()[0] == 1


async def _join_worker(worker: asyncio.Task[_T]) -> _T:
    """Wait for a write; cancellation joins it before the runtime releases dependencies."""
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        # A failed worker must not replace cancellation with an ordinary error:
        # the scheduler would catch it, continue, and sleep through shutdown.
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        with suppress(Exception):
            worker.result()
        raise


async def sweep_presentations(
    store: WorkStore,
    config: SuperAgentRetentionConfig,
    *,
    now: datetime | None = None,
) -> RetentionCounts:
    """Delete only old, delivered display cards, in one WorkStore transaction.

    Every row in delivered_presentations represents an already delivered card;
    expires_at is a reference-resolution TTL, not an action resolution signal.
    Unknown/corrupt item bindings and unresolved actions are retained indefinitely.
    """
    current = now or utc_now()
    if current.tzinfo is None:
        current = current.replace(tzinfo=UTC)
    cutoff = (current - timedelta(days=config.delivered_presentations_days)).isoformat()

    def sweep(conn: sqlite3.Connection) -> RetentionCounts:
        deleted, kept = 0, 0
        rows = conn.execute(
            "SELECT id, items_json FROM delivered_presentations WHERE julianday(created_at) < julianday(?)",
            (cutoff,),
        ).fetchall()
        for row in rows:
            try:
                items = _ITEMS.validate_json(row["items_json"])
            except ValueError:
                kept += 1
                continue
            if any(_unresolved_item(conn, item) for item in items):
                kept += 1
                continue
            deleted += conn.execute(
                "DELETE FROM delivered_presentations WHERE id=?", (row["id"],),
            ).rowcount
        return RetentionCounts(deleted, kept)

    counts = await _join_worker(asyncio.create_task(store.run_write(sweep)))
    logger.info(
        "Projects retention {}: presentations_deleted={}, presentations_kept_unresolved={}",
        store.owner_store_id, counts.presentations_deleted, counts.presentations_kept_unresolved,
    )
    return counts


def _is_finished(row: SessionAssignmentRowPayload) -> bool:
    attention = row.attention
    return (
        row.origin_status == "verified"
        and not row.recovery_required
        and row.live_activity.state == "idle"
        and row.progress.settlement_status in _FINISHED
        and not attention.open_questions
        and not attention.pending_approvals
        and attention.needs_review_reason is None
        and attention.external_wait is None
    )


async def archive_finished_sessions(
    store: WorkStore,
    mutations: ProjectsMutationService,
    projection: ProjectsReadProjection,
    *,
    quiet_days: int,
    now: datetime | None = None,
) -> int:
    """Archive sessions with nothing open once their goal is closed or they have been quiet.

    An owner restore counts as activity, so this never undoes that choice the next day.
    """
    if quiet_days <= 0:
        return 0
    seen_at = now or utc_now()
    cutoff = seen_at - timedelta(days=quiet_days)
    archived = 0
    for project in await store.list_projects():
        detail = await projection.detail(project.id, include_history=False)
        if detail is None:
            continue

        def touches(conn: sqlite3.Connection, project_id: str = project.id) -> dict[str, datetime]:
            rows = conn.execute(
                """SELECT assignment_id AS id, created_at FROM work_entries
                    WHERE project_id=? AND assignment_id IS NOT NULL
                UNION ALL SELECT id, started_at FROM assignments WHERE project_id=?
                UNION ALL SELECT json_extract(result_json, '$.assignment.id'), created_at
                    FROM operation_receipts
                    WHERE project_id=? AND operation_kind='projects.assignment.archive'
                UNION ALL SELECT question.assignment_id, answer.created_at
                    FROM work_entries AS answer,
                         json_each(answer.payload_json, '$.decision_refs') AS ref
                    JOIN work_entries AS question ON question.id = ref.value
                    WHERE answer.project_id=? AND answer.kind='decision'
                      AND question.kind='question' AND question.assignment_id IS NOT NULL""",
                (project_id, project_id, project_id, project_id),
            ).fetchall()
            latest: dict[str, datetime] = {}
            for row in rows:
                at = datetime.fromisoformat(row["created_at"])
                latest[row["id"]] = max(at, latest.get(row["id"], at))
            return latest

        touched = await store.run_read(touches)
        outcomes = {item.id: item for item in await store.list_outcomes(project_id=project.id)}
        flagged = {item.assignment_id for item in detail.flagged_results}
        waiting = {item.assignment_id for item in detail.active_dispatches}
        rows = [
            *detail.project.project_sessions,
            *(row for outcome in detail.project.outcomes for row in outcome.sessions),
        ]
        for row in rows:
            outcome = outcomes.get(row.outcome_id) if row.outcome_id else None
            if (
                not _is_finished(row)
                or row.assignment_id in flagged
                or row.assignment_id in waiting
                or (outcome is not None and outcome.held)
            ):
                continue
            last = touched[row.assignment_id]
            if row.progress.last_settled_at:
                last = max(last, datetime.fromisoformat(row.progress.last_settled_at))
            closed = (
                outcome is not None
                and outcome.disposition != "open"
                and last <= outcome.updated_at
            )
            if not closed and last > cutoff:
                continue
            try:
                await _join_worker(asyncio.create_task(mutations.archive_assignment(
                    operation_id=f"auto-archive:{row.assignment_id}:{row.assignment_revision}",
                    project_id=project.id,
                    assignment_id=row.assignment_id,
                    archived=True,
                    expected_revision=row.assignment_revision,
                    actor_id="auto_archive",
                    seen_at=seen_at,
                )))
                archived += 1
            except (ProjectsMutationError, RevisionConflictError) as exc:
                # Work started, or the owner changed the link, since it was read.
                logger.debug("Projects auto-archive skipped {}: {}", row.assignment_id, exc)
    if archived:
        logger.info("Projects auto-archive {}: sessions={}", store.owner_store_id, archived)
    return archived


class ProjectsRetentionRuntime:
    """Own the periodic sweep and async deletion observers for the composed stores."""

    def __init__(
        self,
        stores: Sequence[tuple[WorkStore, ProjectsMutationService]],
        *,
        sessions: SessionManager,
        queue: DestinationRoutedQueue,
        config: SuperAgentConfig,
        projection: ProjectsReadProjection | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        now_fn: Callable[[], datetime] = utc_now,
    ) -> None:
        self._stores = tuple(stores)
        self._sessions = sessions
        self._queue = queue
        self._config = config
        self._projection = projection
        self._sleep = sleep
        self._now_fn = now_fn
        self._loop: asyncio.AbstractEventLoop | None = None
        self._scheduler: asyncio.Task[None] | None = None
        self._deletions: dict[str, asyncio.Task[None]] = {}
        self._notifications: deque[tuple[str, datetime]] = deque()
        self._notification_lock = Lock()
        self._closed = False

    def start(self) -> None:
        """Call after recovery and startup sweeps; disabled Projects is a silent no-op."""
        if not self._config.enabled or self._scheduler is not None or self._closed:
            return
        self._loop = asyncio.get_running_loop()
        self._sessions.add_delete_observer(self._observe_deletion)
        self._scheduler = self._loop.create_task(self._run(), name="projects-retention")

    async def _run(self) -> None:
        while True:
            for store, mutations in self._stores:
                try:
                    await sweep_presentations(store, self._config.retention, now=self._now_fn())
                except Exception:
                    logger.exception("Projects retention sweep failed for {}", store.owner_store_id)
                if self._projection is None:
                    continue
                try:
                    await archive_finished_sessions(
                        store, mutations, self._projection,
                        quiet_days=self._config.retention.auto_archive_sessions_days,
                        now=self._now_fn(),
                    )
                except Exception:
                    logger.exception("Projects auto-archive failed for {}", store.owner_store_id)
            await self._sleep(self._config.retention.cleanup_interval_hours * 3600)

    def _observe_deletion(self, key: str) -> None:
        with self._notification_lock:
            loop = self._loop
            if self._closed or loop is None:
                return
            # Session deletion may run in an HTTP worker thread. No file or
            # SQLite work belongs on that thread. Keep notifications until the
            # loop admits them, including when shutdown wins the scheduling race.
            self._notifications.append((key, self._now_fn()))
            try:
                loop.call_soon_threadsafe(self._drain_notifications)
            except RuntimeError:
                logger.warning("Projects session deletion cleanup unavailable during shutdown")

    def _drain_notifications(self) -> None:
        with self._notification_lock:
            pending = tuple(self._notifications)
            self._notifications.clear()
        for key, deleted_at in pending:
            self._schedule_deletion(key, deleted_at)

    def _schedule_deletion(self, key: str, deleted_at: datetime) -> None:
        if key in self._deletions:
            return
        task = asyncio.create_task(self._delete_session(key, deleted_at))
        self._deletions[key] = task
        task.add_done_callback(lambda _task: self._deletions.pop(key, None))

    async def _delete_session(self, key: str, deleted_at: datetime) -> None:
        try:
            rows = await asyncio.to_thread(self._queue.reconcile_session, key)
            for row in rows:
                if row.status not in ("queued", "held") or row.created_at > deleted_at:
                    continue
                # Public destination withdrawal never admits work or acknowledges
                # uncertain delivery. Source claims reconcile lazily through the
                # dispatcher's existing public owner-exit path below.
                await asyncio.to_thread(self._queue.withdraw_action, key, row.action_id)
        except Exception:
            logger.exception("Projects routed withdrawal failed for deleted session {}", key)

        for store, mutations in self._stores:
            try:
                assignments = await store.list_assignments(session_key=key)
                guard = ProjectMemoryGuard(store, store_identity=store.owner_store_id)
                for assignment in assignments:
                    if assignment.started_at > deleted_at:
                        continue
                    try:
                        if assignment.active:
                            await mutations.end_assignment(
                                operation_id=f"session-deleted:end:{assignment.id}:{assignment.revision}",
                                project_id=assignment.project_id,
                                assignment_id=assignment.id,
                                expected_revision=assignment.revision,
                                actor_id="session_deleted",
                                reason="session_deleted",
                            )
                        # Also repair pre-existing ended links missing a tombstone.
                        await guard.mark_session_excluded(
                            origin=assignment.origin, project_id=assignment.project_id,
                            reason="project_linked",
                        )
                    except Exception:
                        logger.exception("Projects deleted-session assignment cleanup failed: {}", assignment.id)
                if mutations.dispatcher is not None:
                    attempts = await store.run_read(lambda conn: conn.execute(
                        "SELECT action_id, project_id, actor_id FROM dispatch_attempts WHERE source_session_key=?",
                        (key,),
                    ).fetchall())
                    for attempt in attempts:
                        receipt = await asyncio.to_thread(
                            self._queue.lookup_receipt, key, str(attempt["action_id"]),
                        )
                        if receipt is None or receipt.status != "withdrawn" or receipt.created_at > deleted_at:
                            continue
                        try:
                            await mutations.dispatcher.withdraw_dispatch(
                                operation_id=f"session-deleted:withdraw:{attempt['action_id']}",
                                project_id=str(attempt["project_id"]),
                                action_id=str(attempt["action_id"]),
                                actor_id=str(attempt["actor_id"]),
                            )
                        except Exception:
                            logger.exception("Projects deleted-session claim cleanup failed: {}", attempt["action_id"])
            except Exception:
                logger.exception("Projects session deletion cleanup failed for store {}", store.owner_store_id)

    async def close(self) -> None:
        """Detach observers, cancel the timer, and join already admitted deletion work."""
        self._sessions.remove_delete_observer(self._observe_deletion)
        with self._notification_lock:
            self._closed = True
        self._drain_notifications()
        if self._scheduler is not None:
            self._scheduler.cancel()
            with suppress(asyncio.CancelledError):
                await self._scheduler
        await asyncio.gather(*tuple(self._deletions.values()), return_exceptions=True)
