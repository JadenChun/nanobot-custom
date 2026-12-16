"""Presentation-only retention, protected work, and cancellable scheduling."""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event as ThreadEvent

import pytest

from kohaku.config.schema import SuperAgentConfig, SuperAgentRetentionConfig
from kohaku.projects.memory_guard import ProjectMemoryGuard
from kohaku.projects.models import SourceOrigin, WorkEntryPayload
from kohaku.projects.mutations import ProjectsMutationService
from kohaku.projects.presentations import PresentationItem, PresentationStore
from kohaku.projects.retention import ProjectsRetentionRuntime, sweep_presentations
from kohaku.projects.store import CURRENT_SCHEMA_VERSION, WorkStore
from kohaku.session.manager import SessionManager
from kohaku.session.routed_queue import DestinationRoutedQueue
from tests.projects.dispatch_support import backend, dispatcher, link, request, seed

NOW = datetime(2026, 12, 16, 12, tzinfo=UTC)
OLD = NOW - timedelta(days=8)


def origin() -> SourceOrigin:
    return SourceOrigin(store_identity="owner", session_key="websocket:home", incarnation="inc", generation=0)


async def card(
    store: WorkStore, identifier: str, created_at: datetime, items: list[PresentationItem],
) -> None:
    await PresentationStore(store, now_fn=lambda: created_at).record_presentation(
        origin=origin(), message_id=identifier, presentation_id=identifier,
        audience="owner_home", card_kind="attention_list", items=items, ttl_seconds=60,
    )


async def card_ids(store: WorkStore) -> set[str]:
    return await store.run_read(lambda conn: {
        str(row[0]) for row in conn.execute("SELECT id FROM delivered_presentations")
    })


async def test_retention_old_delivered_recent_and_unresolved_presentations(tmp_path: Path) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner")
    project = await store.create_project(name="Project")
    question = await store.append_work_entry(
        project_id=project.id, kind="question", actor_kind="worker", actor_id="worker",
        payload=WorkEntryPayload(summary="Approve?", question_status="open"),
    )
    await card(store, "old-delivered", OLD, [])
    await card(store, "boundary", NOW - timedelta(days=7), [])
    await card(store, "recent", NOW - timedelta(days=1), [])
    await card(store, "unresolved", OLD, [PresentationItem(
        ordinal=1, item_type="question", item_id=question.id, project_id=project.id, label="Approve?",
    )])
    await card(store, "aggregate", OLD, [PresentationItem(
        ordinal=1, item_type="project", item_id=project.id, label="Project",
    )])
    await card(store, "proposal", OLD, [PresentationItem(
        ordinal=1, item_type="proposal", item_id="proposal-pending", label="Review suggestion",
    )])
    await card(store, "unknown-question", OLD, [PresentationItem(
        ordinal=1, item_type="question", item_id="missing-question", label="Unknown question",
    )])
    counts = await sweep_presentations(store, SuperAgentRetentionConfig(), now=NOW)
    assert counts.presentations_deleted == 1
    assert counts.presentations_kept_unresolved == 4
    assert await card_ids(store) == {"boundary", "recent", "unresolved", "aggregate", "proposal", "unknown-question"}
    assert await store.schema_version() == CURRENT_SCHEMA_VERSION == 8
    assert (await sweep_presentations(store, SuperAgentRetentionConfig(), now=NOW)).presentations_deleted == 0


async def test_retention_resolved_question_deleted_corrupt_card_retained(tmp_path: Path) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner")
    project = await store.create_project(name="Project")
    question = await store.append_work_entry(
        project_id=project.id, kind="question", actor_kind="worker", actor_id="worker",
        payload=WorkEntryPayload(summary="Answered", question_status="resolved"),
    )
    await card(store, "resolved", OLD, [PresentationItem(
        ordinal=1, item_type="question", item_id=question.id, project_id=project.id, label="Answered",
    )])
    await card(store, "corrupt", OLD, [])
    await store.run_write(lambda conn: conn.execute(
        "UPDATE delivered_presentations SET items_json='broken' WHERE id='corrupt'",
    ).rowcount)
    counts = await sweep_presentations(store, SuperAgentRetentionConfig(), now=NOW)
    assert counts.presentations_deleted == 1 and counts.presentations_kept_unresolved == 1
    assert await card_ids(store) == {"corrupt"}


@pytest.mark.parametrize("protected", ["held", "dispatch", "launch"])
async def test_retention_keeps_cards_referenced_by_unresolved_work(tmp_path: Path, protected: str) -> None:
    destination = backend(tmp_path)
    source = await seed(destination)
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner")
    await link(store, source)
    if protected == "held":
        await store.update_outcome("o", expected_revision=1, held=True)
    elif protected == "dispatch":
        queue = DestinationRoutedQueue(destination)
        await dispatcher(store, queue, "next_turn").confirm_dispatch(
            **request(source), operation_id="dispatch", actor_id="owner",
        )
    else:
        await store.run_write(lambda conn: conn.execute(
            """INSERT INTO launch_reservations
                (identity,principal,installation,request_id,payload_digest,confirmed_json,
                 project_id,role,state,created_at,updated_at)
                VALUES ('launch','owner','desktop','launch','digest','{}','p','Drafting','unknown',?,?)""",
            (OLD.isoformat(), OLD.isoformat()),
        ).rowcount)
    await card(store, "protected", OLD, [PresentationItem(
        ordinal=1, item_type="project", item_id="p", label="Project",
    )])
    counts = await sweep_presentations(store, SuperAgentRetentionConfig(), now=NOW)
    assert counts.presentations_deleted == 0 and counts.presentations_kept_unresolved == 1


async def test_retention_leaves_receipts_exclusions_dispatch_launch_and_queue_untouched(tmp_path: Path) -> None:
    destination = backend(tmp_path)
    source = await seed(destination)
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner")
    await link(store, source)
    queue = DestinationRoutedQueue(destination)
    service = dispatcher(store, queue, "next_turn")
    result = await service.confirm_dispatch(**request(source), operation_id="dispatch", actor_id="owner")
    await service.withdraw_dispatch(operation_id="withdraw", project_id="p", action_id=result["action_id"])
    await store.run_write(lambda conn: conn.execute(
        """INSERT INTO launch_reservations
            (identity,principal,installation,request_id,payload_digest,confirmed_json,
             project_id,role,state,created_at,updated_at)
            VALUES ('launch','owner','desktop','launch','digest','{"request":"retained"}',
                    'p','Drafting','abandoned',?,?)""",
        (OLD.isoformat(), OLD.isoformat()),
    ).rowcount)
    await ProjectMemoryGuard(store, store_identity=source.store_identity).mark_session_excluded(
        origin=source, reason="project_linked", project_id="p",
    )
    await card(store, "old-delivered", OLD, [])

    def snapshot(conn: sqlite3.Connection) -> dict[str, list[tuple[object, ...]]]:
        return {table: [tuple(row) for row in conn.execute(f"SELECT * FROM {table}")]
                for table in ("operation_receipts", "memory_exclusions", "dispatch_attempts", "launch_reservations")}

    before = await store.run_read(snapshot)
    queue_before = queue.path.read_bytes()
    assert before["operation_receipts"] and before["memory_exclusions"]
    assert (await sweep_presentations(store, SuperAgentRetentionConfig(), now=NOW)).presentations_deleted == 1
    assert await store.run_read(snapshot) == before
    assert queue.path.read_bytes() == queue_before


async def test_retention_scheduler_starts_repeats_and_cancels(tmp_path: Path) -> None:
    sessions = SessionManager(tmp_path / "workspace", sessions_root=tmp_path / "sessions")
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner")
    await card(store, "first", OLD, [])
    reached_sleep: asyncio.Queue[float] = asyncio.Queue()
    advance = asyncio.Event()
    timer_cancelled = asyncio.Event()

    async def sleep(delay: float) -> None:
        await reached_sleep.put(delay)
        try:
            await advance.wait()
            advance.clear()
        except asyncio.CancelledError:
            timer_cancelled.set()
            raise

    runtime = ProjectsRetentionRuntime(
        [(store, ProjectsMutationService(store))], sessions=sessions,
        queue=DestinationRoutedQueue(sessions.routed_backend),
        config=SuperAgentConfig(), sleep=sleep, now_fn=lambda: NOW,
    )
    runtime.start()
    runtime.start()
    try:
        assert await asyncio.wait_for(reached_sleep.get(), 5) == 86400
        assert await card_ids(store) == set()
        await card(store, "second", OLD, [])
        advance.set()
        assert await asyncio.wait_for(reached_sleep.get(), 5) == 86400
        assert await card_ids(store) == set()
    finally:
        await asyncio.wait_for(runtime.close(), 5)
    assert timer_cancelled.is_set()
    await runtime.close()


async def test_retention_scheduler_failure_retries_other_stores(tmp_path: Path) -> None:
    sessions = SessionManager(tmp_path / "workspace", sessions_root=tmp_path / "sessions")
    broken_path = tmp_path / "broken.db"
    broken_path.write_text("not SQLite", encoding="utf-8")
    broken = WorkStore(broken_path, owner_store_id="broken")
    good = WorkStore.for_runtime(tmp_path, owner_store_id="good")
    await card(good, "old", OLD, [])
    sleeping = asyncio.Event()

    async def sleep(_delay: float) -> None:
        sleeping.set()
        await asyncio.Future[None]()

    runtime = ProjectsRetentionRuntime(
        [(broken, ProjectsMutationService(broken)), (good, ProjectsMutationService(good))],
        sessions=sessions, queue=DestinationRoutedQueue(sessions.routed_backend),
        config=SuperAgentConfig(), sleep=sleep, now_fn=lambda: NOW,
    )
    runtime.start()
    try:
        await asyncio.wait_for(sleeping.wait(), 5)
        assert await card_ids(good) == set()
    finally:
        await asyncio.wait_for(runtime.close(), 5)


async def test_retention_disabled_runtime_has_no_side_effects(tmp_path: Path) -> None:
    sessions = SessionManager(tmp_path / "workspace", sessions_root=tmp_path / "sessions")
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner")
    runtime = ProjectsRetentionRuntime(
        [(store, ProjectsMutationService(store))], sessions=sessions,
        queue=DestinationRoutedQueue(sessions.routed_backend), config=SuperAgentConfig(enabled=False),
    )
    runtime.start()
    await asyncio.sleep(0)
    assert not store.db_path.exists()
    await runtime.close()


async def test_retention_cancellation_survives_a_failing_database_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner")
    entered = ThreadEvent()
    release = ThreadEvent()

    def fail_worker(_callback: object) -> None:
        entered.set()
        assert release.wait(5)
        raise RuntimeError("database failure during cancellation")

    monkeypatch.setattr(store, "run_write_sync", fail_worker)
    task = asyncio.create_task(sweep_presentations(store, SuperAgentRetentionConfig()))
    assert await asyncio.wait_for(asyncio.to_thread(entered.wait, 5), 5)
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 5)
