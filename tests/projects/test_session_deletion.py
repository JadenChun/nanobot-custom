"""Session lifecycle fan-out, Projects retirement, destination withdrawals and isolation."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from kohaku.config.schema import SuperAgentConfig
from kohaku.projects.memory_guard import ProjectMemoryGuard
from kohaku.projects.models import SourceOrigin, utc_now
from kohaku.projects.mutations import ProjectsMutationService
from kohaku.projects.retention import ProjectsRetentionRuntime
from kohaku.projects.shared_artifacts import SharedArtifactAccessError, SharedArtifactStore
from kohaku.projects.store import WorkStore
from kohaku.session.execution_owner import acquire_execution
from kohaku.session.input_attempt import InputAttemptSource
from kohaku.session.manager import SessionManager
from kohaku.session.routed_queue import (
    DestinationRoutedQueue,
    PreReleaseDecision,
    RoutedInputRecord,
)
from kohaku.session.runtime_authority import DurableSessionAuthority
from kohaku.session.turn_writer import SourceTurnWriter
from tests.projects.dispatch_support import KEY, dispatcher, link, request, seed


@pytest.fixture
async def managed_sessions(tmp_path: Path) -> AsyncIterator[SessionManager]:
    (tmp_path / "workspace").mkdir()
    lease = await DurableSessionAuthority(
        tmp_path / "workspace", sessions_root=tmp_path / "sessions",
    ).acquire()
    try:
        yield lease.manager
    finally:
        assert lease.close is not None
        await lease.close()


async def test_delete_session_ends_assignments_withdraws_queued_held_and_keeps_tombstone(
    tmp_path: Path, managed_sessions: SessionManager,
) -> None:
    sessions = managed_sessions
    sessions.upsert_session_metadata(KEY, {"webui": True}, create_if_absent=True)
    async with acquire_execution(sessions.routed_backend, KEY, run_id="previous") as owner:
        writer = SourceTurnWriter(sessions.routed_backend.source, owner, run_id="previous")
        writer.begin_root_turn(turn_id="turn_4")
        writer.append_message({"role": "user", "content": "direct input"})
        writer.settle_root_turn("completed", turn_id="turn_4")
    meta = sessions.read_saved_source_metadata(KEY)
    assert meta is not None
    source = SourceOrigin.from_origin(meta.state)
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner")
    await link(store, source)
    queue = DestinationRoutedQueue(sessions.routed_backend)
    dispatch = dispatcher(store, queue, "next_turn")
    queued = await dispatch.confirm_dispatch(**request(source), operation_id="queued", actor_id="owner")
    held_request = request(source)
    held_request["step_id"] = "held-step"
    held = await dispatch.confirm_dispatch(**held_request, operation_id="held", actor_id="owner")
    held_receipt = queue.lookup_receipt(KEY, held["action_id"])
    assert held_receipt is not None
    queue.interrupt_verified(lambda _rows: {held_receipt.receipt_id})

    async def uncertain(_row: RoutedInputRecord) -> PreReleaseDecision:
        return PreReleaseDecision(False, "unconfirmed", "test_uncertainty")

    unsure = await queue.submit_start(
        action_id="unsure", session_key=KEY, owner_id="owner",
        source_origin=InputAttemptSource(source.store_identity, KEY, source.incarnation, source.generation),
        instruction="Keep uncertain", payload_digest="uncertain-digest", pre_release_gate=uncertain,
    )
    assert unsure.status == "unconfirmed"
    shared = SharedArtifactStore(store)
    content = tmp_path / "evidence.txt"
    content.write_text("Handoff evidence", encoding="utf-8")
    artifact = await shared.share_snapshot(
        project_id="p", target_assignment_id="a", source_origin=source, target_origin=source,
        source_path=content, shared_by_actor_id="owner", allowed_source_roots=[tmp_path],
    )
    mutations = ProjectsMutationService(store, shared_artifacts=shared, source_reader=sessions, dispatcher=dispatch)
    primary_calls: list[str] = []
    sessions.set_delete_observer(primary_calls.append)
    sleeping = asyncio.Event()

    async def sleep(_delay: float) -> None:
        sleeping.set()
        await asyncio.Future[None]()

    runtime = ProjectsRetentionRuntime(
        [(store, mutations)], sessions=sessions, queue=queue, config=SuperAgentConfig(), sleep=sleep,
    )
    runtime.start()
    try:
        await asyncio.wait_for(sleeping.wait(), 5)
        assert await asyncio.to_thread(sessions.delete_session, KEY)
        # Drain callbacks already submitted from the deleting thread. Shutdown
        # joins admitted cleanup and demonstrates that it owns these async jobs.
        await asyncio.sleep(0)
    finally:
        await asyncio.wait_for(runtime.close(), 5)
    assignment = await store.get_assignment("a")
    assert assignment is not None and not assignment.active and assignment.revision == 2
    assert primary_calls == [KEY]
    for action_id in (queued["action_id"], held["action_id"]):
        receipt = queue.lookup_receipt(KEY, action_id)
        assert receipt is not None and receipt.status == "withdrawn"
        claim = await store.run_read(lambda conn: conn.execute(
            "SELECT claim_state FROM dispatch_attempts WHERE action_id=?", (action_id,),
        ).fetchone())
        assert claim[0] == "released"
    unchanged = queue.lookup_receipt(KEY, "unsure")
    assert unchanged is not None and unchanged.status == "unconfirmed"
    revoked = await shared.get_artifact(artifact.id)
    assert revoked is not None and revoked.status == "revoked" and revoked.revoked_reason == "session_deleted"
    with pytest.raises(SharedArtifactAccessError):
        await shared.read_snapshot(artifact.id, reader_origin=source)
    assert not ProjectMemoryGuard(store, store_identity=source.store_identity).is_session_memory_eligible(KEY)
    counts = await store.run_read(lambda conn: tuple(
        conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        for table in ("operation_receipts", "memory_exclusions")
    ))
    assert all(count > 0 for count in counts)
    assert KEY in store.memory_markers_path.read_text(encoding="utf-8")
    reason = await store.run_read(lambda conn: conn.execute(
        "SELECT json_extract(result_json, '$.reason') FROM operation_receipts WHERE operation_kind='projects.assignment.end'",
    ).fetchone()[0])
    assert reason == "session_deleted"

    # Restarting the observer and deleting the already absent session repeats the
    # cleanup safely without changing revisions or adding duplicate receipts.
    again = ProjectsRetentionRuntime(
        [(store, mutations)], sessions=sessions, queue=queue, config=SuperAgentConfig(),
    )
    again.start()
    try:
        assert not sessions.delete_session(KEY)
        await asyncio.sleep(0)
    finally:
        await again.close()
    assert await store.get_assignment("a") == assignment
    assert await store.run_read(lambda conn: tuple(
        conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        for table in ("operation_receipts", "memory_exclusions")
    )) == counts
    assert primary_calls == [KEY, KEY]


async def test_delete_session_failure_isolated_across_registered_project_stores(tmp_path: Path) -> None:
    sessions = SessionManager(tmp_path / "workspace", sessions_root=tmp_path / "sessions")
    source = await seed(sessions.routed_backend)
    first = WorkStore.for_runtime(tmp_path, owner_store_id="first")
    second = WorkStore.for_runtime(tmp_path, owner_store_id="second")
    await link(first, source)
    await link(second, source)
    broken_path = tmp_path / "broken.db"
    broken_path.write_text("broken SQLite", encoding="utf-8")
    broken = WorkStore(broken_path, owner_store_id="broken")
    callbacks: list[str] = []
    sessions.set_delete_observer(callbacks.append)

    def failing_observer(_key: str) -> None:
        raise RuntimeError("observer failure")

    sessions.add_delete_observer(failing_observer)
    runtime = ProjectsRetentionRuntime(
        [(broken, ProjectsMutationService(broken)),
         (first, ProjectsMutationService(first, source_reader=sessions)),
         (second, ProjectsMutationService(second, source_reader=sessions))],
        sessions=sessions, queue=DestinationRoutedQueue(sessions.routed_backend), config=SuperAgentConfig(),
    )
    runtime.start()
    try:
        assert sessions.delete_session(KEY)
        # Close immediately, before the loop can admit the observer callback.
    finally:
        await asyncio.wait_for(runtime.close(), 5)
    assert callbacks == [KEY]
    for store in (first, second):
        assignment = await store.get_assignment("a")
        assert assignment is not None and not assignment.active
        assert not ProjectMemoryGuard(store, store_identity=source.store_identity).is_session_memory_eligible(KEY)


async def test_delete_session_ignores_assignments_created_after_notification(tmp_path: Path) -> None:
    sessions = SessionManager(tmp_path / "workspace", sessions_root=tmp_path / "sessions")
    source = await seed(sessions.routed_backend)
    deleted_at = utc_now()
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner")
    await link(store, source)
    runtime = ProjectsRetentionRuntime(
        [(store, ProjectsMutationService(store))], sessions=sessions,
        queue=DestinationRoutedQueue(sessions.routed_backend), config=SuperAgentConfig(), now_fn=lambda: deleted_at,
    )
    runtime.start()
    try:
        assert sessions.delete_session(KEY)
        await asyncio.sleep(0)
    finally:
        await asyncio.wait_for(runtime.close(), 5)
    assignment = await store.get_assignment("a")
    assert assignment is not None and assignment.active


@pytest.mark.parametrize("canonical", [False, True])
async def test_delete_observer_registration_preserves_primary_and_detaches(tmp_path: Path, canonical: bool) -> None:
    sessions = SessionManager(tmp_path / "workspace", sessions_root=tmp_path / "sessions")
    if canonical:
        await seed(sessions.routed_backend)
    else:
        sessions.get_or_create(KEY)
        sessions.save(sessions.get_or_create(KEY))
    calls: list[str] = []

    def extra(_key: str) -> None:
        calls.append("extra")

    sessions.add_delete_observer(extra)
    sessions.add_delete_observer(extra)
    sessions.set_delete_observer(lambda _key: calls.append("primary"))
    assert sessions.delete_session(KEY)
    assert calls == ["primary", "extra"]
    sessions.remove_delete_observer(extra)
    sessions.remove_delete_observer(extra)
    sessions.delete_session(KEY)
    assert calls == ["primary", "extra", "primary"]
