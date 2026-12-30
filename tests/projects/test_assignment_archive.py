"""Owner archive and restore of project sessions: the link stays, the Board gets shorter."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from kohaku.projects.models import SourceOrigin, WorkEntryPayload, utc_now
from kohaku.projects.mutations import (
    ForbiddenMutationError,
    ProjectsMutationError,
    ProjectsMutationService,
)
from kohaku.projects.projection import ProjectsReadProjection
from kohaku.projects.receipts import OperationPayloadConflictError
from kohaku.projects.store import RevisionConflictError, WorkStore
from kohaku.session.source_store import SettledTurnSummary
from tests.projects.test_projects_projection import (
    _FakeRunStateReader,
    _FakeSavedMetadata,
    _FakeSavedSourceReader,
    _FakeSourceState,
    _pending_question,
)

KEY = "websocket:worker"
ORIGIN = SourceOrigin(store_identity="store", session_key=KEY, incarnation="inc", generation=0)


class _UnreadableRunState:
    def snapshot(self, session_key: str) -> dict[str, object] | None:
        raise OSError(session_key)


async def _store(tmp_path: Path) -> WorkStore:
    store = WorkStore(tmp_path / "work.db", owner_store_id="store")
    await store.create_project(name="Exact Name", project_id="p")
    await store.link_session(
        project_id="p", assignment_id="a", role="Drafting", origin=ORIGIN
    )
    return store


def _claim(conn: sqlite3.Connection) -> None:
    conn.execute("""INSERT INTO dispatch_attempts
        (action_id,operation_id,project_id,step_id,step_revision,assignment_id,
         assignment_revision,mode,actor_kind,actor_id,source_store_identity,source_session_key,
         source_incarnation,source_generation,payload_digest,instruction,status,claim_state,
         created_at,updated_at)
        VALUES ('action','dispatch-op','p','step',1,'a',1,'start','owner','owner',
                'store','websocket:worker','inc',0,'digest','Work','claimed','active','now','now')""")


async def _archive(
    service: ProjectsMutationService, op: str, archived: bool, revision: int, **extra: object
) -> dict[str, object]:
    return await service.archive_assignment(
        operation_id=op, project_id="p", assignment_id="a", archived=archived,
        expected_revision=revision, **extra,  # type: ignore[arg-type]
    )


def _projection(
    store: WorkStore,
    *,
    run: str | None = None,
    settled_at: str | None = None,
    question: bool = False,
) -> ProjectsReadProjection:
    settled = None if settled_at is None else SettledTurnSummary(
        store_identity="store", session_key=KEY, incarnation="inc", generation=0,
        turn_id="turn", run_id="run", source_revision=2, event_count=2,
        settled_at=settled_at, disposition="completed",
    )
    saved = _FakeSavedMetadata(
        state=_FakeSourceState("store", KEY, "inc", 0, 2), last_settled_turn=settled
    )
    snapshots: dict[str, dict[str, object]] = {} if run is None else {
        KEY: {"state": run, "run_id": "run", "turn_id": "turn", "source_incarnation": "inc"}
    }
    return ProjectsReadProjection(
        store, source_reader=_FakeSavedSourceReader({KEY: saved}),
        run_state_reader=_FakeRunStateReader(snapshots),
        questions_reader=lambda: (
            [_pending_question("q", KEY, "Which budget?")] if question else []
        ),
    )


async def _shown(projection: ProjectsReadProjection) -> tuple[list[str], list[str], int]:
    """Listed sessions, archived sessions and attention, checked against the overview."""
    detail = await projection.detail("p")
    assert detail is not None
    overview = await projection.overview()
    assert overview.needs_attention_count == len(detail.project.attention_items)
    assert overview.projects[0].counts == detail.project.counts
    listed = [row.assignment_id for row in detail.project.project_sessions]
    return (
        listed, [row.assignment_id for row in detail.archived_sessions],
        overview.needs_attention_count,
    )


async def test_project_history_combines_active_and_archived_reports(tmp_path: Path) -> None:
    store = await _store(tmp_path)
    await store.create_project(name="Other", project_id="other")
    for project, assignment in [("p", "active"), ("other", "outside")]:
        await store.link_session(
            project_id=project, assignment_id=assignment, role=assignment,
            origin=ORIGIN.model_copy(update={"session_key": f"websocket:{assignment}"}),
        )
    for day, assignment in [(1, "active"), (2, "a"), (3, "active"), (4, "outside")]:
        await store.seed_fixture_entry(
            project_id="other" if assignment == "outside" else "p",
            assignment_id=assignment, kind="result",
            created_at=datetime(2026, 5, day, 12, tzinfo=timezone.utc),
            payload=WorkEntryPayload(summary=f"May {day} report. Full details for day {day}."),
        )
    await _archive(ProjectsMutationService(store), "archive", True, 1)
    detail = await _projection(store).detail("p", include_history=True)
    assert detail is not None
    assert [(item.assignment_id, item.summary) for item in detail.activity] == [
        ("active", "May 3 report. Full details for day 3."),
        ("a", "May 2 report. Full details for day 2."),
        ("active", "May 1 report. Full details for day 1."),
    ]


async def test_archive_keeps_link_replays_and_restores(tmp_path: Path) -> None:
    store = await _store(tmp_path)
    service = ProjectsMutationService(store)
    first = await _archive(service, "op-1", True, 1)
    assert first["changed"] is True and first["replayed"] is False
    current = await store.get_assignment("a")
    assert current is not None and current.active and current.ended_at is None
    assert current.archived_at is not None and current.revision == 2

    assert await _archive(service, "op-1", True, 1) == {**first, "replayed": True}
    with pytest.raises(OperationPayloadConflictError):
        await _archive(service, "op-1", False, 2)
    with pytest.raises(RevisionConflictError):
        await _archive(service, "op-2", False, 1)

    await _archive(service, "op-3", False, 2)
    restored = await store.get_assignment("a")
    assert restored is not None and restored.archived_at is None and restored.revision == 3
    # Restoring a listed session changes nothing.
    assert (await _archive(service, "op-4", False, 3))["changed"] is False
    unchanged = await store.get_assignment("a")
    assert unchanged is not None and unchanged.revision == 3


async def test_archive_is_owner_only_and_refuses_ended_links(tmp_path: Path) -> None:
    store = await _store(tmp_path)
    service = ProjectsMutationService(store)
    with pytest.raises(ForbiddenMutationError):
        await _archive(service, "op-1", True, 1, actor_kind="worker", owner_authorized=False)
    await store.run_write(lambda c: c.execute(
        "UPDATE assignments SET active=0, ended_at=started_at WHERE id='a'").rowcount)
    with pytest.raises(RevisionConflictError):
        await _archive(service, "op-2", True, 1)


@pytest.mark.parametrize("busy", ["running", "waiting_approval", "stopping", "unreadable", "claim"])
async def test_archive_refuses_a_session_with_work_in_progress(tmp_path: Path, busy: str) -> None:
    store = await _store(tmp_path)
    if busy == "claim":
        await store.run_write(_claim)
        reader = None
    elif busy == "unreadable":
        reader = _UnreadableRunState()
    else:
        reader = _FakeRunStateReader({KEY: {"state": busy}})
    with pytest.raises(ProjectsMutationError) as caught:
        await _archive(ProjectsMutationService(store, run_state_reader=reader), "op", True, 1)
    assert (caught.value.error_code, caught.value.status_code) == ("worker_busy", 409)
    current = await store.get_assignment("a")
    assert current is not None and current.archived_at is None and current.revision == 1


async def test_archived_session_with_an_open_question_stays_listed(tmp_path: Path) -> None:
    store = await _store(tmp_path)
    assert await _shown(_projection(store, question=True)) == (["a"], [], 1)
    service = ProjectsMutationService(store)
    await _archive(service, "op-1", True, 1)
    before = (utc_now() - timedelta(hours=1)).isoformat()
    assert await _shown(_projection(store, settled_at=before, question=True)) == (["a"], [], 1)
    # Once answered, the archive takes effect.
    assert await _shown(_projection(store, settled_at=before)) == ([], ["a"], 0)


@pytest.mark.parametrize("event", ["running", "waiting_approval", "question", "settled"])
async def test_archived_session_returns_when_something_new_happens(
    tmp_path: Path, event: str
) -> None:
    store = await _store(tmp_path)
    service = ProjectsMutationService(store)
    await _archive(service, "op-1", True, 1)
    later = (utc_now() + timedelta(seconds=1)).isoformat()
    if event == "question":
        projection = _projection(store, question=True)
    elif event == "settled":
        projection = _projection(store, settled_at=later)
    else:
        projection = _projection(store, run=event)
    listed, archived, _attention = await _shown(projection)
    assert (listed, archived) == (["a"], [])


async def test_archived_session_only_blocks_project_deletion_while_running(tmp_path: Path) -> None:
    store = await _store(tmp_path)
    await _archive(ProjectsMutationService(store), "op-1", True, 1)
    running = ProjectsMutationService(
        store, run_state_reader=_FakeRunStateReader({KEY: {"state": "running"}}))
    with pytest.raises(ProjectsMutationError) as caught:
        await running.purge_project(operation_id="purge-1", project_id="p", confirm_name="Exact Name")
    assert caught.value.error_code == "project_busy"
    assert caught.value.details["active_assignments"] == 1
    quiet = ProjectsMutationService(store, run_state_reader=_FakeRunStateReader({}))
    result = await quiet.purge_project(
        operation_id="purge-2", project_id="p", confirm_name="Exact Name")
    assert result["purged"]


async def test_v10_links_gain_an_empty_archive_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kohaku.projects import store as schema

    with monkeypatch.context() as patch:
        patch.setattr(schema, "CURRENT_SCHEMA_VERSION", 10)
        old = WorkStore(tmp_path / "work.db", owner_store_id="store")
        await old.initialize()

        def seed(conn: sqlite3.Connection) -> None:
            columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(assignments)")}
            assert "archived_at" not in columns
            conn.execute("""INSERT INTO projects (id,name,purpose,workspace_refs_json,archived,revision,
                created_at,updated_at) VALUES ('p','Old','','[]',0,1,
                '2026-12-01T00:00:00+00:00','2026-12-01T00:00:00+00:00')""")
            conn.execute("""INSERT INTO assignments (id,project_id,role,store_identity,session_key,
                incarnation,generation,started_source_revision,started_at,active,revision)
                VALUES ('a','p','Drafting','store','websocket:worker','inc',0,1,
                '2026-12-01T00:00:00+00:00',1,1)""")

        await old.run_write(seed)
    reopened = WorkStore(tmp_path / "work.db", owner_store_id="store")
    assert await reopened.initialize() == schema.CURRENT_SCHEMA_VERSION
    migrated = await reopened.get_assignment("a")
    assert migrated is not None and migrated.active and migrated.archived_at is None
    assert (await _archive(ProjectsMutationService(reopened), "op", True, 1))["changed"] is True
