"""Tests for Increment-1 WP-3 Core models, protocols, and SQLite WorkStore."""

from __future__ import annotations

import asyncio
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import pytest

from kohaku.projects import (
    CURRENT_SCHEMA_VERSION,
    ActiveAssignmentConflictError,
    ApprovalsReader,
    CrossProjectReferenceError,
    NamespaceMismatchError,
    RecordNotFoundError,
    RevisionConflictError,
    RunStateReader,
    SavedSourceReader,
    SchemaMigrationError,
    SourceOrigin,
    UnsupportedSchemaVersionError,
    WorkEntryPayload,
    WorkStore,
    WorkStoreInvariantError,
    work_db_path,
)
from kohaku.projects.store import _MIGRATIONS  # pyright: ignore[reportPrivateUsage]


def _origin(
    session_key: str = "webui:chat-1",
    *,
    store_identity: str = "store-alpha",
    incarnation: str = "inc-1",
    generation: int = 0,
) -> SourceOrigin:
    return SourceOrigin(
        store_identity=store_identity,
        session_key=session_key,
        incarnation=incarnation,
        generation=generation,
    )


@dataclass(frozen=True)
class _FakeSourceState:
    store_identity: str
    session_key: str
    incarnation: str
    generation: int
    revision: int


@dataclass(frozen=True)
class _FakeSavedMetadata:
    state: _FakeSourceState
    webui: bool = True
    workspace_scope: object = None
    workspace_scope_present: bool = False
    last_settled_turn: object = None
    recovery_required: bool = False
    has_execution_lease: bool = False


class _FakeSavedSourceReader:
    def __init__(self, records: dict[str, _FakeSavedMetadata]) -> None:
        self._records = records
        self.calls: list[str] = []

    def read_saved_source_metadata(self, key: str) -> _FakeSavedMetadata | None:
        self.calls.append(key)
        return self._records.get(key)

    def get_or_create(self, key: str) -> object:  # pragma: no cover - must never be called
        raise AssertionError(f"get_or_create must never be called during linking ({key})")


class _FakeRunStateReader:
    def snapshot(self, session_key: str) -> dict[str, object] | None:
        return {"state": "running", "session_key": session_key}


class _FakeApproval:
    approval_id = "appr-1"
    control_session_key = "webui:home"
    session_key = "webui:chat-1"
    session_incarnation = "inc-1"
    run_id = "run-1"
    effect_id = "call-1"
    generation = 0
    summary = "needs confirmation"
    kind = "native"
    turn_id = "turn-1"
    tool_name = "exec"
    command = None
    save_exclusion_command = None
    child_id = None


class _FakeApprovalsReader:
    def pending_approvals_for_key(self, session_key: str) -> list[_FakeApproval]:
        return [_FakeApproval()] if session_key == "webui:home" else []


def test_source_origin_same_origin_checks_all_four_fields() -> None:
    base = _origin("webui:research", store_identity="store-a", incarnation="inc-1", generation=0)
    assert base.same_origin(
        _FakeSourceState(
            store_identity="store-a",
            session_key="webui:research",
            incarnation="inc-1",
            generation=0,
            revision=42,
        )
    )
    assert not base.same_origin(_origin("webui:research", store_identity="store-b"))
    assert not base.same_origin(_origin("webui:drafting", store_identity="store-a"))
    assert not base.same_origin(_origin("webui:research", store_identity="store-a", incarnation="inc-2"))
    assert not base.same_origin(_origin("webui:research", store_identity="store-a", generation=1))


def test_work_db_path_uses_owner_namespace_and_rejects_traversal(tmp_path: Path) -> None:
    path = work_db_path(tmp_path, "owner-store-01")
    assert path == tmp_path / "projects" / "owner-store-01" / "work.db"
    # Never depends on any focused folder name
    assert work_db_path(tmp_path, "owner-store-01") == path

    for bad in ("", " ", "../other", "a/b", "a\\b", "owner:1", ".."):
        with pytest.raises(ValueError):
            work_db_path(tmp_path, bad)


def test_runtime_protocols_accept_structural_readers() -> None:
    assert isinstance(_FakeSavedSourceReader({}), SavedSourceReader)
    assert isinstance(_FakeRunStateReader(), RunStateReader)
    assert isinstance(_FakeApprovalsReader(), ApprovalsReader)


async def test_clean_creation_pragmas_and_reopen_persistence(tmp_path: Path) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-main")
    version = await store.initialize()
    assert version == CURRENT_SCHEMA_VERSION
    assert store.db_path == tmp_path / "projects" / "owner-main" / "work.db"
    assert store.db_path.exists()

    # Verify PRAGMAs on WorkStore connections and WAL mode persistence
    with store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
        journal_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        foreign_keys = conn.execute("PRAGMA foreign_keys").fetchone()[0]
        busy_timeout = conn.execute("PRAGMA busy_timeout").fetchone()[0]
        assert str(journal_mode).lower() == "wal"
        assert foreign_keys == 1
        assert busy_timeout == 5000

    project = await store.create_project(name="Acme Proposal", purpose="Client quote")
    outcome = await store.create_outcome(
        project_id=project.id,
        objective="Deliver costed proposal",
        criteria="Comparison + approved budget",
    )
    asg = await store.link_session(
        origin=_origin("webui:acme-research"),
        project_id=project.id,
        outcome_id=outcome.id,
        role="research",
        started_source_revision=3,
    )
    entry = await store.append_work_entry(
        project_id=project.id,
        outcome_id=outcome.id,
        assignment_id=asg.id,
        kind="result",
        actor_kind="worker",
        actor_id="webui:acme-research",
        payload=WorkEntryPayload(
            summary="Three vendor quotes collected",
            next_action="Check support fees",
            evidence_refs=["quote://v1"],
            source_origin=asg.origin,
            source_turn_id="turn-1",
            source_run_id="run-1",
            source_revision=4,
            covers_turn=True,
        ),
    )

    reopened = WorkStore.for_runtime(tmp_path, owner_store_id="owner-main")
    assert await reopened.schema_version() == CURRENT_SCHEMA_VERSION
    got_project = await reopened.get_project(project.id)
    got_outcome = await reopened.get_outcome(outcome.id)
    got_asg = await reopened.get_assignment(asg.id)
    got_entry = await reopened.get_work_entry(entry.id)
    assert got_project == project
    assert got_outcome == outcome
    assert got_asg == asg
    assert got_entry == entry


async def test_schema_version_and_namespace_mismatch_fail_closed(tmp_path: Path) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-a")
    await store.initialize()

    wrong_owner = WorkStore(store.db_path, owner_store_id="owner-b")
    with pytest.raises(NamespaceMismatchError):
        await wrong_owner.initialize()

    # Simulate newer unsupported schema version written by a future release
    with sqlite3.connect(store.db_path) as conn:
        conn.execute("UPDATE schema_meta SET version = ?", (CURRENT_SCHEMA_VERSION + 5,))
        conn.commit()

    future_check = WorkStore(store.db_path, owner_store_id="owner-a")
    with pytest.raises(UnsupportedSchemaVersionError):
        await future_check.initialize()

    # Simulate partial/corrupt DB lacking schema_meta
    corrupt_path = tmp_path / "corrupt.db"
    with sqlite3.connect(corrupt_path) as conn:
        conn.execute("CREATE TABLE projects (id TEXT PRIMARY KEY)")
        conn.commit()
    corrupt_store = WorkStore(corrupt_path, owner_store_id="owner-a")
    with pytest.raises(SchemaMigrationError):
        await corrupt_store.initialize()


async def test_additive_schema_migration_upgrades_older_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-mig")
    await store.initialize()
    await store.create_project(name="Before Upgrade")

    next_version = CURRENT_SCHEMA_VERSION + 1
    migrated_called: list[int] = []

    def _migrate_next(conn: sqlite3.Connection) -> None:
        migrated_called.append(next_version)
        conn.execute("ALTER TABLE projects ADD COLUMN migration_tag TEXT NOT NULL DEFAULT 'next'")

    monkeypatch.setattr("kohaku.projects.store.CURRENT_SCHEMA_VERSION", next_version)
    monkeypatch.setitem(_MIGRATIONS, next_version, _migrate_next)

    upgraded = WorkStore.for_runtime(tmp_path, owner_store_id="owner-mig")
    assert await upgraded.initialize() == next_version
    assert migrated_called == [next_version]
    assert await upgraded.schema_version() == next_version
    projects = await upgraded.list_projects()
    assert len(projects) == 1
    assert projects[0].name == "Before Upgrade"


async def test_schema_v2_creates_inc2_tables_and_supports_run_helpers(
    tmp_path: Path,
) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-v2")
    assert await store.initialize() == CURRENT_SCHEMA_VERSION

    tables = await store.run_read(
        lambda conn: {
            str(row["name"])
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
    )
    assert {
        "operation_receipts",
        "shared_artifacts",
        "memory_exclusions",
        "delivered_presentations",
        "dispatch_attempts",
    }.issubset(tables)

    def _insert_exclusion(conn: sqlite3.Connection) -> int:
        conn.execute(
            "INSERT INTO memory_exclusions "
            "(id, store_identity, session_key, incarnation, generation, reason, project_id, created_at) "
            "VALUES ('excl_1', 'store-1', 'websocket:home', NULL, NULL, 'home_session', NULL, '2026-12-13T00:00:00+00:00')"
        )
        row = conn.execute("SELECT COUNT(*) AS cnt FROM memory_exclusions").fetchone()
        return int(row["cnt"])

    assert await store.run_write(_insert_exclusion) == 1


async def test_folderless_project_shared_folder_projects_and_single_outcome_count(
    tmp_path: Path,
) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-main")
    await store.initialize()

    # Project with 0 folders
    acme = await store.create_project(name="Acme", purpose="No repo proposal", workspace_refs=[])
    assert acme.workspace_refs == []

    # Two independent projects sharing 1 folder
    shared_folder = "/Users/example/repos/kohaku"
    beacon = await store.create_project(
        name="Beacon", purpose="Client A", workspace_refs=[shared_folder]
    )
    internal = await store.create_project(
        name="Kohaku Core", purpose="Platform", workspace_refs=[shared_folder]
    )
    assert beacon.id != internal.id
    assert beacon.workspace_refs == [shared_folder]
    assert internal.workspace_refs == [shared_folder]

    # One Acme outcome with two linked sessions (Research + Drafting) must still count once
    proposal = await store.create_outcome(
        project_id=acme.id,
        objective="Complete Acme proposal",
        criteria="Quotes + budget + final draft",
    )
    research_asg = await store.link_session(
        origin=_origin("webui:acme-research"),
        project_id=acme.id,
        outcome_id=proposal.id,
        role="Research",
    )
    drafting_asg = await store.link_session(
        origin=_origin("webui:acme-drafting"),
        project_id=acme.id,
        outcome_id=proposal.id,
        role="Drafting",
    )

    outcomes = await store.list_outcomes(project_id=acme.id)
    assignments = await store.list_assignments(project_id=acme.id, outcome_id=proposal.id)
    assert len(outcomes) == 1
    assert outcomes[0].id == proposal.id
    assert {a.id for a in assignments} == {research_asg.id, drafting_asg.id}


async def test_cross_project_and_outcome_assignment_mismatch_rejected(tmp_path: Path) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-main")
    await store.initialize()

    proj_a = await store.create_project(name="Project A")
    proj_b = await store.create_project(name="Project B")
    out_a1 = await store.create_outcome(project_id=proj_a.id, objective="Outcome A1")
    out_a2 = await store.create_outcome(project_id=proj_a.id, objective="Outcome A2")

    # Cannot link Outcome from Project A to Assignment in Project B
    with pytest.raises(CrossProjectReferenceError):
        await store.link_session(
            origin=_origin("webui:b-worker"),
            project_id=proj_b.id,
            outcome_id=out_a1.id,
            role="worker",
        )

    asg_a1 = await store.link_session(
        origin=_origin("webui:a1-worker"),
        project_id=proj_a.id,
        outcome_id=out_a1.id,
        role="worker",
    )
    asg_a_general = await store.link_session(
        origin=_origin("webui:a-general"),
        project_id=proj_a.id,
        outcome_id=None,
        role="explorer",
    )

    # Cannot create work entry in Project B referencing Project A outcome or assignment
    with pytest.raises(CrossProjectReferenceError):
        await store.append_work_entry(
            project_id=proj_b.id,
            outcome_id=out_a1.id,
            kind="note",
            actor_kind="owner",
            actor_id="owner",
            payload=WorkEntryPayload(summary="Wrong project outcome"),
        )
    with pytest.raises(CrossProjectReferenceError):
        await store.append_work_entry(
            project_id=proj_b.id,
            assignment_id=asg_a1.id,
            kind="note",
            actor_kind="owner",
            actor_id="owner",
            payload=WorkEntryPayload(summary="Wrong project assignment"),
        )

    # Even within Project A, entry cannot set both outcome_id and assignment_id when they disagree
    with pytest.raises(CrossProjectReferenceError):
        await store.append_work_entry(
            project_id=proj_a.id,
            outcome_id=out_a2.id,
            assignment_id=asg_a1.id,
            kind="result",
            actor_kind="worker",
            actor_id="webui:a1-worker",
            payload=WorkEntryPayload(summary="Mismatched outcome within same project"),
        )
    with pytest.raises(CrossProjectReferenceError):
        await store.append_work_entry(
            project_id=proj_a.id,
            outcome_id=out_a1.id,
            assignment_id=asg_a_general.id,
            kind="result",
            actor_kind="worker",
            actor_id="webui:a-general",
            payload=WorkEntryPayload(summary="Project-only assignment cannot claim outcome"),
        )

    # Mismatched source_origin on payload is also rejected
    with pytest.raises(WorkStoreInvariantError):
        await store.append_work_entry(
            project_id=proj_a.id,
            outcome_id=out_a1.id,
            assignment_id=asg_a1.id,
            kind="result",
            actor_kind="worker",
            actor_id="webui:a1-worker",
            payload=WorkEntryPayload(
                summary="Forged origin",
                source_origin=_origin("webui:other-session"),
            ),
        )

    # Verify SQLite composite foreign keys also enforce these invariants at raw SQL layer
    with store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO assignments (
                    id, project_id, outcome_id, role, store_identity, session_key,
                    incarnation, generation, started_source_revision, ended_source_revision,
                    active, revision, started_at, ended_at
                ) VALUES (
                    'raw_asg', ?, ?, 'worker', 'store-alpha', 'webui:raw',
                    'inc-1', 0, 0, NULL, 1, 1, '2026-12-13T00:00:00+00:00', NULL
                )
                """,
                (proj_b.id, out_a1.id),
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO work_entries (
                    id, project_id, outcome_id, assignment_id, kind, actor_kind, actor_id,
                    operation_id, subject, prior_entry_id, revision, payload_json,
                    is_fixture, created_at
                ) VALUES (
                    'raw_ent', ?, ?, ?, 'note', 'owner', 'owner',
                    NULL, NULL, NULL, 1, '{"summary": "bad"}', 0, '2026-12-13T00:00:00+00:00'
                )
                """,
                (proj_a.id, out_a2.id, asg_a1.id),
            )


async def test_unique_active_assignment_and_retired_history_preserved(tmp_path: Path) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-main")
    await store.initialize()

    proj = await store.create_project(name="Kohaku")
    out_export = await store.create_outcome(project_id=proj.id, objective="CSV export")
    out_reconnect = await store.create_outcome(project_id=proj.id, objective="Mobile reconnect")

    session_origin = _origin("webui:worker-1", store_identity="store-alpha", incarnation="inc-1")
    first = await store.link_session(
        origin=session_origin,
        project_id=proj.id,
        outcome_id=out_export.id,
        role="developer",
        started_source_revision=2,
    )

    # Second active link for same (store_identity, session_key) fails without retiring
    with pytest.raises(ActiveAssignmentConflictError):
        await store.link_session(
            origin=session_origin,
            project_id=proj.id,
            outcome_id=out_reconnect.id,
            role="developer",
            started_source_revision=5,
        )

    # Same session_key under a different store_identity is allowed
    other_store_asg = await store.link_session(
        origin=_origin("webui:worker-1", store_identity="store-beta"),
        project_id=proj.id,
        outcome_id=out_reconnect.id,
        role="verifier",
    )
    assert other_store_asg.active is True

    # Atomically retire first assignment and create replacement active link (e.g. after /new)
    new_origin = _origin(
        "webui:worker-1", store_identity="store-alpha", incarnation="inc-1", generation=1
    )
    second = await store.link_session(
        origin=new_origin,
        project_id=proj.id,
        outcome_id=out_reconnect.id,
        role="developer",
        started_source_revision=0,
        retire_existing=True,
        ended_source_revision=8,
        expected_assignment_revision=first.revision,
    )

    active = await store.get_active_assignment_for_session("store-alpha", "webui:worker-1")
    assert active == second

    all_for_key = await store.list_assignments(project_id=proj.id, session_key="webui:worker-1")
    alpha_links = [a for a in all_for_key if a.origin.store_identity == "store-alpha"]
    assert len(alpha_links) == 2
    assert alpha_links[0].id == first.id
    assert alpha_links[0].active is False
    assert alpha_links[0].ended_source_revision == 8
    assert alpha_links[0].ended_at is not None
    assert alpha_links[1].id == second.id
    assert alpha_links[1].active is True


async def test_non_creating_link_existing_session(tmp_path: Path) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-main")
    await store.initialize()
    proj = await store.create_project(name="Acme")

    reader = _FakeSavedSourceReader(
        {
            "webui:existing": _FakeSavedMetadata(
                state=_FakeSourceState(
                    store_identity="store-alpha",
                    session_key="webui:existing",
                    incarnation="inc-9",
                    generation=2,
                    revision=14,
                )
            )
        }
    )

    with pytest.raises(RecordNotFoundError):
        await store.link_existing_session(
            source_reader=reader,
            session_key="webui:missing",
            project_id=proj.id,
            role="research",
        )

    asg = await store.link_existing_session(
        source_reader=reader,
        session_key="webui:existing",
        project_id=proj.id,
        role="research",
    )
    assert asg.started_source_revision == 14
    assert asg.origin == _origin(
        "webui:existing", store_identity="store-alpha", incarnation="inc-9", generation=2
    )
    assert reader.calls == ["webui:missing", "webui:existing"]


async def test_optimistic_revision_conflict_across_records_and_concurrent_writers(
    tmp_path: Path,
) -> None:
    writer_a = WorkStore.for_runtime(tmp_path, owner_store_id="owner-main")
    writer_b = WorkStore.for_runtime(tmp_path, owner_store_id="owner-main")
    await writer_a.initialize()
    await writer_b.initialize()

    proj = await writer_a.create_project(name="Acme")
    read_a = await writer_a.get_project(proj.id)
    read_b = await writer_b.get_project(proj.id)
    assert read_a is not None and read_b is not None

    results = await asyncio.gather(
        writer_a.update_project(proj.id, expected_revision=read_a.revision, purpose="Writer A"),
        writer_b.update_project(proj.id, expected_revision=read_b.revision, purpose="Writer B"),
        return_exceptions=True,
    )
    successes = [r for r in results if not isinstance(r, BaseException)]
    failures = [r for r in results if isinstance(r, BaseException)]
    assert len(successes) == 1
    assert len(failures) == 1
    assert isinstance(failures[0], RevisionConflictError)

    # Outcome optimistic conflict
    out = await writer_a.create_outcome(project_id=proj.id, objective="Initial")
    updated_out = await writer_a.update_outcome(
        out.id, expected_revision=out.revision, disposition="accepted"
    )
    assert updated_out.revision == 2
    with pytest.raises(RevisionConflictError):
        await writer_b.update_outcome(out.id, expected_revision=out.revision, held=True)

    # Assignment optimistic conflict
    asg = await writer_a.link_session(
        origin=_origin("webui:race"), project_id=proj.id, role="research"
    )
    retired = await writer_a.retire_assignment(
        asg.id, expected_revision=asg.revision, ended_source_revision=3
    )
    assert retired.revision == 2
    with pytest.raises(RevisionConflictError):
        await writer_b.retire_assignment(asg.id, expected_revision=asg.revision)

    # Question resolution optimistic conflict + immutability of notes/results
    question = await writer_a.append_work_entry(
        project_id=proj.id,
        kind="question",
        actor_kind="worker",
        actor_id="webui:drafting",
        subject="budget_ceiling",
        payload=WorkEntryPayload(
            summary="Which budget ceiling should the proposal use?",
            question_status="open",
        ),
    )
    decision = await writer_a.append_work_entry(
        project_id=proj.id,
        kind="decision",
        actor_kind="owner",
        actor_id="desktop-owner",
        subject="budget_ceiling",
        payload=WorkEntryPayload(summary="RM 25,000", rationale="Client ceiling"),
    )
    resolved = await writer_a.resolve_question(
        question.id,
        expected_revision=question.revision,
        question_status="resolved",
        resolved_by_entry_id=decision.id,
    )
    assert resolved.revision == 2
    assert resolved.payload.question_status == "resolved"
    assert resolved.payload.resolved_by_entry_id == decision.id
    with pytest.raises(RevisionConflictError):
        await writer_b.resolve_question(
            question.id,
            expected_revision=question.revision,
            question_status="resolved",
            resolved_by_entry_id=decision.id,
        )

    note = await writer_a.append_work_entry(
        project_id=proj.id,
        kind="note",
        actor_kind="owner",
        actor_id="desktop-owner",
        payload=WorkEntryPayload(summary="Immutable note"),
    )
    with pytest.raises(WorkStoreInvariantError):
        await writer_a.resolve_question(note.id, expected_revision=note.revision)


async def test_fixture_seeding_and_cleanup_round_trip(tmp_path: Path) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-main")
    await store.initialize()

    proj = await store.create_project(name="Acme")
    outcome = await store.create_outcome(project_id=proj.id, objective="Finish proposal")
    real_entry = await store.append_work_entry(
        project_id=proj.id,
        outcome_id=outcome.id,
        kind="note",
        actor_kind="owner",
        actor_id="desktop-owner",
        payload=WorkEntryPayload(summary="Real owner note"),
    )
    f1 = await store.seed_fixture_entry(
        project_id=proj.id,
        outcome_id=outcome.id,
        kind="result",
        payload=WorkEntryPayload(summary="Fixture quote 1"),
    )
    f2 = await store.seed_fixture_entry(
        project_id=proj.id,
        outcome_id=outcome.id,
        kind="question",
        prior_entry_id=f1.id,
        payload=WorkEntryPayload(
            summary="Fixture question?",
            question_status="open",
            external_wait=None,
        ),
    )
    await store.update_outcome(
        outcome.id,
        expected_revision=outcome.revision,
        next_entry_id=f2.id,
        next_action="Answer fixture question",
    )

    all_entries = await store.list_work_entries(project_id=proj.id, include_fixtures=True)
    non_fixture = await store.list_work_entries(project_id=proj.id, include_fixtures=False)
    assert [e.id for e in all_entries] == [real_entry.id, f1.id, f2.id]
    assert [e.id for e in non_fixture] == [real_entry.id]

    removed = await store.clear_fixtures()
    assert removed == 2

    reopened = WorkStore.for_runtime(tmp_path, owner_store_id="owner-main")
    remaining = await reopened.list_work_entries(project_id=proj.id, include_fixtures=True)
    assert [e.id for e in remaining] == [real_entry.id]
    refreshed_outcome = await reopened.get_outcome(outcome.id)
    assert refreshed_outcome is not None
    assert refreshed_outcome.next_entry_id is None


@pytest.mark.parametrize("version", [4, 6])
@pytest.mark.parametrize("status", [
    "pending_claim", "claimed", "queued", "authorized", "consumed", "held",
    "rejected", "unconfirmed", "withdrawn",
])
@pytest.mark.parametrize("receipt", ["absent", "matching", "malformed"])
async def test_v8_verifies_every_legacy_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: int, status: str, receipt: str,
) -> None:
    import json

    from kohaku.projects import store as schema
    from kohaku.projects.dispatcher import DispatchRequest
    from kohaku.projects.receipts import canonical_payload_digest, record_receipt_in_tx
    from kohaku.session.input_attempt import InputAttemptSource
    from kohaku.session.routed_queue import DestinationRoutedQueue, RoutedInputRecord
    from tests.projects.dispatch_support import backend, dispatcher, link, request, seed

    queue = DestinationRoutedQueue(backend(tmp_path))
    origin = await seed(queue.backend)
    with monkeypatch.context() as patch:
        patch.setattr(schema, "CURRENT_SCHEMA_VERSION", version)
        store = WorkStore(tmp_path / "work.db", owner_store_id=origin.store_identity)
        await link(store, origin)
        req = DispatchRequest.model_validate(dict(request(origin), operation_id="op"))
        digest = canonical_payload_digest(req)
        row = RoutedInputRecord(
            action_id="act", owner_id="owner", session_key=origin.session_key,
            source_origin=InputAttemptSource(**origin.model_dump()), mode="next_turn",
            instruction=req.instruction, payload_digest=digest, predecessor_turn_id="turn_4",
            status=status if status not in ("pending_claim", "claimed") else "queued",
        )
        evidence = None if receipt == "absent" else "{" if receipt == "malformed" else json.dumps({
            "receipt_id": row.receipt_id, "admitted_turn_id": None, "followup_id": None,
        })
        if receipt != "absent":
            with queue.backend.locked_session_files():
                queue._save([row])

        def legacy(c: sqlite3.Connection) -> None:
            c.execute("""INSERT INTO dispatch_attempts (
                action_id,operation_id,project_id,outcome_id,step_id,step_revision,
                assignment_id,assignment_revision,mode,actor_kind,actor_id,
                source_store_identity,source_session_key,source_incarnation,source_generation,
                predecessor_turn_id,target_run_id,target_turn_id,payload_digest,instruction,
                required_inputs_json,status,destination_receipt_json,created_at,updated_at)
                VALUES ('act','op','p','o','draft',1,'a',1,'next_turn','owner','owner',
                ?,?,?,?,'turn_4','run','turn',?,?,'{"budget_ceiling":1}',?,?, 'before','before')""",
                (origin.store_identity, origin.session_key, origin.incarnation, origin.generation,
                 digest, req.instruction, status, evidence))
            record_receipt_in_tx(
                c, operation_id="op", operation_kind="projects.dispatch.confirm", actor_kind="owner",
                actor_id="owner", project_id="p", origin=origin, payload_digest=digest,
                result=dict(action_id="act", destination_label="Drafting", overlap_warning=None,
                            manual=False, locality=None),
            )

        await store.run_write(legacy)
    reopened = WorkStore(store.db_path, owner_store_id=origin.store_identity)
    assert await reopened.initialize() == CURRENT_SCHEMA_VERSION
    bootstrap = await reopened.run_read(lambda c: c.execute("SELECT * FROM dispatch_attempts").fetchone())
    assert bootstrap["receipt_check"] == "pending"
    assert bootstrap["authorization_possible"] == (0 if status == "pending_claim" and receipt == "absent" else 1)
    assert bootstrap["claim_state"] == ("released" if status in ("withdrawn", "rejected") else "active")
    service = dispatcher(reopened, queue, "next_turn")
    (view,) = await service.reconcile_all_pending()
    saved = await reopened.run_read(lambda c: dict(c.execute("SELECT * FROM dispatch_attempts").fetchone()))
    quarantined = receipt == "malformed" or (receipt == "matching" and status == "pending_claim") or (
        receipt == "absent" and status in ("queued", "authorized", "consumed", "held", "unconfirmed")
    )
    assert saved["receipt_check"] == ("quarantined" if quarantined else "verified")
    assert saved["status"] in ("pending_claim", "claimed", "held", "withdrawn", "rejected")
    if quarantined and saved["claim_state"] == "active":
        assert (view["status"], view["hold_reason"]) == ("unconfirmed", "receipt_mismatch")
    if not quarantined:
        assert saved["destination_receipt_json"] is None
    if status in ("withdrawn", "rejected"):
        assert saved["claim_state"] == "released"
    await service.reconcile_all_pending()
    assert await reopened.run_read(lambda c: dict(c.execute("SELECT * FROM dispatch_attempts").fetchone())) == saved
    # The original CHECK remains; new delivery-status writes are refused by guards.
    with pytest.raises(sqlite3.IntegrityError, match="claim phase"):
        await reopened.run_write(lambda c: c.execute("UPDATE dispatch_attempts SET status='consumed'").rowcount)
    ddl = await reopened.run_read(lambda c: str(c.execute(
        "SELECT sql FROM sqlite_master WHERE name='dispatch_attempts'"
    ).fetchone()[0]))
    assert "'consumed'" in ddl
    launch_ddl = await reopened.run_read(lambda c: str(c.execute(
        "SELECT sql FROM sqlite_master WHERE name='launch_hold_new_delivery'"
    ).fetchone()[0]))
    assert "'abandoned'" in launch_ddl and "claim_state='active'" in launch_ddl


async def test_v8_partial_claim_index_preserves_historical_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kohaku.projects import store as schema

    with monkeypatch.context() as patch:
        patch.setattr(schema, "CURRENT_SCHEMA_VERSION", 6)
        store = WorkStore(tmp_path / "work.db", owner_store_id="store-alpha")
        await store.create_project(name="Project", project_id="p")
        await store.link_session(origin=_origin(), project_id="p", role="Drafting", assignment_id="a")

        def insert(c: sqlite3.Connection) -> None:
            for n, phase in enumerate(("withdrawn", "rejected", "withdrawn", "consumed")):
                c.execute("""INSERT INTO dispatch_attempts (
                    action_id,operation_id,project_id,step_id,step_revision,assignment_id,
                    assignment_revision,mode,actor_kind,actor_id,source_store_identity,
                    source_session_key,source_incarnation,source_generation,payload_digest,
                    instruction,status,created_at,updated_at)
                    VALUES (?,?,'p','same',1,'a',1,'start','owner','owner','store-alpha',
                    'webui:chat-1','inc-1',0,'d','instruction',?,'before','before')""",
                    (f"act{n}", f"op{n}", phase))
        await store.run_write(insert)
    reopened = WorkStore(store.db_path, owner_store_id="store-alpha")
    assert await reopened.initialize() == CURRENT_SCHEMA_VERSION
    assert await reopened.run_read(lambda c: [tuple(r) for r in c.execute(
        "SELECT claim_state,count(*) FROM dispatch_attempts GROUP BY claim_state ORDER BY claim_state"
    )]) == [("active", 1), ("released", 3)]

    def upsert(c: sqlite3.Connection) -> None:
        columns = [str(r[1]) for r in c.execute("PRAGMA table_info(dispatch_attempts)")]
        values = dict(c.execute("SELECT * FROM dispatch_attempts WHERE action_id='act3'").fetchone())
        values.update(action_id="new", operation_id="new", status="claimed")
        sql = (f"INSERT INTO dispatch_attempts ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)}) "
               "ON CONFLICT(project_id,step_id,step_revision) WHERE claim_state = 'active' DO NOTHING")
        assert c.execute(sql, [values[k] for k in columns]).rowcount == 0
        c.execute("UPDATE dispatch_attempts SET claim_state='released' WHERE action_id='act3'")
        assert c.execute(sql, [values[k] for k in columns]).rowcount == 1
        values.update(action_id="guard", operation_id="guard", step_id="guard", status="authorized")
        with pytest.raises(sqlite3.IntegrityError, match="claim phase"):
            c.execute(sql, [values[k] for k in columns])
        values.update(action_id="operation-conflict", operation_id="new", step_id="other", status="claimed")
        with pytest.raises(sqlite3.IntegrityError, match="operation_id"):
            c.execute(sql, [values[k] for k in columns])
    await reopened.run_write(upsert)
