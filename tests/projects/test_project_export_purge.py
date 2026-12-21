"""Owner archive and purge, including retained tombstones and filesystem recovery."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from kohaku.bus.queue import MessageBus
from kohaku.projects.export import ProjectExportTooLargeError, export_project
from kohaku.projects.invalidation import ProjectsInvalidationCoordinator
from kohaku.projects.models import SourceOrigin, WorkEntryPayload
from kohaku.projects.mutations import (
    ForbiddenMutationError,
    ProjectsMutationError,
    ProjectsMutationService,
)
from kohaku.projects.receipts import OperationPayloadConflictError
from kohaku.projects.shared_artifacts import SharedArtifactIntegrityError, SharedArtifactStore
from kohaku.projects.store import RevisionConflictError, WorkStore


async def _seed(tmp_path: Path) -> tuple[WorkStore, SharedArtifactStore, Path]:
    store = WorkStore(tmp_path / 'work.db', owner_store_id='store')
    await store.create_project(name='Exact Name', project_id='p', workspace_refs=[str(tmp_path)])
    await store.create_project(name='Other', project_id='other')
    await store.create_outcome(project_id='p', objective='Goal', outcome_id='o')
    origin = SourceOrigin(store_identity='store', session_key='websocket:worker', incarnation='inc', generation=0)
    await store.link_session(project_id='p', outcome_id='o', assignment_id='a', role='worker', origin=origin)
    await store.append_work_entry(project_id='p', kind='note', actor_kind='owner', actor_id='owner',
                                  payload=WorkEntryPayload(summary='Archive me'), entry_id='e1')
    await store.append_work_entry(project_id='p', kind='note', actor_kind='owner', actor_id='owner',
                                  payload=WorkEntryPayload(summary='Followup'), entry_id='e2', prior_entry_id='e1')
    source = tmp_path / 'source.txt'
    source.write_text('snapshot content')
    artifacts = SharedArtifactStore(store)
    artifact = await artifacts.share_snapshot(
        project_id='p', target_assignment_id='a', source_origin=origin, target_origin=origin,
        source_path=source, shared_by_actor_id='owner', allowed_source_roots=[tmp_path],
    )

    def seed(conn: sqlite3.Connection) -> None:
        conn.execute("UPDATE assignments SET active=0, ended_at=started_at WHERE id='a'")
        conn.execute("""INSERT INTO memory_exclusions
            (id,store_identity,session_key,incarnation,generation,reason,project_id,created_at)
            VALUES ('x','store','websocket:worker','inc',0,'project_link','p','now')""")
        conn.execute("""INSERT INTO creation_previews
            (id,project_id,project_revision,kind,digest,preview,state,created_at)
            VALUES ('preview','p',1,'session','digest','{}','discarded',1)""")
        conn.execute("""INSERT INTO launch_reservations
            (identity,principal,installation,request_id,payload_digest,confirmed_json,project_id,
             outcome_id,role,state,created_at,updated_at)
            VALUES ('launch','owner','desktop','request','digest','{}','p','o','worker','abandoned','now','now')""")
        conn.execute("""INSERT INTO dispatch_attempts
            (action_id,operation_id,project_id,outcome_id,step_id,step_revision,assignment_id,
             assignment_revision,mode,actor_kind,actor_id,source_store_identity,source_session_key,
             source_incarnation,source_generation,payload_digest,instruction,status,claim_state,created_at,updated_at)
            VALUES ('action','dispatch-op','p','o','step',1,'a',1,'start','owner','owner',
                    'store','websocket:worker','inc',0,'digest','Work','withdrawn','released','now','now')""")
        for pid in ('p', 'other'):
            conn.execute("""INSERT INTO delivered_presentations
                (id,store_identity,session_key,incarnation,generation,message_id,audience,card_kind,items_json,created_at)
                VALUES (?,'store','websocket:home','home-inc',0,?,'owner','project',?,'now')""",
                (f'card-{pid}', f'msg-{pid}', json.dumps([
                    {'ordinal': 1, 'item_type': 'project', 'item_id': pid, 'label': pid},
                ])))
    await store.run_write(seed)
    # An ordinary receipt must survive along with the purge's own receipt.
    await ProjectsMutationService(store).create_project(operation_id='create-receipt', name='Receipt project')
    await store.run_write(lambda c: c.execute(
        "UPDATE operation_receipts SET project_id='p' WHERE operation_id='create-receipt'",
    ).rowcount)
    return store, artifacts, Path(artifact.snapshot_path)


async def test_export_content_all_tables_json_and_no_blobs(tmp_path: Path) -> None:
    store, _artifacts, snapshot = await _seed(tmp_path)
    body = json.loads(await export_project(store, 'p'))
    assert body['format'] == 'kohaku.project-export' and body['version'] == 1
    assert body['exported_at']
    tables = body['tables']
    populated_tables = {'projects', 'outcomes', 'assignments', 'work_entries', 'shared_artifacts',
                           'delivered_presentations', 'dispatch_attempts', 'launch_reservations',
                           'creation_previews', 'memory_exclusions', 'operation_receipts'}
    assert set(tables) == populated_tables | {'work_proposals'}
    assert all(tables[name] for name in populated_tables)
    assert not tables['work_proposals']
    assert tables['projects'][0]['workspace_refs'] == [str(tmp_path)]
    assert tables['work_entries'][0]['payload']['summary'] == 'Archive me'
    assert tables['launch_reservations'][0]['confirmed'] == {}
    assert tables['creation_previews'][0]['preview'] == {}
    assert [r['id'] for r in tables['delivered_presentations']] == ['card-p']
    assert tables['shared_artifacts'][0]['snapshot_path'] == str(snapshot)
    def mixed(conn: sqlite3.Connection) -> None:
        conn.execute("UPDATE delivered_presentations SET items_json=? WHERE id='card-p'", (json.dumps([
            {'ordinal': 1, 'item_type': 'project', 'item_id': 'p', 'label': 'Mine'},
            {'ordinal': 2, 'item_type': 'project', 'item_id': 'other', 'label': 'Private other label'},
        ]),))
    await store.run_write(mixed)
    assert b'Private other label' not in await export_project(store, 'p')

    assert b'snapshot content' not in await export_project(store, 'p')
    columns = await store.run_read(lambda c: [str(col[1]) for row in c.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ) for col in c.execute(f'PRAGMA table_info("{row[0]}")')])
    assert not any(word in column.lower() for column in columns for word in ('token', 'credential', 'secret', 'password'))


async def test_export_serialized_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kohaku.projects import export

    store, _, _ = await _seed(tmp_path)
    monkeypatch.setattr(export, 'MAX_EXPORT_BYTES', 100)
    with pytest.raises(ProjectExportTooLargeError):
        await export_project(store, 'p')


@pytest.mark.parametrize(('change', 'key'), [
    ("UPDATE assignments SET active=1,ended_at=NULL WHERE id='a'", 'active_assignments'),
    ("UPDATE dispatch_attempts SET claim_state='active' WHERE action_id='action'", 'active_dispatch_claims'),
    ("UPDATE dispatch_attempts SET status='held' WHERE action_id='action'", 'queued_or_held_rows'),
    ("UPDATE dispatch_attempts SET destination_receipt_json='{\"status\":\"queued\"}' WHERE action_id='action'", 'queued_or_held_rows'),
    ("UPDATE launch_reservations SET state='reserved' WHERE identity='launch'", 'incomplete_launch_reservations'),
])
async def test_purge_refuses_each_busy_condition(tmp_path: Path, change: str, key: str) -> None:
    store, artifacts, snapshot = await _seed(tmp_path)
    await store.run_write(lambda c: c.execute(change).rowcount)
    with pytest.raises(ProjectsMutationError) as caught:
        await ProjectsMutationService(store, shared_artifacts=artifacts).purge_project(
            operation_id='purge', project_id='p', confirm_name='Exact Name')
    assert caught.value.error_code == 'project_busy' and caught.value.status_code == 409
    assert caught.value.details[key] == 1
    assert await store.get_project('p') is not None and snapshot.exists()


async def test_purge_owner_name_revision_guards(tmp_path: Path) -> None:
    store, artifacts, _ = await _seed(tmp_path)
    service = ProjectsMutationService(store, shared_artifacts=artifacts)
    with pytest.raises(ForbiddenMutationError):
        await service.purge_project(operation_id='purge', project_id='p', confirm_name='Exact Name', owner_authorized=False)
    for name in ('exact name', 'Exact Name ', ''):
        with pytest.raises(ProjectsMutationError) as caught:
            await service.purge_project(operation_id='purge', project_id='p', confirm_name=name)
        assert caught.value.error_code == 'confirmation_mismatch'
    with pytest.raises(RevisionConflictError):
        await service.purge_project(operation_id='purge', project_id='p', confirm_name='Exact Name', expected_revision=99)


async def test_purge_all_rows_files_tombstones_replay_and_invalidation(tmp_path: Path) -> None:
    store, artifacts, snapshot = await _seed(tmp_path)
    invalidator = ProjectsInvalidationCoordinator(bus=MessageBus(), work_store=store)
    reasons: list[str] = []
    invalidator.set_emitter(lambda reason, _ids: reasons.append(reason))
    invalidator.start()
    service = ProjectsMutationService(store, shared_artifacts=artifacts, invalidation_coordinator=invalidator)
    try:
        result = await service.purge_project(operation_id='purge', project_id='p', confirm_name='Exact Name', expected_revision=1)
        assert result['purged'] and not result['replayed']
        assert not snapshot.exists()
        assert await store.get_project('p') is None
        assert await store.get_project('other') is not None
        for table in ('outcomes', 'assignments', 'work_entries', 'shared_artifacts', 'dispatch_attempts', 'launch_reservations', 'creation_previews'):
            assert await store.run_read(lambda c: c.execute(f'SELECT count(*) FROM {table} WHERE project_id=\'p\'').fetchone()[0]) == 0
        assert await store.run_read(lambda c: c.execute("SELECT count(*) FROM memory_exclusions WHERE project_id='p'").fetchone()[0]) == 2
        assert await store.run_read(lambda c: c.execute("SELECT count(*) FROM operation_receipts WHERE project_id='p'").fetchone()[0]) == 2
        assert await store.run_read(lambda c: [r[0] for r in c.execute('SELECT id FROM delivered_presentations')]) == ['card-other']
        assert await store.run_read(lambda c: c.execute('PRAGMA foreign_key_check').fetchall()) == []
        assert 'websocket:worker' in store.memory_markers_path.read_text()
        replay = await service.purge_project(operation_id='purge', project_id='p', confirm_name='Exact Name', expected_revision=1)
        assert replay == {**result, 'replayed': True}
        with pytest.raises(OperationPayloadConflictError):
            await service.purge_project(operation_id='purge', project_id='p', confirm_name='Other', expected_revision=1)
        with pytest.raises(OperationPayloadConflictError):
            await service.purge_project(operation_id='purge', project_id='other', confirm_name='Exact Name', expected_revision=1)
        # Flush the existing debounced invalidator without a polling loop.
        await invalidator.flush_now()
        assert reasons
    finally:
        invalidator.close()


async def test_purge_cleanup_retry_and_symlink_target_untouched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, artifacts, snapshot = await _seed(tmp_path)
    service = ProjectsMutationService(store, shared_artifacts=artifacts)
    original = artifacts.delete_project_snapshots

    async def fail(_paths: object) -> None:
        raise OSError('temporary cleanup failure')

    monkeypatch.setattr(artifacts, 'delete_project_snapshots', fail)
    with pytest.raises(OSError):
        await service.purge_project(operation_id='purge', project_id='p', confirm_name='Exact Name')
    assert await store.get_project('p') is None and snapshot.exists()
    snapshot.unlink()
    target = tmp_path / 'unrelated.txt'
    target.write_text('keep me')
    snapshot.symlink_to(target)
    monkeypatch.setattr(artifacts, 'delete_project_snapshots', original)
    assert (await service.purge_project(operation_id='purge', project_id='p', confirm_name='Exact Name'))['replayed']
    assert target.read_text() == 'keep me' and not snapshot.is_symlink()
    with pytest.raises(SharedArtifactIntegrityError):
        await artifacts.delete_project_snapshots([str(target)])


async def test_purge_legacy_link_creates_session_tombstone(tmp_path: Path) -> None:
    from kohaku.projects.memory_guard import ProjectMemoryGuard

    store, artifacts, _ = await _seed(tmp_path)
    await store.run_write(lambda c: c.execute('DELETE FROM memory_exclusions').rowcount)
    await ProjectsMutationService(store, shared_artifacts=artifacts).purge_project(
        operation_id='purge', project_id='p', confirm_name='Exact Name')
    guard = ProjectMemoryGuard(store, store_identity='store')
    assert not guard.is_session_memory_eligible('websocket:worker')
    # A later reset must not turn project-linked history into global memory.
    assert not guard.is_session_memory_eligible('websocket:worker', incarnation='later', generation=2)


async def test_purge_v8_migration_keeps_original_receipt_scope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kohaku.projects import store as schema

    with monkeypatch.context() as patch:
        patch.setattr(schema, 'CURRENT_SCHEMA_VERSION', 8)
        store = WorkStore(tmp_path / 'work.db', owner_store_id='store')
        service = ProjectsMutationService(store)
        created = await service.create_project(operation_id='create', name='Migrated')
        project_id = created['project']['id']
        await store.run_write(lambda c: c.execute("""INSERT INTO memory_exclusions
            (id,store_identity,session_key,reason,project_id,created_at)
            VALUES ('x','store','websocket:old','project_linked',?,'now')""", (project_id,)).rowcount)
    store = WorkStore(store.db_path, owner_store_id='store')
    assert await store.initialize() == schema.CURRENT_SCHEMA_VERSION
    service = ProjectsMutationService(store)
    await service.purge_project(operation_id='purge', project_id=project_id, confirm_name='Migrated')
    assert (await service.create_project(operation_id='create', name='Migrated'))['replayed']
    assert await store.run_read(lambda c: c.execute('PRAGMA foreign_key_check').fetchall()) == []
    assert await store.run_read(lambda c: c.execute("SELECT project_id FROM memory_exclusions WHERE id='x'").fetchone()[0]) == project_id


async def test_purge_refuses_queued_destination_with_released_source_claim(tmp_path: Path) -> None:
    from kohaku.session.routed_queue import DestinationRoutedQueue
    from tests.projects.dispatch_support import backend, dispatcher, link, request, seed

    queue = DestinationRoutedQueue(backend(tmp_path))
    origin = await seed(queue.backend)
    store = WorkStore(tmp_path / 'work.db', owner_store_id=origin.store_identity)
    await link(store, origin)
    dispatch = dispatcher(store, queue, 'next_turn')
    await dispatch.confirm_dispatch(operation_id='dispatch', **request(origin))

    def release_source(conn: sqlite3.Connection) -> None:
        conn.execute("UPDATE assignments SET active=0, ended_at=started_at WHERE id='a'")
        conn.execute("UPDATE dispatch_attempts SET claim_state='released',status='withdrawn'")
    await store.run_write(release_source)
    with pytest.raises(ProjectsMutationError) as caught:
        await ProjectsMutationService(store, dispatcher=dispatch).purge_project(
            operation_id='purge', project_id='p', confirm_name='Project')
    assert caught.value.details['active_dispatch_claims'] == 0
    assert caught.value.details['queued_or_held_rows'] == 1
    assert await store.get_project('p') is not None
