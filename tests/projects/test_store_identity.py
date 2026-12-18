"""Orphan recovery never splits store identity or restores once-linked global memory."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from loguru import logger

from kohaku.projects.memory_guard import ProjectMemoryGuard
from kohaku.projects.store import WorkStore, memory_exclusion_markers_path, work_db_path
from kohaku.projects.store_identity import (
    ORPHAN_STORES_NOTICE,
    OrphanMemoryExclusions,
    adopt_orphan_store,
    prepare_gateway_store_identity,
)
from kohaku.session.canonical_event_index import read_canonical_events_by_ids
from kohaku.session.manager import JsonlSessionStore
from kohaku.session.store_identity import (
    derived_sessions_store_identity,
    sessions_store_identity,
    store_identity_path,
)
from tests.projects.dispatch_support import KEY, backend, link, seed


def _session(sessions: Path, key: str) -> None:
    sessions.mkdir(exist_ok=True)
    (sessions / f"{JsonlSessionStore.storage_key(key)}.jsonl").write_text("{}\n")


def _db(root: Path, identity: str, keys: list[str]) -> Path:
    path = work_db_path(root, identity)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE assignments (session_key TEXT)")
        conn.executemany("INSERT INTO assignments VALUES (?)", [(key,) for key in keys])
    return path


def _markers(db: Path, keys: list[str]) -> None:
    memory_exclusion_markers_path(db).write_text(json.dumps({"version": 1, "session_keys": keys}))


@pytest.mark.parametrize("existing_derived", [False, True])
def test_exactly_one_candidate_adopted(tmp_path: Path, existing_derived: bool) -> None:
    sessions = tmp_path / "sessions"
    _session(sessions, KEY)
    if existing_derived:
        sessions_store_identity(sessions)
    db = _db(tmp_path, "old-owner", [KEY])
    before = db.read_bytes()
    _db(tmp_path, "unrelated", ["cli:elsewhere"])
    assert adopt_orphan_store(sessions, tmp_path) is None
    assert sessions_store_identity(sessions) == "old-owner"
    assert json.loads(store_identity_path(sessions).read_bytes())["source"] == "adopted"
    assert db.read_bytes() == before


def test_zero_candidates_keeps_legacy_hash(tmp_path: Path) -> None:
    sessions = tmp_path / "sessions"
    _session(sessions, KEY)
    _db(tmp_path, "unrelated", ["cli:elsewhere"])
    assert adopt_orphan_store(sessions, tmp_path) is None
    assert sessions_store_identity(sessions) == derived_sessions_store_identity(sessions)
    assert json.loads(store_identity_path(sessions).read_bytes())["source"] == "derived"


def test_stray_projects_entries_do_not_block_adoption_or_memory(tmp_path: Path) -> None:
    sessions = tmp_path / "sessions"
    _session(sessions, KEY)
    _db(tmp_path, "old-owner", [KEY])
    (tmp_path / "projects" / ".DS_Store").write_bytes(b"\x00\x00")
    (tmp_path / "projects" / "notes.txt").write_text("stray")
    (tmp_path / "projects" / ".hidden-dir").mkdir()
    assert adopt_orphan_store(sessions, tmp_path) is None
    assert sessions_store_identity(sessions) == "old-owner"
    guard = OrphanMemoryExclusions(tmp_path, "old-owner")
    assert guard.is_session_memory_eligible("cli:ordinary")


def test_multiple_candidates_notice_and_all_orphan_exclusions(tmp_path: Path) -> None:
    sessions = tmp_path / "sessions"
    for key in (KEY, "cli:marker-only", "cli:db-only", "cli:ordinary"):
        _session(sessions, key)
    first = _db(tmp_path, "old-first", [KEY])
    _markers(first, [KEY, "cli:marker-only"])
    second = _db(tmp_path, "old-second", [KEY, "cli:db-only"])
    _markers(second, [KEY, "cli:db-only"])
    third = _db(tmp_path, "old-without-markers", ["cli:db-only"])
    before = {path: path.read_bytes() for path in (first, second, third)}
    messages: list[str] = []
    sink = logger.add(lambda message: messages.append(str(message)))
    try:
        assert adopt_orphan_store(sessions, tmp_path) == ORPHAN_STORES_NOTICE
    finally:
        logger.remove(sink)
    identity = sessions_store_identity(sessions)
    assert identity == derived_sessions_store_identity(sessions)
    assert any("ambiguous" in message for message in messages)
    guard = ProjectMemoryGuard(
        None, markers_path=memory_exclusion_markers_path(work_db_path(tmp_path, identity)),
        orphan_exclusions=OrphanMemoryExclusions(tmp_path, identity),
        home_session_key_provider=lambda: "websocket:home",
    )
    for key in (KEY, "cli:marker-only", "cli:db-only"):
        assert not guard.is_session_memory_eligible(key)
    assert guard.is_session_memory_eligible("cli:ordinary")
    # Home feeds shared memory like an ordinary chat unless it is excluded explicitly.
    assert guard.is_session_memory_eligible("websocket:home")
    assert all(path.read_bytes() == raw for path, raw in before.items())


@pytest.mark.parametrize("orphan_kind", ["marker-only", "no-matching-assignments"])
def test_orphans_honoured_even_without_adoption_candidates(tmp_path: Path, orphan_kind: str) -> None:
    sessions = tmp_path / "sessions"
    _session(sessions, KEY)
    db = work_db_path(tmp_path, "old-owner")
    db.parent.mkdir(parents=True)
    if orphan_kind == "no-matching-assignments":
        _db(tmp_path, "old-owner", ["cli:unrelated"])
    _markers(db, [KEY])
    assert adopt_orphan_store(sessions, tmp_path) is None
    identity = sessions_store_identity(sessions)
    assert identity == derived_sessions_store_identity(sessions)
    guard = OrphanMemoryExclusions(tmp_path, identity)
    assert not guard.is_session_memory_eligible(KEY)
    assert guard.is_session_memory_eligible("cli:ordinary")


@pytest.mark.parametrize("source", ["derived", "adopted"])
def test_referenced_derived_and_adopted_records_never_replaced(tmp_path: Path, source: str) -> None:
    sessions = tmp_path / "sessions"
    _session(sessions, KEY)
    identity = sessions_store_identity(sessions)
    path = store_identity_path(sessions)
    path.write_text(json.dumps({"version": 1, "store_identity": identity, "source": source}))
    if source == "derived":
        _db(tmp_path, identity, ["cli:not-in-this-folder"])
    _db(tmp_path, "old-candidate", [KEY])
    before = path.read_bytes()
    assert adopt_orphan_store(sessions, tmp_path) is None
    assert path.read_bytes() == before
    assert not OrphanMemoryExclusions(tmp_path, identity).is_session_memory_eligible(KEY)


@pytest.mark.parametrize("failure", ["corrupt-marker", "corrupt-db", "marker-symlink", "db-symlink"])
def test_unreadable_orphan_fails_closed_until_repaired(tmp_path: Path, failure: str) -> None:
    sessions = tmp_path / "sessions"
    _session(sessions, KEY)
    _session(sessions, "cli:ordinary")
    identity = sessions_store_identity(sessions)
    db = _db(tmp_path, "orphan", [KEY])
    markers = memory_exclusion_markers_path(db)
    if failure == "corrupt-marker":
        markers.write_text("bad json")
    elif failure == "corrupt-db":
        db.write_bytes(b"not sqlite")
    elif failure == "marker-symlink":
        markers.symlink_to(tmp_path / "missing-marker")
    else:
        db.unlink()
        db.symlink_to(tmp_path / "missing-db")
    guard = ProjectMemoryGuard(
        None, markers_path=memory_exclusion_markers_path(work_db_path(tmp_path, identity)),
        orphan_exclusions=OrphanMemoryExclusions(tmp_path, identity),
    )
    assert not guard.is_session_memory_eligible(KEY)
    assert not guard.is_session_memory_eligible("cli:ordinary")
    if markers.is_symlink():
        markers.unlink()
    if db.is_symlink():
        db.unlink()
    _markers(db, [KEY])
    assert not guard.is_session_memory_eligible(KEY)
    assert guard.is_session_memory_eligible("cli:ordinary")


def test_unreadable_candidate_prevents_unproven_unique_adoption(tmp_path: Path) -> None:
    sessions = tmp_path / "sessions"
    _session(sessions, KEY)
    _db(tmp_path, "readable", [KEY])
    bad = _db(tmp_path, "unreadable", [KEY])
    bad.write_bytes(b"corrupt sqlite")
    assert adopt_orphan_store(sessions, tmp_path) == ORPHAN_STORES_NOTICE
    assert sessions_store_identity(sessions) == derived_sessions_store_identity(sessions)


async def test_move_keeps_work_store_markers_source_preferences_and_index(tmp_path: Path) -> None:
    destination = backend(tmp_path)
    origin = await seed(destination)
    identity = sessions_store_identity(destination.sessions_dir)
    store = WorkStore.for_runtime(tmp_path, owner_store_id=identity)
    await link(store, origin)
    prefs = destination.source.update_next_turn_preferences(KEY, {"model_preset": "next"})
    assert prefs is not None and prefs.store_identity == identity
    snapshot = destination.source.load_source_snapshot(KEY)
    event_id = snapshot.events[0]["_event_id"]
    assert read_canonical_events_by_ids(
        destination, KEY, [event_id], expected_source=snapshot.state,
    )[event_id] == snapshot.events[0]
    db_path, markers_path = store.db_path, store.memory_markers_path
    original_bytes = destination.get_session_path(KEY).read_bytes()
    moved = destination.sessions_dir.rename(destination.sessions_dir.with_name("moved-folder"))
    destination.sessions_dir = moved
    # A fresh SourceSessionStore, preference reader and event index all use the persisted id.
    moved_snapshot = destination.source.load_source_snapshot(KEY)
    assert moved_snapshot.state.store_identity == identity == origin.store_identity
    assert destination.source.read_next_turn_preferences(KEY) == prefs
    assert read_canonical_events_by_ids(
        destination, KEY, [event_id], expected_source=snapshot.state,
    )[event_id] == snapshot.events[0]
    reopened = WorkStore.for_runtime(tmp_path, owner_store_id=sessions_store_identity(moved))
    assert reopened.db_path == db_path and reopened.memory_markers_path == markers_path
    assert not ProjectMemoryGuard(reopened).is_session_memory_eligible(KEY)
    assert not ProjectMemoryGuard(None, markers_path=markers_path).is_session_memory_eligible(KEY)
    assert destination.get_session_path(KEY).read_bytes() == original_bytes


@pytest.mark.parametrize("witness", ["marker", "claim"])
def test_gateway_preflight_witness_finds_namespace(tmp_path: Path, witness: str) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    root = tmp_path / "sessions"
    root.mkdir()
    sessions = root / ("a" * 32)
    _session(sessions, KEY)
    if witness == "marker":
        marker = workspace / ".nanobot" / "workspace-id"
        marker.parent.mkdir()
        marker.write_text(sessions.name)
    else:
        (sessions / ".workspace").write_text(str(workspace))
    _db(tmp_path, "old-owner", [KEY])
    assert prepare_gateway_store_identity(workspace, root, tmp_path) is None
    assert sessions_store_identity(sessions) == "old-owner"
