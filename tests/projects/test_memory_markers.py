"""Memory exclusion markers keep isolation working without a readable work store."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kohaku.config.schema import Config
from kohaku.projects import store as store_module
from kohaku.projects.memory_guard import ProjectMemoryGuard
from kohaku.projects.store import (
    WorkStore,
    memory_exclusion_markers_path,
    read_memory_exclusion_markers,
)
from kohaku.webui.settings_api import runtime_capabilities


def _store(tmp_path: Path) -> WorkStore:
    return WorkStore.for_runtime(tmp_path, owner_store_id="owner-markers")


async def test_initialize_creates_empty_marker_file(tmp_path: Path) -> None:
    store = _store(tmp_path)
    await store.initialize()
    assert store.memory_markers_path == memory_exclusion_markers_path(store.db_path)
    assert read_memory_exclusion_markers(store.memory_markers_path) == frozenset()


async def test_link_records_marker_before_commit(tmp_path: Path) -> None:
    store = _store(tmp_path)
    await store.initialize()
    guard = ProjectMemoryGuard(store)
    await guard.mark_session_excluded(session_key="websocket:acme", reason="project_linked")
    assert read_memory_exclusion_markers(store.memory_markers_path) == {"websocket:acme"}


async def test_marker_write_failure_rolls_back_the_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _store(tmp_path)
    await store.initialize()

    def _fail(_path: Path, _keys: frozenset[str]) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(store_module, "_write_memory_exclusion_markers", _fail)
    with pytest.raises(OSError):
        await ProjectMemoryGuard(store).mark_session_excluded(
            session_key="websocket:acme", reason="project_linked"
        )
    rows = await store.run_read(
        lambda conn: conn.execute("SELECT session_key FROM memory_exclusions").fetchall()
    )
    assert rows == []


async def test_corrupt_marker_file_is_rebuilt_from_the_database(tmp_path: Path) -> None:
    store = _store(tmp_path)
    await store.initialize()
    guard = ProjectMemoryGuard(store)
    await guard.mark_session_excluded(session_key="websocket:acme", reason="project_linked")
    store.memory_markers_path.write_text("garbage")
    fresh = WorkStore(store.db_path, owner_store_id="owner-markers")
    await ProjectMemoryGuard(fresh).mark_session_excluded(
        session_key="websocket:beacon", reason="project_linked"
    )
    assert read_memory_exclusion_markers(store.memory_markers_path) == {
        "websocket:acme",
        "websocket:beacon",
    }


def test_guard_without_store_uses_markers(tmp_path: Path) -> None:
    markers = tmp_path / "projects" / "owner" / "memory-excluded-sessions.json"
    guard = ProjectMemoryGuard(None, markers_path=markers)
    # Never used Projects: no markers and no database, so memory stays on.
    assert guard.is_session_memory_eligible("cli:ordinary") is True

    markers.parent.mkdir(parents=True)
    (markers.parent / "work.db").write_bytes(b"")
    # A database from before marker files cannot be verified.
    assert guard.is_session_memory_eligible("cli:ordinary") is False

    markers.write_text(json.dumps({"version": 1, "session_keys": ["websocket:acme"]}))
    assert guard.is_session_memory_eligible("websocket:acme") is False
    assert guard.is_session_memory_eligible("cli:ordinary") is True

    markers.write_text(json.dumps({"version": 2, "session_keys": []}))
    assert guard.is_session_memory_eligible("cli:ordinary") is False


def test_home_session_feeds_memory_like_an_ordinary_chat(tmp_path: Path) -> None:
    markers = tmp_path / "memory-excluded-sessions.json"
    guard = ProjectMemoryGuard(
        None,
        markers_path=markers,
        home_session_key_provider=lambda: "websocket:home",
    )
    assert guard.is_session_memory_eligible("websocket:home") is True
    assert guard.is_session_memory_eligible("cli:ordinary") is True

    # An explicit exclusion still wins, even for Home.
    markers.write_text(json.dumps({"version": 1, "session_keys": ["websocket:home"]}))
    assert guard.is_session_memory_eligible("websocket:home") is False


def test_home_lookup_failure_does_not_block_memory(tmp_path: Path) -> None:
    def broken() -> str | None:
        raise RuntimeError("sidebar state unreadable")

    guard = ProjectMemoryGuard(
        None,
        markers_path=tmp_path / "memory-excluded-sessions.json",
        home_session_key_provider=broken,
    )
    assert guard.is_session_memory_eligible("websocket:home") is True


def test_superagent_is_on_by_default_and_exposed_as_capability() -> None:
    assert Config().superagent.enabled is True
    assert Config.model_validate({"superagent": {"enabled": False}}).superagent.enabled is False
    assert Config.model_validate({"superagent": {"enabled": True}}).superagent.enabled is True
    assert runtime_capabilities("browser")["superagent"] is False
    assert runtime_capabilities("native")["superagent"] is False
    assert runtime_capabilities("native", {"superagent": True})["superagent"] is True
