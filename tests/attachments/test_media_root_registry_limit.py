from pathlib import Path

import pytest

from kohaku.attachments import _media
from kohaku.attachments._media import (
    MediaCustody,
    MediaRetentionError,
    atomic_write,
    configured_custody,
    identity,
    object_json,
)
from kohaku.session.manager import SessionManager


@pytest.fixture
def custody(tmp_path):
    return MediaCustody(tmp_path.resolve() / "media")


def seed(store, count):
    rows = []
    for index in range(count):
        path = store.root.parent / f"root-{index}"
        path.mkdir()
        rows.append({"kind": "memory", "path": str(path), "identity": list(identity(path.stat()))})
    atomic_write(store.registry, {"version": 1, "generation": 7, "roots": rows})
    return rows


def incoming(store):
    path = store.root.parent / "incoming"
    path.mkdir()
    return path


@pytest.mark.parametrize("count", [1024, 1025])
def test_prune_before_append(custody, count):
    rows = seed(custody, count)
    Path(rows[0]["path"]).rmdir()
    replaced = Path(rows[1]["path"])
    replaced.rename(replaced.with_name("previous"))
    replaced.mkdir()
    new = incoming(custody)
    custody.declare("memory", new)
    registry, _ = custody.declarations()
    assert registry["generation"] == 8
    assert registry["roots"][:-1] == rows[2:]
    assert registry["roots"][-1]["path"] == str(new)
    assert not custody.overflow.exists()


@pytest.mark.parametrize("count", [1024, 1025])
def test_full_registry_blocks_gc(custody, count, caplog):
    seed(custody, count)
    before = custody.registry.read_bytes()
    new = incoming(custody)
    blob = custody.root / "live.png"
    blob.write_bytes(b"live")
    custody.declare("memory", new)
    assert custody.registry.read_bytes() == before
    assert custody.overflow.exists()
    assert str(count) in caplog.text and str(new) not in caplog.text
    with pytest.raises(MediaRetentionError, match="GC disabled"), custody.maintenance():
        pytest.fail("maintenance ran")
    assert blob.read_bytes() == b"live"
    if count > 1024:
        with pytest.raises(MediaRetentionError):
            custody.declarations()


def test_overflow_recovery(custody, monkeypatch):
    monkeypatch.setattr(_media, "_MAX_DECLARED_ROOTS", 2)
    rows = seed(custody, 2)
    new = incoming(custody)
    custody.declare("memory", new)
    custody.declare("memory", new)
    assert len(object_json(custody.overflow.read_bytes())["skipped"]) == 1
    Path(rows[0]["path"]).rmdir()
    custody.declare("memory", Path(rows[1]["path"]))
    assert custody.overflow.exists()
    assert len(custody.declarations()[0]["roots"]) == 2
    custody.declare("memory", new)
    assert not custody.overflow.exists()
    assert custody.declarations()[0]["roots"][-1]["path"] == str(new)


@pytest.mark.parametrize("marker", [b"not json", b'{"skipped": 3, "saturated": false}',
                                    b'{"skipped": [["memory", "relative", 1]], "saturated": false}'])
def test_malformed_overflow_marker_keeps_gc_off(custody, monkeypatch, marker):
    monkeypatch.setattr(_media, "_MAX_DECLARED_ROOTS", 2)
    seed(custody, 1)
    custody.overflow.write_bytes(marker)
    custody.declare("memory", incoming(custody))
    assert object_json(custody.overflow.read_bytes())["saturated"] is True
    with pytest.raises(MediaRetentionError, match="GC disabled"), custody.maintenance():
        pytest.fail("maintenance ran")


def test_missing_on_other_device(custody, monkeypatch):
    monkeypatch.setattr(_media, "_MAX_DECLARED_ROOTS", 1)
    rows = seed(custody, 1)
    Path(rows[0]["path"]).rmdir()
    rows[0]["identity"][0] += 1
    atomic_write(custody.registry, {"version": 1, "generation": 7, "roots": rows})
    custody.declare("memory", incoming(custody))
    assert custody.declarations()[0]["roots"] == rows
    assert custody.overflow.exists()


@pytest.mark.parametrize("error", ["version", "duplicate", "identity"])
def test_invalid_registry(custody, error):
    rows = seed(custody, 1)
    if error == "duplicate":
        rows.append(rows[0])
    if error == "identity":
        rows[0]["identity"] = [True, 5]
    atomic_write(custody.registry, {
        "version": 2 if error == "version" else 1, "generation": 7, "roots": rows,
    })
    with pytest.raises(MediaRetentionError):
        custody.declarations()
    with pytest.raises(MediaRetentionError):
        custody.declare("memory", incoming(custody))


def test_session_startup_at_capacity(tmp_path, monkeypatch):
    monkeypatch.setattr(_media, "_MAX_DECLARED_ROOTS", 1)
    store = configured_custody()
    store.root.parent.mkdir(parents=True, exist_ok=True)
    seed(store, 1)
    manager = SessionManager(workspace=tmp_path.resolve() / "workspace")
    assert manager.sessions_dir.is_dir()
    assert store.overflow.exists()


def test_over_limit_unchanged_declaration_remaps_missing_root(custody, monkeypatch):
    monkeypatch.setattr(_media, "_MAX_DECLARED_ROOTS", 1)
    rows = seed(custody, 2)
    for row in rows:
        row["identity"][0] += 1
    atomic_write(custody.registry, {"version": 1, "generation": 7, "roots": rows})
    path = Path(rows[0]["path"])
    custody.declare("memory", path)
    assert custody.overflow.exists()
    Path(rows[1]["path"]).rmdir()
    custody.declare("memory", path)
    assert not custody.overflow.exists()
    assert custody.declarations()[0]["generation"] == 8


def test_uncertain_and_protected_roots_survive(custody, monkeypatch):
    monkeypatch.setattr(_media, "_MAX_DECLARED_ROOTS", 2)
    protected = custody.root / "session-artifacts"
    protected.mkdir(parents=True)
    custody.declare("session-artifacts", protected)
    protected.rmdir()
    denied = incoming(custody)
    custody.declare("memory", denied)
    original = _media.directory_fd

    def open_directory(path):
        if path == denied:
            raise PermissionError
        return original(path)

    monkeypatch.setattr(_media, "directory_fd", open_directory)
    before = custody.registry.read_bytes()
    custody.declare("memory", custody.root)
    assert custody.registry.read_bytes() == before
    assert custody.overflow.exists()


def test_missing_workspace_prunes_session(custody, monkeypatch):
    monkeypatch.setattr(_media, "_MAX_DECLARED_ROOTS", 1)
    workspace = incoming(custody)
    namespace = workspace.parent / "sessions" / "namespace"
    namespace.mkdir(parents=True)
    custody.declare("sessions", namespace, workspace=workspace, sessions_root=namespace.parent)
    workspace.rmdir()
    custody.declare("memory", custody.root)
    assert custody.declarations()[0]["roots"][0]["kind"] == "memory"
