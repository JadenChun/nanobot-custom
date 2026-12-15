"""A sessions-folder identity survives relocation and rejects ambiguous disk evidence."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from loguru import logger

from kohaku.session import store_identity as identity_module
from kohaku.session.store_identity import (
    SessionsStoreIdentityError,
    sessions_store_identity,
    store_identity_path,
)


def test_legacy_hash_restart_and_move(tmp_path: Path) -> None:
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    legacy = hashlib.sha256(str(sessions.resolve()).encode()).hexdigest()
    assert sessions_store_identity(sessions) == legacy
    path = store_identity_path(sessions)
    assert json.loads(path.read_bytes()) == {
        "version": 1, "store_identity": legacy, "source": "derived",
    }
    assert sessions_store_identity(sessions) == legacy
    moved = sessions.rename(tmp_path / "renamed")
    assert sessions_store_identity(moved) == legacy
    assert legacy != hashlib.sha256(str(moved.resolve()).encode()).hexdigest()


def test_concurrent_first_writers_converge(tmp_path: Path) -> None:
    barrier = threading.Barrier(16)

    def start(_: int) -> str:
        barrier.wait(timeout=10)
        return sessions_store_identity(tmp_path)

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(start, range(16)))
    assert len(set(results)) == 1
    assert json.loads(store_identity_path(tmp_path).read_bytes())["store_identity"] == results[0]
    assert list(store_identity_path(tmp_path).parent.glob("*.tmp")) == []


@pytest.mark.parametrize("raw", [
    b"garbage", b"[]", b"{}", b"x" * 4097,
    b'{"version":true,"store_identity":"safe","source":"derived"}',
    b'{"version":1,"store_identity":"../unsafe","source":"derived"}',
    b'{"version":1,"store_identity":"safe..unsafe","source":"derived"}',
    b'{"version":1,"store_identity":"safe","source":"unknown"}',
    b'{"version":1,"store_identity":"safe","source":"derived","extra":1}',
    b'{"version":1,"version":1,"store_identity":"safe","source":"derived"}',
])
def test_bad_identity_never_rederived(tmp_path: Path, raw: bytes) -> None:
    path = store_identity_path(tmp_path)
    path.parent.mkdir()
    path.write_bytes(raw)
    with pytest.raises(SessionsStoreIdentityError, match="Cannot read sessions store identity"):
        sessions_store_identity(tmp_path)
    assert path.read_bytes() == raw


@pytest.mark.parametrize("dangling", [False, True])
def test_symlink_identity_refused(tmp_path: Path, dangling: bool) -> None:
    path = store_identity_path(tmp_path)
    path.parent.mkdir()
    target = tmp_path / "target"
    if not dangling:
        target.write_text('{"version":1,"store_identity":"safe","source":"derived"}')
    path.symlink_to(target)
    with pytest.raises(SessionsStoreIdentityError):
        sessions_store_identity(tmp_path)
    assert path.is_symlink()


def test_metadata_directory_symlink_refused(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir()
    store_identity_path(tmp_path).parent.symlink_to(target)
    with pytest.raises(SessionsStoreIdentityError):
        sessions_store_identity(tmp_path)
    assert list(target.iterdir()) == []


def test_read_only_fallback_warns_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    messages: list[str] = []

    def readonly(*args: object, **kwargs: object) -> None:
        raise OSError(errno.EROFS, "read-only filesystem")

    monkeypatch.setattr(identity_module, "_write_identity", readonly)
    sink = logger.add(lambda message: messages.append(str(message)))
    try:
        expected = hashlib.sha256(str(tmp_path.resolve()).encode()).hexdigest()
        assert sessions_store_identity(tmp_path) == expected
        assert sessions_store_identity(tmp_path) == expected
    finally:
        logger.remove(sink)
    assert sum("read-only" in message for message in messages) == 1
    assert not store_identity_path(tmp_path).exists()


def test_unreadable_existing_identity_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sessions_store_identity(tmp_path)
    original_open = os.open

    def unreadable(path: object, flags: int, *args: object, **kwargs: object) -> int:
        if path == identity_module.STORE_IDENTITY_NAME:
            raise PermissionError(errno.EACCES, "permission denied")
        return original_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", unreadable)
    with pytest.raises(SessionsStoreIdentityError, match="permission denied"):
        sessions_store_identity(tmp_path)


@pytest.mark.parametrize("metadata_exists", [False, True])
def test_actual_read_only_directory(tmp_path: Path, metadata_exists: bool) -> None:
    if metadata_exists:
        store_identity_path(tmp_path).parent.mkdir()
    tmp_path.chmod(0o500)
    try:
        expected = hashlib.sha256(str(tmp_path.resolve()).encode()).hexdigest()
        assert sessions_store_identity(tmp_path) == expected
        assert not store_identity_path(tmp_path).exists()
    finally:
        tmp_path.chmod(0o700)


def test_session_layer_has_no_projects_import() -> None:
    import ast

    root = Path(identity_module.__file__).parent
    for path in root.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("kohaku.projects"), path
            elif isinstance(node, ast.Import):
                assert not any(alias.name.startswith("kohaku.projects") for alias in node.names), path
