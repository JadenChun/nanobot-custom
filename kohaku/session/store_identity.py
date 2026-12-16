"""Durable sessions-folder identity, independent of the folder's current path."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import stat
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from loguru import logger

# Use the existing metadata directory: managed namespaces reject unknown root entries.
STORE_IDENTITY_DIRECTORY = ".session-prefs"
STORE_IDENTITY_NAME = ".store-identity.json"
_MAX_BYTES = 4096
# Kept in agreement with projects.store.validate_owner_store_id, without that dependency.
_STORE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")
_READ_ONLY_ERRORS = {errno.EACCES, errno.EPERM, errno.EROFS}
_warned_read_only: set[Path] = set()
_warning_lock = threading.Lock()


class SessionsStoreIdentityError(RuntimeError):
    """An existing identity cannot be trusted; deriving another would split the store."""


@dataclass(frozen=True)
class SessionsStoreIdentity:
    store_identity: str
    source: Literal["derived", "adopted"]


def store_identity_path(sessions_dir: Path) -> Path:
    return sessions_dir / STORE_IDENTITY_DIRECTORY / STORE_IDENTITY_NAME


def derived_sessions_store_identity(sessions_dir: Path) -> str:
    """The exact pre-persistence identity, for first upgrade and orphan discovery only."""
    return hashlib.sha256(str(sessions_dir.resolve()).encode()).hexdigest()


def _valid_id(identity: str) -> bool:
    return _STORE_ID_RE.fullmatch(identity) is not None and ".." not in identity


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("duplicate identity field")
        result[name] = value
    return result


def read_sessions_store_identity(sessions_dir: Path) -> SessionsStoreIdentity | None:
    """Read a bounded regular file without following metadata-directory or file symlinks."""
    directory_fd = -1
    try:
        directory_fd = os.open(
            sessions_dir / STORE_IDENTITY_DIRECTORY,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
        )
        fd = os.open(
            STORE_IDENTITY_NAME, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
            dir_fd=directory_fd,
        )
        with os.fdopen(fd, "rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_BYTES:
                raise ValueError("identity must be a small regular file")
            raw = handle.read(_MAX_BYTES + 1)
        if len(raw) > _MAX_BYTES:
            raise ValueError("identity exceeds size limit")
        value: object = json.loads(raw, object_pairs_hook=_unique_fields)
        if not isinstance(value, dict):
            raise ValueError("identity must be an object")
        data = cast(dict[str, object], value)
        identity, source = data.get("store_identity"), data.get("source")
        if (
            set(data) != {"version", "store_identity", "source"}
            or type(data.get("version")) is not int
            or data["version"] != 1
            or not isinstance(identity, str)
            or not _valid_id(identity)
            or source not in ("derived", "adopted")
        ):
            raise ValueError("invalid identity record")
        assert source == "derived" or source == "adopted"
        return SessionsStoreIdentity(identity, source)
    except FileNotFoundError:
        return None
    except (OSError, ValueError, RecursionError) as exc:
        raise SessionsStoreIdentityError(
            f"Cannot read sessions store identity {store_identity_path(sessions_dir)}: {exc}"
        ) from exc
    finally:
        if directory_fd >= 0:
            os.close(directory_fd)


def _write_identity(
    sessions_dir: Path, record: SessionsStoreIdentity, *, replace: bool,
) -> None:
    if not os.access(sessions_dir, os.W_OK):
        raise PermissionError(errno.EACCES, "sessions directory is read-only")
    directory = sessions_dir / STORE_IDENTITY_DIRECTORY
    try:
        directory.mkdir(mode=0o700)
    except FileExistsError:
        pass
    parent_fd = os.open(sessions_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(parent_fd)
        directory_fd = os.open(
            STORE_IDENTITY_DIRECTORY, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
            dir_fd=parent_fd,
        )
    finally:
        os.close(parent_fd)
    temporary = f".store-identity-{uuid.uuid4().hex}.tmp"
    try:
        fd = os.open(
            temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600, dir_fd=directory_fd,
        )
        with os.fdopen(fd, "wb") as handle:
            handle.write(json.dumps({
                "version": 1, "store_identity": record.store_identity, "source": record.source,
            }).encode() + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        if replace:
            os.replace(
                temporary, STORE_IDENTITY_NAME,
                src_dir_fd=directory_fd, dst_dir_fd=directory_fd,
            )
        else:
            os.link(
                temporary, STORE_IDENTITY_NAME,
                src_dir_fd=directory_fd, dst_dir_fd=directory_fd, follow_symlinks=False,
            )
        os.fsync(directory_fd)
    finally:
        try:
            os.unlink(temporary, dir_fd=directory_fd)
        except FileNotFoundError:
            pass
        os.close(directory_fd)


def sessions_store_identity(sessions_dir: Path) -> str:
    """Keep the legacy hash on first use, then follow the identity when the folder moves.

    No identity cache: gateway orphan adoption can replace an unused derived record.
    Concurrent first writers publish with link/only-if-absent and read the winner.
    """
    existing = read_sessions_store_identity(sessions_dir)
    if existing is not None:
        return existing.store_identity
    derived = derived_sessions_store_identity(sessions_dir)
    try:
        _write_identity(sessions_dir, SessionsStoreIdentity(derived, "derived"), replace=False)
    except FileExistsError:
        pass
    except OSError as exc:
        # A concurrent writer's record, including a bad one, always wins over fallback.
        existing = read_sessions_store_identity(sessions_dir)
        if existing is not None:
            return existing.store_identity
        if exc.errno not in _READ_ONLY_ERRORS:
            raise SessionsStoreIdentityError(f"Cannot persist sessions store identity: {exc}") from exc
        resolved = sessions_dir.resolve()
        with _warning_lock:
            if resolved not in _warned_read_only:
                _warned_read_only.add(resolved)
                logger.warning(
                    "Sessions directory is read-only; using path-derived store identity: {}",
                    resolved,
                )
        return derived
    existing = read_sessions_store_identity(sessions_dir)
    if existing is None:
        raise SessionsStoreIdentityError("Sessions store identity disappeared after publication")
    return existing.store_identity


def adopt_sessions_store_identity(
    sessions_dir: Path, identity: str, *, expected: SessionsStoreIdentity | None,
) -> str:
    """Gateway-only pre-reader adoption; never overwrite an adopted or changed record."""
    if not _valid_id(identity):
        raise SessionsStoreIdentityError("Invalid adopted sessions store identity")
    current = read_sessions_store_identity(sessions_dir)
    if current != expected or (current is not None and current.source == "adopted"):
        return sessions_store_identity(sessions_dir)
    try:
        _write_identity(
            sessions_dir, SessionsStoreIdentity(identity, "adopted"), replace=current is not None,
        )
    except FileExistsError:
        pass
    except OSError as exc:
        raise SessionsStoreIdentityError(f"Cannot persist adopted sessions store identity: {exc}") from exc
    return sessions_store_identity(sessions_dir)
