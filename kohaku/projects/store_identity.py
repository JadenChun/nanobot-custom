"""Gateway pre-reader orphan adoption and read-only orphan memory isolation."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from loguru import logger

from kohaku.projects.store import (
    MemoryExclusionMarkersError,
    memory_exclusion_markers_path,
    read_memory_exclusion_markers,
    validate_owner_store_id,
    work_db_path,
)
from kohaku.session.manager import JsonlSessionStore
from kohaku.session.store_identity import (
    adopt_sessions_store_identity,
    derived_sessions_store_identity,
    read_sessions_store_identity,
    sessions_store_identity,
)

ORPHAN_STORES_NOTICE = (
    "Projects could not safely identify the store for this sessions folder. "
    "Multiple or unreadable previous stores need owner review. "
    "Global memory remains excluded for previously linked chats; unreadable stores "
    "keep memory excluded for all chats until they can be checked."
)


def _assignment_keys(db_path: Path) -> frozenset[str]:
    """Never construct WorkStore: orphan reads must not create or migrate databases."""
    if db_path.is_symlink():
        raise OSError("orphan database is a symlink")
    with closing(sqlite3.connect(db_path.absolute().as_uri() + "?mode=ro", uri=True)) as conn:
        rows = conn.execute("SELECT DISTINCT session_key FROM assignments").fetchall()
    keys: set[str] = set()
    for (key,) in rows:
        if not isinstance(key, str) or not key:
            raise ValueError("invalid orphan assignment session key")
        keys.add(key)
    return frozenset(keys)


def _project_directories(runtime_data_root: Path) -> tuple[Path, ...]:
    projects = runtime_data_root / "projects"
    if not projects.exists():
        return ()
    result: list[Path] = []
    for directory in projects.iterdir():
        # A symlink could point at any store; it cannot prove memory eligibility.
        if directory.is_symlink():
            raise OSError("orphan Projects namespace is a symlink")
        # Stray files (.DS_Store) and invalid names can never hold a WorkStore:
        # work_db_path only accepts valid owner store ids.
        if not directory.is_dir():
            continue
        try:
            validate_owner_store_id(directory.name)
        except ValueError:
            continue
        result.append(directory)
    return tuple(result)


def _session_keys(sessions_dir: Path) -> frozenset[str]:
    return frozenset(
        key for path in sessions_dir.iterdir()
        if path.suffix == ".jsonl"
        and (key := JsonlSessionStore.session_key_from_path(path)) is not None
        and path.is_file()
    )


def adopt_orphan_store(sessions_dir: Path, runtime_data_root: Path) -> str | None:
    """Resolve an unclaimed namespace before any source store can read its identity.

    An adopted record or a derived record already referenced by assignments is final.
    Unknown/unreadable databases prevent adoption, since uniqueness cannot be proven.
    The return value uses the existing Projects-unavailable owner notice path.
    """
    record = read_sessions_store_identity(sessions_dir)
    if record is not None and record.source == "adopted":
        return None
    derived = derived_sessions_store_identity(sessions_dir)
    current_id = record.store_identity if record is not None else derived
    current_db = work_db_path(runtime_data_root, current_id)
    try:
        if (current_db.exists() or current_db.is_symlink()) and _assignment_keys(current_db):
            sessions_store_identity(sessions_dir)
            return None
    except (OSError, sqlite3.Error, ValueError) as exc:
        logger.warning("Current Projects store unreadable; keeping sessions identity: {}", exc)
        sessions_store_identity(sessions_dir)
        return ORPHAN_STORES_NOTICE

    candidates: list[str] = []
    unreadable = False
    try:
        keys = _session_keys(sessions_dir)
        directories = _project_directories(runtime_data_root)
        for directory in directories:
            if directory.name in {derived, current_id}:
                continue
            db_path = directory / "work.db"
            if not db_path.exists() and not db_path.is_symlink():
                continue
            try:
                if _assignment_keys(db_path) & keys:
                    candidates.append(directory.name)
            except (OSError, sqlite3.Error, ValueError) as exc:
                unreadable = True
                logger.warning("Orphan Projects store unreadable; refusing adoption: {}: {}", db_path, exc)
    except (OSError, ValueError) as exc:
        unreadable = True
        logger.warning("Orphan Projects inventory unreadable; refusing adoption: {}", exc)
    if len(candidates) == 1 and not unreadable:
        adopted = adopt_sessions_store_identity(sessions_dir, candidates[0], expected=record)
        logger.info("Sessions folder adopted Projects store identity {}", adopted)
        return None
    sessions_store_identity(sessions_dir)
    if len(candidates) > 1 or unreadable:
        logger.warning("Projects store identity is ambiguous; owner review required: {}", candidates)
        return ORPHAN_STORES_NOTICE
    return None


def prepare_gateway_store_identity(
    workspace: Path, sessions_root: Path, runtime_data_root: Path,
) -> str | None:
    """Find the existing namespace using the same witnesses checked by runtime preflight.

    This runs before authority acquisition: list_modes builds SavedSourceProof values
    through backend.source, so running in build_agent/build_channels would be too late.
    A new workspace has no sessions or origins to adopt; its first reader persists the id.
    """
    namespaces: set[Path] = set()
    marker = workspace / ".nanobot" / "workspace-id"
    if marker.exists():
        namespace = sessions_root / marker.read_text(encoding="utf-8").strip()
        if namespace.is_dir():
            namespaces.add(namespace.resolve())
    if sessions_root.is_dir():
        for namespace in sessions_root.iterdir():
            claim = namespace / ".workspace"
            if namespace.is_dir() and claim.is_file():
                claimed = Path(claim.read_text(encoding="utf-8").strip()).expanduser().resolve()
                if claimed == workspace.resolve():
                    namespaces.add(namespace.resolve())
    if len(namespaces) > 1:
        raise RuntimeError("Conflicting sessions namespaces during Projects adoption")
    if not namespaces:
        return None
    return adopt_orphan_store(next(iter(namespaces)), runtime_data_root)


class OrphanMemoryExclusions:
    """Read orphan markers on every check, failing closed while any evidence is unreadable.

    Matching is by session key, across all incarnations and generations. A missing marker
    falls back to read-only assignments for old stores. No database is opened for writing.
    """

    def __init__(self, runtime_data_root: Path, owner_store_id: str) -> None:
        self._runtime_data_root = runtime_data_root
        self._owner_store_id = owner_store_id

    def is_session_memory_eligible(self, session_key: str) -> bool:
        try:
            for directory in _project_directories(self._runtime_data_root):
                if directory.name == self._owner_store_id:
                    continue
                db_path = directory / "work.db"
                marker_path = memory_exclusion_markers_path(db_path)
                if marker_path.is_symlink():
                    raise OSError("orphan marker file is a symlink")
                markers = read_memory_exclusion_markers(marker_path)
                if markers is None and (db_path.exists() or db_path.is_symlink()):
                    markers = _assignment_keys(db_path)
                if markers is not None and session_key in markers:
                    return False
            return True
        except (OSError, sqlite3.Error, ValueError, MemoryExclusionMarkersError) as exc:
            logger.warning("Orphan memory exclusions unreadable; failing closed for all chats: {}", exc)
            return False
