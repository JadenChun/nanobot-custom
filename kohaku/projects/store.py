"""SQLite-backed work store for Increment-1 projects, assignments, and entries."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import sqlite3
import stat
import threading
import uuid
from collections.abc import Callable, Generator, Sequence
from datetime import datetime
from pathlib import Path
from typing import TypeVar, cast

from pydantic import TypeAdapter

from kohaku.projects.models import (
    AssignmentRecord,
    ProjectRecord,
    SourceOrigin,
    SourceOriginLike,
    WorkEntryKind,
    WorkEntryPayload,
    WorkEntryRecord,
    utc_now,
)
from kohaku.projects.protocols import SavedSourceReader

CURRENT_SCHEMA_VERSION = 14
# Keep the last compatible database for rollback across the delivery format change.
_BACKUP_BEFORE_VERSION = 13


class _UnsetType:
    pass


_UNSET = _UnsetType()

_T = TypeVar("_T")

_OWNER_STORE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_STRING_LIST_ADAPTER = TypeAdapter(list[str])


class WorkStoreError(RuntimeError):
    """Base error raised by ``WorkStore``."""


class NamespaceMismatchError(WorkStoreError):
    """Database ``owner_store_id`` does not match the caller's store namespace."""


class UnsupportedSchemaVersionError(WorkStoreError):
    """Database schema version is newer than this code supports."""


class SchemaMigrationError(WorkStoreError):
    """Database metadata or migration state is invalid."""


class RecordNotFoundError(WorkStoreError):
    """Referenced project, assignment, or work entry does not exist."""


class RevisionConflictError(WorkStoreError):
    """Optimistic concurrency check failed because the record revision changed."""


class WorkStoreInvariantError(WorkStoreError):
    """Operation violated a structural or domain invariant."""


class ActiveAssignmentConflictError(WorkStoreInvariantError):
    """Session origin already holds a different active assignment."""


class CrossProjectReferenceError(WorkStoreInvariantError):
    """Referenced entity belongs to a different project."""


def validate_owner_store_id(owner_store_id: str) -> str:
    """Validate that ``owner_store_id`` is a safe single path segment."""
    if _OWNER_STORE_ID_RE.fullmatch(owner_store_id) is None:
        raise ValueError(
            "owner_store_id must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"
        )
    if owner_store_id in {".", ".."} or ".." in owner_store_id:
        raise ValueError("owner_store_id cannot contain path traversal segments")
    return owner_store_id


def work_db_path(runtime_data_root: Path | str, owner_store_id: str) -> Path:
    """Return ``<runtime_data_root>/projects/<owner_store_id>/work.db``.

    Always keyed by the stable owner/store namespace, never by a focused folder.
    """
    validated_owner = validate_owner_store_id(owner_store_id)
    return Path(runtime_data_root).expanduser() / "projects" / validated_owner / "work.db"


MEMORY_EXCLUSION_MARKERS_NAME = "memory-excluded-sessions.json"
_MEMORY_MARKERS_VERSION = 1
_MEMORY_MARKERS_SQL = (
    "SELECT session_key FROM assignments WHERE project_id IS NOT NULL "
    "UNION SELECT session_key FROM memory_exclusions"
)


class MemoryExclusionMarkersError(RuntimeError):
    """The memory exclusion marker file exists but cannot be trusted."""


def memory_exclusion_markers_path(db_path: Path | str) -> Path:
    """Return the marker file kept beside ``work.db``."""
    return Path(db_path).expanduser().parent / MEMORY_EXCLUSION_MARKERS_NAME


def read_memory_exclusion_markers(path: Path | str) -> frozenset[str] | None:
    """Return session keys ever linked to a Project, or ``None`` when no file exists.

    The file lets memory isolation work without opening ``work.db``. It only
    grows: every write transaction adds its linked keys before it commits.
    """
    try:
        raw = Path(path).read_bytes()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise MemoryExclusionMarkersError(f"marker file unreadable: {exc}") from exc
    try:
        value: object = json.loads(raw)
    except ValueError as exc:
        raise MemoryExclusionMarkersError("marker file is not valid JSON") from exc
    if not isinstance(value, dict):
        raise MemoryExclusionMarkersError("marker file has an invalid shape")
    data = cast(dict[str, object], value)
    keys = data.get("session_keys")
    if data.get("version") != _MEMORY_MARKERS_VERSION or not isinstance(keys, list):
        raise MemoryExclusionMarkersError("marker file has an invalid shape")
    result: set[str] = set()
    for key in cast(list[object], keys):
        if not isinstance(key, str):
            raise MemoryExclusionMarkersError("marker file has an invalid key")
        result.add(key)
    return frozenset(result)


def _write_memory_exclusion_markers(path: Path, keys: frozenset[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {"version": _MEMORY_MARKERS_VERSION, "session_keys": sorted(keys)},
        separators=(",", ":"),
    ).encode()
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()
    dir_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def _backup_database(db_path: Path, version: int) -> None:
    """Copy the committed database to work.v<version>.db beside it.

    The caller holds the write lock, so nothing changes between the copy and the upgrade.
    The copy takes its final name only when complete, and replaces one from an earlier try.
    """
    target = db_path.with_name(f"{db_path.stem}.v{version}{db_path.suffix}")
    partial = target.with_name(f".{target.name}.tmp")
    try:
        partial.unlink(missing_ok=True)
        os.close(os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
        with contextlib.closing(sqlite3.connect(db_path, timeout=5.0)) as source:
            with contextlib.closing(sqlite3.connect(partial)) as copy:
                source.backup(copy)
        os.chmod(partial, stat.S_IMODE(db_path.stat().st_mode))
        os.replace(partial, target)
        if os.name != "nt":
            dir_fd = os.open(target.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
    except (OSError, sqlite3.Error) as exc:
        raise SchemaMigrationError(f"Cannot back up work store before upgrade: {exc}") from exc
    finally:
        with contextlib.suppress(OSError):
            partial.unlink()


@contextlib.contextmanager
def _foreign_keys_off(conn: sqlite3.Connection) -> Generator[None, None, None]:
    """Turn foreign keys off for table rebuilds. Enter before BEGIN: inside it, this is ignored."""
    conn.execute("PRAGMA foreign_keys = OFF")
    try:
        yield
    finally:
        conn.execute("PRAGMA foreign_keys = ON")


def _check_foreign_keys(conn: sqlite3.Connection) -> None:
    row = conn.execute("PRAGMA foreign_key_check").fetchone()
    if row is not None:
        raise SchemaMigrationError(f"Upgrade left a broken reference in table {row[0]!r}")


_V1_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS projects (
        id TEXT PRIMARY KEY CHECK (length(trim(id)) > 0),
        name TEXT NOT NULL CHECK (length(trim(name)) > 0),
        purpose TEXT NOT NULL DEFAULT '',
        workspace_refs_json TEXT NOT NULL DEFAULT '[]',
        archived INTEGER NOT NULL DEFAULT 0 CHECK (archived IN (0, 1)),
        revision INTEGER NOT NULL DEFAULT 1 CHECK (revision >= 1),
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_projects_archived_updated
        ON projects(archived, updated_at, id)
    """,
    """
    CREATE TABLE IF NOT EXISTS outcomes (
        id TEXT PRIMARY KEY CHECK (length(trim(id)) > 0),
        project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE RESTRICT,
        objective TEXT NOT NULL CHECK (length(trim(objective)) > 0),
        criteria TEXT NOT NULL DEFAULT '',
        disposition TEXT NOT NULL DEFAULT 'open'
            CHECK (disposition IN ('open', 'accepted', 'cancelled')),
        held INTEGER NOT NULL DEFAULT 0 CHECK (held IN (0, 1)),
        next_entry_id TEXT NULL,
        next_action TEXT NULL,
        revision INTEGER NOT NULL DEFAULT 1 CHECK (revision >= 1),
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        UNIQUE (project_id, id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_outcomes_project
        ON outcomes(project_id, disposition, updated_at, id)
    """,
    """
    CREATE TABLE IF NOT EXISTS assignments (
        id TEXT PRIMARY KEY CHECK (length(trim(id)) > 0),
        project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE RESTRICT,
        outcome_id TEXT NULL,
        role TEXT NOT NULL CHECK (length(trim(role)) > 0),
        store_identity TEXT NOT NULL CHECK (length(trim(store_identity)) > 0),
        session_key TEXT NOT NULL CHECK (length(trim(session_key)) > 0),
        incarnation TEXT NOT NULL CHECK (length(trim(incarnation)) > 0),
        generation INTEGER NOT NULL CHECK (generation >= 0),
        started_source_revision INTEGER NOT NULL CHECK (started_source_revision >= 0),
        ended_source_revision INTEGER NULL
            CHECK (ended_source_revision IS NULL OR ended_source_revision >= 0),
        active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1)),
        revision INTEGER NOT NULL DEFAULT 1 CHECK (revision >= 1),
        started_at TEXT NOT NULL,
        ended_at TEXT NULL,
        CHECK (
            (active = 1 AND ended_at IS NULL AND ended_source_revision IS NULL)
            OR (active = 0 AND ended_at IS NOT NULL)
        ),
        CHECK (
            ended_source_revision IS NULL
            OR ended_source_revision >= started_source_revision
        ),
        UNIQUE (project_id, id),
        UNIQUE (project_id, outcome_id, id),
        FOREIGN KEY (project_id, outcome_id)
            REFERENCES outcomes(project_id, id) ON DELETE RESTRICT
    )
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS idx_assignments_active_session
        ON assignments(store_identity, session_key)
        WHERE active = 1
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_assignments_project
        ON assignments(project_id, active, started_at, id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_assignments_outcome
        ON assignments(outcome_id, active, started_at, id)
    """,
    """
    CREATE TABLE IF NOT EXISTS work_entries (
        id TEXT PRIMARY KEY CHECK (length(trim(id)) > 0),
        project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE RESTRICT,
        outcome_id TEXT NULL,
        assignment_id TEXT NULL,
        kind TEXT NOT NULL CHECK (kind IN ('result', 'note', 'decision', 'question')),
        actor_kind TEXT NOT NULL CHECK (length(trim(actor_kind)) > 0),
        actor_id TEXT NOT NULL CHECK (length(trim(actor_id)) > 0),
        operation_id TEXT NULL,
        subject TEXT NULL,
        prior_entry_id TEXT NULL,
        revision INTEGER NOT NULL DEFAULT 1 CHECK (revision >= 1),
        payload_json TEXT NOT NULL,
        is_fixture INTEGER NOT NULL DEFAULT 0 CHECK (is_fixture IN (0, 1)),
        created_at TEXT NOT NULL,
        UNIQUE (project_id, id),
        FOREIGN KEY (project_id, outcome_id)
            REFERENCES outcomes(project_id, id) ON DELETE RESTRICT,
        FOREIGN KEY (project_id, assignment_id)
            REFERENCES assignments(project_id, id) ON DELETE RESTRICT,
        FOREIGN KEY (project_id, outcome_id, assignment_id)
            REFERENCES assignments(project_id, outcome_id, id) ON DELETE RESTRICT,
        FOREIGN KEY (project_id, prior_entry_id)
            REFERENCES work_entries(project_id, id) ON DELETE RESTRICT
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_work_entries_project_created
        ON work_entries(project_id, created_at, id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_work_entries_outcome_created
        ON work_entries(outcome_id, created_at, id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_work_entries_assignment_created
        ON work_entries(assignment_id, created_at, id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_work_entries_subject
        ON work_entries(project_id, subject, revision)
        WHERE subject IS NOT NULL
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_work_entries_operation
        ON work_entries(project_id, operation_id)
        WHERE operation_id IS NOT NULL
    """,
)


def _migrate_v1(conn: sqlite3.Connection) -> None:
    for statement in _V1_STATEMENTS:
        conn.execute(statement)


_V2_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS operation_receipts (
        operation_id TEXT PRIMARY KEY CHECK (length(trim(operation_id)) > 0),
        operation_kind TEXT NOT NULL CHECK (length(trim(operation_kind)) > 0),
        project_id TEXT NULL REFERENCES projects(id) ON DELETE RESTRICT,
        actor_kind TEXT NOT NULL CHECK (length(trim(actor_kind)) > 0),
        actor_id TEXT NOT NULL CHECK (length(trim(actor_id)) > 0),
        source_store_identity TEXT NULL,
        source_session_key TEXT NULL,
        source_incarnation TEXT NULL,
        source_generation INTEGER NULL
            CHECK (source_generation IS NULL OR source_generation >= 0),
        tool_execution_id TEXT NULL,
        payload_digest TEXT NOT NULL CHECK (length(trim(payload_digest)) > 0),
        status TEXT NOT NULL CHECK (status IN ('committed', 'rejected')),
        entry_id TEXT NULL,
        result_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS idx_operation_receipts_tool_exec
        ON operation_receipts(
            source_store_identity,
            source_session_key,
            source_incarnation,
            source_generation,
            tool_execution_id
        )
        WHERE tool_execution_id IS NOT NULL
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_operation_receipts_project_created
        ON operation_receipts(project_id, created_at, operation_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS shared_artifacts (
        id TEXT PRIMARY KEY CHECK (length(trim(id)) > 0),
        project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE RESTRICT,
        target_assignment_id TEXT NOT NULL CHECK (length(trim(target_assignment_id)) > 0),
        source_store_identity TEXT NOT NULL CHECK (length(trim(source_store_identity)) > 0),
        source_session_key TEXT NOT NULL CHECK (length(trim(source_session_key)) > 0),
        source_incarnation TEXT NOT NULL CHECK (length(trim(source_incarnation)) > 0),
        source_generation INTEGER NOT NULL CHECK (source_generation >= 0),
        target_store_identity TEXT NOT NULL CHECK (length(trim(target_store_identity)) > 0),
        target_session_key TEXT NOT NULL CHECK (length(trim(target_session_key)) > 0),
        target_incarnation TEXT NOT NULL CHECK (length(trim(target_incarnation)) > 0),
        target_generation INTEGER NOT NULL CHECK (target_generation >= 0),
        source_path TEXT NOT NULL CHECK (length(trim(source_path)) > 0),
        snapshot_path TEXT NOT NULL CHECK (length(trim(snapshot_path)) > 0),
        sha256_digest TEXT NOT NULL CHECK (length(trim(sha256_digest)) > 0),
        byte_size INTEGER NOT NULL CHECK (byte_size >= 0),
        media_type TEXT NOT NULL DEFAULT 'application/octet-stream',
        label TEXT NOT NULL DEFAULT '',
        shared_by_actor_id TEXT NOT NULL CHECK (length(trim(shared_by_actor_id)) > 0),
        status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'revoked', 'expired')),
        revoked_reason TEXT NULL,
        expires_at TEXT NULL,
        created_at TEXT NOT NULL,
        revoked_at TEXT NULL,
        FOREIGN KEY (project_id, target_assignment_id)
            REFERENCES assignments(project_id, id) ON DELETE RESTRICT
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_shared_artifacts_target_assignment
        ON shared_artifacts(project_id, target_assignment_id, status, created_at)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_shared_artifacts_target_session
        ON shared_artifacts(target_store_identity, target_session_key, status)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_shared_artifacts_source_session
        ON shared_artifacts(source_store_identity, source_session_key, status)
    """,
    """
    CREATE TABLE IF NOT EXISTS memory_exclusions (
        id TEXT PRIMARY KEY CHECK (length(trim(id)) > 0),
        store_identity TEXT NOT NULL CHECK (length(trim(store_identity)) > 0),
        session_key TEXT NOT NULL CHECK (length(trim(session_key)) > 0),
        incarnation TEXT NULL,
        generation INTEGER NULL CHECK (generation IS NULL OR generation >= 0),
        reason TEXT NOT NULL CHECK (length(trim(reason)) > 0),
        project_id TEXT NULL REFERENCES projects(id) ON DELETE RESTRICT,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_memory_exclusions_session
        ON memory_exclusions(store_identity, session_key)
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS idx_memory_exclusions_unique
        ON memory_exclusions(
            store_identity,
            session_key,
            COALESCE(incarnation, ''),
            COALESCE(generation, -1),
            reason
        )
    """,
)


def _migrate_v2(conn: sqlite3.Connection) -> None:
    for statement in _V2_STATEMENTS:
        conn.execute(statement)


_V3_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS delivered_presentations (
        id TEXT PRIMARY KEY CHECK (length(trim(id)) > 0),
        store_identity TEXT NOT NULL CHECK (length(trim(store_identity)) > 0),
        session_key TEXT NOT NULL CHECK (length(trim(session_key)) > 0),
        incarnation TEXT NOT NULL CHECK (length(trim(incarnation)) > 0),
        generation INTEGER NOT NULL CHECK (generation >= 0),
        message_id TEXT NOT NULL CHECK (length(trim(message_id)) > 0),
        audience TEXT NOT NULL CHECK (length(trim(audience)) > 0),
        card_kind TEXT NOT NULL CHECK (length(trim(card_kind)) > 0),
        items_json TEXT NOT NULL,
        expires_at TEXT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_delivered_presentations_origin
        ON delivered_presentations(
            store_identity,
            session_key,
            incarnation,
            generation,
            created_at,
            id
        )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_delivered_presentations_message
        ON delivered_presentations(session_key, message_id)
    """,
)


def _migrate_v3(conn: sqlite3.Connection) -> None:
    for statement in _V3_STATEMENTS:
        conn.execute(statement)


_V4_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS dispatch_attempts (
        action_id TEXT PRIMARY KEY CHECK (length(trim(action_id)) > 0),
        operation_id TEXT NOT NULL CHECK (length(trim(operation_id)) > 0),
        project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE RESTRICT,
        outcome_id TEXT NULL,
        step_id TEXT NOT NULL CHECK (length(trim(step_id)) > 0),
        step_revision INTEGER NOT NULL CHECK (step_revision >= 1),
        assignment_id TEXT NOT NULL CHECK (length(trim(assignment_id)) > 0),
        assignment_revision INTEGER NOT NULL CHECK (assignment_revision >= 1),
        mode TEXT NOT NULL CHECK (mode IN ('start', 'steer', 'next_turn')),
        actor_kind TEXT NOT NULL CHECK (length(trim(actor_kind)) > 0),
        actor_id TEXT NOT NULL CHECK (length(trim(actor_id)) > 0),
        source_store_identity TEXT NOT NULL CHECK (length(trim(source_store_identity)) > 0),
        source_session_key TEXT NOT NULL CHECK (length(trim(source_session_key)) > 0),
        source_incarnation TEXT NOT NULL CHECK (length(trim(source_incarnation)) > 0),
        source_generation INTEGER NOT NULL CHECK (source_generation >= 0),
        target_run_id TEXT NULL,
        target_turn_id TEXT NULL,
        predecessor_turn_id TEXT NULL,
        payload_digest TEXT NOT NULL CHECK (length(trim(payload_digest)) > 0),
        instruction TEXT NOT NULL CHECK (length(trim(instruction)) > 0),
        required_inputs_json TEXT NOT NULL DEFAULT '{}',
        model_binding_json TEXT NULL,
        status TEXT NOT NULL CHECK (
            status IN (
                'pending_claim',
                'claimed',
                'queued',
                'authorized',
                'consumed',
                'held',
                'rejected',
                'unconfirmed',
                'withdrawn'
            )
        ),
        hold_reason TEXT NULL,
        review_flagged INTEGER NOT NULL DEFAULT 0 CHECK (review_flagged IN (0, 1)),
        destination_receipt_json TEXT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY (project_id, assignment_id)
            REFERENCES assignments(project_id, id) ON DELETE RESTRICT
    )
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS idx_dispatch_attempts_step_claim
        ON dispatch_attempts(project_id, step_id, step_revision)
        WHERE status NOT IN ('withdrawn', 'rejected')
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS idx_dispatch_attempts_operation_id
        ON dispatch_attempts(operation_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_dispatch_attempts_assignment_status
        ON dispatch_attempts(project_id, assignment_id, status, created_at)
    """,
)


def _migrate_v4(conn: sqlite3.Connection) -> None:
    for statement in _V4_STATEMENTS:
        conn.execute(statement)


def _migrate_v5(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE launch_reservations (
            identity TEXT PRIMARY KEY NOT NULL,
            principal TEXT NOT NULL, installation TEXT NOT NULL, request_id TEXT NOT NULL,
            payload_digest TEXT NOT NULL, confirmed_json TEXT NOT NULL,
            project_id TEXT NOT NULL REFERENCES projects(id), outcome_id TEXT,
            role TEXT NOT NULL, predecessor_id TEXT, predecessor_revision INTEGER,
            state TEXT NOT NULL CHECK(state IN ('reserved','unknown','allocated','linked')),
            session_key TEXT UNIQUE, origin_json TEXT, successor_id TEXT UNIQUE,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            UNIQUE(principal, installation, request_id),
            UNIQUE(predecessor_id, predecessor_revision),
            CHECK((predecessor_id IS NULL) = (predecessor_revision IS NULL)),
            CHECK(predecessor_revision IS NULL OR predecessor_revision > 0),
            CHECK((state = 'linked') = (successor_id IS NOT NULL)),
            CHECK((state IN ('allocated','linked')) = (session_key IS NOT NULL)),
            CHECK((session_key IS NULL) = (origin_json IS NULL)),
            FOREIGN KEY(project_id, outcome_id) REFERENCES outcomes(project_id, id),
            FOREIGN KEY(project_id, predecessor_id) REFERENCES assignments(project_id, id),
            FOREIGN KEY(project_id, outcome_id, predecessor_id)
                REFERENCES assignments(project_id, outcome_id, id),
            FOREIGN KEY(project_id, successor_id) REFERENCES assignments(project_id, id),
            FOREIGN KEY(project_id, outcome_id, successor_id)
                REFERENCES assignments(project_id, outcome_id, id)
        )
    """)
    conn.execute("""
        CREATE UNIQUE INDEX launch_pending_role
        ON launch_reservations(project_id, ifnull(outcome_id,''), role)
        WHERE state != 'linked'
    """)
    # A dispatch reserved after the hold must not advance to its claim CAS.
    conn.execute("""
        CREATE TRIGGER launch_hold_new_delivery AFTER INSERT ON dispatch_attempts
        WHEN NEW.status = 'pending_claim' AND EXISTS (
            SELECT 1 FROM launch_reservations
            WHERE predecessor_id = NEW.assignment_id AND state != 'linked'
        )
        BEGIN
            UPDATE dispatch_attempts SET status='held', hold_reason='replacement_pending'
            WHERE action_id=NEW.action_id;
        END
    """)


def _migrate_v6(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE creation_previews (
            id TEXT PRIMARY KEY NOT NULL,
            project_id TEXT NOT NULL REFERENCES projects(id),
            project_revision INTEGER NOT NULL,
            kind TEXT NOT NULL CHECK(kind IN ('session','worktree')),
            digest TEXT NOT NULL,
            preview TEXT NOT NULL,
            state TEXT NOT NULL CHECK(state IN ('preview','pending','ready')),
            created_at INTEGER NOT NULL
        )
    """)
    conn.execute("CREATE INDEX creation_project ON creation_previews(project_id,state,kind)")


def _rewrite_ddl(sql: str, *replacements: tuple[str, str]) -> str:
    """Apply each replacement once; refuse to migrate if the stored DDL drifted."""
    for old, new in replacements:
        if old not in sql:
            raise RuntimeError(f"Projects schema v7 migration: unexpected DDL, missing {old!r}")
        sql = sql.replace(old, new, 1)
    return sql


def _migrate_v7(conn: sqlite3.Connection) -> None:
    # SQLite CHECKs and the inline predecessor UNIQUE require a table rebuild.
    # Nothing references either table; preserve all rows and foreign keys inside
    # the caller's migration transaction. Checking the schema makes this repeatable.
    conn.execute("DROP TRIGGER IF EXISTS launch_hold_new_delivery")
    launch_sql = str(conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='launch_reservations'"
    ).fetchone()[0])
    if "'abandoned'" not in launch_sql:
        conn.execute(_rewrite_ddl(
            launch_sql,
            ("CREATE TABLE launch_reservations", "CREATE TABLE launch_reservations_v7"),
            ("'reserved','unknown','allocated','linked'",
             "'reserved','unknown','allocated','linked','abandoned'"),
            ("UNIQUE(predecessor_id, predecessor_revision),", ""),
        ))
        conn.execute("INSERT INTO launch_reservations_v7 SELECT * FROM launch_reservations")
        conn.execute("DROP TABLE launch_reservations")
        conn.execute("ALTER TABLE launch_reservations_v7 RENAME TO launch_reservations")
    conn.execute("DROP INDEX IF EXISTS launch_pending_role")
    conn.execute("""
        CREATE UNIQUE INDEX launch_pending_role
        ON launch_reservations(project_id, ifnull(outcome_id,''), role)
        WHERE state NOT IN ('linked','abandoned')
    """)
    conn.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS launch_predecessor
        ON launch_reservations(predecessor_id, predecessor_revision)
        WHERE state != 'abandoned'
    """)
    conn.execute("""
        CREATE TRIGGER launch_hold_new_delivery AFTER INSERT ON dispatch_attempts
        WHEN NEW.status = 'pending_claim' AND EXISTS (
            SELECT 1 FROM launch_reservations
            WHERE predecessor_id = NEW.assignment_id AND state NOT IN ('linked','abandoned')
        )
        BEGIN
            UPDATE dispatch_attempts SET status='held', hold_reason='replacement_pending'
            WHERE action_id=NEW.action_id;
        END
    """)
    preview_sql = str(conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='creation_previews'"
    ).fetchone()[0])
    if "'failed'" not in preview_sql:
        conn.execute(_rewrite_ddl(
            preview_sql,
            ("CREATE TABLE creation_previews", "CREATE TABLE creation_previews_v7"),
            ("'preview','pending','ready'", "'preview','pending','ready','failed','discarded'"),
        ))
        conn.execute("INSERT INTO creation_previews_v7 SELECT * FROM creation_previews")
        conn.execute("DROP TABLE creation_previews")
        conn.execute("ALTER TABLE creation_previews_v7 RENAME TO creation_previews")
    columns = {row[1] for row in conn.execute("PRAGMA table_info(creation_previews)")}
    if "failure_reason" not in columns:
        conn.execute("ALTER TABLE creation_previews ADD COLUMN failure_reason TEXT")
    conn.execute("""CREATE INDEX IF NOT EXISTS creation_project
                    ON creation_previews(project_id,state,kind)""")


def _migrate_v8(conn: sqlite3.Connection) -> None:
    # SQL-only bootstrap. The gateway verifies legacy bindings before attaching mutations.
    conn.execute("""
        ALTER TABLE dispatch_attempts ADD COLUMN claim_state TEXT NOT NULL DEFAULT 'active'
          CHECK (claim_state IN ('active','released'));
    """)
    conn.execute("""
        ALTER TABLE dispatch_attempts ADD COLUMN receipt_id TEXT NULL
          CHECK (receipt_id IS NULL OR length(trim(receipt_id)) > 0);
    """)
    conn.execute("""
        ALTER TABLE dispatch_attempts ADD COLUMN authorization_possible INTEGER NOT NULL DEFAULT 0
          CHECK (authorization_possible IN (0,1));
    """)
    conn.execute("""
        ALTER TABLE dispatch_attempts ADD COLUMN receipt_check TEXT NOT NULL DEFAULT 'pending'
          CHECK (receipt_check IN ('pending','verified','quarantined'));
    """)
    conn.execute("""
        UPDATE dispatch_attempts SET
          claim_state=CASE WHEN status IN ('withdrawn','rejected') THEN 'released' ELSE 'active' END,
          authorization_possible=CASE
            WHEN status='pending_claim' AND destination_receipt_json IS NULL THEN 0 ELSE 1 END;
    """)
    conn.execute("""
        DROP INDEX idx_dispatch_attempts_step_claim;
    """)
    conn.execute("""
        CREATE UNIQUE INDEX idx_dispatch_attempts_step_claim
          ON dispatch_attempts(project_id,step_id,step_revision) WHERE claim_state = 'active';
    """)
    conn.execute("""
        DROP INDEX idx_dispatch_attempts_assignment_status;
    """)
    conn.execute("""
        CREATE INDEX idx_dispatch_attempts_assignment_claim
          ON dispatch_attempts(project_id,assignment_id,claim_state,created_at);
    """)
    conn.execute("""
        CREATE INDEX idx_dispatch_attempts_receipt_check ON dispatch_attempts(receipt_check);
    """)
    conn.execute("""
        DROP TRIGGER IF EXISTS dispatch_review_on_decision;
    """)
    conn.execute("""
        CREATE TRIGGER dispatch_review_on_decision AFTER INSERT ON work_entries
        WHEN NEW.kind='decision'
        BEGIN
          UPDATE dispatch_attempts SET review_flagged=1,updated_at=NEW.created_at
          WHERE project_id=NEW.project_id AND authorization_possible=1 AND NOT review_flagged
            AND EXISTS(SELECT 1 FROM json_each(required_inputs_json)
                       WHERE key=NEW.subject AND value<NEW.revision);
        END;
    """)
    conn.execute("""
        DROP TRIGGER IF EXISTS launch_hold_new_delivery;
    """)
    conn.execute("""
        CREATE TRIGGER launch_hold_new_delivery AFTER INSERT ON dispatch_attempts
        WHEN NEW.status='pending_claim' AND NEW.claim_state='active' AND EXISTS (
          SELECT 1 FROM launch_reservations WHERE predecessor_id=NEW.assignment_id
            AND state NOT IN ('linked','abandoned')
        )
        BEGIN
          UPDATE dispatch_attempts SET status='held',hold_reason='replacement_pending'
          WHERE action_id=NEW.action_id;
        END;
    """)
    conn.execute("""
        CREATE TRIGGER dispatch_source_status_insert BEFORE INSERT ON dispatch_attempts
        WHEN NEW.status NOT IN ('pending_claim','claimed','held','withdrawn','rejected')
        BEGIN SELECT RAISE(ABORT,'dispatch source status must be a claim phase'); END;
    """)
    conn.execute("""
        CREATE TRIGGER dispatch_source_status_update BEFORE UPDATE OF status ON dispatch_attempts
        WHEN NEW.status NOT IN ('pending_claim','claimed','held','withdrawn','rejected')
        BEGIN SELECT RAISE(ABORT,'dispatch source status must be a claim phase'); END;
    """)


def _migrate_v9(conn: sqlite3.Connection) -> None:
    # Exclusions and dedup receipts outlive a purged project. Keep their original
    # project_id as a tombstone scope rather than clearing it (which breaks replay).
    # Neither table is referenced by other tables; preserve every column and index.
    for table in ("memory_exclusions", "operation_receipts"):
        ddl = str(conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,),
        ).fetchone()[0])
        indexes = [str(row[0]) for row in conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='index' AND tbl_name=? AND sql IS NOT NULL",
            (table,),
        )]
        ddl = _rewrite_ddl(
            ddl,
            (f"CREATE TABLE {table}", f"CREATE TABLE {table}_v9"),
            ("project_id TEXT NULL REFERENCES projects(id) ON DELETE RESTRICT", "project_id TEXT NULL"),
        )
        conn.execute(ddl)
        conn.execute(f"INSERT INTO {table}_v9 SELECT * FROM {table}")
        conn.execute(f"DROP TABLE {table}")
        conn.execute(f"ALTER TABLE {table}_v9 RENAME TO {table}")
        for index in indexes:
            conn.execute(index)


def _migrate_v10(conn: sqlite3.Connection) -> None:
    conn.execute("""CREATE TABLE IF NOT EXISTS work_proposals (
        id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
        source TEXT NOT NULL, payload TEXT NOT NULL, state TEXT NOT NULL,
        expires_at INTEGER NOT NULL, reason TEXT
    )""")


def _migrate_v11(conn: sqlite3.Connection) -> None:
    # Archiving only hides a session on the Board. It is separate from `active`, which
    # project context, reporting and dispatch all require.
    conn.execute("ALTER TABLE assignments ADD COLUMN archived_at TEXT NULL")


# Version 12 makes project_id optional and removes goals and decisions. Each rebuilt table is
# written out in full: (table, new definition, columns carried over).
_V12_TABLES: tuple[tuple[str, str, str], ...] = (
    (
        "assignments",
        """
        CREATE TABLE assignments_v12 (
            id TEXT PRIMARY KEY CHECK (length(trim(id)) > 0),
            project_id TEXT NULL REFERENCES projects(id) ON DELETE RESTRICT,
            role TEXT NOT NULL CHECK (length(trim(role)) > 0),
            store_identity TEXT NOT NULL CHECK (length(trim(store_identity)) > 0),
            session_key TEXT NOT NULL CHECK (length(trim(session_key)) > 0),
            incarnation TEXT NOT NULL CHECK (length(trim(incarnation)) > 0),
            generation INTEGER NOT NULL CHECK (generation >= 0),
            started_source_revision INTEGER NOT NULL CHECK (started_source_revision >= 0),
            ended_source_revision INTEGER NULL
                CHECK (ended_source_revision IS NULL OR ended_source_revision >= 0),
            active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1)),
            revision INTEGER NOT NULL DEFAULT 1 CHECK (revision >= 1),
            started_at TEXT NOT NULL,
            ended_at TEXT NULL,
            archived_at TEXT NULL,
            CHECK (
                (active = 1 AND ended_at IS NULL AND ended_source_revision IS NULL)
                OR (active = 0 AND ended_at IS NOT NULL)
            ),
            CHECK (
                ended_source_revision IS NULL
                OR ended_source_revision >= started_source_revision
            ),
            UNIQUE (project_id, id)
        )
        """,
        "id, project_id, role, store_identity, session_key, incarnation, generation, "
        "started_source_revision, ended_source_revision, active, revision, started_at, "
        "ended_at, archived_at",
    ),
    (
        "work_entries",
        """
        CREATE TABLE work_entries_v12 (
            id TEXT PRIMARY KEY CHECK (length(trim(id)) > 0),
            project_id TEXT NULL REFERENCES projects(id) ON DELETE RESTRICT,
            assignment_id TEXT NULL REFERENCES assignments(id) ON DELETE RESTRICT,
            kind TEXT NOT NULL CHECK (kind IN ('result', 'note')),
            actor_kind TEXT NOT NULL CHECK (length(trim(actor_kind)) > 0),
            actor_id TEXT NOT NULL CHECK (length(trim(actor_id)) > 0),
            operation_id TEXT NULL,
            subject TEXT NULL,
            prior_entry_id TEXT NULL,
            revision INTEGER NOT NULL DEFAULT 1 CHECK (revision >= 1),
            payload_json TEXT NOT NULL,
            is_fixture INTEGER NOT NULL DEFAULT 0 CHECK (is_fixture IN (0, 1)),
            created_at TEXT NOT NULL,
            UNIQUE (project_id, id),
            FOREIGN KEY (project_id, assignment_id)
                REFERENCES assignments(project_id, id) ON DELETE RESTRICT,
            FOREIGN KEY (project_id, prior_entry_id)
                REFERENCES work_entries(project_id, id) ON DELETE RESTRICT
        )
        """,
        "id, project_id, assignment_id, kind, actor_kind, actor_id, operation_id, subject, "
        "prior_entry_id, revision, payload_json, is_fixture, created_at",
    ),
    (
        "dispatch_attempts",
        """
        CREATE TABLE dispatch_attempts_v12 (
            action_id TEXT PRIMARY KEY CHECK (length(trim(action_id)) > 0),
            operation_id TEXT NOT NULL CHECK (length(trim(operation_id)) > 0),
            project_id TEXT NULL REFERENCES projects(id) ON DELETE RESTRICT,
            step_id TEXT NOT NULL CHECK (length(trim(step_id)) > 0),
            step_revision INTEGER NOT NULL CHECK (step_revision >= 1),
            assignment_id TEXT NOT NULL CHECK (length(trim(assignment_id)) > 0)
                REFERENCES assignments(id) ON DELETE RESTRICT,
            assignment_revision INTEGER NOT NULL CHECK (assignment_revision >= 1),
            mode TEXT NOT NULL CHECK (mode IN ('start', 'steer', 'next_turn')),
            actor_kind TEXT NOT NULL CHECK (length(trim(actor_kind)) > 0),
            actor_id TEXT NOT NULL CHECK (length(trim(actor_id)) > 0),
            source_store_identity TEXT NOT NULL CHECK (length(trim(source_store_identity)) > 0),
            source_session_key TEXT NOT NULL CHECK (length(trim(source_session_key)) > 0),
            source_incarnation TEXT NOT NULL CHECK (length(trim(source_incarnation)) > 0),
            source_generation INTEGER NOT NULL CHECK (source_generation >= 0),
            target_run_id TEXT NULL,
            target_turn_id TEXT NULL,
            predecessor_turn_id TEXT NULL,
            payload_digest TEXT NOT NULL CHECK (length(trim(payload_digest)) > 0),
            instruction TEXT NOT NULL CHECK (length(trim(instruction)) > 0),
            model_binding_json TEXT NULL,
            status TEXT NOT NULL CHECK (
                status IN (
                    'pending_claim',
                    'claimed',
                    'queued',
                    'authorized',
                    'consumed',
                    'held',
                    'rejected',
                    'unconfirmed',
                    'withdrawn'
                )
            ),
            hold_reason TEXT NULL,
            review_flagged INTEGER NOT NULL DEFAULT 0 CHECK (review_flagged IN (0, 1)),
            destination_receipt_json TEXT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            claim_state TEXT NOT NULL DEFAULT 'active'
                CHECK (claim_state IN ('active','released')),
            receipt_id TEXT NULL
                CHECK (receipt_id IS NULL OR length(trim(receipt_id)) > 0),
            authorization_possible INTEGER NOT NULL DEFAULT 0
                CHECK (authorization_possible IN (0,1)),
            receipt_check TEXT NOT NULL DEFAULT 'pending'
                CHECK (receipt_check IN ('pending','verified','quarantined')),
            FOREIGN KEY (project_id, assignment_id)
                REFERENCES assignments(project_id, id) ON DELETE RESTRICT
        )
        """,
        "action_id, operation_id, project_id, step_id, step_revision, assignment_id, "
        "assignment_revision, mode, actor_kind, actor_id, source_store_identity, "
        "source_session_key, source_incarnation, source_generation, target_run_id, "
        "target_turn_id, predecessor_turn_id, payload_digest, instruction, model_binding_json, "
        "status, hold_reason, review_flagged, destination_receipt_json, created_at, updated_at, "
        "claim_state, receipt_id, authorization_possible, receipt_check",
    ),
    (
        "launch_reservations",
        """
        CREATE TABLE launch_reservations_v12 (
            identity TEXT PRIMARY KEY NOT NULL,
            principal TEXT NOT NULL, installation TEXT NOT NULL, request_id TEXT NOT NULL,
            payload_digest TEXT NOT NULL, confirmed_json TEXT NOT NULL,
            project_id TEXT NULL REFERENCES projects(id),
            role TEXT NOT NULL,
            predecessor_id TEXT REFERENCES assignments(id),
            predecessor_revision INTEGER,
            state TEXT NOT NULL CHECK(state IN ('reserved','unknown','allocated','linked','abandoned')),
            session_key TEXT UNIQUE, origin_json TEXT,
            successor_id TEXT UNIQUE REFERENCES assignments(id),
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            UNIQUE(principal, installation, request_id),
            CHECK((predecessor_id IS NULL) = (predecessor_revision IS NULL)),
            CHECK(predecessor_revision IS NULL OR predecessor_revision > 0),
            CHECK((state = 'linked') = (successor_id IS NOT NULL)),
            CHECK((state IN ('allocated','linked')) = (session_key IS NOT NULL)),
            CHECK((session_key IS NULL) = (origin_json IS NULL)),
            FOREIGN KEY(project_id, predecessor_id) REFERENCES assignments(project_id, id),
            FOREIGN KEY(project_id, successor_id) REFERENCES assignments(project_id, id)
        )
        """,
        "identity, principal, installation, request_id, payload_digest, confirmed_json, "
        "project_id, role, predecessor_id, predecessor_revision, state, session_key, "
        "origin_json, successor_id, created_at, updated_at",
    ),
    (
        "creation_previews",
        """
        CREATE TABLE creation_previews_v12 (
            id TEXT PRIMARY KEY NOT NULL,
            project_id TEXT NULL REFERENCES projects(id),
            project_revision INTEGER NOT NULL,
            kind TEXT NOT NULL CHECK(kind IN ('session','worktree')),
            digest TEXT NOT NULL,
            preview TEXT NOT NULL,
            state TEXT NOT NULL CHECK(state IN ('preview','pending','ready','failed','discarded')),
            created_at INTEGER NOT NULL,
            failure_reason TEXT
        )
        """,
        "id, project_id, project_revision, kind, digest, preview, state, created_at, "
        "failure_reason",
    ),
    (
        "work_proposals",
        """
        CREATE TABLE work_proposals_v12 (
            id TEXT PRIMARY KEY,
            project_id TEXT NULL REFERENCES projects(id) ON DELETE CASCADE,
            source TEXT NOT NULL, payload TEXT NOT NULL, state TEXT NOT NULL,
            expires_at INTEGER NOT NULL, reason TEXT
        )
        """,
        "id, project_id, source, payload, state, expires_at, reason",
    ),
)

_V12_CLEANUP: tuple[str, ...] = (
    """
    UPDATE work_entries SET prior_entry_id = NULL WHERE prior_entry_id IN
        (SELECT id FROM work_entries WHERE kind IN ('decision', 'question'))
    """,
    "DELETE FROM work_entries WHERE kind IN ('decision', 'question')",
    # Saved cards and previews are read by strict models that refuse the retired keys.
    """
    DELETE FROM work_proposals WHERE CASE WHEN json_valid(payload)
        THEN json_extract(payload, '$.mode') = 'confirm_decision' END
    """,
    """
    UPDATE work_proposals SET payload = json_remove(
        payload, '$.outcome_id', '$.outcome_objective', '$.owner_action_hint', '$.required_inputs'
    )
    WHERE CASE WHEN json_valid(payload) THEN coalesce(
        json_type(payload, '$.outcome_id'), json_type(payload, '$.outcome_objective'),
        json_type(payload, '$.owner_action_hint'), json_type(payload, '$.required_inputs')
    ) IS NOT NULL END
    """,
    """
    UPDATE creation_previews
    SET preview = json_remove(preview, '$.draft.outcome_id', '$.request.outcome_id')
    WHERE CASE WHEN json_valid(preview) THEN coalesce(
        json_type(preview, '$.draft.outcome_id'), json_type(preview, '$.request.outcome_id')
    ) IS NOT NULL END
    """,
)

# Indexes, then triggers. SQLite treats NULLs as distinct and skips a composite key when one part
# is NULL, so rows without a Project need ifnull() and the project match triggers.
_V12_INDEXES_AND_TRIGGERS: tuple[str, ...] = (
    """
    CREATE UNIQUE INDEX idx_assignments_active_session
        ON assignments(store_identity, session_key) WHERE active = 1
    """,
    "CREATE INDEX idx_assignments_project ON assignments(project_id, active, started_at, id)",
    "CREATE INDEX idx_work_entries_project_created ON work_entries(project_id, created_at, id)",
    """
    CREATE INDEX idx_work_entries_assignment_created
        ON work_entries(assignment_id, created_at, id)
    """,
    """
    CREATE INDEX idx_work_entries_subject
        ON work_entries(project_id, subject, revision) WHERE subject IS NOT NULL
    """,
    """
    CREATE INDEX idx_work_entries_operation
        ON work_entries(project_id, operation_id) WHERE operation_id IS NOT NULL
    """,
    """
    CREATE UNIQUE INDEX idx_dispatch_attempts_step_claim
        ON dispatch_attempts(ifnull(project_id,''), step_id, step_revision)
        WHERE claim_state = 'active'
    """,
    "CREATE UNIQUE INDEX idx_dispatch_attempts_operation_id ON dispatch_attempts(operation_id)",
    """
    CREATE INDEX idx_dispatch_attempts_assignment_claim
        ON dispatch_attempts(project_id, assignment_id, claim_state, created_at)
    """,
    "CREATE INDEX idx_dispatch_attempts_receipt_check ON dispatch_attempts(receipt_check)",
    """
    CREATE UNIQUE INDEX launch_pending_role
        ON launch_reservations(ifnull(project_id,''), role)
        WHERE state NOT IN ('linked','abandoned')
    """,
    """
    CREATE UNIQUE INDEX launch_predecessor
        ON launch_reservations(predecessor_id, predecessor_revision)
        WHERE state != 'abandoned'
    """,
    "CREATE INDEX creation_project ON creation_previews(project_id, state, kind)",
    """
    CREATE TRIGGER launch_hold_new_delivery AFTER INSERT ON dispatch_attempts
    WHEN NEW.status='pending_claim' AND NEW.claim_state='active' AND EXISTS (
        SELECT 1 FROM launch_reservations WHERE predecessor_id=NEW.assignment_id
            AND state NOT IN ('linked','abandoned')
    )
    BEGIN
        UPDATE dispatch_attempts SET status='held',hold_reason='replacement_pending'
        WHERE action_id=NEW.action_id;
    END
    """,
    """
    CREATE TRIGGER dispatch_source_status_insert BEFORE INSERT ON dispatch_attempts
    WHEN NEW.status NOT IN ('pending_claim','claimed','held','withdrawn','rejected')
    BEGIN SELECT RAISE(ABORT,'dispatch source status must be a claim phase'); END
    """,
    """
    CREATE TRIGGER dispatch_source_status_update BEFORE UPDATE OF status ON dispatch_attempts
    WHEN NEW.status NOT IN ('pending_claim','claimed','held','withdrawn','rejected')
    BEGIN SELECT RAISE(ABORT,'dispatch source status must be a claim phase'); END
    """,
    *(
        f"""
        CREATE TRIGGER {table}_project_{name} BEFORE {event} ON {table}
        WHEN EXISTS (
            SELECT 1 FROM assignments
            WHERE id IN ({new_ids}) AND project_id IS NOT NEW.project_id
        )
        BEGIN SELECT RAISE(ABORT,'project differs from the chat'); END
        """
        for table, new_ids, columns in (
            ("work_entries", "NEW.assignment_id", "assignment_id"),
            ("dispatch_attempts", "NEW.assignment_id", "assignment_id"),
            (
                "launch_reservations",
                "NEW.predecessor_id, NEW.successor_id",
                "predecessor_id, successor_id",
            ),
        )
        for name, event in (
            ("insert", "INSERT"),
            ("update", f"UPDATE OF project_id, {columns}"),
        )
    ),
)


def _migrate_v12(conn: sqlite3.Connection) -> None:
    # Runs with foreign keys off. Triggers go first and come back last: renaming a table
    # fails while a trigger names a table that is missing.
    for trigger in (
        "dispatch_review_on_decision",
        "launch_hold_new_delivery",
        "dispatch_source_status_insert",
        "dispatch_source_status_update",
    ):
        conn.execute(f"DROP TRIGGER IF EXISTS {trigger}")
    for statement in _V12_CLEANUP:
        conn.execute(statement)
    for table, definition, columns in _V12_TABLES:
        conn.execute(definition)
        conn.execute(f"INSERT INTO {table}_v12 ({columns}) SELECT {columns} FROM {table}")
        conn.execute(f"DROP TABLE {table}")
        conn.execute(f"ALTER TABLE {table}_v12 RENAME TO {table}")
    conn.execute("DROP TABLE outcomes")
    for statement in _V12_INDEXES_AND_TRIGGERS:
        conn.execute(statement)


def _migrate_v13(conn: sqlite3.Connection) -> None:
    conn.execute("ALTER TABLE dispatch_attempts ADD COLUMN v11_request_fields TEXT")


def _migrate_v14(conn: sqlite3.Connection) -> None:
    conn.execute("ALTER TABLE projects ADD COLUMN primary_workspace TEXT NULL")


def _v11_dispatches(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    # Retain only the fields needed to verify the original request, never a new instruction.
    return conn.execute("""
        SELECT action_id, operation_id, receipt_id, payload_digest, outcome_id, required_inputs_json
        FROM dispatch_attempts WHERE receipt_check='verified' AND receipt_id IS NOT NULL
    """).fetchall()


def _saved_v11_dispatches(path: Path, owner: str) -> list[sqlite3.Row]:
    backup = path.with_name(f"{path.stem}.v11{path.suffix}")
    if backup.is_symlink() or not backup.is_file():
        return []
    try:
        with contextlib.closing(sqlite3.connect(
            backup.absolute().as_uri() + "?mode=ro", uri=True,
        )) as source:
            source.row_factory = sqlite3.Row
            source.execute("PRAGMA trusted_schema=OFF")
            meta = source.execute("SELECT version, owner_store_id FROM schema_meta").fetchall()
            if len(meta) == 1 and tuple(meta[0]) == (11, owner):
                return _v11_dispatches(source)
    except sqlite3.Error:
        # Without original evidence the dispatcher keeps the delivery unconfirmed.
        return []
    return []


_MIGRATIONS: dict[int, Callable[[sqlite3.Connection], None]] = {
    1: _migrate_v1,
    2: _migrate_v2,
    3: _migrate_v3,
    4: _migrate_v4,
    5: _migrate_v5,
    6: _migrate_v6,
    7: _migrate_v7,
    8: _migrate_v8,
    9: _migrate_v9,
    10: _migrate_v10,
    11: _migrate_v11,
    12: _migrate_v12,
    13: _migrate_v13,
    14: _migrate_v14,
}


def _col_str(row: sqlite3.Row, key: str) -> str:
    value: object = row[key]
    if not isinstance(value, str):
        raise SchemaMigrationError(f"Expected string column {key!r}")
    return value


def _col_opt_str(row: sqlite3.Row, key: str) -> str | None:
    value: object = row[key]
    if value is None:
        return None
    if not isinstance(value, str):
        raise SchemaMigrationError(f"Expected nullable string column {key!r}")
    return value


def _col_int(row: sqlite3.Row, key: str) -> int:
    value: object = row[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise SchemaMigrationError(f"Expected integer column {key!r}")
    return value


def _col_opt_int(row: sqlite3.Row, key: str) -> int | None:
    value: object = row[key]
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise SchemaMigrationError(f"Expected nullable integer column {key!r}")
    return value


def _col_bool(row: sqlite3.Row, key: str) -> bool:
    value = _col_int(row, key)
    if value not in (0, 1):
        raise SchemaMigrationError(f"Expected boolean 0/1 column {key!r}")
    return value == 1


def _has_primary_workspace_column(conn: sqlite3.Connection) -> bool:
    cols = conn.execute("PRAGMA table_info(projects)").fetchall()
    return any(str(row[1]) == "primary_workspace" for row in cols)


def _row_to_project(row: sqlite3.Row) -> ProjectRecord:
    refs_json = _col_str(row, "workspace_refs_json")
    workspace_refs = _STRING_LIST_ADAPTER.validate_json(refs_json)
    primary_workspace = (
        _col_opt_str(row, "primary_workspace") if "primary_workspace" in row.keys() else None
    )
    return ProjectRecord(
        id=_col_str(row, "id"),
        name=_col_str(row, "name"),
        purpose=_col_str(row, "purpose"),
        primary_workspace=primary_workspace,
        workspace_refs=workspace_refs,
        archived=_col_bool(row, "archived"),
        revision=_col_int(row, "revision"),
        created_at=datetime.fromisoformat(_col_str(row, "created_at")),
        updated_at=datetime.fromisoformat(_col_str(row, "updated_at")),
    )


def _row_to_assignment(row: sqlite3.Row) -> AssignmentRecord:
    ended_at_raw = _col_opt_str(row, "ended_at")
    archived_raw = _col_opt_str(row, "archived_at")
    return AssignmentRecord(
        id=_col_str(row, "id"),
        project_id=_col_opt_str(row, "project_id"),
        role=_col_str(row, "role"),
        origin=SourceOrigin(
            store_identity=_col_str(row, "store_identity"),
            session_key=_col_str(row, "session_key"),
            incarnation=_col_str(row, "incarnation"),
            generation=_col_int(row, "generation"),
        ),
        started_source_revision=_col_int(row, "started_source_revision"),
        ended_source_revision=_col_opt_int(row, "ended_source_revision"),
        active=_col_bool(row, "active"),
        revision=_col_int(row, "revision"),
        started_at=datetime.fromisoformat(_col_str(row, "started_at")),
        ended_at=datetime.fromisoformat(ended_at_raw) if ended_at_raw is not None else None,
        archived_at=(
            datetime.fromisoformat(archived_raw) if archived_raw is not None else None
        ),
    )


def _parse_entry_kind(value: str) -> WorkEntryKind:
    if value == "result":
        return "result"
    if value == "note":
        return "note"
    raise SchemaMigrationError(f"Invalid work entry kind {value!r}")


def _row_to_work_entry(row: sqlite3.Row) -> WorkEntryRecord:
    payload = WorkEntryPayload.model_validate_json(_col_str(row, "payload_json"))
    return WorkEntryRecord(
        id=_col_str(row, "id"),
        project_id=_col_opt_str(row, "project_id"),
        assignment_id=_col_opt_str(row, "assignment_id"),
        kind=_parse_entry_kind(_col_str(row, "kind")),
        actor_kind=_col_str(row, "actor_kind"),
        actor_id=_col_str(row, "actor_id"),
        operation_id=_col_opt_str(row, "operation_id"),
        subject=_col_opt_str(row, "subject"),
        prior_entry_id=_col_opt_str(row, "prior_entry_id"),
        revision=_col_int(row, "revision"),
        payload=payload,
        created_at=datetime.fromisoformat(_col_str(row, "created_at")),
    )


class WorkStore:
    """Async facade over a WAL-mode SQLite database for project work records."""

    def __init__(self, db_path: Path | str, *, owner_store_id: str) -> None:
        self.db_path = Path(db_path).expanduser()
        self.owner_store_id = validate_owner_store_id(owner_store_id)
        self.memory_markers_path = memory_exclusion_markers_path(self.db_path)
        self._init_lock = threading.RLock()
        self._initialized = False
        self._markers_lock = threading.Lock()
        self._marker_keys: frozenset[str] | None = None

    @classmethod
    def for_runtime(
        cls, runtime_data_root: Path | str, *, owner_store_id: str
    ) -> WorkStore:
        """Build a ``WorkStore`` rooted at ``<runtime_data_root>/projects/<owner_store_id>/work.db``."""
        return cls(
            work_db_path(runtime_data_root, owner_store_id),
            owner_store_id=owner_store_id,
        )

    def _connect(self, *, create_parent: bool = False) -> sqlite3.Connection:
        if create_parent:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            self.db_path,
            timeout=5.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        return conn

    @contextlib.contextmanager
    def _transaction(
        self, conn: sqlite3.Connection, *, write: bool
    ) -> Generator[sqlite3.Connection, None, None]:
        conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        try:
            yield conn
            if write:
                # Record linked sessions before the link can commit, so memory
                # isolation never depends on this database staying readable.
                self._sync_memory_markers_in_tx(conn)
        except BaseException:
            with contextlib.suppress(sqlite3.Error):
                conn.execute("ROLLBACK")
            raise
        else:
            conn.execute("COMMIT")

    def _sync_memory_markers_in_tx(self, conn: sqlite3.Connection) -> None:
        try:
            rows = conn.execute(_MEMORY_MARKERS_SQL).fetchall()
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc):
                return
            raise
        keys = frozenset(str(row[0]) for row in rows)
        with self._markers_lock:
            if self._marker_keys is not None and keys <= self._marker_keys:
                return
            try:
                existing = read_memory_exclusion_markers(self.memory_markers_path)
            except MemoryExclusionMarkersError:
                # The database is authoritative while it is readable.
                existing = None
            merged = keys | (existing or frozenset())
            if existing is None or not keys <= existing:
                _write_memory_exclusion_markers(self.memory_markers_path, merged)
            self._marker_keys = merged

    def _initialize_sync(self) -> int:
        with self._init_lock:
            version = self._migrate_sync()
            # Only after COMMIT: a failed commit must leave initialization pending.
            self._initialized = True
            return version

    def _migrate_sync(self) -> int:
        with self._init_lock:
            with contextlib.closing(self._connect(create_parent=True)) as conn:
                with _foreign_keys_off(conn), self._transaction(conn, write=True):
                    table_rows = conn.execute(
                        "SELECT name FROM sqlite_master "
                        "WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
                    ).fetchall()
                    existing_tables = {_col_str(row, "name") for row in table_rows}
                    now_iso = utc_now().isoformat()

                    if "schema_meta" not in existing_tables:
                        if existing_tables:
                            raise SchemaMigrationError(
                                "Refusing to initialize work store: existing tables lack schema_meta"
                            )
                        conn.execute(
                            """
                            CREATE TABLE schema_meta (
                                singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
                                version INTEGER NOT NULL CHECK (version >= 1),
                                owner_store_id TEXT NOT NULL
                                    CHECK (length(trim(owner_store_id)) > 0),
                                updated_at TEXT NOT NULL
                            )
                            """
                        )
                        for target in range(1, CURRENT_SCHEMA_VERSION + 1):
                            _MIGRATIONS[target](conn)
                        _check_foreign_keys(conn)
                        conn.execute(
                            "INSERT INTO schema_meta "
                            "(singleton_id, version, owner_store_id, updated_at) "
                            "VALUES (1, ?, ?, ?)",
                            (CURRENT_SCHEMA_VERSION, self.owner_store_id, now_iso),
                        )
                        return CURRENT_SCHEMA_VERSION

                    meta_rows = conn.execute(
                        "SELECT singleton_id, version, owner_store_id FROM schema_meta"
                    ).fetchall()
                    if len(meta_rows) != 1:
                        raise SchemaMigrationError(
                            f"Invalid schema_meta row count: {len(meta_rows)}"
                        )
                    meta = meta_rows[0]
                    stored_version = _col_int(meta, "version")
                    stored_owner = _col_str(meta, "owner_store_id")
                    if stored_owner != self.owner_store_id:
                        raise NamespaceMismatchError(
                            f"Work store belongs to namespace {stored_owner!r}, "
                            f"cannot open as {self.owner_store_id!r}"
                        )
                    if stored_version > CURRENT_SCHEMA_VERSION:
                        raise UnsupportedSchemaVersionError(
                            f"Work store schema version {stored_version} is newer than "
                            f"supported version {CURRENT_SCHEMA_VERSION}"
                        )
                    if stored_version < 1:
                        raise SchemaMigrationError(
                            f"Invalid work store schema version: {stored_version}"
                        )
                    if stored_version < CURRENT_SCHEMA_VERSION:
                        if stored_version < _BACKUP_BEFORE_VERSION:
                            _backup_database(self.db_path, stored_version)
                        prior: list[sqlite3.Row] = []
                        for target in range(stored_version + 1, CURRENT_SCHEMA_VERSION + 1):
                            if target == 12 and CURRENT_SCHEMA_VERSION >= 13:
                                prior = _v11_dispatches(conn)
                            if target == 13 and stored_version == 12:
                                prior = _saved_v11_dispatches(self.db_path, self.owner_store_id)
                            _MIGRATIONS[target](conn)
                            if target == 13:
                                conn.executemany("""
                                    UPDATE dispatch_attempts SET v11_request_fields=json_object(
                                        'outcome_id', :outcome_id, 'required_inputs', json(:required_inputs_json))
                                    WHERE action_id=:action_id AND operation_id=:operation_id
                                      AND receipt_id=:receipt_id AND payload_digest=:payload_digest
                                      AND json_valid(:required_inputs_json)
                                """, [dict(row) for row in prior])
                        _check_foreign_keys(conn)
                        conn.execute(
                            "UPDATE schema_meta SET version = ?, updated_at = ? "
                            "WHERE singleton_id = 1",
                            (CURRENT_SCHEMA_VERSION, now_iso),
                        )
                    return CURRENT_SCHEMA_VERSION

    def _ensure_initialized_sync(self) -> None:
        if self._initialized:
            return
        self._initialize_sync()

    async def initialize(self) -> int:
        """Initialize or migrate the SQLite store and verify its namespace."""
        return await asyncio.to_thread(self._initialize_sync)

    async def schema_version(self) -> int:
        """Return the verified schema version stored in ``schema_meta``."""
        return await asyncio.to_thread(self._schema_version_sync)

    def _schema_version_sync(self) -> int:
        self._ensure_initialized_sync()
        with contextlib.closing(self._connect()) as conn:
            with self._transaction(conn, write=False):
                row = conn.execute(
                    "SELECT version FROM schema_meta WHERE singleton_id = 1"
                ).fetchone()
                if row is None:
                    raise SchemaMigrationError("schema_meta row missing")
                return _col_int(row, "version")

    def run_read_sync(self, fn: Callable[[sqlite3.Connection], _T]) -> _T:
        """Execute a synchronous read transaction against the initialized work store."""
        self._ensure_initialized_sync()
        with contextlib.closing(self._connect()) as conn:
            with self._transaction(conn, write=False):
                return fn(conn)

    def run_write_sync(self, fn: Callable[[sqlite3.Connection], _T]) -> _T:
        """Execute a synchronous IMMEDIATE write transaction against the work store."""
        self._ensure_initialized_sync()
        with contextlib.closing(self._connect()) as conn:
            with self._transaction(conn, write=True):
                return fn(conn)

    async def run_read(self, fn: Callable[[sqlite3.Connection], _T]) -> _T:
        """Execute ``fn(conn)`` inside an async read transaction on ``work.db``."""
        return await asyncio.to_thread(self.run_read_sync, fn)

    async def run_write(self, fn: Callable[[sqlite3.Connection], _T]) -> _T:
        """Execute ``fn(conn)`` inside an async IMMEDIATE write transaction on ``work.db``."""
        return await asyncio.to_thread(self.run_write_sync, fn)

    # ------------------------------------------------------------------
    # Projects
    # ------------------------------------------------------------------

    async def create_project(
        self,
        *,
        name: str,
        purpose: str = "",
        primary_workspace: str | None = None,
        workspace_refs: Sequence[str] = (),
        project_id: str | None = None,
        archived: bool = False,
    ) -> ProjectRecord:
        """Create and persist a new project record."""
        return await asyncio.to_thread(
            self._create_project_sync,
            name=name,
            purpose=purpose,
            primary_workspace=primary_workspace,
            workspace_refs=list(workspace_refs),
            project_id=project_id,
            archived=archived,
        )

    def _create_project_sync(
        self,
        *,
        name: str,
        purpose: str,
        primary_workspace: str | None,
        workspace_refs: list[str],
        project_id: str | None,
        archived: bool,
    ) -> ProjectRecord:
        now = utc_now()
        effective_primary = (
            primary_workspace
            if primary_workspace is not None
            else (workspace_refs[0] if len(workspace_refs) == 1 else None)
        )
        record = ProjectRecord(
            id=project_id or _new_id("proj"),
            name=name,
            purpose=purpose,
            primary_workspace=effective_primary,
            workspace_refs=workspace_refs,
            archived=archived,
            revision=1,
            created_at=now,
            updated_at=now,
        )
        self._ensure_initialized_sync()
        with contextlib.closing(self._connect()) as conn:
            with self._transaction(conn, write=True):
                existing = conn.execute(
                    "SELECT 1 FROM projects WHERE id = ?", (record.id,)
                ).fetchone()
                if existing is not None:
                    raise WorkStoreInvariantError(f"Project {record.id!r} already exists")
                if _has_primary_workspace_column(conn):
                    conn.execute(
                        """
                        INSERT INTO projects (
                            id, name, purpose, primary_workspace, workspace_refs_json,
                            archived, revision, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            record.id,
                            record.name,
                            record.purpose,
                            record.primary_workspace,
                            json.dumps(record.workspace_refs),
                            1 if record.archived else 0,
                            record.revision,
                            record.created_at.isoformat(),
                            record.updated_at.isoformat(),
                        ),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO projects (
                            id, name, purpose, workspace_refs_json,
                            archived, revision, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            record.id,
                            record.name,
                            record.purpose,
                            json.dumps(record.workspace_refs),
                            1 if record.archived else 0,
                            record.revision,
                            record.created_at.isoformat(),
                            record.updated_at.isoformat(),
                        ),
                    )
        return record

    async def get_project(self, project_id: str) -> ProjectRecord | None:
        """Fetch one project by ID, or ``None`` if absent."""
        return await asyncio.to_thread(self._get_project_sync, project_id)

    def _get_project_sync(self, project_id: str) -> ProjectRecord | None:
        self._ensure_initialized_sync()
        with contextlib.closing(self._connect()) as conn:
            with self._transaction(conn, write=False):
                row = conn.execute(
                    "SELECT * FROM projects WHERE id = ?", (project_id,)
                ).fetchone()
                return _row_to_project(row) if row is not None else None

    async def list_projects(self, *, include_archived: bool = False) -> list[ProjectRecord]:
        """List projects ordered by creation/update determinism."""
        return await asyncio.to_thread(
            self._list_projects_sync, include_archived=include_archived
        )

    def _list_projects_sync(self, *, include_archived: bool) -> list[ProjectRecord]:
        self._ensure_initialized_sync()
        with contextlib.closing(self._connect()) as conn:
            with self._transaction(conn, write=False):
                if include_archived:
                    rows = conn.execute(
                        "SELECT * FROM projects ORDER BY created_at ASC, id ASC"
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM projects WHERE archived = 0 ORDER BY created_at ASC, id ASC"
                    ).fetchall()
                return [_row_to_project(row) for row in rows]

    async def update_project(
        self,
        project_id: str,
        *,
        expected_revision: int,
        name: str | None = None,
        purpose: str | None = None,
        primary_workspace: str | None | _UnsetType = _UNSET,
        workspace_refs: Sequence[str] | None = None,
        archived: bool | None = None,
    ) -> ProjectRecord:
        """Update a project using optimistic concurrency on ``expected_revision``."""
        return await asyncio.to_thread(
            self._update_project_sync,
            project_id,
            expected_revision=expected_revision,
            name=name,
            purpose=purpose,
            primary_workspace=primary_workspace,
            workspace_refs=list(workspace_refs) if workspace_refs is not None else None,
            archived=archived,
        )

    def _update_project_sync(
        self,
        project_id: str,
        *,
        expected_revision: int,
        name: str | None,
        purpose: str | None,
        primary_workspace: str | None | _UnsetType,
        workspace_refs: list[str] | None,
        archived: bool | None,
    ) -> ProjectRecord:
        self._ensure_initialized_sync()
        with contextlib.closing(self._connect()) as conn:
            with self._transaction(conn, write=True):
                row = conn.execute(
                    "SELECT * FROM projects WHERE id = ?", (project_id,)
                ).fetchone()
                if row is None:
                    raise RecordNotFoundError(f"Project {project_id!r} not found")
                current = _row_to_project(row)
                if current.revision != expected_revision:
                    raise RevisionConflictError(
                        f"Project {project_id!r} revision is {current.revision}, "
                        f"expected {expected_revision}"
                    )
                now = utc_now()
                next_refs = (
                    current.workspace_refs if workspace_refs is None else workspace_refs
                )
                if isinstance(primary_workspace, _UnsetType):
                    next_primary = current.primary_workspace
                    if next_primary is not None and next_primary not in next_refs:
                        next_primary = next_refs[0] if len(next_refs) == 1 else None
                    elif next_primary is None and workspace_refs is not None and len(next_refs) == 1:
                        next_primary = next_refs[0]
                else:
                    next_primary = primary_workspace
                updated = ProjectRecord(
                    id=current.id,
                    name=current.name if name is None else name,
                    purpose=current.purpose if purpose is None else purpose,
                    primary_workspace=next_primary,
                    workspace_refs=next_refs,
                    archived=current.archived if archived is None else archived,
                    revision=current.revision + 1,
                    created_at=current.created_at,
                    updated_at=now,
                )
                if _has_primary_workspace_column(conn):
                    cursor = conn.execute(
                        """
                        UPDATE projects
                        SET name = ?, purpose = ?, primary_workspace = ?, workspace_refs_json = ?,
                            archived = ?, revision = ?, updated_at = ?
                        WHERE id = ? AND revision = ?
                        """,
                        (
                            updated.name,
                            updated.purpose,
                            updated.primary_workspace,
                            json.dumps(updated.workspace_refs),
                            1 if updated.archived else 0,
                            updated.revision,
                            updated.updated_at.isoformat(),
                            project_id,
                            expected_revision,
                        ),
                    )
                else:
                    cursor = conn.execute(
                        """
                        UPDATE projects
                        SET name = ?, purpose = ?, workspace_refs_json = ?,
                            archived = ?, revision = ?, updated_at = ?
                        WHERE id = ? AND revision = ?
                        """,
                        (
                            updated.name,
                            updated.purpose,
                            json.dumps(updated.workspace_refs),
                            1 if updated.archived else 0,
                            updated.revision,
                            updated.updated_at.isoformat(),
                            project_id,
                            expected_revision,
                        ),
                    )
                if cursor.rowcount != 1:
                    raise RevisionConflictError(
                        f"Project {project_id!r} was modified concurrently"
                    )
                return updated

    # ------------------------------------------------------------------
    # Assignments & non-creating session linking
    # ------------------------------------------------------------------

    async def link_session(
        self,
        *,
        origin: SourceOriginLike,
        project_id: str | None,
        role: str,
        started_source_revision: int = 0,
        retire_existing: bool = False,
        ended_source_revision: int | None = None,
        expected_assignment_revision: int | None = None,
        assignment_id: str | None = None,
    ) -> AssignmentRecord:
        """Link a validated canonical ``SourceOrigin`` to a project without creating sessions.

        If ``retire_existing`` is ``True``, any currently active assignment for
        ``(origin.store_identity, origin.session_key)`` is atomically retired in the
        same transaction while retaining historical links.
        """
        validated_origin = SourceOrigin.from_origin(origin)
        return await asyncio.to_thread(
            self._link_session_sync,
            origin=validated_origin,
            project_id=project_id,
            role=role,
            started_source_revision=started_source_revision,
            retire_existing=retire_existing,
            ended_source_revision=ended_source_revision,
            expected_assignment_revision=expected_assignment_revision,
            assignment_id=assignment_id,
        )

    async def link_existing_session(
        self,
        *,
        source_reader: SavedSourceReader,
        session_key: str,
        project_id: str | None,
        role: str,
        retire_existing: bool = False,
        ended_source_revision: int | None = None,
        expected_assignment_revision: int | None = None,
        assignment_id: str | None = None,
    ) -> AssignmentRecord:
        """Look up an existing session via non-creating ``SavedSourceReader`` and link it.

        Never calls ``SessionManager.get_or_create``. Raises ``RecordNotFoundError``
        when no saved canonical session exists for ``session_key``.
        """
        metadata = await asyncio.to_thread(source_reader.read_saved_source_metadata, session_key)
        if metadata is None:
            raise RecordNotFoundError(
                f"No existing saved session source found for key {session_key!r}"
            )
        origin = SourceOrigin.from_origin(metadata.state)
        return await self.link_session(
            origin=origin,
            project_id=project_id,
            role=role,
            started_source_revision=metadata.state.revision,
            retire_existing=retire_existing,
            ended_source_revision=ended_source_revision,
            expected_assignment_revision=expected_assignment_revision,
            assignment_id=assignment_id,
        )

    def _link_session_sync(
        self,
        *,
        origin: SourceOrigin,
        project_id: str | None,
        role: str,
        started_source_revision: int,
        retire_existing: bool,
        ended_source_revision: int | None,
        expected_assignment_revision: int | None,
        assignment_id: str | None,
    ) -> AssignmentRecord:
        now = utc_now()
        record = AssignmentRecord(
            id=assignment_id or _new_id("asg"),
            project_id=project_id,
            role=role,
            origin=origin,
            started_source_revision=started_source_revision,
            ended_source_revision=None,
            active=True,
            revision=1,
            started_at=now,
            ended_at=None,
        )
        self._ensure_initialized_sync()
        with contextlib.closing(self._connect()) as conn:
            with self._transaction(conn, write=True):
                if conn.execute(
                    "SELECT 1 FROM projects WHERE id = ?", (record.project_id,)
                ).fetchone() is None and record.project_id is not None:
                    raise RecordNotFoundError(f"Project {record.project_id!r} not found")
                if conn.execute(
                    "SELECT 1 FROM assignments WHERE id = ?", (record.id,)
                ).fetchone() is not None:
                    raise WorkStoreInvariantError(f"Assignment {record.id!r} already exists")

                active_row = conn.execute(
                    """
                    SELECT * FROM assignments
                    WHERE store_identity = ? AND session_key = ? AND active = 1
                    """,
                    (record.origin.store_identity, record.origin.session_key),
                ).fetchone()
                if active_row is not None:
                    existing = _row_to_assignment(active_row)
                    if not retire_existing:
                        raise ActiveAssignmentConflictError(
                            f"Session ({record.origin.store_identity}, "
                            f"{record.origin.session_key}) already has active assignment "
                            f"{existing.id!r}"
                        )
                    if (
                        expected_assignment_revision is not None
                        and existing.revision != expected_assignment_revision
                    ):
                        raise RevisionConflictError(
                            f"Active assignment {existing.id!r} revision is {existing.revision}, "
                            f"expected {expected_assignment_revision}"
                        )
                    if (
                        ended_source_revision is not None
                        and ended_source_revision < existing.started_source_revision
                    ):
                        raise WorkStoreInvariantError(
                            "ended_source_revision cannot precede started_source_revision"
                        )
                    retire_cursor = conn.execute(
                        """
                        UPDATE assignments
                        SET active = 0, ended_at = ?, ended_source_revision = ?,
                            revision = revision + 1
                        WHERE id = ? AND revision = ? AND active = 1
                        """,
                        (
                            now.isoformat(),
                            ended_source_revision,
                            existing.id,
                            existing.revision,
                        ),
                    )
                    if retire_cursor.rowcount != 1:
                        raise RevisionConflictError(
                            f"Active assignment {existing.id!r} changed concurrently"
                        )
                elif expected_assignment_revision is not None:
                    raise RecordNotFoundError(
                        "Expected active assignment to retire was not found"
                    )

                conn.execute(
                    """
                    INSERT INTO assignments (
                        id, project_id, role,
                        store_identity, session_key, incarnation, generation,
                        started_source_revision, ended_source_revision,
                        active, revision, started_at, ended_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, 1, ?, ?, NULL)
                    """,
                    (
                        record.id,
                        record.project_id,
                        record.role,
                        record.origin.store_identity,
                        record.origin.session_key,
                        record.origin.incarnation,
                        record.origin.generation,
                        record.started_source_revision,
                        record.revision,
                        record.started_at.isoformat(),
                    ),
                )
        return record

    async def get_assignment(self, assignment_id: str) -> AssignmentRecord | None:
        """Fetch one assignment by ID, or ``None`` if absent."""
        return await asyncio.to_thread(self._get_assignment_sync, assignment_id)

    def _get_assignment_sync(self, assignment_id: str) -> AssignmentRecord | None:
        self._ensure_initialized_sync()
        with contextlib.closing(self._connect()) as conn:
            with self._transaction(conn, write=False):
                row = conn.execute(
                    "SELECT * FROM assignments WHERE id = ?", (assignment_id,)
                ).fetchone()
                return _row_to_assignment(row) if row is not None else None

    async def get_active_assignment_for_session(
        self, store_identity: str, session_key: str
    ) -> AssignmentRecord | None:
        """Fetch the single active assignment for ``(store_identity, session_key)``."""
        return await asyncio.to_thread(
            self._get_active_assignment_for_session_sync, store_identity, session_key
        )

    def _get_active_assignment_for_session_sync(
        self, store_identity: str, session_key: str
    ) -> AssignmentRecord | None:
        self._ensure_initialized_sync()
        with contextlib.closing(self._connect()) as conn:
            with self._transaction(conn, write=False):
                row = conn.execute(
                    """
                    SELECT * FROM assignments
                    WHERE store_identity = ? AND session_key = ? AND active = 1
                    """,
                    (store_identity, session_key),
                ).fetchone()
                return _row_to_assignment(row) if row is not None else None

    async def standalone_work(self) -> tuple[list[AssignmentRecord], list[WorkEntryRecord]]:
        """Read only active standalone chats and their reports in one snapshot."""
        def read(conn: sqlite3.Connection) -> tuple[list[AssignmentRecord], list[WorkEntryRecord]]:
            chats = [_row_to_assignment(row) for row in conn.execute(
                "SELECT * FROM assignments WHERE active=1 AND project_id IS NULL ORDER BY started_at DESC"
            )]
            entries = [_row_to_work_entry(row) for row in conn.execute(
                """SELECT w.* FROM work_entries w JOIN assignments a ON a.id=w.assignment_id
                   WHERE w.project_id IS NULL AND a.active=1 AND a.project_id IS NULL
                   ORDER BY w.created_at, w.id"""
            )] if chats else []
            return chats, entries
        return await self.run_read(read)

    async def list_assignments(
        self,
        *,
        project_id: str | None = None,
        session_key: str | None = None,
        active_only: bool = False,
    ) -> list[AssignmentRecord]:
        """List assignments, preserving historical inactive links unless ``active_only``."""
        return await asyncio.to_thread(
            self._list_assignments_sync,
            project_id=project_id,
            session_key=session_key,
            active_only=active_only,
        )

    def _list_assignments_sync(
        self,
        *,
        project_id: str | None,
        session_key: str | None,
        active_only: bool,
    ) -> list[AssignmentRecord]:
        self._ensure_initialized_sync()
        clauses: list[str] = []
        params: list[object] = []
        if project_id is not None:
            clauses.append("project_id = ?")
            params.append(project_id)
        if session_key is not None:
            clauses.append("session_key = ?")
            params.append(session_key)
        if active_only:
            clauses.append("active = 1")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM assignments {where} ORDER BY started_at ASC, id ASC"
        with contextlib.closing(self._connect()) as conn:
            with self._transaction(conn, write=False):
                rows = conn.execute(sql, tuple(params)).fetchall()
                return [_row_to_assignment(row) for row in rows]

    async def retire_assignment(
        self,
        assignment_id: str,
        *,
        expected_revision: int,
        ended_source_revision: int | None = None,
    ) -> AssignmentRecord:
        """Retire an active assignment while retaining its historical record."""
        return await asyncio.to_thread(
            self._retire_assignment_sync,
            assignment_id,
            expected_revision=expected_revision,
            ended_source_revision=ended_source_revision,
        )

    def _retire_assignment_sync(
        self,
        assignment_id: str,
        *,
        expected_revision: int,
        ended_source_revision: int | None,
    ) -> AssignmentRecord:
        self._ensure_initialized_sync()
        with contextlib.closing(self._connect()) as conn:
            with self._transaction(conn, write=True):
                row = conn.execute(
                    "SELECT * FROM assignments WHERE id = ?", (assignment_id,)
                ).fetchone()
                if row is None:
                    raise RecordNotFoundError(f"Assignment {assignment_id!r} not found")
                current = _row_to_assignment(row)
                if current.revision != expected_revision:
                    raise RevisionConflictError(
                        f"Assignment {assignment_id!r} revision is {current.revision}, "
                        f"expected {expected_revision}"
                    )
                if not current.active:
                    raise WorkStoreInvariantError(
                        f"Assignment {assignment_id!r} is already retired"
                    )
                now = utc_now()
                retired = AssignmentRecord(
                    id=current.id,
                    project_id=current.project_id,
                    role=current.role,
                    origin=current.origin,
                    started_source_revision=current.started_source_revision,
                    ended_source_revision=ended_source_revision,
                    active=False,
                    revision=current.revision + 1,
                    started_at=current.started_at,
                    ended_at=now,
                    archived_at=current.archived_at,
                )
                cursor = conn.execute(
                    """
                    UPDATE assignments
                    SET active = 0, ended_source_revision = ?, ended_at = ?, revision = ?
                    WHERE id = ? AND revision = ? AND active = 1
                    """,
                    (
                        retired.ended_source_revision,
                        retired.ended_at.isoformat() if retired.ended_at is not None else None,
                        retired.revision,
                        assignment_id,
                        expected_revision,
                    ),
                )
                if cursor.rowcount != 1:
                    raise RevisionConflictError(
                        f"Assignment {assignment_id!r} was modified concurrently"
                    )
                return retired

    async def update_assignment(
        self,
        assignment_id: str,
        *,
        expected_revision: int,
        role: str | None = None,
    ) -> AssignmentRecord:
        """Update an active assignment's role."""
        return await asyncio.to_thread(
            self._update_assignment_sync,
            assignment_id,
            expected_revision=expected_revision,
            role=role,
        )

    def _update_assignment_sync(
        self,
        assignment_id: str,
        *,
        expected_revision: int,
        role: str | None,
    ) -> AssignmentRecord:
        self._ensure_initialized_sync()
        with contextlib.closing(self._connect()) as conn:
            with self._transaction(conn, write=True):
                row = conn.execute(
                    "SELECT * FROM assignments WHERE id = ?", (assignment_id,)
                ).fetchone()
                if row is None:
                    raise RecordNotFoundError(f"Assignment {assignment_id!r} not found")
                current = _row_to_assignment(row)
                if current.revision != expected_revision:
                    raise RevisionConflictError(
                        f"Assignment {assignment_id!r} revision is {current.revision}, "
                        f"expected {expected_revision}"
                    )
                if not current.active:
                    raise WorkStoreInvariantError(
                        f"Cannot update retired assignment {assignment_id!r}"
                    )
                updated = AssignmentRecord(
                    id=current.id,
                    project_id=current.project_id,
                    role=current.role if role is None else role,
                    origin=current.origin,
                    started_source_revision=current.started_source_revision,
                    ended_source_revision=current.ended_source_revision,
                    active=current.active,
                    revision=current.revision + 1,
                    started_at=current.started_at,
                    ended_at=current.ended_at,
                    archived_at=current.archived_at,
                )
                cursor = conn.execute(
                    """
                    UPDATE assignments
                    SET role = ?, revision = ?
                    WHERE id = ? AND revision = ? AND active = 1
                    """,
                    (
                        updated.role,
                        updated.revision,
                        assignment_id,
                        expected_revision,
                    ),
                )
                if cursor.rowcount != 1:
                    raise RevisionConflictError(
                        f"Assignment {assignment_id!r} was modified concurrently"
                    )
                return updated

    # ------------------------------------------------------------------
    # Work entries & Increment-1 fixture helpers
    # ------------------------------------------------------------------

    async def append_work_entry(
        self,
        *,
        project_id: str | None,
        kind: WorkEntryKind,
        actor_kind: str,
        actor_id: str,
        payload: WorkEntryPayload,
        assignment_id: str | None = None,
        operation_id: str | None = None,
        subject: str | None = None,
        prior_entry_id: str | None = None,
        revision: int = 1,
        entry_id: str | None = None,
        created_at: datetime | None = None,
    ) -> WorkEntryRecord:
        """Append a work entry after validating project, assignment, and origin."""
        return await asyncio.to_thread(
            self._insert_work_entry_sync,
            project_id=project_id,
            kind=kind,
            actor_kind=actor_kind,
            actor_id=actor_id,
            payload=payload,
            assignment_id=assignment_id,
            operation_id=operation_id,
            subject=subject,
            prior_entry_id=prior_entry_id,
            revision=revision,
            entry_id=entry_id,
            created_at=created_at,
            is_fixture=False,
        )

    async def seed_fixture_entry(
        self,
        *,
        project_id: str | None,
        kind: WorkEntryKind,
        payload: WorkEntryPayload,
        actor_kind: str = "fixture",
        actor_id: str = "increment1-fixture",
        assignment_id: str | None = None,
        operation_id: str | None = None,
        subject: str | None = None,
        prior_entry_id: str | None = None,
        revision: int = 1,
        entry_id: str | None = None,
        created_at: datetime | None = None,
    ) -> WorkEntryRecord:
        """Seed an isolated Increment-1 testing fixture entry marked ``is_fixture = 1``."""
        return await asyncio.to_thread(
            self._insert_work_entry_sync,
            project_id=project_id,
            kind=kind,
            actor_kind=actor_kind,
            actor_id=actor_id,
            payload=payload,
            assignment_id=assignment_id,
            operation_id=operation_id,
            subject=subject,
            prior_entry_id=prior_entry_id,
            revision=revision,
            entry_id=entry_id,
            created_at=created_at,
            is_fixture=True,
        )

    async def clear_fixtures(self) -> int:
        """Remove all Increment-1 fixture work entries and return the deleted count."""
        return await asyncio.to_thread(self._clear_fixtures_sync)

    def _clear_fixtures_sync(self) -> int:
        self._ensure_initialized_sync()
        with contextlib.closing(self._connect()) as conn:
            with self._transaction(conn, write=True):
                conn.execute(
                    "UPDATE work_entries SET prior_entry_id = NULL WHERE is_fixture = 1"
                )
                cursor = conn.execute("DELETE FROM work_entries WHERE is_fixture = 1")
                return cursor.rowcount

    def _insert_work_entry_sync(
        self,
        *,
        project_id: str | None,
        kind: WorkEntryKind,
        actor_kind: str,
        actor_id: str,
        payload: WorkEntryPayload,
        assignment_id: str | None,
        operation_id: str | None,
        subject: str | None,
        prior_entry_id: str | None,
        revision: int,
        entry_id: str | None,
        created_at: datetime | None,
        is_fixture: bool,
    ) -> WorkEntryRecord:
        record = WorkEntryRecord(
            id=entry_id or _new_id("ent"),
            project_id=project_id,
            assignment_id=assignment_id,
            kind=kind,
            actor_kind=actor_kind,
            actor_id=actor_id,
            operation_id=operation_id,
            subject=subject,
            prior_entry_id=prior_entry_id,
            revision=revision,
            payload=payload,
            created_at=created_at or utc_now(),
        )
        self._ensure_initialized_sync()
        with contextlib.closing(self._connect()) as conn:
            with self._transaction(conn, write=True):
                self._insert_work_entry_in_tx(conn, record, is_fixture=is_fixture)
        return record

    def _insert_work_entry_in_tx(
        self,
        conn: sqlite3.Connection,
        record: WorkEntryRecord,
        *,
        is_fixture: bool,
    ) -> None:
        if record.project_id is None:
            if record.assignment_id is None:
                raise WorkStoreInvariantError("A WorkEntry needs a Project or a chat")
        elif conn.execute(
            "SELECT 1 FROM projects WHERE id = ?", (record.project_id,)
        ).fetchone() is None:
            raise RecordNotFoundError(f"Project {record.project_id!r} not found")
        if conn.execute(
            "SELECT 1 FROM work_entries WHERE id = ?", (record.id,)
        ).fetchone() is not None:
            raise WorkStoreInvariantError(f"WorkEntry {record.id!r} already exists")

        assignment: AssignmentRecord | None = None
        if record.assignment_id is not None:
            assignment = self._verify_assignment_project_sync(
                conn, assignment_id=record.assignment_id, project_id=record.project_id
            )
        if assignment is not None and record.payload.source_origin is not None:
            if not record.payload.source_origin.same_origin(assignment.origin):
                raise WorkStoreInvariantError(
                    f"WorkEntry source_origin does not match assignment {assignment.id!r} origin"
                )
        if record.prior_entry_id is not None:
            prior = self._verify_entry_project_sync(
                conn, entry_id=record.prior_entry_id, project_id=record.project_id
            )
            # No Project scopes these, so the chat must.
            if record.project_id is None and prior.assignment_id != record.assignment_id:
                raise CrossProjectReferenceError(
                    f"WorkEntry {prior.id!r} belongs to another chat"
                )
        conn.execute(
            """
            INSERT INTO work_entries (
                id, project_id, assignment_id, kind,
                actor_kind, actor_id, operation_id, subject, prior_entry_id,
                revision, payload_json, is_fixture, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.id,
                record.project_id,
                record.assignment_id,
                record.kind,
                record.actor_kind,
                record.actor_id,
                record.operation_id,
                record.subject,
                record.prior_entry_id,
                record.revision,
                record.payload.model_dump_json(),
                1 if is_fixture else 0,
                record.created_at.isoformat(),
            ),
        )

    async def get_work_entry(self, entry_id: str) -> WorkEntryRecord | None:
        """Fetch one work entry by ID, or ``None`` if absent."""
        return await asyncio.to_thread(self._get_work_entry_sync, entry_id)

    def _get_work_entry_sync(self, entry_id: str) -> WorkEntryRecord | None:
        self._ensure_initialized_sync()
        with contextlib.closing(self._connect()) as conn:
            with self._transaction(conn, write=False):
                row = conn.execute(
                    "SELECT * FROM work_entries WHERE id = ?", (entry_id,)
                ).fetchone()
                return _row_to_work_entry(row) if row is not None else None

    async def list_work_entries(
        self,
        *,
        project_id: str | None = None,
        assignment_id: str | None = None,
        kind: WorkEntryKind | None = None,
        include_fixtures: bool = True,
    ) -> list[WorkEntryRecord]:
        """List work entries matching optional filters in chronological order."""
        return await asyncio.to_thread(
            self._list_work_entries_sync,
            project_id=project_id,
            assignment_id=assignment_id,
            kind=kind,
            include_fixtures=include_fixtures,
        )

    def _list_work_entries_sync(
        self,
        *,
        project_id: str | None,
        assignment_id: str | None,
        kind: WorkEntryKind | None,
        include_fixtures: bool,
    ) -> list[WorkEntryRecord]:
        self._ensure_initialized_sync()
        clauses: list[str] = []
        params: list[object] = []
        if project_id is not None:
            clauses.append("project_id = ?")
            params.append(project_id)
        if assignment_id is not None:
            clauses.append("assignment_id = ?")
            params.append(assignment_id)
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        if not include_fixtures:
            clauses.append("is_fixture = 0")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM work_entries {where} ORDER BY created_at ASC, id ASC"
        with contextlib.closing(self._connect()) as conn:
            with self._transaction(conn, write=False):
                rows = conn.execute(sql, tuple(params)).fetchall()
                return [_row_to_work_entry(row) for row in rows]

    # ------------------------------------------------------------------
    # Internal invariant checks
    # ------------------------------------------------------------------

    @staticmethod
    def _verify_assignment_project_sync(
        conn: sqlite3.Connection, *, assignment_id: str, project_id: str | None
    ) -> AssignmentRecord:
        row = conn.execute(
            "SELECT * FROM assignments WHERE id = ?", (assignment_id,)
        ).fetchone()
        if row is None:
            raise RecordNotFoundError(f"Assignment {assignment_id!r} not found")
        assignment = _row_to_assignment(row)
        if assignment.project_id != project_id:
            raise CrossProjectReferenceError(
                f"Assignment {assignment_id!r} belongs to project {assignment.project_id!r}, "
                f"not {project_id!r}"
            )
        return assignment

    @staticmethod
    def _verify_entry_project_sync(
        conn: sqlite3.Connection, *, entry_id: str, project_id: str | None
    ) -> WorkEntryRecord:
        row = conn.execute(
            "SELECT * FROM work_entries WHERE id = ?", (entry_id,)
        ).fetchone()
        if row is None:
            raise RecordNotFoundError(f"WorkEntry {entry_id!r} not found")
        entry = _row_to_work_entry(row)
        if entry.project_id != project_id:
            raise CrossProjectReferenceError(
                f"WorkEntry {entry_id!r} belongs to project {entry.project_id!r}, "
                f"not {project_id!r}"
            )
        return entry


__all__ = [
    "ActiveAssignmentConflictError",
    "CURRENT_SCHEMA_VERSION",
    "CrossProjectReferenceError",
    "NamespaceMismatchError",
    "RecordNotFoundError",
    "RevisionConflictError",
    "SchemaMigrationError",
    "UnsupportedSchemaVersionError",
    "WorkStore",
    "WorkStoreError",
    "WorkStoreInvariantError",
    "validate_owner_store_id",
    "work_db_path",
]
