"""SQLite-backed work store for Increment-1 projects, outcomes, assignments, and entries."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import sqlite3
import threading
import uuid
from collections.abc import Callable, Generator, Sequence
from datetime import datetime
from pathlib import Path
from typing import TypeVar, cast

from pydantic import TypeAdapter

from kohaku.projects.models import (
    AssignmentRecord,
    OutcomeDisposition,
    OutcomeRecord,
    ProjectRecord,
    QuestionStatus,
    SourceOrigin,
    SourceOriginLike,
    WorkEntryKind,
    WorkEntryPayload,
    WorkEntryRecord,
    utc_now,
)
from kohaku.projects.protocols import SavedSourceReader

CURRENT_SCHEMA_VERSION = 11

_T = TypeVar("_T")

_OWNER_STORE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_STRING_LIST_ADAPTER = TypeAdapter(list[str])


class _UnsetType:
    """Sentinel distinguishing omitted optional update arguments from explicit ``None``."""


_UNSET = _UnsetType()


class WorkStoreError(RuntimeError):
    """Base error raised by ``WorkStore``."""


class NamespaceMismatchError(WorkStoreError):
    """Database ``owner_store_id`` does not match the caller's store namespace."""


class UnsupportedSchemaVersionError(WorkStoreError):
    """Database schema version is newer than this code supports."""


class SchemaMigrationError(WorkStoreError):
    """Database metadata or migration state is invalid."""


class RecordNotFoundError(WorkStoreError):
    """Referenced project, outcome, assignment, or work entry does not exist."""


class RevisionConflictError(WorkStoreError):
    """Optimistic concurrency check failed because the record revision changed."""


class WorkStoreInvariantError(WorkStoreError):
    """Operation violated a structural or domain invariant."""


class ActiveAssignmentConflictError(WorkStoreInvariantError):
    """Session origin already holds a different active assignment."""


class CrossProjectReferenceError(WorkStoreInvariantError):
    """Referenced entity belongs to a different project or incompatible outcome."""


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
    "SELECT session_key FROM assignments UNION SELECT session_key FROM memory_exclusions"
)


class MemoryExclusionMarkersError(RuntimeError):
    """The memory exclusion marker file exists but cannot be trusted."""


def memory_exclusion_markers_path(db_path: Path | str) -> Path:
    """Return the marker file kept beside ``work.db``."""
    return Path(db_path).expanduser().parent / MEMORY_EXCLUSION_MARKERS_NAME


def read_memory_exclusion_markers(path: Path | str) -> frozenset[str] | None:
    """Return session keys ever linked to Projects, or ``None`` when no file exists.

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


def _row_to_project(row: sqlite3.Row) -> ProjectRecord:
    refs_json = _col_str(row, "workspace_refs_json")
    workspace_refs = _STRING_LIST_ADAPTER.validate_json(refs_json)
    return ProjectRecord(
        id=_col_str(row, "id"),
        name=_col_str(row, "name"),
        purpose=_col_str(row, "purpose"),
        workspace_refs=workspace_refs,
        archived=_col_bool(row, "archived"),
        revision=_col_int(row, "revision"),
        created_at=datetime.fromisoformat(_col_str(row, "created_at")),
        updated_at=datetime.fromisoformat(_col_str(row, "updated_at")),
    )


def _parse_disposition(value: str) -> OutcomeDisposition:
    if value == "open":
        return "open"
    if value == "accepted":
        return "accepted"
    if value == "cancelled":
        return "cancelled"
    raise SchemaMigrationError(f"Invalid outcome disposition {value!r}")


def _row_to_outcome(row: sqlite3.Row) -> OutcomeRecord:
    return OutcomeRecord(
        id=_col_str(row, "id"),
        project_id=_col_str(row, "project_id"),
        objective=_col_str(row, "objective"),
        criteria=_col_str(row, "criteria"),
        disposition=_parse_disposition(_col_str(row, "disposition")),
        held=_col_bool(row, "held"),
        next_entry_id=_col_opt_str(row, "next_entry_id"),
        next_action=_col_opt_str(row, "next_action"),
        revision=_col_int(row, "revision"),
        created_at=datetime.fromisoformat(_col_str(row, "created_at")),
        updated_at=datetime.fromisoformat(_col_str(row, "updated_at")),
    )


def _row_to_assignment(row: sqlite3.Row) -> AssignmentRecord:
    ended_at_raw = _col_opt_str(row, "ended_at")
    archived_raw = _col_opt_str(row, "archived_at")
    return AssignmentRecord(
        id=_col_str(row, "id"),
        project_id=_col_str(row, "project_id"),
        outcome_id=_col_opt_str(row, "outcome_id"),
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
    if value == "decision":
        return "decision"
    if value == "question":
        return "question"
    raise SchemaMigrationError(f"Invalid work entry kind {value!r}")


def _row_to_work_entry(row: sqlite3.Row) -> WorkEntryRecord:
    payload = WorkEntryPayload.model_validate_json(_col_str(row, "payload_json"))
    return WorkEntryRecord(
        id=_col_str(row, "id"),
        project_id=_col_str(row, "project_id"),
        outcome_id=_col_opt_str(row, "outcome_id"),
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
                with self._transaction(conn, write=True):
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
                        for target in range(stored_version + 1, CURRENT_SCHEMA_VERSION + 1):
                            _MIGRATIONS[target](conn)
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
        workspace_refs: Sequence[str] = (),
        project_id: str | None = None,
        archived: bool = False,
    ) -> ProjectRecord:
        """Create and persist a new project record."""
        return await asyncio.to_thread(
            self._create_project_sync,
            name=name,
            purpose=purpose,
            workspace_refs=list(workspace_refs),
            project_id=project_id,
            archived=archived,
        )

    def _create_project_sync(
        self,
        *,
        name: str,
        purpose: str,
        workspace_refs: list[str],
        project_id: str | None,
        archived: bool,
    ) -> ProjectRecord:
        now = utc_now()
        record = ProjectRecord(
            id=project_id or _new_id("proj"),
            name=name,
            purpose=purpose,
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
                updated = ProjectRecord(
                    id=current.id,
                    name=current.name if name is None else name,
                    purpose=current.purpose if purpose is None else purpose,
                    workspace_refs=(
                        current.workspace_refs if workspace_refs is None else workspace_refs
                    ),
                    archived=current.archived if archived is None else archived,
                    revision=current.revision + 1,
                    created_at=current.created_at,
                    updated_at=now,
                )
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
    # Outcomes
    # ------------------------------------------------------------------

    async def create_outcome(
        self,
        *,
        project_id: str,
        objective: str,
        criteria: str = "",
        disposition: OutcomeDisposition = "open",
        held: bool = False,
        next_entry_id: str | None = None,
        next_action: str | None = None,
        outcome_id: str | None = None,
    ) -> OutcomeRecord:
        """Create and persist a tracked outcome owned by strictly one project."""
        return await asyncio.to_thread(
            self._create_outcome_sync,
            project_id=project_id,
            objective=objective,
            criteria=criteria,
            disposition=disposition,
            held=held,
            next_entry_id=next_entry_id,
            next_action=next_action,
            outcome_id=outcome_id,
        )

    def _create_outcome_sync(
        self,
        *,
        project_id: str,
        objective: str,
        criteria: str,
        disposition: OutcomeDisposition,
        held: bool,
        next_entry_id: str | None,
        next_action: str | None,
        outcome_id: str | None,
    ) -> OutcomeRecord:
        now = utc_now()
        record = OutcomeRecord(
            id=outcome_id or _new_id("out"),
            project_id=project_id,
            objective=objective,
            criteria=criteria,
            disposition=disposition,
            held=held,
            next_entry_id=next_entry_id,
            next_action=next_action,
            revision=1,
            created_at=now,
            updated_at=now,
        )
        self._ensure_initialized_sync()
        with contextlib.closing(self._connect()) as conn:
            with self._transaction(conn, write=True):
                if conn.execute(
                    "SELECT 1 FROM projects WHERE id = ?", (record.project_id,)
                ).fetchone() is None:
                    raise RecordNotFoundError(f"Project {record.project_id!r} not found")
                if conn.execute(
                    "SELECT 1 FROM outcomes WHERE id = ?", (record.id,)
                ).fetchone() is not None:
                    raise WorkStoreInvariantError(f"Outcome {record.id!r} already exists")
                if record.next_entry_id is not None:
                    self._verify_entry_project_sync(
                        conn, entry_id=record.next_entry_id, project_id=record.project_id
                    )
                conn.execute(
                    """
                    INSERT INTO outcomes (
                        id, project_id, objective, criteria, disposition,
                        held, next_entry_id, next_action, revision, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.id,
                        record.project_id,
                        record.objective,
                        record.criteria,
                        record.disposition,
                        1 if record.held else 0,
                        record.next_entry_id,
                        record.next_action,
                        record.revision,
                        record.created_at.isoformat(),
                        record.updated_at.isoformat(),
                    ),
                )
        return record

    async def get_outcome(self, outcome_id: str) -> OutcomeRecord | None:
        """Fetch one outcome by ID, or ``None`` if absent."""
        return await asyncio.to_thread(self._get_outcome_sync, outcome_id)

    def _get_outcome_sync(self, outcome_id: str) -> OutcomeRecord | None:
        self._ensure_initialized_sync()
        with contextlib.closing(self._connect()) as conn:
            with self._transaction(conn, write=False):
                row = conn.execute(
                    "SELECT * FROM outcomes WHERE id = ?", (outcome_id,)
                ).fetchone()
                return _row_to_outcome(row) if row is not None else None

    async def list_outcomes(
        self,
        *,
        project_id: str | None = None,
        disposition: OutcomeDisposition | None = None,
    ) -> list[OutcomeRecord]:
        """List outcomes optionally filtered by project and disposition (counted once each)."""
        return await asyncio.to_thread(
            self._list_outcomes_sync, project_id=project_id, disposition=disposition
        )

    def _list_outcomes_sync(
        self,
        *,
        project_id: str | None,
        disposition: OutcomeDisposition | None,
    ) -> list[OutcomeRecord]:
        self._ensure_initialized_sync()
        clauses: list[str] = []
        params: list[object] = []
        if project_id is not None:
            clauses.append("project_id = ?")
            params.append(project_id)
        if disposition is not None:
            clauses.append("disposition = ?")
            params.append(disposition)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM outcomes {where} ORDER BY created_at ASC, id ASC"
        with contextlib.closing(self._connect()) as conn:
            with self._transaction(conn, write=False):
                rows = conn.execute(sql, tuple(params)).fetchall()
                return [_row_to_outcome(row) for row in rows]

    async def update_outcome(
        self,
        outcome_id: str,
        *,
        expected_revision: int,
        objective: str | None = None,
        criteria: str | None = None,
        disposition: OutcomeDisposition | None = None,
        held: bool | None = None,
        next_entry_id: str | None | _UnsetType = _UNSET,
        next_action: str | None | _UnsetType = _UNSET,
    ) -> OutcomeRecord:
        """Update an outcome using optimistic concurrency on ``expected_revision``."""
        return await asyncio.to_thread(
            self._update_outcome_sync,
            outcome_id,
            expected_revision=expected_revision,
            objective=objective,
            criteria=criteria,
            disposition=disposition,
            held=held,
            next_entry_id=next_entry_id,
            next_action=next_action,
        )

    def _update_outcome_sync(
        self,
        outcome_id: str,
        *,
        expected_revision: int,
        objective: str | None,
        criteria: str | None,
        disposition: OutcomeDisposition | None,
        held: bool | None,
        next_entry_id: str | None | _UnsetType,
        next_action: str | None | _UnsetType,
    ) -> OutcomeRecord:
        self._ensure_initialized_sync()
        with contextlib.closing(self._connect()) as conn:
            with self._transaction(conn, write=True):
                row = conn.execute(
                    "SELECT * FROM outcomes WHERE id = ?", (outcome_id,)
                ).fetchone()
                if row is None:
                    raise RecordNotFoundError(f"Outcome {outcome_id!r} not found")
                current = _row_to_outcome(row)
                if current.revision != expected_revision:
                    raise RevisionConflictError(
                        f"Outcome {outcome_id!r} revision is {current.revision}, "
                        f"expected {expected_revision}"
                    )
                resolved_next_entry_id = (
                    current.next_entry_id
                    if isinstance(next_entry_id, _UnsetType)
                    else next_entry_id
                )
                resolved_next_action = (
                    current.next_action
                    if isinstance(next_action, _UnsetType)
                    else next_action
                )
                if resolved_next_entry_id is not None:
                    self._verify_entry_project_sync(
                        conn, entry_id=resolved_next_entry_id, project_id=current.project_id
                    )
                now = utc_now()
                updated = OutcomeRecord(
                    id=current.id,
                    project_id=current.project_id,
                    objective=current.objective if objective is None else objective,
                    criteria=current.criteria if criteria is None else criteria,
                    disposition=current.disposition if disposition is None else disposition,
                    held=current.held if held is None else held,
                    next_entry_id=resolved_next_entry_id,
                    next_action=resolved_next_action,
                    revision=current.revision + 1,
                    created_at=current.created_at,
                    updated_at=now,
                )
                cursor = conn.execute(
                    """
                    UPDATE outcomes
                    SET objective = ?, criteria = ?, disposition = ?, held = ?,
                        next_entry_id = ?, next_action = ?, revision = ?, updated_at = ?
                    WHERE id = ? AND revision = ?
                    """,
                    (
                        updated.objective,
                        updated.criteria,
                        updated.disposition,
                        1 if updated.held else 0,
                        updated.next_entry_id,
                        updated.next_action,
                        updated.revision,
                        updated.updated_at.isoformat(),
                        outcome_id,
                        expected_revision,
                    ),
                )
                if cursor.rowcount != 1:
                    raise RevisionConflictError(
                        f"Outcome {outcome_id!r} was modified concurrently"
                    )
                return updated

    # ------------------------------------------------------------------
    # Assignments & non-creating session linking
    # ------------------------------------------------------------------

    async def link_session(
        self,
        *,
        origin: SourceOriginLike,
        project_id: str,
        role: str,
        started_source_revision: int = 0,
        outcome_id: str | None = None,
        retire_existing: bool = False,
        ended_source_revision: int | None = None,
        expected_assignment_revision: int | None = None,
        assignment_id: str | None = None,
    ) -> AssignmentRecord:
        """Link a validated canonical ``SourceOrigin`` to a project/outcome without creating sessions.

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
            outcome_id=outcome_id,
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
        project_id: str,
        role: str,
        outcome_id: str | None = None,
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
            outcome_id=outcome_id,
            retire_existing=retire_existing,
            ended_source_revision=ended_source_revision,
            expected_assignment_revision=expected_assignment_revision,
            assignment_id=assignment_id,
        )

    def _link_session_sync(
        self,
        *,
        origin: SourceOrigin,
        project_id: str,
        role: str,
        started_source_revision: int,
        outcome_id: str | None,
        retire_existing: bool,
        ended_source_revision: int | None,
        expected_assignment_revision: int | None,
        assignment_id: str | None,
    ) -> AssignmentRecord:
        now = utc_now()
        record = AssignmentRecord(
            id=assignment_id or _new_id("asg"),
            project_id=project_id,
            outcome_id=outcome_id,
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
                ).fetchone() is None:
                    raise RecordNotFoundError(f"Project {record.project_id!r} not found")
                if record.outcome_id is not None:
                    self._verify_outcome_project_sync(
                        conn, outcome_id=record.outcome_id, project_id=record.project_id
                    )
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
                        id, project_id, outcome_id, role,
                        store_identity, session_key, incarnation, generation,
                        started_source_revision, ended_source_revision,
                        active, revision, started_at, ended_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 1, ?, ?, NULL)
                    """,
                    (
                        record.id,
                        record.project_id,
                        record.outcome_id,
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

    async def list_assignments(
        self,
        *,
        project_id: str | None = None,
        outcome_id: str | None = None,
        session_key: str | None = None,
        active_only: bool = False,
    ) -> list[AssignmentRecord]:
        """List assignments, preserving historical inactive links unless ``active_only``."""
        return await asyncio.to_thread(
            self._list_assignments_sync,
            project_id=project_id,
            outcome_id=outcome_id,
            session_key=session_key,
            active_only=active_only,
        )

    def _list_assignments_sync(
        self,
        *,
        project_id: str | None,
        outcome_id: str | None,
        session_key: str | None,
        active_only: bool,
    ) -> list[AssignmentRecord]:
        self._ensure_initialized_sync()
        clauses: list[str] = []
        params: list[object] = []
        if project_id is not None:
            clauses.append("project_id = ?")
            params.append(project_id)
        if outcome_id is not None:
            clauses.append("outcome_id = ?")
            params.append(outcome_id)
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
                    outcome_id=current.outcome_id,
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
        outcome_id: str | None | _UnsetType = _UNSET,
        role: str | None = None,
    ) -> AssignmentRecord:
        """Update an active assignment's role or same-project outcome link."""
        return await asyncio.to_thread(
            self._update_assignment_sync,
            assignment_id,
            expected_revision=expected_revision,
            outcome_id=outcome_id,
            role=role,
        )

    def _update_assignment_sync(
        self,
        assignment_id: str,
        *,
        expected_revision: int,
        outcome_id: str | None | _UnsetType,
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
                resolved_outcome_id = (
                    current.outcome_id
                    if isinstance(outcome_id, _UnsetType)
                    else outcome_id
                )
                if resolved_outcome_id is not None:
                    self._verify_outcome_project_sync(
                        conn, outcome_id=resolved_outcome_id, project_id=current.project_id
                    )
                updated = AssignmentRecord(
                    id=current.id,
                    project_id=current.project_id,
                    outcome_id=resolved_outcome_id,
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
                    SET outcome_id = ?, role = ?, revision = ?
                    WHERE id = ? AND revision = ? AND active = 1
                    """,
                    (
                        updated.outcome_id,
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
        project_id: str,
        kind: WorkEntryKind,
        actor_kind: str,
        actor_id: str,
        payload: WorkEntryPayload,
        outcome_id: str | None = None,
        assignment_id: str | None = None,
        operation_id: str | None = None,
        subject: str | None = None,
        prior_entry_id: str | None = None,
        revision: int = 1,
        entry_id: str | None = None,
        created_at: datetime | None = None,
    ) -> WorkEntryRecord:
        """Append a work entry after validating project, outcome, assignment, and origin."""
        return await asyncio.to_thread(
            self._insert_work_entry_sync,
            project_id=project_id,
            kind=kind,
            actor_kind=actor_kind,
            actor_id=actor_id,
            payload=payload,
            outcome_id=outcome_id,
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
        project_id: str,
        kind: WorkEntryKind,
        payload: WorkEntryPayload,
        actor_kind: str = "fixture",
        actor_id: str = "increment1-fixture",
        outcome_id: str | None = None,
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
            outcome_id=outcome_id,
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
                    """
                    UPDATE outcomes
                    SET next_entry_id = NULL
                    WHERE next_entry_id IN (
                        SELECT id FROM work_entries WHERE is_fixture = 1
                    )
                    """
                )
                conn.execute(
                    "UPDATE work_entries SET prior_entry_id = NULL WHERE is_fixture = 1"
                )
                cursor = conn.execute("DELETE FROM work_entries WHERE is_fixture = 1")
                return cursor.rowcount

    def _insert_work_entry_sync(
        self,
        *,
        project_id: str,
        kind: WorkEntryKind,
        actor_kind: str,
        actor_id: str,
        payload: WorkEntryPayload,
        outcome_id: str | None,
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
            outcome_id=outcome_id,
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
        if conn.execute(
            "SELECT 1 FROM projects WHERE id = ?", (record.project_id,)
        ).fetchone() is None:
            raise RecordNotFoundError(f"Project {record.project_id!r} not found")
        if conn.execute(
            "SELECT 1 FROM work_entries WHERE id = ?", (record.id,)
        ).fetchone() is not None:
            raise WorkStoreInvariantError(f"WorkEntry {record.id!r} already exists")

        if record.outcome_id is not None:
            self._verify_outcome_project_sync(
                conn, outcome_id=record.outcome_id, project_id=record.project_id
            )
        assignment: AssignmentRecord | None = None
        if record.assignment_id is not None:
            assignment = self._verify_assignment_project_sync(
                conn, assignment_id=record.assignment_id, project_id=record.project_id
            )
        if record.outcome_id is not None and assignment is not None:
            if assignment.outcome_id != record.outcome_id:
                raise CrossProjectReferenceError(
                    f"WorkEntry outcome_id {record.outcome_id!r} does not match "
                    f"assignment {assignment.id!r} outcome_id {assignment.outcome_id!r}"
                )
        if assignment is not None and record.payload.source_origin is not None:
            if not record.payload.source_origin.same_origin(assignment.origin):
                raise WorkStoreInvariantError(
                    f"WorkEntry source_origin does not match assignment {assignment.id!r} origin"
                )
        if record.prior_entry_id is not None:
            self._verify_entry_project_sync(
                conn, entry_id=record.prior_entry_id, project_id=record.project_id
            )
        if record.payload.resolved_by_entry_id is not None:
            self._verify_entry_project_sync(
                conn,
                entry_id=record.payload.resolved_by_entry_id,
                project_id=record.project_id,
            )

        conn.execute(
            """
            INSERT INTO work_entries (
                id, project_id, outcome_id, assignment_id, kind,
                actor_kind, actor_id, operation_id, subject, prior_entry_id,
                revision, payload_json, is_fixture, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.id,
                record.project_id,
                record.outcome_id,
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
        outcome_id: str | None = None,
        assignment_id: str | None = None,
        kind: WorkEntryKind | None = None,
        include_fixtures: bool = True,
    ) -> list[WorkEntryRecord]:
        """List work entries matching optional filters in chronological order."""
        return await asyncio.to_thread(
            self._list_work_entries_sync,
            project_id=project_id,
            outcome_id=outcome_id,
            assignment_id=assignment_id,
            kind=kind,
            include_fixtures=include_fixtures,
        )

    def _list_work_entries_sync(
        self,
        *,
        project_id: str | None,
        outcome_id: str | None,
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
        if outcome_id is not None:
            clauses.append("outcome_id = ?")
            params.append(outcome_id)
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

    async def resolve_question(
        self,
        question_entry_id: str,
        *,
        expected_revision: int,
        question_status: QuestionStatus = "resolved",
        resolved_by_entry_id: str | None = None,
    ) -> WorkEntryRecord:
        """Update a question entry's resolution status using optimistic concurrency."""
        return await asyncio.to_thread(
            self._resolve_question_sync,
            question_entry_id,
            expected_revision=expected_revision,
            question_status=question_status,
            resolved_by_entry_id=resolved_by_entry_id,
        )

    def _resolve_question_sync(
        self,
        question_entry_id: str,
        *,
        expected_revision: int,
        question_status: QuestionStatus,
        resolved_by_entry_id: str | None,
    ) -> WorkEntryRecord:
        self._ensure_initialized_sync()
        with contextlib.closing(self._connect()) as conn:
            with self._transaction(conn, write=True):
                row = conn.execute(
                    "SELECT * FROM work_entries WHERE id = ?", (question_entry_id,)
                ).fetchone()
                if row is None:
                    raise RecordNotFoundError(f"WorkEntry {question_entry_id!r} not found")
                current = _row_to_work_entry(row)
                if current.kind != "question":
                    raise WorkStoreInvariantError(
                        f"WorkEntry {question_entry_id!r} has kind {current.kind!r}; "
                        "only question entries can transition status"
                    )
                if current.revision != expected_revision:
                    raise RevisionConflictError(
                        f"Question {question_entry_id!r} revision is {current.revision}, "
                        f"expected {expected_revision}"
                    )
                if resolved_by_entry_id is not None:
                    self._verify_entry_project_sync(
                        conn, entry_id=resolved_by_entry_id, project_id=current.project_id
                    )
                new_payload = current.payload.model_copy(
                    update={
                        "question_status": question_status,
                        "resolved_by_entry_id": resolved_by_entry_id,
                    }
                )
                updated = current.model_copy(
                    update={
                        "revision": current.revision + 1,
                        "payload": new_payload,
                    }
                )
                cursor = conn.execute(
                    """
                    UPDATE work_entries
                    SET revision = ?, payload_json = ?
                    WHERE id = ? AND revision = ? AND kind = 'question'
                    """,
                    (
                        updated.revision,
                        updated.payload.model_dump_json(),
                        question_entry_id,
                        expected_revision,
                    ),
                )
                if cursor.rowcount != 1:
                    raise RevisionConflictError(
                        f"Question {question_entry_id!r} was modified concurrently"
                    )
                return updated

    # ------------------------------------------------------------------
    # Internal invariant checks
    # ------------------------------------------------------------------

    @staticmethod
    def _verify_outcome_project_sync(
        conn: sqlite3.Connection, *, outcome_id: str, project_id: str
    ) -> OutcomeRecord:
        row = conn.execute("SELECT * FROM outcomes WHERE id = ?", (outcome_id,)).fetchone()
        if row is None:
            raise RecordNotFoundError(f"Outcome {outcome_id!r} not found")
        outcome = _row_to_outcome(row)
        if outcome.project_id != project_id:
            raise CrossProjectReferenceError(
                f"Outcome {outcome_id!r} belongs to project {outcome.project_id!r}, "
                f"not {project_id!r}"
            )
        return outcome

    @staticmethod
    def _verify_assignment_project_sync(
        conn: sqlite3.Connection, *, assignment_id: str, project_id: str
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
        conn: sqlite3.Connection, *, entry_id: str, project_id: str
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
