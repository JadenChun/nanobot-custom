"""Single owner-authorized mutation service for Increment-2 project work records.

All Desktop HTTP, WebSocket ``webui_request``, and Mobile owner mutations flow
through ``ProjectsMutationService``. Every mutation is idempotent via
``operation_receipts``, enforces optimistic concurrency and WP-8 privacy/reuse
guards, and NEVER enqueues, injects, or dispatches an LLM turn.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import TypeAdapter

from kohaku.projects.creation import ProjectCreation
from kohaku.projects.dispatcher import ProjectsDispatcher
from kohaku.projects.export import PROJECT_PRESENTATIONS_SQL
from kohaku.projects.invalidation import ProjectsInvalidationCoordinator
from kohaku.projects.memory_guard import ProjectMemoryGuard
from kohaku.projects.models import (
    AssignmentRecord,
    ProjectRecord,
    SourceOrigin,
    SourceOriginLike,
    utc_now,
)
from kohaku.projects.protocols import ApprovalsReader, RunStateReader, SavedSourceReader
from kohaku.projects.receipts import (
    OperationReceipt,
    canonical_payload_digest,
    find_replay_receipt_in_tx,
    get_receipt_by_operation_id_in_tx,
    record_receipt_in_tx,
)
from kohaku.projects.reuse_policy import ReusePolicy, SessionSnapshotReader
from kohaku.projects.shared_artifacts import (
    SharedArtifactAccessError,
    SharedArtifactRecord,
    SharedArtifactStore,
)
from kohaku.projects.store import (
    ActiveAssignmentConflictError,
    CrossProjectReferenceError,
    RecordNotFoundError,
    RevisionConflictError,
    SchemaMigrationError,
    WorkStore,
    WorkStoreError,
)

_STRING_LIST_ADAPTER = TypeAdapter(list[str])


class ProjectsMutationError(WorkStoreError):
    """Base error raised by ``ProjectsMutationService`` with frozen HTTP/error metadata."""

    def __init__(
        self,
        detail: str,
        *,
        error_code: str,
        status_code: int,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(detail)
        self.error_code = error_code
        self.status_code = status_code
        self.detail = detail
        self.details = dict(details) if details is not None else {}


class InvalidMutationRequestError(ProjectsMutationError):
    """Malformed or invalid owner mutation request parameters."""

    def __init__(self, detail: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            detail,
            error_code="invalid_request",
            status_code=400,
            details=details,
        )


class ForbiddenMutationError(ProjectsMutationError):
    """Caller lacks owner authority to execute this mutation."""

    def __init__(self, detail: str = "Owner authorization is required.") -> None:
        super().__init__(
            detail,
            error_code="forbidden",
            status_code=403,
            details={},
        )


class ReuseDeniedError(ProjectsMutationError):
    """WP-8 reuse policy denied attaching or reconnecting this session."""

    def __init__(
        self,
        *,
        detail: str,
        reason_code: str,
        requires_fresh_session: bool,
    ) -> None:
        super().__init__(
            detail,
            error_code="reuse_denied",
            status_code=409,
            details={
                "reason_code": reason_code,
                "requires_fresh_session": requires_fresh_session,
            },
        )


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def _require_non_empty(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvalidMutationRequestError(f"{field_name} must be a non-empty string")
    return value.strip()


def _optional_non_empty(value: object, *, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise InvalidMutationRequestError(f"{field_name} must be a string or null")
    trimmed = value.strip()
    return trimmed or None


def _require_positive_int(value: object, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise InvalidMutationRequestError(f"{field_name} must be a positive integer")
    return value


def _col_str(row: sqlite3.Row, key: str) -> str:
    val: object = row[key]
    if not isinstance(val, str):
        raise SchemaMigrationError(f"Expected string column {key!r}")
    return val


def _col_opt_str(row: sqlite3.Row, key: str) -> str | None:
    val: object = row[key]
    if val is None:
        return None
    if not isinstance(val, str):
        raise SchemaMigrationError(f"Expected nullable string column {key!r}")
    return val


def _col_int(row: sqlite3.Row, key: str) -> int:
    val: object = row[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise SchemaMigrationError(f"Expected integer column {key!r}")
    return val


def _col_opt_int(row: sqlite3.Row, key: str) -> int | None:
    val: object = row[key]
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int):
        raise SchemaMigrationError(f"Expected nullable integer column {key!r}")
    return val


def _col_bool(row: sqlite3.Row, key: str) -> bool:
    val = _col_int(row, key)
    if val not in (0, 1):
        raise SchemaMigrationError(f"Expected boolean column {key!r}")
    return val == 1


def _row_to_project(row: sqlite3.Row) -> ProjectRecord:
    primary_workspace = (
        _col_opt_str(row, "primary_workspace") if "primary_workspace" in row.keys() else None
    )
    return ProjectRecord(
        id=_col_str(row, "id"),
        name=_col_str(row, "name"),
        purpose=_col_str(row, "purpose"),
        primary_workspace=primary_workspace,
        workspace_refs=_STRING_LIST_ADAPTER.validate_json(_col_str(row, "workspace_refs_json")),
        archived=_col_bool(row, "archived"),
        revision=_col_int(row, "revision"),
        created_at=datetime.fromisoformat(_col_str(row, "created_at")),
        updated_at=datetime.fromisoformat(_col_str(row, "updated_at")),
    )


def _row_to_assignment(row: sqlite3.Row) -> AssignmentRecord:
    ended_raw = _col_opt_str(row, "ended_at")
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
        ended_at=datetime.fromisoformat(ended_raw) if ended_raw is not None else None,
        archived_at=(
            datetime.fromisoformat(archived_raw) if archived_raw is not None else None
        ),
    )


def _ensure_memory_exclusion_in_tx(
    conn: sqlite3.Connection,
    *,
    origin: SourceOrigin,
    project_id: str,
    reason: str = "project_linked",
    now_iso: str,
) -> str:
    existing = conn.execute(
        """
        SELECT id FROM memory_exclusions
        WHERE store_identity = ?
          AND session_key = ?
          AND COALESCE(incarnation, '') = COALESCE(?, '')
          AND COALESCE(generation, -1) = COALESCE(?, -1)
          AND reason = ?
        LIMIT 1
        """,
        (
            origin.store_identity,
            origin.session_key,
            origin.incarnation,
            origin.generation,
            reason,
        ),
    ).fetchone()
    if existing is not None:
        return str(existing["id"])
    excl_id = _new_id("excl")
    conn.execute(
        """
        INSERT INTO memory_exclusions (
            id, store_identity, session_key, incarnation, generation,
            reason, project_id, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            excl_id,
            origin.store_identity,
            origin.session_key,
            origin.incarnation,
            origin.generation,
            reason,
            project_id,
            now_iso,
        ),
    )
    return excl_id


def _revoke_assignment_artifacts_in_tx(
    conn: sqlite3.Connection,
    *,
    assignment_id: str,
    reason: str,
    revoked_at_iso: str,
) -> list[str]:
    rows = conn.execute(
        """
        SELECT id FROM shared_artifacts
        WHERE target_assignment_id = ? AND status = 'active'
        ORDER BY created_at ASC, id ASC
        """,
        (assignment_id,),
    ).fetchall()
    if not rows:
        return []
    ids = [str(row["id"]) for row in rows]
    conn.execute(
        """
        UPDATE shared_artifacts
        SET status = 'revoked', revoked_reason = ?, revoked_at = ?
        WHERE target_assignment_id = ? AND status = 'active'
        """,
        (reason, revoked_at_iso, assignment_id),
    )
    return ids


def _extract_workspace_path(raw_scope: object) -> str | None:
    if raw_scope is None:
        return None
    if isinstance(raw_scope, Mapping):
        mapping = cast(Mapping[str, object], raw_scope)
        val = mapping.get("project_path") or mapping.get("path")
        return str(val) if isinstance(val, (str, Path)) and str(val).strip() else None
    val = getattr(raw_scope, "project_path", None)
    return str(val) if isinstance(val, (str, Path)) and str(val).strip() else None


def _serialize_artifact(record: SharedArtifactRecord) -> dict[str, Any]:
    return record.model_dump(mode="json")


class ProjectsMutationService:
    """Single owner-authorized mutation handler for projects, links, and shares."""

    def __init__(
        self,
        store: WorkStore,
        *,
        shared_artifacts: SharedArtifactStore | None = None,
        memory_guard: ProjectMemoryGuard | None = None,
        source_reader: SavedSourceReader | None = None,
        run_state_reader: RunStateReader | None = None,
        approvals_reader: ApprovalsReader | None = None,
        session_reader: SessionSnapshotReader | None = None,
        invalidation_coordinator: ProjectsInvalidationCoordinator | None = None,
        default_workspace: Path | str | None = None,
        dispatcher: ProjectsDispatcher | None = None,
        creation: ProjectCreation | None = None,
        reuse_policy: ReusePolicy | None = None,
    ) -> None:
        self._store = store
        self._shared_artifacts = shared_artifacts or SharedArtifactStore(store)
        if self._shared_artifacts.work_store is not store:
            raise ValueError("Shared artifacts and mutations must use the same WorkStore runner.")
        self._memory_guard = memory_guard or ProjectMemoryGuard(
            store, store_identity=store.owner_store_id
        )
        self._source_reader = source_reader
        self._run_state_reader = run_state_reader
        self._approvals_reader = approvals_reader
        self._session_reader = session_reader
        self._invalidation = invalidation_coordinator
        self._default_workspace = default_workspace
        self.dispatcher = dispatcher
        self.creation = creation
        if creation is not None:
            creation.mutations = self
        self._reuse_policy = reuse_policy or ReusePolicy(store)

    def _notify_work_changed(
        self, *, project_id: str | None = None, session_key: str | None = None
    ) -> None:
        if self._invalidation is not None:
            self._invalidation.notify_work_changed(
                project_id=project_id,
                session_key=session_key,
            )

    @staticmethod
    def _require_owner(actor_kind: str, actor_id: str, owner_authorized: bool) -> str:
        if not owner_authorized or actor_kind != "owner":
            raise ForbiddenMutationError("Only the authorized owner may perform this mutation.")
        return _require_non_empty(actor_id, field_name="actor_id")

    async def _check_replay_read(
        self,
        *,
        operation_id: str,
        operation_kind: str,
        actor_kind: str,
        actor_id: str,
        payload_digest: str,
        project_id: str | None,
    ) -> dict[str, Any] | None:
        def _read(conn: sqlite3.Connection) -> OperationReceipt | None:
            return find_replay_receipt_in_tx(
                conn,
                operation_id=operation_id,
                operation_kind=operation_kind,
                actor_kind=actor_kind,
                actor_id=actor_id,
                payload_digest=payload_digest,
                project_id=project_id,
            )

        receipt = await self._store.run_read(_read)
        if receipt is None:
            return None
        return {**receipt.result, "operation_id": operation_id, "replayed": True}

    # ------------------------------------------------------------------
    # 1. projects.project.create
    # ------------------------------------------------------------------

    async def create_project(
        self,
        *,
        operation_id: str,
        name: str,
        purpose: str = "",
        primary_workspace: str | None = None,
        workspace_refs: Sequence[str] = (),
        actor_kind: str = "owner",
        actor_id: str = "owner",
        owner_authorized: bool = True,
    ) -> dict[str, Any]:
        cleaned_actor = self._require_owner(actor_kind, actor_id, owner_authorized)
        cleaned_op = _require_non_empty(operation_id, field_name="operation_id")
        cleaned_name = _require_non_empty(name, field_name="name")
        if not isinstance(cast(object, purpose), str):
            raise InvalidMutationRequestError("purpose must be a string")
        cleaned_purpose = purpose.strip()
        cleaned_primary: str | None = None
        if primary_workspace is not None:
            cleaned_primary = _require_non_empty(primary_workspace, field_name="primary_workspace")
        if isinstance(workspace_refs, (str, bytes)):
            raise InvalidMutationRequestError("workspace_refs must be a list of strings")
        cleaned_refs: list[str] = []
        seen_refs: set[str] = set()
        if cleaned_primary is not None:
            seen_refs.add(cleaned_primary)
            cleaned_refs.append(cleaned_primary)
        for item in workspace_refs:
            ref = _require_non_empty(item, field_name="workspace_refs[]")
            if ref not in seen_refs:
                seen_refs.add(ref)
                cleaned_refs.append(ref)
        effective_primary = (
            cleaned_primary
            if cleaned_primary is not None
            else (cleaned_refs[0] if len(cleaned_refs) == 1 else None)
        )

        canonical_input: dict[str, Any] = {
            "name": cleaned_name,
            "purpose": cleaned_purpose,
            "workspace_refs": cleaned_refs,
        }
        if cleaned_primary is not None:
            canonical_input["primary_workspace"] = cleaned_primary
        payload_digest = canonical_payload_digest(canonical_input)

        def _tx(conn: sqlite3.Connection) -> tuple[dict[str, Any], str]:
            existing = get_receipt_by_operation_id_in_tx(conn, cleaned_op)
            if existing is not None:
                matched = find_replay_receipt_in_tx(
                    conn,
                    operation_id=cleaned_op,
                    operation_kind="projects.project.create",
                    actor_kind=actor_kind,
                    actor_id=cleaned_actor,
                    payload_digest=payload_digest,
                    project_id=existing.project_id,
                )
                assert matched is not None
                return {**matched.result, "operation_id": cleaned_op, "replayed": True}, (
                    matched.project_id or ""
                )

            now = utc_now()
            record = ProjectRecord(
                id=_new_id("proj"),
                name=cleaned_name,
                purpose=cleaned_purpose,
                primary_workspace=effective_primary,
                workspace_refs=cleaned_refs,
                archived=False,
                revision=1,
                created_at=now,
                updated_at=now,
            )
            has_primary = any(
                str(row[1]) == "primary_workspace"
                for row in conn.execute("PRAGMA table_info(projects)").fetchall()
            )
            if has_primary:
                conn.execute(
                    """
                    INSERT INTO projects (
                        id, name, purpose, primary_workspace, workspace_refs_json,
                        archived, revision, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, 0, ?, ?, ?)
                    """,
                    (
                        record.id,
                        record.name,
                        record.purpose,
                        record.primary_workspace,
                        json.dumps(record.workspace_refs),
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
                    ) VALUES (?, ?, ?, ?, 0, ?, ?, ?)
                    """,
                    (
                        record.id,
                        record.name,
                        record.purpose,
                        json.dumps(record.workspace_refs),
                        record.revision,
                        record.created_at.isoformat(),
                        record.updated_at.isoformat(),
                    ),
                )
            result_body: dict[str, Any] = {
                "operation_id": cleaned_op,
                "replayed": False,
                "project": record.model_dump(mode="json"),
            }
            record_receipt_in_tx(
                conn,
                operation_id=cleaned_op,
                operation_kind="projects.project.create",
                actor_kind=actor_kind,
                actor_id=cleaned_actor,
                payload_digest=payload_digest,
                status="committed",
                project_id=record.id,
                result=result_body,
                created_at=now,
            )
            return result_body, record.id

        response, proj_id = await self._store.run_write(_tx)
        if not response["replayed"]:
            self._notify_work_changed(project_id=proj_id)
        return response

    async def archive_project(
        self,
        *,
        operation_id: str,
        project_id: str,
        archived: bool = True,
        expected_revision: int | None = None,
        actor_kind: str = "owner",
        actor_id: str = "owner",
        owner_authorized: bool = True,
    ) -> dict[str, Any]:
        cleaned_actor = self._require_owner(actor_kind, actor_id, owner_authorized)
        cleaned_op = _require_non_empty(operation_id, field_name="operation_id")
        cleaned_proj = _require_non_empty(project_id, field_name="project_id")
        if not isinstance(cast(object, archived), bool):
            raise InvalidMutationRequestError("archived must be a boolean")
        if expected_revision is not None:
            _require_positive_int(expected_revision, field_name="expected_revision")

        canonical_input = {
            "project_id": cleaned_proj,
            "archived": archived,
            "expected_revision": expected_revision,
        }
        payload_digest = canonical_payload_digest(canonical_input)

        def _tx(conn: sqlite3.Connection) -> tuple[dict[str, Any], bool]:
            existing = get_receipt_by_operation_id_in_tx(conn, cleaned_op)
            if existing is not None:
                matched = find_replay_receipt_in_tx(
                    conn,
                    operation_id=cleaned_op,
                    operation_kind="projects.project.archive",
                    actor_kind=actor_kind,
                    actor_id=cleaned_actor,
                    payload_digest=payload_digest,
                    project_id=cleaned_proj,
                )
                assert matched is not None
                return {**matched.result, "operation_id": cleaned_op, "replayed": True}, False

            row = conn.execute(
                "SELECT * FROM projects WHERE id = ?", (cleaned_proj,)
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(f"Project {cleaned_proj!r} not found")
            current = _row_to_project(row)
            if expected_revision is not None and current.revision != expected_revision:
                raise RevisionConflictError(
                    f"Project {cleaned_proj!r} revision is {current.revision}, "
                    f"expected {expected_revision}"
                )

            now = utc_now()
            changed = current.archived != archived
            if changed:
                updated = ProjectRecord(
                    id=current.id,
                    name=current.name,
                    purpose=current.purpose,
                    primary_workspace=current.primary_workspace,
                    workspace_refs=current.workspace_refs,
                    archived=archived,
                    revision=current.revision + 1,
                    created_at=current.created_at,
                    updated_at=now,
                )
                cursor = conn.execute(
                    """
                    UPDATE projects
                    SET archived = ?, revision = ?, updated_at = ?
                    WHERE id = ? AND revision = ?
                    """,
                    (
                        1 if updated.archived else 0,
                        updated.revision,
                        updated.updated_at.isoformat(),
                        cleaned_proj,
                        current.revision,
                    ),
                )
                if cursor.rowcount != 1:
                    raise RevisionConflictError(
                        f"Project {cleaned_proj!r} was modified concurrently"
                    )
            else:
                updated = current

            result_body: dict[str, Any] = {
                "operation_id": cleaned_op,
                "replayed": False,
                "changed": changed,
                "project": updated.model_dump(mode="json"),
            }
            record_receipt_in_tx(
                conn,
                operation_id=cleaned_op,
                operation_kind="projects.project.archive",
                actor_kind=actor_kind,
                actor_id=cleaned_actor,
                payload_digest=payload_digest,
                status="committed",
                project_id=cleaned_proj,
                result=result_body,
                created_at=now,
            )
            return result_body, changed

        response, changed = await self._store.run_write(_tx)
        if not response["replayed"] and changed:
            self._notify_work_changed(project_id=cleaned_proj)
        return response

    async def purge_project(
        self,
        *,
        operation_id: str,
        project_id: str,
        confirm_name: str,
        expected_revision: int | None = None,
        actor_kind: str = "owner",
        actor_id: str = "owner",
        owner_authorized: bool = True,
    ) -> dict[str, Any]:
        cleaned_actor = self._require_owner(actor_kind, actor_id, owner_authorized)
        cleaned_op = _require_non_empty(operation_id, field_name="operation_id")
        cleaned_proj = _require_non_empty(project_id, field_name="project_id")
        if not isinstance(cast(object, confirm_name), str):
            raise InvalidMutationRequestError("confirm_name must be a string")
        if expected_revision is not None:
            _require_positive_int(expected_revision, field_name="expected_revision")
        digest = canonical_payload_digest({
            "project_id": cleaned_proj, "confirm_name": confirm_name,
            "expected_revision": expected_revision,
        })
        finished_sends = (
            await self.dispatcher.finished_send_actions(project_id=cleaned_proj)
            if self.dispatcher is not None else set[str]()
        )

        def tx(conn: sqlite3.Connection) -> dict[str, Any]:
            receipt = find_replay_receipt_in_tx(
                conn, operation_id=cleaned_op, operation_kind="projects.project.purge",
                actor_kind=actor_kind, actor_id=cleaned_actor, payload_digest=digest,
                project_id=cleaned_proj,
            )
            if receipt is not None:
                return {**receipt.result, "replayed": True}
            project = conn.execute("SELECT * FROM projects WHERE id=?", (cleaned_proj,)).fetchone()
            if project is None:
                raise RecordNotFoundError(f"Project {cleaned_proj!r} not found")
            if confirm_name != project["name"]:
                raise ProjectsMutationError(
                    "Type the project's current name exactly.",
                    error_code="confirmation_mismatch", status_code=400,
                )
            if expected_revision is not None and expected_revision != project["revision"]:
                raise RevisionConflictError("Project revision changed; refresh before deleting.")
            counts = {
                # An archived session no longer holds the project open unless it is running.
                "active_assignments": sum(
                    1 for row in conn.execute(
                        "SELECT session_key,archived_at FROM assignments WHERE project_id=? AND active=1",
                        (cleaned_proj,),
                    ).fetchall()
                    if row["archived_at"] is None or self._session_is_live(str(row["session_key"]))
                ),
                # A delivered send keeps its claim for good, so it must not hold the project open.
                "active_dispatch_claims": sum(
                    str(row[0]) not in finished_sends for row in conn.execute(
                        "SELECT action_id FROM dispatch_attempts "
                        "WHERE project_id=? AND claim_state='active'",
                        (cleaned_proj,),
                    )
                ),
                # Retain held source rows even if their claim has already released.
                "queued_or_held_rows": conn.execute(
                    """SELECT count(*) FROM dispatch_attempts WHERE project_id=? AND
                       (status IN ('queued','held') OR
                        json_extract(destination_receipt_json, '$.status') IN ('queued','held'))""",
                    (cleaned_proj,),
                ).fetchone()[0],
                "incomplete_launch_reservations": conn.execute(
                    """SELECT count(*) FROM launch_reservations WHERE project_id=?
                       AND state NOT IN ('linked','abandoned')""", (cleaned_proj,),
                ).fetchone()[0],
            }
            if self.dispatcher is not None:
                action_ids = {str(row[0]) for row in conn.execute(
                    "SELECT action_id FROM dispatch_attempts WHERE project_id=?", (cleaned_proj,),
                )}
                routed_ids = {str(row[0]) for row in conn.execute(
                    """SELECT action_id FROM dispatch_attempts WHERE project_id=? AND
                       (status IN ('queued','held') OR
                        json_extract(destination_receipt_json, '$.status') IN ('queued','held'))""",
                    (cleaned_proj,),
                )}
                routed_ids.update(
                    record.action_id for record in self.dispatcher.queue.snapshot_records()
                    if record.action_id in action_ids and record.status in ("queued", "held")
                )
                counts["queued_or_held_rows"] = len(routed_ids)
            if any(counts.values()):
                raise ProjectsMutationError(
                    "Archive its sessions, withdraw routed work, and finish or abandon launches before deleting.",
                    error_code="project_busy", status_code=409, details=counts,
                )
            paths = [str(row[0]) for row in conn.execute(
                "SELECT snapshot_path FROM shared_artifacts WHERE project_id=?", (cleaned_proj,),
            )]
            # Snapshot bindings must remain replayable until filesystem cleanup succeeds.
            result: dict[str, Any] = {
                "operation_id": cleaned_op, "replayed": False, "project_id": cleaned_proj,
                "purged": True, "snapshot_paths": paths,
            }
            # Assignment membership excludes the whole session, including later
            # incarnations. Preserve that invariant for legacy links which never
            # wrote a memory_exclusions row as well as current owner links.
            for linked in conn.execute(
                "SELECT DISTINCT store_identity,session_key FROM assignments WHERE project_id=?",
                (cleaned_proj,),
            ).fetchall():
                conn.execute(
                    """INSERT OR IGNORE INTO memory_exclusions
                       (id,store_identity,session_key,reason,project_id,created_at)
                       VALUES (?,?,?,'project_purged',?,?)""",
                    (_new_id("excl"), linked["store_identity"], linked["session_key"],
                     cleaned_proj, utc_now().isoformat()),
                )
            # A presentation can contain several projects; invalidate the whole ordinal
            # binding rather than silently making an old ordinal point at another item.
            conn.execute(
                f"DELETE FROM delivered_presentations WHERE id IN (SELECT id FROM ({PROJECT_PRESENTATIONS_SQL}))",
                {"project": cleaned_proj},
            )
            for table in ("creation_previews", "launch_reservations", "dispatch_attempts", "shared_artifacts"):
                conn.execute(f"DELETE FROM {table} WHERE project_id=?", (cleaned_proj,))
            # RESTRICT applies immediately even within one DELETE for self references.
            conn.execute("UPDATE work_entries SET prior_entry_id=NULL WHERE project_id=?", (cleaned_proj,))
            for table in ("work_entries", "assignments"):
                conn.execute(f"DELETE FROM {table} WHERE project_id=?", (cleaned_proj,))
            # V9 removes only the projects FKs on the two retained tombstone tables.
            record_receipt_in_tx(
                conn, operation_id=cleaned_op, operation_kind="projects.project.purge",
                actor_kind=actor_kind, actor_id=cleaned_actor, payload_digest=digest,
                project_id=cleaned_proj, result=result,
            )
            conn.execute("DELETE FROM projects WHERE id=?", (cleaned_proj,))
            return result

        result = await self._store.run_write(tx)
        paths = _STRING_LIST_ADAPTER.validate_python(result["snapshot_paths"])
        try:
            await self._shared_artifacts.delete_project_snapshots(paths)
        finally:
            self._notify_work_changed(project_id=cleaned_proj)
        return {key: value for key, value in result.items() if key != "snapshot_paths"}

    # ------------------------------------------------------------------
    # 2. projects.assignment.attach
    # ------------------------------------------------------------------

    async def attach_assignment(
        self,
        *,
        operation_id: str,
        project_id: str,
        role: str,
        session_key: str,
        expected_origin: SourceOriginLike | Mapping[str, Any] | None = None,
        actor_kind: str = "owner",
        actor_id: str = "owner",
        owner_authorized: bool = True,
    ) -> dict[str, Any]:
        cleaned_actor = self._require_owner(actor_kind, actor_id, owner_authorized)
        cleaned_op = _require_non_empty(operation_id, field_name="operation_id")
        cleaned_proj = _require_non_empty(project_id, field_name="project_id")
        cleaned_role = _require_non_empty(role, field_name="role")
        from kohaku.webui.home_history import is_archived

        cleaned_key = _require_non_empty(session_key, field_name="session_key")
        if is_archived(cleaned_key):
            raise ForbiddenMutationError("Home history is read-only")

        parsed_expected_origin: SourceOrigin | None = None
        if expected_origin is not None:
            try:
                if isinstance(expected_origin, Mapping):
                    parsed_expected_origin = SourceOrigin.model_validate(dict(expected_origin))
                else:
                    parsed_expected_origin = SourceOrigin.from_origin(expected_origin)
            except Exception as exc:
                raise InvalidMutationRequestError(f"Invalid expected_origin: {exc}") from exc

        canonical_input = {
            "project_id": cleaned_proj,
            "role": cleaned_role,
            "session_key": cleaned_key,
            "expected_origin": (
                parsed_expected_origin.model_dump(mode="json")
                if parsed_expected_origin is not None
                else None
            ),
        }
        payload_digest = canonical_payload_digest(canonical_input)

        replayed = await self._check_replay_read(
            operation_id=cleaned_op,
            operation_kind="projects.assignment.attach",
            actor_kind=actor_kind,
            actor_id=cleaned_actor,
            payload_digest=payload_digest,
            project_id=cleaned_proj,
        )
        if replayed is not None:
            return replayed

        if self._source_reader is None:
            raise ReuseDeniedError(
                detail="Canonical session source metadata reader is unavailable.",
                reason_code="source_metadata_unavailable",
                requires_fresh_session=True,
            )

        decision = await self._reuse_policy.evaluate(
            project_id=cleaned_proj,
            session_key=cleaned_key,
            role=cleaned_role,
            expected_origin=parsed_expected_origin,
            owner_authorized=owner_authorized,
            actor_kind=actor_kind,
            explicit_reconnect=False,
            source_reader=self._source_reader,
            run_state_reader=self._run_state_reader,
            approvals_reader=self._approvals_reader,
            session_reader=self._session_reader,
            default_workspace=self._default_workspace,
        )
        if not decision.allowed:
            raise ReuseDeniedError(
                detail=decision.detail,
                reason_code=decision.reason_code,
                requires_fresh_session=decision.requires_fresh_session,
            )

        saved_meta = await asyncio.to_thread(
            self._source_reader.read_saved_source_metadata, cleaned_key
        )
        if saved_meta is None:
            raise ReuseDeniedError(
                detail="Canonical session source origin is unavailable.",
                reason_code="source_origin_unavailable",
                requires_fresh_session=True,
            )
        live_origin = SourceOrigin.from_origin(saved_meta.state)
        started_rev = saved_meta.state.revision
        tracked = await self._store.list_assignments(session_key=cleaned_key, active_only=True)
        finished_sends: set[str] = set()
        for link in tracked:
            if link.project_id is None:
                finished_sends |= await self._finished_sends(link.id)

        def _tx(conn: sqlite3.Connection) -> dict[str, Any]:
            existing = find_replay_receipt_in_tx(
                conn,
                operation_id=cleaned_op,
                operation_kind="projects.assignment.attach",
                actor_kind=actor_kind,
                actor_id=cleaned_actor,
                payload_digest=payload_digest,
                project_id=cleaned_proj,
            )
            if existing is not None:
                return {**existing.result, "operation_id": cleaned_op, "replayed": True}

            proj_row = conn.execute(
                "SELECT * FROM projects WHERE id = ?", (cleaned_proj,)
            ).fetchone()
            if proj_row is None:
                raise RecordNotFoundError(f"Project {cleaned_proj!r} not found")
            if _col_bool(proj_row, "archived"):
                raise ReuseDeniedError(
                    detail=f"Project {cleaned_proj!r} is archived.",
                    reason_code="project_archived",
                    requires_fresh_session=False,
                )

            active_row = conn.execute(
                """
                SELECT * FROM assignments
                WHERE store_identity = ? AND session_key = ? AND active = 1
                """,
                (live_origin.store_identity, live_origin.session_key),
            ).fetchone()
            now = utc_now()
            if active_row is not None:
                active_asg = _row_to_assignment(active_row)
                if active_asg.project_id is not None:
                    raise ActiveAssignmentConflictError(
                        f"Session ({live_origin.store_identity}, {live_origin.session_key}) "
                        f"already has active assignment {active_asg.id!r}"
                    )
                record = self._join_project_in_tx(
                    conn,
                    current=active_asg,
                    live_origin=live_origin,
                    project_id=cleaned_proj,
                    role=cleaned_role,
                    finished_sends=finished_sends,
                )
            else:
                record = AssignmentRecord(
                    id=_new_id("asg"),
                    project_id=cleaned_proj,
                    role=cleaned_role,
                    origin=live_origin,
                    started_source_revision=started_rev,
                    ended_source_revision=None,
                    active=True,
                    revision=1,
                    started_at=now,
                    ended_at=None,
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
            _ensure_memory_exclusion_in_tx(
                conn,
                origin=record.origin,
                project_id=cleaned_proj,
                reason="project_linked",
                now_iso=now.isoformat(),
            )
            result_body: dict[str, Any] = {
                "operation_id": cleaned_op,
                "replayed": False,
                "assignment": record.model_dump(mode="json"),
            }
            record_receipt_in_tx(
                conn,
                operation_id=cleaned_op,
                operation_kind="projects.assignment.attach",
                actor_kind=actor_kind,
                actor_id=cleaned_actor,
                payload_digest=payload_digest,
                status="committed",
                project_id=cleaned_proj,
                origin=record.origin,
                result=result_body,
                created_at=now,
            )
            return result_body

        response = await self._store.run_write(_tx)
        if not response["replayed"]:
            await self._memory_guard.mark_session_excluded(
                origin=live_origin,
                reason="project_linked",
                project_id=cleaned_proj,
            )
            self._notify_work_changed(project_id=cleaned_proj, session_key=cleaned_key)
        return response

    # ------------------------------------------------------------------
    # 3. projects.assignment.end
    # ------------------------------------------------------------------

    async def _finished_sends(self, assignment_id: str) -> set[str]:
        """Delivered sends of a chat. Read before the write transaction."""
        if self.dispatcher is None:
            return set()
        return await self.dispatcher.finished_send_actions(assignment_id=assignment_id)

    @staticmethod
    def _send_in_progress(
        conn: sqlite3.Connection, assignment_id: str, finished_sends: set[str]
    ) -> bool:
        return any(
            str(row[0]) not in finished_sends
            for row in conn.execute(
                "SELECT action_id FROM dispatch_attempts "
                "WHERE assignment_id=? AND claim_state='active'",
                (assignment_id,),
            )
        )

    def _join_project_in_tx(
        self,
        conn: sqlite3.Connection,
        *,
        current: AssignmentRecord,
        live_origin: SourceOrigin,
        project_id: str,
        role: str,
        finished_sends: set[str],
    ) -> AssignmentRecord:
        """Move a tracked chat without a Project, with its reports and sends, into one."""
        if not current.origin.same_origin(live_origin):
            raise ReuseDeniedError(
                detail="Session changed since it was tracked.",
                reason_code="origin_mismatch",
                requires_fresh_session=False,
            )
        if (
            self._session_is_live(current.origin.session_key)
            or self._send_in_progress(conn, current.id, finished_sends)
            or conn.execute(
                """SELECT 1 FROM launch_reservations
                   WHERE (predecessor_id=? OR successor_id=? OR session_key=?)
                   AND state NOT IN ('linked','abandoned')""",
                (current.id, current.id, current.origin.session_key),
            ).fetchone() is not None
        ):
            raise ProjectsMutationError(
                "This session is running or has work on the way. Try again when it is done.",
                error_code="worker_busy", status_code=409,
            )
        moved = current.model_copy(update={
            "project_id": project_id,
            "role": role,
            "archived_at": None,
            "revision": current.revision + 1,
        })
        # The chat record moves first: the other tables must match it.
        cursor = conn.execute(
            """UPDATE assignments SET project_id=?, role=?, archived_at=NULL, revision=?
               WHERE id=? AND revision=? AND active=1""",
            (project_id, role, moved.revision, current.id, current.revision),
        )
        if cursor.rowcount != 1:
            raise RevisionConflictError(f"Assignment {current.id!r} was modified concurrently")
        for table in ("work_entries", "dispatch_attempts"):
            conn.execute(
                f"UPDATE {table} SET project_id=? WHERE assignment_id=? AND project_id IS NULL",
                (project_id, current.id),
            )
        conn.execute(
            """UPDATE launch_reservations SET project_id=?
               WHERE project_id IS NULL AND (predecessor_id=? OR successor_id=?)""",
            (project_id, current.id, current.id),
        )
        return moved

    async def end_assignment(
        self,
        *,
        operation_id: str,
        project_id: str | None,
        assignment_id: str,
        expected_revision: int,
        actor_kind: str = "owner",
        actor_id: str = "owner",
        owner_authorized: bool = True,
        reason: Literal["assignment_ended", "session_deleted"] = "assignment_ended",
    ) -> dict[str, Any]:
        cleaned_actor = self._require_owner(actor_kind, actor_id, owner_authorized)
        cleaned_op = _require_non_empty(operation_id, field_name="operation_id")
        cleaned_proj = _optional_non_empty(project_id, field_name="project_id")
        cleaned_asg = _require_non_empty(assignment_id, field_name="assignment_id")
        exp_rev = _require_positive_int(expected_revision, field_name="expected_revision")

        canonical_input = {
            "project_id": cleaned_proj,
            "assignment_id": cleaned_asg,
            "expected_revision": exp_rev,
        }
        # Preserve the digest of existing owner-end requests and their replay receipts.
        if reason != "assignment_ended":
            canonical_input["reason"] = reason
        payload_digest = canonical_payload_digest(canonical_input)

        replayed = await self._check_replay_read(
            operation_id=cleaned_op,
            operation_kind="projects.assignment.end",
            actor_kind=actor_kind,
            actor_id=cleaned_actor,
            payload_digest=payload_digest,
            project_id=cleaned_proj,
        )
        if replayed is not None:
            return replayed

        current_asg = await self._store.get_assignment(cleaned_asg)
        if current_asg is None:
            raise RecordNotFoundError(f"Assignment {cleaned_asg!r} not found")
        if current_asg.project_id != cleaned_proj:
            raise CrossProjectReferenceError(
                f"Assignment {cleaned_asg!r} belongs to project {current_asg.project_id!r}, "
                f"not {cleaned_proj!r}"
            )

        ended_rev: int | None = None
        if self._source_reader is not None:
            saved_meta = await asyncio.to_thread(
                self._source_reader.read_saved_source_metadata, current_asg.origin.session_key
            )
            if (
                saved_meta is not None
                and current_asg.origin.same_origin(saved_meta.state)
                and saved_meta.state.revision >= current_asg.started_source_revision
            ):
                ended_rev = saved_meta.state.revision

        def _tx(conn: sqlite3.Connection) -> tuple[dict[str, Any], AssignmentRecord]:
            existing = find_replay_receipt_in_tx(
                conn,
                operation_id=cleaned_op,
                operation_kind="projects.assignment.end",
                actor_kind=actor_kind,
                actor_id=cleaned_actor,
                payload_digest=payload_digest,
                project_id=cleaned_proj,
            )
            if existing is not None:
                return {**existing.result, "operation_id": cleaned_op, "replayed": True}, current_asg

            row = conn.execute(
                "SELECT * FROM assignments WHERE id = ?", (cleaned_asg,)
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(f"Assignment {cleaned_asg!r} not found")
            current = _row_to_assignment(row)
            if current.project_id != cleaned_proj:
                raise CrossProjectReferenceError(
                    f"Assignment {cleaned_asg!r} belongs to project {current.project_id!r}"
                )
            if current.revision != exp_rev:
                raise RevisionConflictError(
                    f"Assignment {cleaned_asg!r} revision is {current.revision}, expected {exp_rev}"
                )
            if not current.active:
                raise RevisionConflictError(f"Assignment {cleaned_asg!r} is already ended")

            now = utc_now()
            retired = AssignmentRecord(
                id=current.id,
                project_id=current.project_id,
                role=current.role,
                origin=current.origin,
                started_source_revision=current.started_source_revision,
                ended_source_revision=ended_rev,
                active=False,
                revision=current.revision + 1,
                started_at=current.started_at,
                ended_at=now,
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
                    cleaned_asg,
                    exp_rev,
                ),
            )
            if cursor.rowcount != 1:
                raise RevisionConflictError(f"Assignment {cleaned_asg!r} was modified concurrently")

            # A chat that never had a Project stays in shared memory.
            if cleaned_proj is not None:
                _ensure_memory_exclusion_in_tx(
                    conn,
                    origin=retired.origin,
                    project_id=cleaned_proj,
                    reason="project_linked",
                    now_iso=now.isoformat(),
                )
            revoked_ids = _revoke_assignment_artifacts_in_tx(
                conn,
                assignment_id=cleaned_asg,
                reason=reason,
                revoked_at_iso=now.isoformat(),
            )
            result_body: dict[str, Any] = {
                "operation_id": cleaned_op,
                "replayed": False,
                "assignment": retired.model_dump(mode="json"),
                "revoked_artifact_ids": revoked_ids,
                "reason": reason,
            }
            record_receipt_in_tx(
                conn,
                operation_id=cleaned_op,
                operation_kind="projects.assignment.end",
                actor_kind=actor_kind,
                actor_id=cleaned_actor,
                payload_digest=payload_digest,
                status="committed",
                project_id=cleaned_proj,
                origin=retired.origin,
                result=result_body,
                created_at=now,
            )
            return result_body, retired

        response, retired = await self._store.run_write(_tx)
        if not response["replayed"]:
            await self._shared_artifacts.revoke_for_assignment(
                cleaned_asg, reason=reason
            )
            if cleaned_proj is not None:
                await self._memory_guard.mark_session_excluded(
                    origin=retired.origin,
                    reason="project_linked",
                    project_id=cleaned_proj,
                )
            self._notify_work_changed(
                project_id=cleaned_proj,
                session_key=retired.origin.session_key,
            )
        return response

    def _session_is_live(self, session_key: str) -> bool:
        if self._run_state_reader is None:
            return False
        try:
            run = self._run_state_reader.snapshot(session_key)
        except Exception:
            # An unreadable run state must not pass for a quiet session.
            return True
        return run is not None and run.get("state") in {"running", "waiting_approval", "stopping"}

    async def archive_assignment(
        self,
        *,
        operation_id: str,
        project_id: str | None,
        assignment_id: str,
        archived: bool,
        expected_revision: int,
        actor_kind: str = "owner",
        actor_id: str = "owner",
        owner_authorized: bool = True,
        seen_at: datetime | None = None,
    ) -> dict[str, Any]:
        """Hide a quiet session on the Board, or restore it. The link stays active.

        ``seen_at`` is when the caller looked at the session. Anything newer brings it back,
        so a turn that finishes during the decision is never hidden.
        """
        cleaned_actor = self._require_owner(actor_kind, actor_id, owner_authorized)
        cleaned_op = _require_non_empty(operation_id, field_name="operation_id")
        cleaned_proj = _optional_non_empty(project_id, field_name="project_id")
        cleaned_asg = _require_non_empty(assignment_id, field_name="assignment_id")
        if not isinstance(cast(object, archived), bool):
            raise InvalidMutationRequestError("archived must be a boolean")
        exp_rev = _require_positive_int(expected_revision, field_name="expected_revision")
        payload_digest = canonical_payload_digest({
            "project_id": cleaned_proj,
            "assignment_id": cleaned_asg,
            "archived": archived,
            "expected_revision": exp_rev,
        })

        finished_sends = await self._finished_sends(cleaned_asg)

        def _tx(conn: sqlite3.Connection) -> tuple[dict[str, Any], str | None]:
            existing = find_replay_receipt_in_tx(
                conn,
                operation_id=cleaned_op,
                operation_kind="projects.assignment.archive",
                actor_kind=actor_kind,
                actor_id=cleaned_actor,
                payload_digest=payload_digest,
                project_id=cleaned_proj,
            )
            if existing is not None:
                return {**existing.result, "operation_id": cleaned_op, "replayed": True}, None

            row = conn.execute(
                "SELECT * FROM assignments WHERE id = ?", (cleaned_asg,)
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(f"Assignment {cleaned_asg!r} not found")
            current = _row_to_assignment(row)
            if current.project_id != cleaned_proj:
                raise CrossProjectReferenceError(
                    f"Assignment {cleaned_asg!r} belongs to project {current.project_id!r}"
                )
            if current.revision != exp_rev:
                raise RevisionConflictError(
                    f"Assignment {cleaned_asg!r} revision is {current.revision}, expected {exp_rev}"
                )
            if not current.active:
                raise RevisionConflictError(f"Assignment {cleaned_asg!r} has already ended")

            now = utc_now()
            # Archiving again moves the cutoff, which hides a session that had come back.
            changed = archived or current.archived_at is not None
            updated = current
            if changed:
                # Queued work is bound to the current revision, so changing it would hold that work.
                if (self._session_is_live(current.origin.session_key)
                        or self._send_in_progress(conn, cleaned_asg, finished_sends)):
                    raise ProjectsMutationError(
                        "This session is running or has work on the way. Try again when it is done.",
                        error_code="worker_busy", status_code=409,
                    )
                updated = current.model_copy(update={
                    "archived_at": (seen_at or now) if archived else None,
                    "revision": current.revision + 1,
                })
                cursor = conn.execute(
                    """
                    UPDATE assignments SET archived_at = ?, revision = ?
                    WHERE id = ? AND revision = ? AND active = 1
                    """,
                    (
                        (seen_at or now).isoformat() if archived else None,
                        updated.revision,
                        cleaned_asg,
                        exp_rev,
                    ),
                )
                if cursor.rowcount != 1:
                    raise RevisionConflictError(
                        f"Assignment {cleaned_asg!r} was modified concurrently"
                    )
            result_body: dict[str, Any] = {
                "operation_id": cleaned_op,
                "replayed": False,
                "changed": changed,
                "assignment": updated.model_dump(mode="json"),
            }
            record_receipt_in_tx(
                conn,
                operation_id=cleaned_op,
                operation_kind="projects.assignment.archive",
                actor_kind=actor_kind,
                actor_id=cleaned_actor,
                payload_digest=payload_digest,
                status="committed",
                project_id=cleaned_proj,
                origin=updated.origin,
                result=result_body,
                created_at=now,
            )
            return result_body, updated.origin.session_key if changed else None

        response, changed_key = await self._store.run_write(_tx)
        if changed_key is not None:
            self._notify_work_changed(project_id=cleaned_proj, session_key=changed_key)
        return response

    # ------------------------------------------------------------------
    # 4. projects.assignment.reconnect
    # ------------------------------------------------------------------

    async def reconnect_assignment(
        self,
        *,
        operation_id: str,
        project_id: str,
        assignment_id: str,
        expected_revision: int,
        new_origin: SourceOriginLike | Mapping[str, Any],
        actor_kind: str = "owner",
        actor_id: str = "owner",
        owner_authorized: bool = True,
    ) -> dict[str, Any]:
        cleaned_actor = self._require_owner(actor_kind, actor_id, owner_authorized)
        cleaned_op = _require_non_empty(operation_id, field_name="operation_id")
        cleaned_proj = _require_non_empty(project_id, field_name="project_id")
        cleaned_asg = _require_non_empty(assignment_id, field_name="assignment_id")
        exp_rev = _require_positive_int(expected_revision, field_name="expected_revision")

        try:
            if isinstance(new_origin, Mapping):
                parsed_new_origin = SourceOrigin.model_validate(dict(new_origin))
            else:
                parsed_new_origin = SourceOrigin.from_origin(new_origin)
        except Exception as exc:
            raise InvalidMutationRequestError(f"Invalid new_origin: {exc}") from exc

        canonical_input = {
            "project_id": cleaned_proj,
            "assignment_id": cleaned_asg,
            "expected_revision": exp_rev,
            "new_origin": parsed_new_origin.model_dump(mode="json"),
        }
        payload_digest = canonical_payload_digest(canonical_input)

        replayed = await self._check_replay_read(
            operation_id=cleaned_op,
            operation_kind="projects.assignment.reconnect",
            actor_kind=actor_kind,
            actor_id=cleaned_actor,
            payload_digest=payload_digest,
            project_id=cleaned_proj,
        )
        if replayed is not None:
            return replayed

        old_asg = await self._store.get_assignment(cleaned_asg)
        if old_asg is None:
            raise RecordNotFoundError(f"Assignment {cleaned_asg!r} not found")
        if old_asg.project_id != cleaned_proj:
            raise CrossProjectReferenceError(
                f"Assignment {cleaned_asg!r} belongs to project {old_asg.project_id!r}, "
                f"not {cleaned_proj!r}"
            )
        if not old_asg.active:
            raise RevisionConflictError(f"Assignment {cleaned_asg!r} is already retired")
        if old_asg.revision != exp_rev:
            raise RevisionConflictError(
                f"Assignment {cleaned_asg!r} revision is {old_asg.revision}, expected {exp_rev}"
            )

        if (
            parsed_new_origin.store_identity != old_asg.origin.store_identity
            or parsed_new_origin.session_key != old_asg.origin.session_key
        ):
            raise ReuseDeniedError(
                detail="Reconnect target must match the existing assignment's store and session_key.",
                reason_code="origin_session_key_mismatch",
                requires_fresh_session=True,
            )

        if parsed_new_origin.same_origin(old_asg.origin):
            raise ReuseDeniedError(
                detail="Session origin has not been reset; reconnect is unnecessary.",
                reason_code="origin_not_reset",
                requires_fresh_session=False,
            )

        if self._source_reader is None:
            raise ReuseDeniedError(
                detail="Canonical session source metadata reader is unavailable.",
                reason_code="source_metadata_unavailable",
                requires_fresh_session=True,
            )

        saved_meta = await asyncio.to_thread(
            self._source_reader.read_saved_source_metadata, parsed_new_origin.session_key
        )
        if saved_meta is None:
            raise ReuseDeniedError(
                detail="Session source is missing; replacement is required.",
                reason_code="source_origin_unavailable",
                requires_fresh_session=True,
            )
        if not parsed_new_origin.same_origin(saved_meta.state):
            raise ReuseDeniedError(
                detail="Supplied new_origin does not match live saved session origin.",
                reason_code="origin_mismatch",
                requires_fresh_session=False,
            )

        decision = await self._reuse_policy.evaluate(
            project_id=cleaned_proj,
            session_key=parsed_new_origin.session_key,
            role=old_asg.role,
            expected_origin=parsed_new_origin,
            owner_authorized=owner_authorized,
            actor_kind=actor_kind,
            explicit_reconnect=True,
            source_reader=self._source_reader,
            run_state_reader=self._run_state_reader,
            approvals_reader=self._approvals_reader,
            session_reader=self._session_reader,
            saved_metadata=saved_meta,
            default_workspace=self._default_workspace,
        )
        if not decision.allowed:
            raise ReuseDeniedError(
                detail=decision.detail,
                reason_code=decision.reason_code,
                requires_fresh_session=decision.requires_fresh_session,
            )

        started_rev = saved_meta.state.revision

        def _tx(conn: sqlite3.Connection) -> dict[str, Any]:
            existing = find_replay_receipt_in_tx(
                conn,
                operation_id=cleaned_op,
                operation_kind="projects.assignment.reconnect",
                actor_kind=actor_kind,
                actor_id=cleaned_actor,
                payload_digest=payload_digest,
                project_id=cleaned_proj,
            )
            if existing is not None:
                return {**existing.result, "operation_id": cleaned_op, "replayed": True}

            row = conn.execute(
                "SELECT * FROM assignments WHERE id = ?", (cleaned_asg,)
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(f"Assignment {cleaned_asg!r} not found")
            current = _row_to_assignment(row)
            if current.project_id != cleaned_proj:
                raise CrossProjectReferenceError(
                    f"Assignment {cleaned_asg!r} belongs to project {current.project_id!r}"
                )
            if not current.active:
                raise RevisionConflictError(f"Assignment {cleaned_asg!r} is already retired")
            if current.revision != exp_rev:
                raise RevisionConflictError(
                    f"Assignment {cleaned_asg!r} revision is {current.revision}, expected {exp_rev}"
                )

            now = utc_now()
            retire_cursor = conn.execute(
                """
                UPDATE assignments
                SET active = 0, ended_source_revision = NULL, ended_at = ?, revision = ?
                WHERE id = ? AND revision = ? AND active = 1
                """,
                (now.isoformat(), current.revision + 1, cleaned_asg, exp_rev),
            )
            if retire_cursor.rowcount != 1:
                raise RevisionConflictError(f"Assignment {cleaned_asg!r} was modified concurrently")

            revoked_ids = _revoke_assignment_artifacts_in_tx(
                conn,
                assignment_id=cleaned_asg,
                reason="assignment_reconnected",
                revoked_at_iso=now.isoformat(),
            )

            fresh = AssignmentRecord(
                id=_new_id("asg"),
                project_id=current.project_id,
                role=current.role,
                origin=parsed_new_origin,
                started_source_revision=started_rev,
                ended_source_revision=None,
                active=True,
                revision=1,
                started_at=now,
                ended_at=None,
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
                    fresh.id,
                    fresh.project_id,
                    fresh.role,
                    fresh.origin.store_identity,
                    fresh.origin.session_key,
                    fresh.origin.incarnation,
                    fresh.origin.generation,
                    fresh.started_source_revision,
                    fresh.revision,
                    fresh.started_at.isoformat(),
                ),
            )
            _ensure_memory_exclusion_in_tx(
                conn,
                origin=fresh.origin,
                project_id=cleaned_proj,
                reason="project_linked",
                now_iso=now.isoformat(),
            )
            result_body: dict[str, Any] = {
                "operation_id": cleaned_op,
                "replayed": False,
                "retired_assignment_id": cleaned_asg,
                "assignment": fresh.model_dump(mode="json"),
                "revoked_artifact_ids": revoked_ids,
            }
            record_receipt_in_tx(
                conn,
                operation_id=cleaned_op,
                operation_kind="projects.assignment.reconnect",
                actor_kind=actor_kind,
                actor_id=cleaned_actor,
                payload_digest=payload_digest,
                status="committed",
                project_id=cleaned_proj,
                origin=fresh.origin,
                result=result_body,
                created_at=now,
            )
            return result_body

        response = await self._store.run_write(_tx)
        if not response["replayed"]:
            await self._shared_artifacts.revoke_for_assignment(
                cleaned_asg, reason="assignment_reconnected"
            )
            await self._memory_guard.mark_session_excluded(
                origin=parsed_new_origin,
                reason="project_linked",
                project_id=cleaned_proj,
            )
            self._notify_work_changed(
                project_id=cleaned_proj,
                session_key=parsed_new_origin.session_key,
            )
        return response

    # ------------------------------------------------------------------
    # 5. projects.artifact.share
    # ------------------------------------------------------------------

    async def share_artifact(
        self,
        *,
        operation_id: str,
        project_id: str,
        target_assignment_id: str,
        source_session_key: str,
        source_path: str,
        label: str | None = None,
        media_type: str | None = None,
        ttl_seconds: float | None = None,
        actor_kind: str = "owner",
        actor_id: str = "owner",
        owner_authorized: bool = True,
    ) -> dict[str, Any]:
        cleaned_actor = self._require_owner(actor_kind, actor_id, owner_authorized)
        cleaned_op = _require_non_empty(operation_id, field_name="operation_id")
        cleaned_proj = _require_non_empty(project_id, field_name="project_id")
        cleaned_target_asg = _require_non_empty(
            target_assignment_id, field_name="target_assignment_id"
        )
        cleaned_src_key = _require_non_empty(
            source_session_key, field_name="source_session_key"
        )
        cleaned_path = _require_non_empty(source_path, field_name="source_path")
        cleaned_label = _optional_non_empty(label, field_name="label")
        cleaned_media_type = _optional_non_empty(media_type, field_name="media_type")
        if ttl_seconds is not None and (
            isinstance(ttl_seconds, bool) or ttl_seconds <= 0
        ):
            raise InvalidMutationRequestError("ttl_seconds must be a positive number")

        canonical_input = {
            "project_id": cleaned_proj,
            "target_assignment_id": cleaned_target_asg,
            "source_session_key": cleaned_src_key,
            "source_path": cleaned_path,
            "label": cleaned_label,
            "media_type": cleaned_media_type,
            "ttl_seconds": float(ttl_seconds) if ttl_seconds is not None else None,
        }
        payload_digest = canonical_payload_digest(canonical_input)

        replayed = await self._check_replay_read(
            operation_id=cleaned_op,
            operation_kind="projects.artifact.share",
            actor_kind=actor_kind,
            actor_id=cleaned_actor,
            payload_digest=payload_digest,
            project_id=cleaned_proj,
        )
        if replayed is not None:
            return replayed

        def _load_share_scope(
            conn: sqlite3.Connection,
        ) -> tuple[ProjectRecord, AssignmentRecord, SourceOrigin | None]:
            proj_row = conn.execute(
                "SELECT * FROM projects WHERE id = ?", (cleaned_proj,)
            ).fetchone()
            if proj_row is None:
                raise RecordNotFoundError(f"Project {cleaned_proj!r} not found")
            project_rec = _row_to_project(proj_row)
            if project_rec.archived:
                raise SharedArtifactAccessError(f"Project {cleaned_proj!r} is archived.")

            tgt_row = conn.execute(
                "SELECT * FROM assignments WHERE id = ?", (cleaned_target_asg,)
            ).fetchone()
            if tgt_row is None:
                raise RecordNotFoundError(f"Target assignment {cleaned_target_asg!r} not found")
            target_asg = _row_to_assignment(tgt_row)
            if target_asg.project_id != cleaned_proj:
                raise SharedArtifactAccessError("Target assignment belongs to a different project.")
            if not target_asg.active:
                raise SharedArtifactAccessError(
                    "Target assignment is inactive and cannot receive shared snapshots."
                )

            src_rows = conn.execute(
                """
                SELECT * FROM assignments
                WHERE session_key = ?
                ORDER BY active DESC, started_at DESC, id DESC
                """,
                (cleaned_src_key,),
            ).fetchall()
            src_origin: SourceOrigin | None = None
            for src_row in src_rows:
                src_asg = _row_to_assignment(src_row)
                if src_asg.project_id != cleaned_proj:
                    raise SharedArtifactAccessError(
                        "Source session belongs to a different project."
                    )
                if src_origin is None:
                    src_origin = src_asg.origin

            return project_rec, target_asg, src_origin

        project, target_asg, assigned_src_origin = await self._store.run_read(_load_share_scope)

        source_workspace: str | None = None
        if self._source_reader is not None:
            src_meta = await asyncio.to_thread(
                self._source_reader.read_saved_source_metadata, cleaned_src_key
            )
            if src_meta is None:
                raise SharedArtifactAccessError("Source session origin could not be verified.")
            live_src_origin = SourceOrigin.from_origin(src_meta.state)
            if assigned_src_origin is not None and not assigned_src_origin.same_origin(
                live_src_origin
            ):
                raise SharedArtifactAccessError(
                    "Source session origin no longer matches project assignment."
                )
            resolved_src_origin = live_src_origin
            source_workspace = _extract_workspace_path(src_meta.workspace_scope)
        elif assigned_src_origin is not None:
            resolved_src_origin = assigned_src_origin
        else:
            raise SharedArtifactAccessError("Source session origin could not be verified.")

        allowed_roots = list(project.workspace_refs) if project.workspace_refs else None

        def _record_tx(
            conn: sqlite3.Connection, artifact: SharedArtifactRecord
        ) -> dict[str, Any]:
            existing = find_replay_receipt_in_tx(
                conn,
                operation_id=cleaned_op,
                operation_kind="projects.artifact.share",
                actor_kind=actor_kind,
                actor_id=cleaned_actor,
                payload_digest=payload_digest,
                project_id=cleaned_proj,
            )
            if existing is not None:
                return {**existing.result, "operation_id": cleaned_op, "replayed": True}

            result_body: dict[str, Any] = {
                "operation_id": cleaned_op,
                "replayed": False,
                "artifact": _serialize_artifact(artifact),
            }
            record_receipt_in_tx(
                conn,
                operation_id=cleaned_op,
                operation_kind="projects.artifact.share",
                actor_kind=actor_kind,
                actor_id=cleaned_actor,
                payload_digest=payload_digest,
                status="committed",
                project_id=cleaned_proj,
                origin=target_asg.origin,
                result=result_body,
                created_at=artifact.created_at,
            )
            return result_body

        response = await self._shared_artifacts.share_snapshot(
            project_id=cleaned_proj,
            target_assignment_id=cleaned_target_asg,
            source_origin=resolved_src_origin,
            target_origin=target_asg.origin,
            source_path=cleaned_path,
            shared_by_actor_id=cleaned_actor,
            actor_kind=actor_kind,
            owner_authorized=owner_authorized,
            label=cleaned_label or "",
            media_type=cleaned_media_type,
            ttl_seconds=float(ttl_seconds) if ttl_seconds is not None else None,
            allowed_source_roots=allowed_roots,
            source_workspace=source_workspace,
            source_reader=self._source_reader,
            record_in_tx=_record_tx,
        )

        if not response["replayed"]:
            self._notify_work_changed(
                project_id=cleaned_proj,
                session_key=target_asg.origin.session_key,
            )
        return response

    # ------------------------------------------------------------------
    # 6. projects.artifact.revoke
    # ------------------------------------------------------------------

    async def revoke_artifact(
        self,
        *,
        operation_id: str,
        project_id: str,
        artifact_id: str,
        reason: str | None = None,
        actor_kind: str = "owner",
        actor_id: str = "owner",
        owner_authorized: bool = True,
    ) -> dict[str, Any]:
        cleaned_actor = self._require_owner(actor_kind, actor_id, owner_authorized)
        cleaned_op = _require_non_empty(operation_id, field_name="operation_id")
        cleaned_proj = _require_non_empty(project_id, field_name="project_id")
        cleaned_art = _require_non_empty(artifact_id, field_name="artifact_id")
        cleaned_reason = _optional_non_empty(reason, field_name="reason")

        canonical_input = {
            "project_id": cleaned_proj,
            "artifact_id": cleaned_art,
            "reason": cleaned_reason,
        }
        payload_digest = canonical_payload_digest(canonical_input)

        replayed = await self._check_replay_read(
            operation_id=cleaned_op,
            operation_kind="projects.artifact.revoke",
            actor_kind=actor_kind,
            actor_id=cleaned_actor,
            payload_digest=payload_digest,
            project_id=cleaned_proj,
        )
        if replayed is not None:
            return replayed

        existing_art = await self._shared_artifacts.get_artifact(cleaned_art)
        if existing_art is None:
            raise RecordNotFoundError(f"Shared artifact {cleaned_art!r} not found")
        if existing_art.project_id != cleaned_proj:
            raise CrossProjectReferenceError(
                f"Shared artifact {cleaned_art!r} belongs to project {existing_art.project_id!r}, "
                f"not {cleaned_proj!r}"
            )

        revoked = await self._shared_artifacts.revoke_artifact(
            cleaned_art,
            reason=cleaned_reason or "owner_revoked",
        )
        result_body: dict[str, Any] = {
            "operation_id": cleaned_op,
            "replayed": False,
            "artifact": _serialize_artifact(revoked),
        }

        def _record_tx(conn: sqlite3.Connection) -> dict[str, Any]:
            existing = find_replay_receipt_in_tx(
                conn,
                operation_id=cleaned_op,
                operation_kind="projects.artifact.revoke",
                actor_kind=actor_kind,
                actor_id=cleaned_actor,
                payload_digest=payload_digest,
                project_id=cleaned_proj,
            )
            if existing is not None:
                return {**existing.result, "operation_id": cleaned_op, "replayed": True}
            record_receipt_in_tx(
                conn,
                operation_id=cleaned_op,
                operation_kind="projects.artifact.revoke",
                actor_kind=actor_kind,
                actor_id=cleaned_actor,
                payload_digest=payload_digest,
                status="committed",
                project_id=cleaned_proj,
                result=result_body,
            )
            return result_body

        response = await self._store.run_write(_record_tx)
        if not response["replayed"]:
            self._notify_work_changed(
                project_id=cleaned_proj,
                session_key=revoked.target_origin.session_key,
            )
        return response


__all__ = [
    "ForbiddenMutationError",
    "InvalidMutationRequestError",
    "ProjectsMutationError",
    "ProjectsMutationService",
    "ReuseDeniedError",
]
