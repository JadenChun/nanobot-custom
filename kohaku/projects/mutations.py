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
from typing import Annotated, Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator

from kohaku.projects.creation import ProjectCreation
from kohaku.projects.dispatcher import ProjectsDispatcher
from kohaku.projects.export import PROJECT_PRESENTATIONS_SQL
from kohaku.projects.invalidation import ObservedDirectInput, ProjectsInvalidationCoordinator
from kohaku.projects.memory_guard import ProjectMemoryGuard
from kohaku.projects.models import (
    AssignmentRecord,
    OutcomeDisposition,
    OutcomeRecord,
    ProjectRecord,
    SourceOrigin,
    SourceOriginLike,
    WorkEntryKind,
    WorkEntryPayload,
    WorkEntryRecord,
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
DirectInputDisposition = Literal["confirm_meaning", "mark_unrelated"]


class _UnsetType:
    """Sentinel distinguishing omitted optional fields from explicit ``None``."""


_UNSET = _UnsetType()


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


class DirectInputConflictError(ProjectsMutationError):
    """Intervening direct user input exists after the question's source boundary."""

    def __init__(
        self,
        *,
        assignment_id: str,
        session_key: str,
        question_source_revision: int | None,
        current_source_revision: int,
        intervening_event_ids: list[str],
        intervening_previews: list[str],
    ) -> None:
        super().__init__(
            "New direct input was sent in the linked chat after this question was asked.",
            error_code="direct_input_conflict",
            status_code=409,
            details={
                "assignment_id": assignment_id,
                "session_key": session_key,
                "question_source_revision": question_source_revision,
                "current_source_revision": current_source_revision,
                "intervening_event_ids": list(intervening_event_ids),
                "intervening_previews": list(intervening_previews),
            },
        )


class AlreadyResolvedError(ProjectsMutationError):
    """Question was already resolved by another decision."""

    def __init__(
        self,
        *,
        decision_entry_id: str | None,
        decision_revision: int | None,
        current_value: str | None,
    ) -> None:
        super().__init__(
            "This question has already been resolved; use decision correction to change it.",
            error_code="already_resolved",
            status_code=409,
            details={
                "decision_entry_id": decision_entry_id,
                "decision_revision": decision_revision,
                "current_value": current_value,
            },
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


class DirectInputResolution(BaseModel):
    """Owner acknowledgment covering intervening direct input observed during resolution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    disposition: DirectInputDisposition
    observed_source_revision: int
    # Client-supplied acknowledgment: bound the list and each id like other request ids.
    observed_event_ids: list[Annotated[str, Field(max_length=128)]] = Field(
        default_factory=list, max_length=64
    )

    @field_validator("observed_source_revision")
    @classmethod
    def _validate_rev(cls, value: int) -> int:
        if isinstance(value, bool) or value < 0:
            raise ValueError("observed_source_revision must be a non-negative integer")
        return value

    @field_validator("observed_event_ids")
    @classmethod
    def _validate_event_ids(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in value:
            trimmed = item.strip()
            if not trimmed:
                raise ValueError("observed_event_ids cannot contain blank items")
            cleaned.append(trimmed)
        return cleaned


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
    return ProjectRecord(
        id=_col_str(row, "id"),
        name=_col_str(row, "name"),
        purpose=_col_str(row, "purpose"),
        workspace_refs=_STRING_LIST_ADAPTER.validate_json(_col_str(row, "workspace_refs_json")),
        archived=_col_bool(row, "archived"),
        revision=_col_int(row, "revision"),
        created_at=datetime.fromisoformat(_col_str(row, "created_at")),
        updated_at=datetime.fromisoformat(_col_str(row, "updated_at")),
    )


def _row_to_outcome(row: sqlite3.Row) -> OutcomeRecord:
    raw_disp = _col_str(row, "disposition")
    if raw_disp not in {"open", "accepted", "cancelled"}:
        raise SchemaMigrationError(f"Invalid outcome disposition {raw_disp!r}")
    return OutcomeRecord(
        id=_col_str(row, "id"),
        project_id=_col_str(row, "project_id"),
        objective=_col_str(row, "objective"),
        criteria=_col_str(row, "criteria"),
        disposition=cast(OutcomeDisposition, raw_disp),
        held=_col_bool(row, "held"),
        next_entry_id=_col_opt_str(row, "next_entry_id"),
        next_action=_col_opt_str(row, "next_action"),
        revision=_col_int(row, "revision"),
        created_at=datetime.fromisoformat(_col_str(row, "created_at")),
        updated_at=datetime.fromisoformat(_col_str(row, "updated_at")),
    )


def _row_to_assignment(row: sqlite3.Row) -> AssignmentRecord:
    ended_raw = _col_opt_str(row, "ended_at")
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
        ended_at=datetime.fromisoformat(ended_raw) if ended_raw is not None else None,
        archived_at=(
            datetime.fromisoformat(archived_raw) if archived_raw is not None else None
        ),
    )


def _row_to_work_entry(row: sqlite3.Row) -> WorkEntryRecord:
    kind = _col_str(row, "kind")
    if kind not in {"result", "note", "decision", "question"}:
        raise SchemaMigrationError(f"Invalid work entry kind {kind!r}")
    payload = WorkEntryPayload.model_validate_json(_col_str(row, "payload_json"))
    return WorkEntryRecord(
        id=_col_str(row, "id"),
        project_id=_col_str(row, "project_id"),
        outcome_id=_col_opt_str(row, "outcome_id"),
        assignment_id=_col_opt_str(row, "assignment_id"),
        kind=cast(WorkEntryKind, kind),
        actor_kind=_col_str(row, "actor_kind"),
        actor_id=_col_str(row, "actor_id"),
        operation_id=_col_opt_str(row, "operation_id"),
        subject=_col_opt_str(row, "subject"),
        prior_entry_id=_col_opt_str(row, "prior_entry_id"),
        revision=_col_int(row, "revision"),
        payload=payload,
        created_at=datetime.fromisoformat(_col_str(row, "created_at")),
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


def _decision_reference_tokens(decision: WorkEntryRecord) -> set[str]:
    tokens = {
        decision.id,
        f"entry:{decision.id}",
        f"decision:{decision.id}",
        f"{decision.id}:{decision.revision}",
        f"{decision.id}@{decision.revision}",
        f"{decision.id}:rev{decision.revision}",
        f"{decision.id}:v{decision.revision}",
    }
    if decision.subject:
        subj = decision.subject.strip()
        rev = decision.revision
        for candidate in (
            subj,
            f"{subj}:{rev}",
            f"{subj}@{rev}",
            f"{subj}#{rev}",
            f"{subj}#rev{rev}",
            f"{subj}:rev{rev}",
            f"{subj}:v{rev}",
            f"{subj}_v{rev}",
            f"{subj}-v{rev}",
            f"{subj} v{rev}",
            f"{subj} rev {rev}",
        ):
            tokens.add(candidate.lower())
    return tokens


def _entry_uses_superseded_decision(
    entry: WorkEntryRecord,
    prior_decision: WorkEntryRecord,
) -> bool:
    if entry.id == prior_decision.id or entry.kind not in {"result", "note"}:
        return False
    refs = entry.payload.decision_refs
    if not refs:
        return False
    tokens = _decision_reference_tokens(prior_decision)
    for raw_ref in refs:
        trimmed = raw_ref.strip()
        if not trimmed:
            continue
        if trimmed in tokens or trimmed.lower() in tokens:
            return True
    return False


def _extract_workspace_path(raw_scope: object) -> str | None:
    if raw_scope is None:
        return None
    if isinstance(raw_scope, Mapping):
        mapping = cast(Mapping[str, object], raw_scope)
        val = mapping.get("project_path") or mapping.get("path")
        return str(val) if isinstance(val, (str, Path)) and str(val).strip() else None
    val = getattr(raw_scope, "project_path", None)
    return str(val) if isinstance(val, (str, Path)) and str(val).strip() else None


def _collapse_preview(text: object) -> str | None:
    if not isinstance(text, str):
        return None
    collapsed = " ".join(text.split())
    if not collapsed:
        return None
    if len(collapsed) <= 200:
        return collapsed
    return collapsed[:199].rstrip() + "…"


def _serialize_artifact(record: SharedArtifactRecord) -> dict[str, Any]:
    return record.model_dump(mode="json")


def _compute_readiness_label_in_tx(
    conn: sqlite3.Connection,
    *,
    project_id: str,
    outcome_id: str | None,
    subject: str | None = None,
) -> str:
    if outcome_id is not None:
        entry_rows = conn.execute(
            "SELECT * FROM work_entries WHERE project_id = ? AND outcome_id = ? ORDER BY created_at ASC, id ASC",
            (project_id, outcome_id),
        ).fetchall()
        asg_rows = conn.execute(
            "SELECT * FROM assignments WHERE project_id = ? AND outcome_id = ? AND active = 1",
            (project_id, outcome_id),
        ).fetchall()
    else:
        entry_rows = conn.execute(
            "SELECT * FROM work_entries WHERE project_id = ? ORDER BY created_at ASC, id ASC",
            (project_id,),
        ).fetchall()
        asg_rows = conn.execute(
            "SELECT * FROM assignments WHERE project_id = ? AND active = 1",
            (project_id,),
        ).fetchall()

    entries = [_row_to_work_entry(r) for r in entry_rows]
    assignments = [_row_to_assignment(r) for r in asg_rows]

    flagged_count = sum(
        1 for e in entries if e.kind in {"result", "note"} and e.payload.needs_review
    )
    if flagged_count > 0:
        noun = "result needs" if flagged_count == 1 else "results need"
        return f"Decision updated · {flagged_count} {noun} review"

    open_questions = [
        e for e in entries if e.kind == "question" and e.payload.question_status != "resolved"
    ]
    if open_questions:
        return "Waiting for owner decision"

    resolved_subject = (subject or "").lower()
    if not resolved_subject:
        decisions = [e for e in entries if e.kind == "decision"]
        if decisions and decisions[-1].subject:
            resolved_subject = decisions[-1].subject.lower()

    if "budget" in resolved_subject:
        has_comparison = any(
            e.kind == "result"
            and (
                "compar" in e.payload.summary.lower()
                or "quote" in e.payload.summary.lower()
                or any(
                    a.id == e.assignment_id
                    and ("research" in a.role.lower() or "compar" in a.role.lower())
                    for a in assignments
                )
            )
            for e in entries
        )
        return "Ready to draft costs" if has_comparison else "Budget saved · waiting for comparison"

    return "Ready for next step"


class ProjectsMutationService:
    """Single owner-authorized mutation handler for projects, outcomes, links, decisions, and shares."""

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
        if isinstance(workspace_refs, (str, bytes)):
            raise InvalidMutationRequestError("workspace_refs must be a list of strings")
        cleaned_refs: list[str] = []
        seen_refs: set[str] = set()
        for item in workspace_refs:
            ref = _require_non_empty(item, field_name="workspace_refs[]")
            if ref not in seen_refs:
                seen_refs.add(ref)
                cleaned_refs.append(ref)

        canonical_input = {
            "name": cleaned_name,
            "purpose": cleaned_purpose,
            "workspace_refs": cleaned_refs,
        }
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
                workspace_refs=cleaned_refs,
                archived=False,
                revision=1,
                created_at=now,
                updated_at=now,
            )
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

    # ------------------------------------------------------------------
    # 2. projects.outcome.create
    # ------------------------------------------------------------------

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
                "active_dispatch_claims": conn.execute(
                    "SELECT count(*) FROM dispatch_attempts WHERE project_id=? AND claim_state='active'",
                    (cleaned_proj,),
                ).fetchone()[0],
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
            for table in ("work_entries", "assignments", "outcomes"):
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

    async def create_outcome(
        self,
        *,
        operation_id: str,
        project_id: str,
        objective: str,
        criteria: str = "",
        actor_kind: str = "owner",
        actor_id: str = "owner",
        owner_authorized: bool = True,
    ) -> dict[str, Any]:
        cleaned_actor = self._require_owner(actor_kind, actor_id, owner_authorized)
        cleaned_op = _require_non_empty(operation_id, field_name="operation_id")
        cleaned_proj = _require_non_empty(project_id, field_name="project_id")
        cleaned_obj = _require_non_empty(objective, field_name="objective")
        if not isinstance(cast(object, criteria), str):
            raise InvalidMutationRequestError("criteria must be a string")
        cleaned_criteria = criteria.strip()

        canonical_input = {
            "project_id": cleaned_proj,
            "objective": cleaned_obj,
            "criteria": cleaned_criteria,
        }
        payload_digest = canonical_payload_digest(canonical_input)

        def _tx(conn: sqlite3.Connection) -> dict[str, Any]:
            existing = find_replay_receipt_in_tx(
                conn,
                operation_id=cleaned_op,
                operation_kind="projects.outcome.create",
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
            project = _row_to_project(proj_row)
            if project.archived:
                raise InvalidMutationRequestError(
                    f"Cannot create outcome in archived project {cleaned_proj!r}"
                )

            now = utc_now()
            record = OutcomeRecord(
                id=_new_id("out"),
                project_id=cleaned_proj,
                objective=cleaned_obj,
                criteria=cleaned_criteria,
                disposition="open",
                held=False,
                next_entry_id=None,
                next_action=None,
                revision=1,
                created_at=now,
                updated_at=now,
            )
            conn.execute(
                """
                INSERT INTO outcomes (
                    id, project_id, objective, criteria, disposition,
                    held, next_entry_id, next_action, revision, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 0, NULL, NULL, ?, ?, ?)
                """,
                (
                    record.id,
                    record.project_id,
                    record.objective,
                    record.criteria,
                    record.disposition,
                    record.revision,
                    record.created_at.isoformat(),
                    record.updated_at.isoformat(),
                ),
            )
            result_body: dict[str, Any] = {
                "operation_id": cleaned_op,
                "replayed": False,
                "outcome": record.model_dump(mode="json"),
            }
            record_receipt_in_tx(
                conn,
                operation_id=cleaned_op,
                operation_kind="projects.outcome.create",
                actor_kind=actor_kind,
                actor_id=cleaned_actor,
                payload_digest=payload_digest,
                status="committed",
                project_id=cleaned_proj,
                result=result_body,
                created_at=now,
            )
            return result_body

        response = await self._store.run_write(_tx)
        if not response["replayed"]:
            self._notify_work_changed(project_id=cleaned_proj)
        return response

    # ------------------------------------------------------------------
    # 3. projects.outcome.update
    # ------------------------------------------------------------------

    async def update_outcome(
        self,
        *,
        operation_id: str,
        project_id: str,
        outcome_id: str,
        expected_revision: int,
        disposition: OutcomeDisposition | None | _UnsetType = _UNSET,
        held: bool | _UnsetType = _UNSET,
        next_action: str | None | _UnsetType = _UNSET,
        actor_kind: str = "owner",
        actor_id: str = "owner",
        owner_authorized: bool = True,
    ) -> dict[str, Any]:
        cleaned_actor = self._require_owner(actor_kind, actor_id, owner_authorized)
        cleaned_op = _require_non_empty(operation_id, field_name="operation_id")
        cleaned_proj = _require_non_empty(project_id, field_name="project_id")
        cleaned_out = _require_non_empty(outcome_id, field_name="outcome_id")
        exp_rev = _require_positive_int(expected_revision, field_name="expected_revision")

        canonical_input: dict[str, Any] = {
            "project_id": cleaned_proj,
            "outcome_id": cleaned_out,
            "expected_revision": exp_rev,
        }
        has_change = False
        resolved_disp: OutcomeDisposition | None = None
        if not isinstance(disposition, _UnsetType):
            if disposition not in {"open", "accepted", "cancelled"}:
                raise InvalidMutationRequestError(
                    "disposition must be 'open', 'accepted', or 'cancelled'"
                )
            resolved_disp = disposition
            canonical_input["disposition"] = disposition
            has_change = True

        resolved_held: bool | None = None
        if not isinstance(held, _UnsetType):
            if type(held) is not bool:
                raise InvalidMutationRequestError("held must be a boolean")
            resolved_held = held
            canonical_input["held"] = held
            has_change = True

        resolved_next_action: str | None | _UnsetType = _UNSET
        if not isinstance(next_action, _UnsetType):
            resolved_next_action = _optional_non_empty(next_action, field_name="next_action")
            canonical_input["next_action"] = resolved_next_action
            has_change = True

        if not has_change:
            raise InvalidMutationRequestError(
                "update_outcome requires at least one of disposition, held, or next_action"
            )

        payload_digest = canonical_payload_digest(canonical_input)

        def _tx(conn: sqlite3.Connection) -> dict[str, Any]:
            existing = find_replay_receipt_in_tx(
                conn,
                operation_id=cleaned_op,
                operation_kind="projects.outcome.update",
                actor_kind=actor_kind,
                actor_id=cleaned_actor,
                payload_digest=payload_digest,
                project_id=cleaned_proj,
            )
            if existing is not None:
                return {**existing.result, "operation_id": cleaned_op, "replayed": True}

            row = conn.execute(
                "SELECT * FROM outcomes WHERE id = ?", (cleaned_out,)
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(f"Outcome {cleaned_out!r} not found")
            current = _row_to_outcome(row)
            if current.project_id != cleaned_proj:
                raise CrossProjectReferenceError(
                    f"Outcome {cleaned_out!r} belongs to project {current.project_id!r}, "
                    f"not {cleaned_proj!r}"
                )
            if current.revision != exp_rev:
                raise RevisionConflictError(
                    f"Outcome {cleaned_out!r} revision is {current.revision}, expected {exp_rev}"
                )

            now = utc_now()
            updated = OutcomeRecord(
                id=current.id,
                project_id=current.project_id,
                objective=current.objective,
                criteria=current.criteria,
                disposition=resolved_disp if resolved_disp is not None else current.disposition,
                held=resolved_held if resolved_held is not None else current.held,
                next_entry_id=current.next_entry_id,
                next_action=(
                    current.next_action
                    if isinstance(resolved_next_action, _UnsetType)
                    else resolved_next_action
                ),
                revision=current.revision + 1,
                created_at=current.created_at,
                updated_at=now,
            )
            cursor = conn.execute(
                """
                UPDATE outcomes
                SET disposition = ?, held = ?, next_action = ?, revision = ?, updated_at = ?
                WHERE id = ? AND revision = ?
                """,
                (
                    updated.disposition,
                    1 if updated.held else 0,
                    updated.next_action,
                    updated.revision,
                    updated.updated_at.isoformat(),
                    cleaned_out,
                    exp_rev,
                ),
            )
            if cursor.rowcount != 1:
                raise RevisionConflictError(f"Outcome {cleaned_out!r} was modified concurrently")

            result_body: dict[str, Any] = {
                "operation_id": cleaned_op,
                "replayed": False,
                "outcome": updated.model_dump(mode="json"),
            }
            record_receipt_in_tx(
                conn,
                operation_id=cleaned_op,
                operation_kind="projects.outcome.update",
                actor_kind=actor_kind,
                actor_id=cleaned_actor,
                payload_digest=payload_digest,
                status="committed",
                project_id=cleaned_proj,
                result=result_body,
                created_at=now,
            )
            return result_body

        response = await self._store.run_write(_tx)
        if not response["replayed"]:
            self._notify_work_changed(project_id=cleaned_proj)
        return response

    # ------------------------------------------------------------------
    # 4. projects.assignment.attach
    # ------------------------------------------------------------------

    async def attach_assignment(
        self,
        *,
        operation_id: str,
        project_id: str,
        role: str,
        session_key: str,
        outcome_id: str | None = None,
        expected_origin: SourceOriginLike | Mapping[str, Any] | None = None,
        actor_kind: str = "owner",
        actor_id: str = "owner",
        owner_authorized: bool = True,
    ) -> dict[str, Any]:
        cleaned_actor = self._require_owner(actor_kind, actor_id, owner_authorized)
        cleaned_op = _require_non_empty(operation_id, field_name="operation_id")
        cleaned_proj = _require_non_empty(project_id, field_name="project_id")
        cleaned_role = _require_non_empty(role, field_name="role")
        cleaned_key = _require_non_empty(session_key, field_name="session_key")
        cleaned_out = _optional_non_empty(outcome_id, field_name="outcome_id")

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
            "outcome_id": cleaned_out,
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
            outcome_id=cleaned_out,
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

            if cleaned_out is not None:
                out_row = conn.execute(
                    "SELECT * FROM outcomes WHERE id = ?", (cleaned_out,)
                ).fetchone()
                if out_row is None:
                    raise RecordNotFoundError(f"Outcome {cleaned_out!r} not found")
                out_rec = _row_to_outcome(out_row)
                if out_rec.project_id != cleaned_proj:
                    raise CrossProjectReferenceError(
                        f"Outcome {cleaned_out!r} belongs to project {out_rec.project_id!r}"
                    )
                if out_rec.disposition != "open":
                    raise ReuseDeniedError(
                        detail=f"Outcome {cleaned_out!r} is {out_rec.disposition}.",
                        reason_code="outcome_not_open",
                        requires_fresh_session=False,
                    )

            active_row = conn.execute(
                """
                SELECT * FROM assignments
                WHERE store_identity = ? AND session_key = ? AND active = 1
                """,
                (live_origin.store_identity, live_origin.session_key),
            ).fetchone()
            if active_row is not None:
                active_asg = _row_to_assignment(active_row)
                raise ActiveAssignmentConflictError(
                    f"Session ({live_origin.store_identity}, {live_origin.session_key}) "
                    f"already has active assignment {active_asg.id!r}"
                )

            now = utc_now()
            record = AssignmentRecord(
                id=_new_id("asg"),
                project_id=cleaned_proj,
                outcome_id=cleaned_out,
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
    # 5. projects.assignment.end
    # ------------------------------------------------------------------

    async def end_assignment(
        self,
        *,
        operation_id: str,
        project_id: str,
        assignment_id: str,
        expected_revision: int,
        actor_kind: str = "owner",
        actor_id: str = "owner",
        owner_authorized: bool = True,
        reason: Literal["assignment_ended", "session_deleted"] = "assignment_ended",
    ) -> dict[str, Any]:
        cleaned_actor = self._require_owner(actor_kind, actor_id, owner_authorized)
        cleaned_op = _require_non_empty(operation_id, field_name="operation_id")
        cleaned_proj = _require_non_empty(project_id, field_name="project_id")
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
                outcome_id=current.outcome_id,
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
        project_id: str,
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
        so a question that arrives during the decision is never hidden.
        """
        cleaned_actor = self._require_owner(actor_kind, actor_id, owner_authorized)
        cleaned_op = _require_non_empty(operation_id, field_name="operation_id")
        cleaned_proj = _require_non_empty(project_id, field_name="project_id")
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
                if self._session_is_live(current.origin.session_key) or conn.execute(
                    "SELECT 1 FROM dispatch_attempts WHERE assignment_id=? AND claim_state='active'",
                    (cleaned_asg,),
                ).fetchone() is not None:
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
    # 6. projects.assignment.reconnect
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
            outcome_id=old_asg.outcome_id,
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
                outcome_id=current.outcome_id,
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
                    id, project_id, outcome_id, role,
                    store_identity, session_key, incarnation, generation,
                    started_source_revision, ended_source_revision,
                    active, revision, started_at, ended_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 1, ?, ?, NULL)
                """,
                (
                    fresh.id,
                    fresh.project_id,
                    fresh.outcome_id,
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
    # 7. projects.question.resolve
    # ------------------------------------------------------------------

    async def _detect_intervening_direct_input(
        self,
        *,
        question: WorkEntryRecord,
        assignment: AssignmentRecord,
        question_receipt: OperationReceipt | None,
    ) -> tuple[int, list[str], list[str]] | None:
        """Inspect canonical SavedSourceReader + bus observer for intervening user input."""
        session_key = assignment.origin.session_key
        q_rev = question.payload.source_revision

        bus_inputs: list[ObservedDirectInput] = []
        if self._invalidation is not None:
            bus_inputs = self._invalidation.direct_inputs_since(
                session_key,
                origin=assignment.origin,
                since_source_revision=q_rev,
                since_created_at=question.created_at,
            )

        saved_meta: Any = None
        if self._source_reader is not None:
            saved_meta = await asyncio.to_thread(
                self._source_reader.read_saved_source_metadata, session_key
            )

        same_live_origin = (
            saved_meta is not None and assignment.origin.same_origin(saved_meta.state)
        )
        live_revision: int | None = (
            int(saved_meta.state.revision) if same_live_origin and saved_meta is not None else None
        )

        canonical_event_ids: list[str] = []
        canonical_previews: list[str] = []
        canonical_checked = False

        if (
            same_live_origin
            and live_revision is not None
            and (q_rev is None or live_revision > q_rev)
            and self._source_reader is not None
        ):
            canonical_reader = getattr(self._source_reader, "read_existing_canonical_source", None)
            if callable(canonical_reader):
                canonical_checked = True
                loaded = await asyncio.to_thread(canonical_reader, session_key)
                if isinstance(loaded, tuple) and len(cast(tuple[object, ...], loaded)) >= 2:
                    snapshot = cast(tuple[object, ...], loaded)[1]
                    events = cast(Sequence[Mapping[str, Any]], getattr(snapshot, "events", ()))
                    tool_event_id = (
                        question_receipt.result.get("tool_event_id")
                        if question_receipt is not None
                        else None
                    )
                    tool_exec_id = (
                        question_receipt.tool_execution_id
                        if question_receipt is not None
                        else None
                    )
                    anchor_idx = -1
                    for idx, ev in enumerate(events):
                        if tool_event_id and ev.get("_event_id") == tool_event_id:
                            anchor_idx = idx
                        elif tool_exec_id and (
                            ev.get("_execution_id") == tool_exec_id
                            or tool_exec_id in cast(Sequence[object], ev.get("_execution_ids") or ())
                        ):
                            anchor_idx = idx
                    if anchor_idx < 0 and question.payload.source_run_id:
                        for idx, ev in enumerate(events):
                            if ev.get("_run_id") == question.payload.source_run_id:
                                anchor_idx = idx
                    search_events = events[anchor_idx + 1 :] if anchor_idx >= 0 else ()
                    if anchor_idx < 0 and q_rev is not None and live_revision > q_rev:
                        # Question was seeded without matching tool event; treat user events
                        # outside question's run_id as intervening candidates.
                        search_events = [
                            ev
                            for ev in events
                            if ev.get("role") == "user"
                            and (
                                question.payload.source_run_id is None
                                or ev.get("_run_id") != question.payload.source_run_id
                            )
                        ]
                    for ev in search_events:
                        if ev.get("role") != "user":
                            continue
                        ev_id = ev.get("_event_id")
                        if isinstance(ev_id, str) and ev_id.strip():
                            canonical_event_ids.append(ev_id.strip())
                        preview = _collapse_preview(ev.get("content"))
                        if preview is not None:
                            canonical_previews.append(preview)

        # Optional test double hook on saved_meta
        meta_inputs = getattr(saved_meta, "intervening_inputs", None) if same_live_origin else None
        if isinstance(meta_inputs, Sequence) and not isinstance(meta_inputs, (str, bytes)):
            for item in cast(Sequence[object], meta_inputs):
                if isinstance(item, Mapping):
                    item_map = cast(Mapping[str, Any], item)
                    eid = item_map.get("event_id")
                    prev = _collapse_preview(item_map.get("preview"))
                    if isinstance(eid, str) and eid.strip():
                        canonical_event_ids.append(eid.strip())
                    if prev:
                        canonical_previews.append(prev)

        merged_ids: list[str] = []
        seen_ids: set[str] = set()
        for eid in [*canonical_event_ids, *(inp.event_id for inp in bus_inputs if inp.event_id)]:
            if eid not in seen_ids:
                seen_ids.add(eid)
                merged_ids.append(eid)

        merged_previews: list[str] = []
        seen_previews: set[str] = set()
        for prev in [*canonical_previews, *(inp.preview for inp in bus_inputs if inp.preview)]:
            if prev not in seen_previews:
                seen_previews.add(prev)
                merged_previews.append(prev)

        has_canonical_advance = (
            same_live_origin
            and live_revision is not None
            and q_rev is not None
            and live_revision > q_rev
            and (not canonical_checked or bool(canonical_event_ids))
        )
        has_bus_or_canonical_events = bool(bus_inputs or canonical_event_ids)

        if not has_canonical_advance and not has_bus_or_canonical_events:
            return None

        observed_rev = live_revision
        if observed_rev is None:
            bus_revs = [inp.source_revision for inp in bus_inputs if inp.source_revision is not None]
            observed_rev = max(bus_revs) if bus_revs else ((q_rev or 0) + max(1, len(merged_ids)))

        return observed_rev, merged_ids, merged_previews

    async def resolve_question(
        self,
        *,
        operation_id: str,
        project_id: str,
        question_entry_id: str,
        expected_revision: int,
        answer_value: str,
        selected_option_id: str | None = None,
        reason: str | None = None,
        direct_input_resolution: DirectInputResolution | Mapping[str, Any] | None = None,
        actor_kind: str = "owner",
        actor_id: str = "owner",
        owner_authorized: bool = True,
    ) -> dict[str, Any]:
        cleaned_actor = self._require_owner(actor_kind, actor_id, owner_authorized)
        cleaned_op = _require_non_empty(operation_id, field_name="operation_id")
        cleaned_proj = _require_non_empty(project_id, field_name="project_id")
        cleaned_q_id = _require_non_empty(question_entry_id, field_name="question_entry_id")
        exp_rev = _require_positive_int(expected_revision, field_name="expected_revision")
        cleaned_answer = _require_non_empty(answer_value, field_name="answer_value")
        cleaned_option = _optional_non_empty(selected_option_id, field_name="selected_option_id")
        cleaned_reason = _optional_non_empty(reason, field_name="reason")

        parsed_resolution: DirectInputResolution | None = None
        if direct_input_resolution is not None:
            try:
                if isinstance(direct_input_resolution, DirectInputResolution):
                    parsed_resolution = direct_input_resolution
                else:
                    parsed_resolution = DirectInputResolution.model_validate(
                        dict(direct_input_resolution)
                    )
            except Exception as exc:
                raise InvalidMutationRequestError(
                    f"Invalid direct_input_resolution: {exc}"
                ) from exc

        canonical_input = {
            "project_id": cleaned_proj,
            "question_entry_id": cleaned_q_id,
            "expected_revision": exp_rev,
            "answer_value": cleaned_answer,
            "selected_option_id": cleaned_option,
            "reason": cleaned_reason,
            "direct_input_resolution": (
                parsed_resolution.model_dump(mode="json")
                if parsed_resolution is not None
                else None
            ),
        }
        payload_digest = canonical_payload_digest(canonical_input)

        replayed = await self._check_replay_read(
            operation_id=cleaned_op,
            operation_kind="projects.question.resolve",
            actor_kind=actor_kind,
            actor_id=cleaned_actor,
            payload_digest=payload_digest,
            project_id=cleaned_proj,
        )
        if replayed is not None:
            return replayed

        def _load_question_context(
            conn: sqlite3.Connection,
        ) -> tuple[WorkEntryRecord, AssignmentRecord | None, OperationReceipt | None, WorkEntryRecord | None]:
            q_row = conn.execute(
                "SELECT * FROM work_entries WHERE id = ?", (cleaned_q_id,)
            ).fetchone()
            if q_row is None:
                raise RecordNotFoundError(f"Question {cleaned_q_id!r} not found")
            q_rec = _row_to_work_entry(q_row)
            if q_rec.project_id != cleaned_proj:
                raise CrossProjectReferenceError(
                    f"Question {cleaned_q_id!r} belongs to project {q_rec.project_id!r}, "
                    f"not {cleaned_proj!r}"
                )
            if q_rec.kind != "question":
                raise InvalidMutationRequestError(
                    f"WorkEntry {cleaned_q_id!r} has kind {q_rec.kind!r}, expected 'question'"
                )
            asg_rec: AssignmentRecord | None = None
            if q_rec.assignment_id is not None:
                a_row = conn.execute(
                    "SELECT * FROM assignments WHERE id = ?", (q_rec.assignment_id,)
                ).fetchone()
                if a_row is not None:
                    asg_rec = _row_to_assignment(a_row)
            q_receipt: OperationReceipt | None = None
            if q_rec.operation_id is not None:
                q_receipt = get_receipt_by_operation_id_in_tx(conn, q_rec.operation_id)
            resolved_dec: WorkEntryRecord | None = None
            if q_rec.payload.resolved_by_entry_id is not None:
                d_row = conn.execute(
                    "SELECT * FROM work_entries WHERE id = ?",
                    (q_rec.payload.resolved_by_entry_id,),
                ).fetchone()
                if d_row is not None:
                    resolved_dec = _row_to_work_entry(d_row)
            return q_rec, asg_rec, q_receipt, resolved_dec

        question, assignment, question_receipt, existing_decision = await self._store.run_read(
            _load_question_context
        )

        if question.payload.question_status == "resolved":
            raise AlreadyResolvedError(
                decision_entry_id=(
                    existing_decision.id
                    if existing_decision is not None
                    else question.payload.resolved_by_entry_id
                ),
                decision_revision=(
                    existing_decision.revision if existing_decision is not None else None
                ),
                current_value=(
                    existing_decision.payload.summary if existing_decision is not None else None
                ),
            )
        if question.revision != exp_rev:
            raise RevisionConflictError(
                f"Question {cleaned_q_id!r} revision is {question.revision}, expected {exp_rev}"
            )

        if assignment is not None:
            conflict = await self._detect_intervening_direct_input(
                question=question,
                assignment=assignment,
                question_receipt=question_receipt,
            )
            if conflict is not None:
                current_source_rev, intervening_ids, intervening_previews = conflict
                covered = (
                    parsed_resolution is not None
                    and parsed_resolution.observed_source_revision == current_source_rev
                    and (
                        not intervening_ids
                        or set(intervening_ids).issubset(set(parsed_resolution.observed_event_ids))
                    )
                )
                if not covered:
                    raise DirectInputConflictError(
                        assignment_id=assignment.id,
                        session_key=assignment.origin.session_key,
                        question_source_revision=question.payload.source_revision,
                        current_source_revision=current_source_rev,
                        intervening_event_ids=intervening_ids,
                        intervening_previews=intervening_previews,
                    )

        def _tx(conn: sqlite3.Connection) -> dict[str, Any]:
            existing = find_replay_receipt_in_tx(
                conn,
                operation_id=cleaned_op,
                operation_kind="projects.question.resolve",
                actor_kind=actor_kind,
                actor_id=cleaned_actor,
                payload_digest=payload_digest,
                project_id=cleaned_proj,
            )
            if existing is not None:
                return {**existing.result, "operation_id": cleaned_op, "replayed": True}

            q_row = conn.execute(
                "SELECT * FROM work_entries WHERE id = ?", (cleaned_q_id,)
            ).fetchone()
            if q_row is None:
                raise RecordNotFoundError(f"Question {cleaned_q_id!r} not found")
            current_q = _row_to_work_entry(q_row)
            if current_q.project_id != cleaned_proj:
                raise CrossProjectReferenceError(
                    f"Question {cleaned_q_id!r} belongs to project {current_q.project_id!r}"
                )
            if current_q.kind != "question":
                raise InvalidMutationRequestError("Entry is not a question")
            if current_q.payload.question_status == "resolved":
                dec_entry: WorkEntryRecord | None = None
                if current_q.payload.resolved_by_entry_id is not None:
                    d_row = conn.execute(
                        "SELECT * FROM work_entries WHERE id = ?",
                        (current_q.payload.resolved_by_entry_id,),
                    ).fetchone()
                    if d_row is not None:
                        dec_entry = _row_to_work_entry(d_row)
                raise AlreadyResolvedError(
                    decision_entry_id=(
                        dec_entry.id
                        if dec_entry is not None
                        else current_q.payload.resolved_by_entry_id
                    ),
                    decision_revision=dec_entry.revision if dec_entry is not None else None,
                    current_value=dec_entry.payload.summary if dec_entry is not None else None,
                )
            if current_q.revision != exp_rev:
                raise RevisionConflictError(
                    f"Question {cleaned_q_id!r} revision is {current_q.revision}, expected {exp_rev}"
                )

            decision_subject = (
                current_q.subject.strip()
                if isinstance(current_q.subject, str) and current_q.subject.strip()
                else f"question:{current_q.id}"
            )
            prior_row = conn.execute(
                """
                SELECT * FROM work_entries
                WHERE project_id = ? AND kind = 'decision' AND subject = ?
                ORDER BY revision DESC, created_at DESC, id DESC
                LIMIT 1
                """,
                (cleaned_proj, decision_subject),
            ).fetchone()
            prior_decision = _row_to_work_entry(prior_row) if prior_row is not None else None
            decision_revision = (prior_decision.revision + 1) if prior_decision is not None else 1

            now = utc_now()
            decision_id = _new_id("ent")
            decision_payload = WorkEntryPayload(
                summary=cleaned_answer,
                next_action=None,
                evidence_refs=[],
                decision_refs=[current_q.id],
                source_origin=None,
                source_turn_id=None,
                source_run_id=None,
                source_revision=None,
                covers_turn=False,
                external_wait=None,
                needs_review=False,
                rationale=cleaned_reason,
                question_status=None,
                resolved_by_entry_id=None,
            )
            decision_record = WorkEntryRecord(
                id=decision_id,
                project_id=cleaned_proj,
                outcome_id=current_q.outcome_id,
                assignment_id=None,
                kind="decision",
                actor_kind=actor_kind,
                actor_id=cleaned_actor,
                operation_id=cleaned_op,
                subject=decision_subject,
                prior_entry_id=prior_decision.id if prior_decision is not None else None,
                revision=decision_revision,
                payload=decision_payload,
                created_at=now,
            )
            conn.execute(
                """
                INSERT INTO work_entries (
                    id, project_id, outcome_id, assignment_id, kind,
                    actor_kind, actor_id, operation_id, subject, prior_entry_id,
                    revision, payload_json, is_fixture, created_at
                ) VALUES (?, ?, ?, NULL, 'decision', ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    decision_record.id,
                    decision_record.project_id,
                    decision_record.outcome_id,
                    decision_record.actor_kind,
                    decision_record.actor_id,
                    decision_record.operation_id,
                    decision_record.subject,
                    decision_record.prior_entry_id,
                    decision_record.revision,
                    decision_record.payload.model_dump_json(),
                    decision_record.created_at.isoformat(),
                ),
            )

            updated_q_payload = current_q.payload.model_copy(
                update={
                    "question_status": "resolved",
                    "resolved_by_entry_id": decision_record.id,
                }
            )
            q_cursor = conn.execute(
                """
                UPDATE work_entries
                SET revision = ?, payload_json = ?
                WHERE id = ? AND revision = ? AND kind = 'question'
                """,
                (
                    current_q.revision + 1,
                    updated_q_payload.model_dump_json(),
                    cleaned_q_id,
                    exp_rev,
                ),
            )
            if q_cursor.rowcount != 1:
                raise RevisionConflictError(f"Question {cleaned_q_id!r} was modified concurrently")

            readiness_label = _compute_readiness_label_in_tx(
                conn,
                project_id=cleaned_proj,
                outcome_id=current_q.outcome_id,
                subject=decision_subject,
            )
            result_body: dict[str, Any] = {
                "operation_id": cleaned_op,
                "replayed": False,
                "question_entry_id": current_q.id,
                "decision_entry_id": decision_record.id,
                "decision_subject": decision_subject,
                "decision_revision": decision_record.revision,
                "decision_value": cleaned_answer,
                "readiness_label": readiness_label,
                "dispatched": False,
            }
            record_receipt_in_tx(
                conn,
                operation_id=cleaned_op,
                operation_kind="projects.question.resolve",
                actor_kind=actor_kind,
                actor_id=cleaned_actor,
                payload_digest=payload_digest,
                status="committed",
                project_id=cleaned_proj,
                entry_id=decision_record.id,
                result=result_body,
                created_at=now,
            )
            return result_body

        response = await self._store.run_write(_tx)
        if not response["replayed"]:
            self._notify_work_changed(project_id=cleaned_proj)
        return response

    # ------------------------------------------------------------------
    # 8. projects.decision.correct
    # ------------------------------------------------------------------

    async def correct_decision(
        self,
        *,
        operation_id: str,
        project_id: str,
        decision_entry_id: str,
        expected_revision: int,
        new_value: str,
        reason: str | None = None,
        actor_kind: str = "owner",
        actor_id: str = "owner",
        owner_authorized: bool = True,
    ) -> dict[str, Any]:
        cleaned_actor = self._require_owner(actor_kind, actor_id, owner_authorized)
        cleaned_op = _require_non_empty(operation_id, field_name="operation_id")
        cleaned_proj = _require_non_empty(project_id, field_name="project_id")
        cleaned_dec_id = _require_non_empty(decision_entry_id, field_name="decision_entry_id")
        exp_rev = _require_positive_int(expected_revision, field_name="expected_revision")
        cleaned_value = _require_non_empty(new_value, field_name="new_value")
        cleaned_reason = _optional_non_empty(reason, field_name="reason")

        canonical_input = {
            "project_id": cleaned_proj,
            "decision_entry_id": cleaned_dec_id,
            "expected_revision": exp_rev,
            "new_value": cleaned_value,
            "reason": cleaned_reason,
        }
        payload_digest = canonical_payload_digest(canonical_input)

        def _tx(conn: sqlite3.Connection) -> dict[str, Any]:
            existing = find_replay_receipt_in_tx(
                conn,
                operation_id=cleaned_op,
                operation_kind="projects.decision.correct",
                actor_kind=actor_kind,
                actor_id=cleaned_actor,
                payload_digest=payload_digest,
                project_id=cleaned_proj,
            )
            if existing is not None:
                return {**existing.result, "operation_id": cleaned_op, "replayed": True}

            dec_row = conn.execute(
                "SELECT * FROM work_entries WHERE id = ?", (cleaned_dec_id,)
            ).fetchone()
            if dec_row is None:
                raise RecordNotFoundError(f"Decision {cleaned_dec_id!r} not found")
            prior = _row_to_work_entry(dec_row)
            if prior.project_id != cleaned_proj:
                raise CrossProjectReferenceError(
                    f"Decision {cleaned_dec_id!r} belongs to project {prior.project_id!r}, "
                    f"not {cleaned_proj!r}"
                )
            if prior.kind != "decision":
                raise InvalidMutationRequestError(
                    f"WorkEntry {cleaned_dec_id!r} has kind {prior.kind!r}, expected 'decision'"
                )
            if prior.revision != exp_rev:
                raise RevisionConflictError(
                    f"Decision {cleaned_dec_id!r} revision is {prior.revision}, expected {exp_rev}"
                )

            subject = (
                prior.subject.strip()
                if isinstance(prior.subject, str) and prior.subject.strip()
                else prior.id
            )
            latest_row = conn.execute(
                """
                SELECT * FROM work_entries
                WHERE project_id = ? AND kind = 'decision' AND subject = ?
                ORDER BY revision DESC, created_at DESC, id DESC
                LIMIT 1
                """,
                (cleaned_proj, subject),
            ).fetchone()
            if latest_row is not None:
                latest = _row_to_work_entry(latest_row)
                if latest.id != prior.id or latest.revision != exp_rev:
                    raise RevisionConflictError(
                        f"Decision {cleaned_dec_id!r} was already superseded by "
                        f"{latest.id!r} (revision {latest.revision})"
                    )

            now = utc_now()
            new_decision_id = _new_id("ent")
            new_revision = prior.revision + 1
            new_payload = WorkEntryPayload(
                summary=cleaned_value,
                next_action=None,
                evidence_refs=[],
                decision_refs=list(prior.payload.decision_refs),
                source_origin=None,
                source_turn_id=None,
                source_run_id=None,
                source_revision=None,
                covers_turn=False,
                external_wait=None,
                needs_review=False,
                rationale=cleaned_reason,
                question_status=None,
                resolved_by_entry_id=None,
            )
            new_record = WorkEntryRecord(
                id=new_decision_id,
                project_id=cleaned_proj,
                outcome_id=prior.outcome_id,
                assignment_id=None,
                kind="decision",
                actor_kind=actor_kind,
                actor_id=cleaned_actor,
                operation_id=cleaned_op,
                subject=subject,
                prior_entry_id=prior.id,
                revision=new_revision,
                payload=new_payload,
                created_at=now,
            )
            conn.execute(
                """
                INSERT INTO work_entries (
                    id, project_id, outcome_id, assignment_id, kind,
                    actor_kind, actor_id, operation_id, subject, prior_entry_id,
                    revision, payload_json, is_fixture, created_at
                ) VALUES (?, ?, ?, NULL, 'decision', ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    new_record.id,
                    new_record.project_id,
                    new_record.outcome_id,
                    new_record.actor_kind,
                    new_record.actor_id,
                    new_record.operation_id,
                    new_record.subject,
                    new_record.prior_entry_id,
                    new_record.revision,
                    new_record.payload.model_dump_json(),
                    new_record.created_at.isoformat(),
                ),
            )

            # Scan ONLY entries/results whose input_versions_used (decision_refs)
            # reference the superseded decision subject/revision.
            candidate_rows = conn.execute(
                """
                SELECT * FROM work_entries
                WHERE project_id = ? AND kind IN ('result', 'note')
                ORDER BY created_at ASC, id ASC
                """,
                (cleaned_proj,),
            ).fetchall()
            stale_reason = (
                f"Uses {subject} rev {prior.revision} ({prior.payload.summary}); "
                f"superseded by rev {new_revision} ({cleaned_value})."
            )
            flagged_ids: list[str] = []
            for row in candidate_rows:
                entry = _row_to_work_entry(row)
                if not _entry_uses_superseded_decision(entry, prior):
                    continue
                updated_payload = entry.payload.model_copy(
                    update={
                        "needs_review": True,
                        "rationale": stale_reason,
                    }
                )
                conn.execute(
                    "UPDATE work_entries SET payload_json = ? WHERE id = ?",
                    (updated_payload.model_dump_json(), entry.id),
                )
                flagged_ids.append(entry.id)

            if flagged_ids:
                noun = "result needs" if len(flagged_ids) == 1 else "results need"
                readiness_label = f"Decision updated · {len(flagged_ids)} {noun} review"
            else:
                readiness_label = "Decision updated"

            result_body: dict[str, Any] = {
                "operation_id": cleaned_op,
                "replayed": False,
                "prior_decision_entry_id": prior.id,
                "decision_entry_id": new_record.id,
                "decision_subject": subject,
                "decision_revision": new_record.revision,
                "previous_value": prior.payload.summary,
                "decision_value": cleaned_value,
                "reason": cleaned_reason,
                "flagged_entry_ids": flagged_ids,
                "readiness_label": readiness_label,
                "dispatched": False,
            }
            record_receipt_in_tx(
                conn,
                operation_id=cleaned_op,
                operation_kind="projects.decision.correct",
                actor_kind=actor_kind,
                actor_id=cleaned_actor,
                payload_digest=payload_digest,
                status="committed",
                project_id=cleaned_proj,
                entry_id=new_record.id,
                result=result_body,
                created_at=now,
            )
            return result_body

        response = await self._store.run_write(_tx)
        if not response["replayed"]:
            if self.dispatcher is not None:
                await self.dispatcher.flag_post_authorization_corrections(
                    cleaned_proj, response["decision_subject"], response["decision_revision"]
                )
            self._notify_work_changed(project_id=cleaned_proj)
        return response

    # ------------------------------------------------------------------
    # 9. projects.artifact.share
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
    # 10. projects.artifact.revoke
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
    "AlreadyResolvedError",
    "DirectInputConflictError",
    "DirectInputDisposition",
    "DirectInputResolution",
    "ForbiddenMutationError",
    "InvalidMutationRequestError",
    "ProjectsMutationError",
    "ProjectsMutationService",
    "ReuseDeniedError",
]
