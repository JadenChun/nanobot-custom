"""Worker progress reporting tool for actively linked project worker sessions."""

from __future__ import annotations

import inspect
import json
import re
import sqlite3
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import unquote, urlsplit

from pydantic import BaseModel, ConfigDict, TypeAdapter

from kohaku.agent.tools.base import Tool, ToolResult
from kohaku.agent.tools.context import RequestContext, current_request_context
from kohaku.projects.models import (
    AssignmentRecord,
    OutcomeRecord,
    ProjectRecord,
    SourceOrigin,
    SourceOriginLike,
    WorkEntryKind,
    WorkEntryPayload,
    WorkEntryRecord,
    utc_now,
)
from kohaku.projects.receipts import (
    OperationPayloadConflictError,
    OperationReceipt,
    canonical_payload_digest,
    find_replay_receipt_in_tx,
    get_receipt_by_operation_id_in_tx,
    get_receipt_by_tool_execution,
    get_receipt_by_tool_execution_in_tx,
    record_receipt_in_tx,
)
from kohaku.projects.store import (
    RecordNotFoundError,
    RevisionConflictError,
    SchemaMigrationError,
    WorkStore,
    WorkStoreError,
    WorkStoreInvariantError,
)

REPORTING_TOOL_NAME = "report_work_update"

MAX_FINDING_CHARS = 1000
MAX_BLOCKER_CHARS = 500
MAX_QUESTION_CHARS = 500
MAX_NEXT_STEP_CHARS = 500
MAX_EVIDENCE_ITEMS = 20
MAX_EVIDENCE_REF_CHARS = 500
MAX_INPUT_VERSION_ITEMS = 20
MAX_INPUT_VERSION_CHARS = 200

_INELIGIBLE_KEY_PREFIXES = (
    "dream:",
    "delegated:",
    "child:",
    "subagent:",
    "websocket:temp",
    "ephemeral:",
)
_INELIGIBLE_CHANNELS = frozenset({"subagent", "delegated"})
_INELIGIBLE_ROLES = frozenset(
    {"main_assistant", "assistant", "home", "subagent", "helper", "delegated"}
)
_DISALLOWED_EVIDENCE_SCHEMES = frozenset({"javascript", "data", "vbscript"})
_LOGICAL_EVIDENCE_SCHEMES = frozenset({"artifact", "shared", "entry", "quote", "http", "https"})
_COLON_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]+$")
_STRING_LIST_ADAPTER = TypeAdapter(list[str])

PermittedEvidenceChecker = Callable[
    [AssignmentRecord, ProjectRecord, Sequence[str]],
    Awaitable[bool] | bool,
]


class WorkerReportError(WorkStoreError):
    """Base error for rejected worker report submissions."""


class WorkerReportEligibilityError(WorkerReportError):
    """Caller session is not an actively linked eligible worker."""


class WorkerReportValidationError(WorkerReportError):
    """Worker report parameters or evidence violated policy bounds."""


class WorkerReportResult(BaseModel):
    """Structured outcome returned when committing or replaying a worker report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    receipt: OperationReceipt
    replayed: bool
    entry: WorkEntryRecord | None = None
    assignment_id: str
    project_id: str
    outcome_id: str | None = None
    outcome_revision: int | None = None
    kind: Literal["result", "note", "question"]
    covers_turn: bool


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
        raise SchemaMigrationError(f"Expected 0/1 boolean column {key!r}")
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


def _row_to_outcome(row: sqlite3.Row) -> OutcomeRecord:
    disposition = _col_str(row, "disposition")
    if disposition not in {"open", "accepted", "cancelled"}:
        raise SchemaMigrationError(f"Invalid outcome disposition {disposition!r}")
    return OutcomeRecord(
        id=_col_str(row, "id"),
        project_id=_col_str(row, "project_id"),
        objective=_col_str(row, "objective"),
        criteria=_col_str(row, "criteria"),
        disposition=cast(Literal["open", "accepted", "cancelled"], disposition),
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


def _active_assignment_in_tx(
    conn: sqlite3.Connection,
    *,
    store_identity: str,
    session_key: str,
) -> AssignmentRecord | None:
    row = conn.execute(
        """
        SELECT * FROM assignments
        WHERE store_identity = ? AND session_key = ? AND active = 1
        """,
        (store_identity, session_key),
    ).fetchone()
    return _row_to_assignment(row) if row is not None else None


def _has_disallowed_flags(mapping: Mapping[str, Any]) -> bool:
    for key in (
        "is_subagent",
        "subagent",
        "delegated_child",
        "child_id",
        "parent_session_key",
        "is_home",
        "home_session",
    ):
        if bool(mapping.get(key)):
            return True
    role = mapping.get("role")
    if isinstance(role, str) and role.strip().lower() in _INELIGIBLE_ROLES:
        return True
    return False


def is_reporting_context_eligible(
    request_ctx: RequestContext | None,
    *,
    home_session_key: str | None = None,
) -> bool:
    """Return whether ``request_ctx`` represents an eligible persistent worker turn."""
    if request_ctx is None or not request_ctx.persistent_session:
        return False
    source_state = request_ctx.source_state
    if source_state is None:
        return False
    source_key = getattr(source_state, "session_key", None)
    if not isinstance(source_key, str) or not source_key.strip():
        return False
    if request_ctx.session_key is not None and request_ctx.session_key != source_key:
        return False
    if source_key.startswith(_INELIGIBLE_KEY_PREFIXES):
        return False
    if request_ctx.channel in _INELIGIBLE_CHANNELS:
        return False
    if request_ctx.sender_id == "subagent":
        return False
    if home_session_key is not None and source_key == home_session_key:
        return False
    if _has_disallowed_flags(request_ctx.metadata) or _has_disallowed_flags(
        request_ctx.attributes
    ):
        return False
    return True


def is_reporting_tool_eligible_in_tx(
    conn: sqlite3.Connection,
    request_ctx: RequestContext | None,
    *,
    home_session_key: str | None = None,
) -> bool:
    """Verify worker context eligibility and an active same-origin assignment in ``conn``."""
    if not is_reporting_context_eligible(request_ctx, home_session_key=home_session_key):
        return False
    assert request_ctx is not None
    assert request_ctx.source_state is not None
    try:
        origin = SourceOrigin.from_origin(request_ctx.source_state)
    except ValueError:
        return False
    assignment = _active_assignment_in_tx(
        conn,
        store_identity=origin.store_identity,
        session_key=origin.session_key,
    )
    if assignment is None or not assignment.active or not assignment.origin.same_origin(origin):
        return False
    project_row = conn.execute(
        "SELECT 1 FROM projects WHERE id = ?",
        (assignment.project_id,),
    ).fetchone()
    return project_row is not None


async def is_reporting_tool_eligible(
    store: WorkStore,
    request_ctx: RequestContext | None,
    *,
    home_session_key: str | None = None,
) -> bool:
    """Return True only when ``request_ctx`` belongs to an actively linked worker session."""
    if not is_reporting_context_eligible(request_ctx, home_session_key=home_session_key):
        return False
    return await store.run_read(
        lambda conn: is_reporting_tool_eligible_in_tx(
            conn,
            request_ctx,
            home_session_key=home_session_key,
        )
    )


def derive_worker_report_operation_id(
    origin: SourceOriginLike,
    tool_execution_id: str,
) -> str:
    """Derive a deterministic operation ID from trusted origin + tool execution ID."""
    validated_origin = SourceOrigin.from_origin(origin)
    if not tool_execution_id.strip():
        raise ValueError("tool_execution_id must be a non-empty string")
    digest = canonical_payload_digest(
        {
            "store_identity": validated_origin.store_identity,
            "session_key": validated_origin.session_key,
            "incarnation": validated_origin.incarnation,
            "generation": validated_origin.generation,
            "tool_execution_id": tool_execution_id,
        }
    )
    return f"op_wr_{digest[:32]}"


def _normalize_optional_text(
    value: object,
    *,
    field_name: str,
    max_chars: int,
) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise WorkerReportValidationError(f"{field_name} must be a string")
    cleaned = value.strip()
    if not cleaned:
        raise WorkerReportValidationError(f"{field_name} cannot be blank when provided")
    if len(cleaned) > max_chars:
        raise WorkerReportValidationError(
            f"{field_name} exceeds maximum length of {max_chars} characters"
        )
    return cleaned


def _normalize_string_list(
    value: object,
    *,
    field_name: str,
    max_items: int,
    max_item_chars: int,
) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise WorkerReportValidationError(f"{field_name} must be an array of strings")
    items = cast(list[object], value)
    if len(items) > max_items:
        raise WorkerReportValidationError(
            f"{field_name} exceeds maximum of {max_items} items"
        )
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, str):
            raise WorkerReportValidationError(f"{field_name} entries must be strings")
        trimmed = item.strip()
        if not trimmed:
            raise WorkerReportValidationError(f"{field_name} cannot contain blank entries")
        if any(ord(ch) < 32 for ch in trimmed):
            raise WorkerReportValidationError(
                f"{field_name} cannot contain control characters"
            )
        if len(trimmed) > max_item_chars:
            raise WorkerReportValidationError(
                f"{field_name} entry exceeds maximum length of {max_item_chars} characters"
            )
        if trimmed not in seen:
            seen.add(trimmed)
            cleaned.append(trimmed)
    return cleaned


def _permitted_workspace_roots(
    request_ctx: RequestContext,
    project: ProjectRecord,
) -> list[Path]:
    roots: list[Path] = []
    if request_ctx.workspace is not None:
        roots.append(request_ctx.workspace.expanduser().resolve(strict=False))
    if request_ctx.workspace_scope is not None:
        project_path = getattr(request_ctx.workspace_scope, "project_path", None)
        if isinstance(project_path, Path):
            roots.append(project_path.expanduser().resolve(strict=False))
    for ref in project.workspace_refs:
        roots.append(Path(ref).expanduser().resolve(strict=False))
    deduped: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        if root not in seen:
            seen.add(root)
            deduped.append(root)
    return deduped


def _is_within_roots(candidate: Path, roots: Sequence[Path]) -> bool:
    if not roots:
        return False
    resolved = candidate.expanduser().resolve(strict=False)
    return any(resolved == root or resolved.is_relative_to(root) for root in roots)


def _validate_evidence_ref_scope(
    ref: str,
    *,
    roots: Sequence[Path],
) -> None:
    if "://" in ref:
        parsed = urlsplit(ref)
        scheme = parsed.scheme.lower()
        if scheme in _DISALLOWED_EVIDENCE_SCHEMES:
            raise WorkerReportValidationError(f"Unsupported evidence URI scheme: {scheme}")
        if scheme == "file":
            path_text = unquote(parsed.path)
            if not path_text or not _is_within_roots(Path(path_text), roots):
                raise WorkerReportValidationError(
                    "File evidence reference is outside permitted workspace scope"
                )
            return
        if scheme in _LOGICAL_EVIDENCE_SCHEMES:
            return
        raise WorkerReportValidationError(f"Unsupported evidence URI scheme: {scheme}")

    if ":" in ref and not ref.startswith(("/", "~", ".")):
        prefix, remainder = ref.split(":", 1)
        if _COLON_SCHEME_RE.fullmatch(prefix):
            if prefix.lower() in {"artifact", "shared", "entry", "quote"} and remainder.strip():
                return
            raise WorkerReportValidationError(
                f"Unsupported evidence reference scheme: {prefix.lower()}"
            )

    candidate = Path(ref)
    if ref.startswith("~") or candidate.is_absolute():
        if not _is_within_roots(candidate, roots):
            raise WorkerReportValidationError(
                "Filesystem evidence reference is outside permitted workspace scope"
            )
        return

    if ".." in candidate.parts:
        raise WorkerReportValidationError(
            "Relative evidence reference cannot contain parent traversal segments"
        )
    if not roots:
        raise WorkerReportValidationError(
            "Filesystem evidence reference is not permitted for a folderless workspace"
        )
    if not any(_is_within_roots(root / candidate, roots) for root in roots):
        raise WorkerReportValidationError(
            "Relative evidence reference escapes permitted workspace scope"
        )


def _parse_report_inputs(
    *,
    finding: object,
    blocker: object,
    question: object,
    permitted_evidence: object,
    input_versions_used: object,
    next_step: object,
    covers_turn: object,
    unexpected: Mapping[str, object],
) -> tuple[
    Literal["result", "note", "question"],
    str,
    str | None,
    list[str],
    list[str],
    str | None,
    bool,
    dict[str, object],
]:
    if unexpected:
        blocked = ", ".join(sorted(unexpected))
        raise WorkerReportValidationError(
            f"Refused: workers cannot supply or override fields ({blocked})"
        )
    if type(covers_turn) is not bool:
        raise WorkerReportValidationError("covers_turn must be a boolean")

    cleaned_finding = _normalize_optional_text(
        finding,
        field_name="finding",
        max_chars=MAX_FINDING_CHARS,
    )
    cleaned_blocker = _normalize_optional_text(
        blocker,
        field_name="blocker",
        max_chars=MAX_BLOCKER_CHARS,
    )
    cleaned_question = _normalize_optional_text(
        question,
        field_name="question",
        max_chars=MAX_QUESTION_CHARS,
    )
    cleaned_next_step = _normalize_optional_text(
        next_step,
        field_name="next_step",
        max_chars=MAX_NEXT_STEP_CHARS,
    )
    evidence_list = _normalize_string_list(
        permitted_evidence,
        field_name="permitted_evidence",
        max_items=MAX_EVIDENCE_ITEMS,
        max_item_chars=MAX_EVIDENCE_REF_CHARS,
    )
    versions_list = _normalize_string_list(
        input_versions_used,
        field_name="input_versions_used",
        max_items=MAX_INPUT_VERSION_ITEMS,
        max_item_chars=MAX_INPUT_VERSION_CHARS,
    )

    if cleaned_finding is None and cleaned_blocker is None and cleaned_question is None:
        raise WorkerReportValidationError(
            "Report requires at least one of finding, blocker, or question"
        )
    if cleaned_question is not None:
        if cleaned_finding is not None or cleaned_blocker is not None:
            raise WorkerReportValidationError(
                "Report an owner question separately from a finding or blocker"
            )
        if covers_turn:
            raise WorkerReportValidationError(
                "A question report cannot set covers_turn=True"
            )
        kind: Literal["result", "note", "question"] = "question"
        summary = cleaned_question
    elif covers_turn:
        kind = "result"
        summary = cleaned_finding if cleaned_finding is not None else cast(str, cleaned_blocker)
    else:
        kind = "note"
        summary = cleaned_finding if cleaned_finding is not None else cast(str, cleaned_blocker)

    canonical_input: dict[str, object] = {
        "finding": cleaned_finding,
        "blocker": cleaned_blocker,
        "question": cleaned_question,
        "permitted_evidence": evidence_list,
        "input_versions_used": versions_list,
        "next_step": cleaned_next_step,
        "covers_turn": covers_turn,
    }
    return (
        kind,
        summary,
        cleaned_blocker,
        evidence_list,
        versions_list,
        cleaned_next_step,
        covers_turn,
        canonical_input,
    )


async def reconcile_worker_tool_execution(
    store: WorkStore,
    *,
    origin: SourceOriginLike,
    tool_execution_id: str,
) -> OperationReceipt | None:
    """Reconcile a lost tool response using ``(origin, tool_execution_id)`` with zero LLM calls."""
    receipt = await get_receipt_by_tool_execution(store, origin, tool_execution_id)
    if receipt is None or receipt.operation_kind != "worker_report":
        return None
    return receipt


async def _run_evidence_checker(
    checker: PermittedEvidenceChecker,
    assignment: AssignmentRecord,
    project: ProjectRecord,
    evidence_refs: Sequence[str],
) -> bool:
    outcome = checker(assignment, project, evidence_refs)
    if inspect.isawaitable(outcome):
        return bool(await outcome)
    return bool(outcome)


async def commit_worker_report(
    store: WorkStore,
    request_ctx: RequestContext | None,
    *,
    finding: str | None = None,
    blocker: str | None = None,
    question: str | None = None,
    permitted_evidence: list[str] | None = None,
    input_versions_used: list[str] | None = None,
    next_step: str | None = None,
    covers_turn: bool = False,
    home_session_key: str | None = None,
    permitted_evidence_checker: PermittedEvidenceChecker | None = None,
    unexpected_fields: Mapping[str, object] | None = None,
) -> WorkerReportResult:
    """Validate and atomically commit (or idempotently replay) one worker report."""
    if not is_reporting_context_eligible(request_ctx, home_session_key=home_session_key):
        raise WorkerReportEligibilityError(
            "report_work_update is only available to actively linked worker sessions"
        )
    assert request_ctx is not None
    assert request_ctx.source_state is not None

    tool_exec = request_ctx.tool_execution
    if tool_exec is None:
        raise WorkerReportEligibilityError(
            "report_work_update requires a trusted tool execution identity"
        )
    if tool_exec.tool_name != REPORTING_TOOL_NAME:
        raise WorkerReportEligibilityError(
            "Tool execution identity does not match report_work_update"
        )

    (
        kind,
        summary,
        cleaned_blocker,
        evidence_list,
        versions_list,
        cleaned_next_step,
        validated_covers_turn,
        canonical_input,
    ) = _parse_report_inputs(
        finding=finding,
        blocker=blocker,
        question=question,
        permitted_evidence=permitted_evidence,
        input_versions_used=input_versions_used,
        next_step=next_step,
        covers_turn=covers_turn,
        unexpected=unexpected_fields or {},
    )

    origin = SourceOrigin.from_origin(request_ctx.source_state)
    raw_revision = getattr(request_ctx.source_state, "revision", None)
    source_revision = (
        raw_revision
        if isinstance(raw_revision, int) and not isinstance(raw_revision, bool) and raw_revision >= 0
        else None
    )
    from kohaku.webui.metadata import WEBUI_TURN_METADATA_KEY

    # Root settlement uses the admitted WebUI ID. The tool trace has its own clock ID.
    raw_turn_id = getattr(request_ctx, "metadata", {}).get(WEBUI_TURN_METADATA_KEY) or request_ctx.turn_id
    turn_id = raw_turn_id.strip() if isinstance(raw_turn_id, str) and raw_turn_id.strip() else None

    operation_id = derive_worker_report_operation_id(origin, tool_exec.execution_id)
    payload_digest = canonical_payload_digest(canonical_input)

    if permitted_evidence_checker is not None and evidence_list:
        scope_check = await store.run_read(
            lambda conn: _read_active_scope_in_tx(conn, origin=origin)
        )
        if scope_check is not None:
            assignment_for_check, project_for_check = scope_check
            if not await _run_evidence_checker(
                permitted_evidence_checker,
                assignment_for_check,
                project_for_check,
                evidence_list,
            ):
                raise WorkerReportValidationError(
                    "Evidence reference rejected by permitted_evidence_checker"
                )

    def _commit_in_tx(conn: sqlite3.Connection) -> WorkerReportResult:
        active_assignment = _active_assignment_in_tx(
            conn,
            store_identity=origin.store_identity,
            session_key=origin.session_key,
        )
        by_op = get_receipt_by_operation_id_in_tx(conn, operation_id)
        by_exec = get_receipt_by_tool_execution_in_tx(conn, origin, tool_exec.execution_id)
        if by_op is not None or by_exec is not None:
            existing_hint = by_op if by_op is not None else by_exec
            assert existing_hint is not None
            expected_project_id = (
                active_assignment.project_id
                if active_assignment is not None
                else existing_hint.project_id
            )
            replayed_receipt = find_replay_receipt_in_tx(
                conn,
                operation_id=operation_id,
                operation_kind="worker_report",
                actor_kind="worker",
                actor_id=origin.session_key,
                payload_digest=payload_digest,
                project_id=expected_project_id,
                origin=origin,
                tool_execution_id=tool_exec.execution_id,
            )
            assert replayed_receipt is not None
            replayed_entry: WorkEntryRecord | None = None
            if replayed_receipt.entry_id is not None:
                entry_row = conn.execute(
                    "SELECT * FROM work_entries WHERE id = ?",
                    (replayed_receipt.entry_id,),
                ).fetchone()
                if entry_row is not None:
                    replayed_entry = _row_to_work_entry(entry_row)
            result_meta = replayed_receipt.result
            raw_outcome_rev = result_meta.get("outcome_revision")
            outcome_rev = (
                raw_outcome_rev
                if isinstance(raw_outcome_rev, int) and not isinstance(raw_outcome_rev, bool)
                else None
            )
            raw_kind = result_meta.get("kind")
            replayed_kind: Literal["result", "note", "question"] = (
                cast(Literal["result", "note", "question"], raw_kind)
                if raw_kind in {"result", "note", "question"}
                else kind
            )
            raw_assignment_id = result_meta.get("assignment_id")
            assignment_id = (
                raw_assignment_id
                if isinstance(raw_assignment_id, str) and raw_assignment_id
                else (active_assignment.id if active_assignment is not None else "unknown")
            )
            raw_outcome_id = result_meta.get("outcome_id")
            outcome_id = raw_outcome_id if isinstance(raw_outcome_id, str) else None
            project_id = (
                replayed_receipt.project_id
                or (active_assignment.project_id if active_assignment is not None else "")
            )
            raw_covers_turn = result_meta.get("covers_turn")
            replayed_covers_turn = (
                raw_covers_turn if isinstance(raw_covers_turn, bool) else validated_covers_turn
            )
            return WorkerReportResult(
                receipt=replayed_receipt,
                replayed=True,
                entry=replayed_entry,
                assignment_id=assignment_id,
                project_id=project_id,
                outcome_id=outcome_id,
                outcome_revision=outcome_rev,
                kind=replayed_kind,
                covers_turn=replayed_covers_turn,
            )

        if (
            active_assignment is None
            or not active_assignment.active
            or not active_assignment.origin.same_origin(origin)
        ):
            raise WorkerReportEligibilityError(
                "Session does not have a matching active project assignment"
            )

        project_row = conn.execute(
            "SELECT * FROM projects WHERE id = ?",
            (active_assignment.project_id,),
        ).fetchone()
        if project_row is None:
            raise RecordNotFoundError(
                f"Project {active_assignment.project_id!r} not found"
            )
        project = _row_to_project(project_row)

        roots = _permitted_workspace_roots(request_ctx, project)
        for ref in evidence_list:
            _validate_evidence_ref_scope(ref, roots=roots)

        outcome: OutcomeRecord | None = None
        if active_assignment.outcome_id is not None:
            outcome_row = conn.execute(
                "SELECT * FROM outcomes WHERE id = ?",
                (active_assignment.outcome_id,),
            ).fetchone()
            if outcome_row is None:
                raise RecordNotFoundError(
                    f"Outcome {active_assignment.outcome_id!r} not found"
                )
            outcome = _row_to_outcome(outcome_row)
            if outcome.project_id != active_assignment.project_id:
                raise WorkStoreInvariantError(
                    f"Outcome {outcome.id!r} does not belong to project "
                    f"{active_assignment.project_id!r}"
                )

        now = utc_now()
        entry_id = f"ent_{uuid.uuid4().hex}"
        payload = WorkEntryPayload(
            summary=summary,
            next_action=cleaned_next_step,
            evidence_refs=evidence_list,
            decision_refs=versions_list,
            source_origin=origin,
            source_turn_id=turn_id,
            source_run_id=tool_exec.run_id,
            source_revision=source_revision,
            covers_turn=validated_covers_turn,
            external_wait=cleaned_blocker,
            needs_review=False,
            rationale=None,
            question_status="open" if kind == "question" else None,
            resolved_by_entry_id=None,
        )
        subject = active_assignment.role if kind == "question" else None
        entry = WorkEntryRecord(
            id=entry_id,
            project_id=active_assignment.project_id,
            outcome_id=active_assignment.outcome_id,
            assignment_id=active_assignment.id,
            kind=kind,
            actor_kind="worker",
            actor_id=origin.session_key,
            operation_id=operation_id,
            subject=subject,
            prior_entry_id=None,
            revision=1,
            payload=payload,
            created_at=now,
        )

        conn.execute(
            """
            INSERT INTO work_entries (
                id, project_id, outcome_id, assignment_id, kind,
                actor_kind, actor_id, operation_id, subject, prior_entry_id,
                revision, payload_json, is_fixture, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
            """,
            (
                entry.id,
                entry.project_id,
                entry.outcome_id,
                entry.assignment_id,
                entry.kind,
                entry.actor_kind,
                entry.actor_id,
                entry.operation_id,
                entry.subject,
                entry.prior_entry_id,
                entry.revision,
                entry.payload.model_dump_json(),
                entry.created_at.isoformat(),
            ),
        )

        updated_outcome_revision: int | None = outcome.revision if outcome is not None else None
        if (
            outcome is not None
            and outcome.disposition == "open"
            and (kind == "result" or cleaned_next_step is not None)
        ):
            next_action_value = (
                cleaned_next_step if cleaned_next_step is not None else outcome.next_action
            )
            new_outcome_revision = outcome.revision + 1
            cursor = conn.execute(
                """
                UPDATE outcomes
                SET next_entry_id = ?, next_action = ?, revision = ?, updated_at = ?
                WHERE id = ? AND revision = ?
                """,
                (
                    entry.id,
                    next_action_value,
                    new_outcome_revision,
                    now.isoformat(),
                    outcome.id,
                    outcome.revision,
                ),
            )
            if cursor.rowcount != 1:
                raise RevisionConflictError(
                    f"Outcome {outcome.id!r} was modified concurrently"
                )
            updated_outcome_revision = new_outcome_revision

        result_payload: dict[str, Any] = {
            "entry_id": entry.id,
            "project_id": active_assignment.project_id,
            "outcome_id": active_assignment.outcome_id,
            "assignment_id": active_assignment.id,
            "assignment_revision": active_assignment.revision,
            "outcome_revision": updated_outcome_revision,
            "kind": kind,
            "covers_turn": validated_covers_turn,
            "tool_execution_id": tool_exec.execution_id,
            "tool_event_id": tool_exec.event_id,
            "tool_ordinal": tool_exec.ordinal,
            "source_run_id": tool_exec.run_id,
            "source_stream_id": tool_exec.stream_id,
            "source_turn_id": turn_id,
            "source_revision": source_revision,
        }
        receipt = record_receipt_in_tx(
            conn,
            operation_id=operation_id,
            operation_kind="worker_report",
            actor_kind="worker",
            actor_id=origin.session_key,
            payload_digest=payload_digest,
            status="committed",
            project_id=active_assignment.project_id,
            origin=origin,
            tool_execution_id=tool_exec.execution_id,
            entry_id=entry.id,
            result=result_payload,
            created_at=now,
        )
        return WorkerReportResult(
            receipt=receipt,
            replayed=False,
            entry=entry,
            assignment_id=active_assignment.id,
            project_id=active_assignment.project_id,
            outcome_id=active_assignment.outcome_id,
            outcome_revision=updated_outcome_revision,
            kind=kind,
            covers_turn=validated_covers_turn,
        )

    return await store.run_write(_commit_in_tx)


def _read_active_scope_in_tx(
    conn: sqlite3.Connection,
    *,
    origin: SourceOrigin,
) -> tuple[AssignmentRecord, ProjectRecord] | None:
    assignment = _active_assignment_in_tx(
        conn,
        store_identity=origin.store_identity,
        session_key=origin.session_key,
    )
    if assignment is None or not assignment.active or not assignment.origin.same_origin(origin):
        return None
    row = conn.execute(
        "SELECT * FROM projects WHERE id = ?",
        (assignment.project_id,),
    ).fetchone()
    if row is None:
        return None
    return assignment, _row_to_project(row)


class ReportWorkUpdateTool(Tool):
    """Worker-only reporting tool for bounded findings, blockers, and owner questions."""

    def __init__(
        self,
        store: WorkStore,
        *,
        home_session_key: str | None | Callable[[], str | None] = None,
        permitted_evidence_checker: PermittedEvidenceChecker | None = None,
    ) -> None:
        self._store = store
        self._home_session_key = home_session_key
        self._permitted_evidence_checker = permitted_evidence_checker

    def _resolve_home_session_key(self) -> str | None:
        if callable(self._home_session_key):
            return self._home_session_key()
        return self._home_session_key

    async def is_eligible(self, request_ctx: RequestContext | None = None) -> bool:
        """Return whether this tool should be exposed to ``request_ctx``."""
        resolved_ctx = request_ctx if request_ctx is not None else current_request_context()
        return await is_reporting_tool_eligible(
            self._store,
            resolved_ctx,
            home_session_key=self._resolve_home_session_key(),
        )

    @property
    def name(self) -> str:
        return REPORTING_TOOL_NAME

    @property
    def description(self) -> str:
        return (
            "Report a bounded finding, blocker, or owner question for your active project "
            "assignment. Intermediate notes set covers_turn=false; final turn results set "
            "covers_turn=true. Workers cannot create outcomes, authorize sends, or resolve decisions."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "finding": {
                    "type": ["string", "null"],
                    "minLength": 1,
                    "maxLength": MAX_FINDING_CHARS,
                    "description": "Concise factual finding or completed result for the assignment.",
                },
                "blocker": {
                    "type": ["string", "null"],
                    "minLength": 1,
                    "maxLength": MAX_BLOCKER_CHARS,
                    "description": "External wait or missing dependency blocking further progress.",
                },
                "question": {
                    "type": ["string", "null"],
                    "minLength": 1,
                    "maxLength": MAX_QUESTION_CHARS,
                    "description": "Exact decision requested from the owner (submitted separately).",
                },
                "permitted_evidence": {
                    "type": ["array", "null"],
                    "maxItems": MAX_EVIDENCE_ITEMS,
                    "items": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_EVIDENCE_REF_CHARS,
                    },
                    "description": "Permitted evidence references (artifacts or workspace-scoped files).",
                },
                "input_versions_used": {
                    "type": ["array", "null"],
                    "maxItems": MAX_INPUT_VERSION_ITEMS,
                    "items": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_INPUT_VERSION_CHARS,
                    },
                    "description": "Decision or input version identifiers actually used.",
                },
                "next_step": {
                    "type": ["string", "null"],
                    "minLength": 1,
                    "maxLength": MAX_NEXT_STEP_CHARS,
                    "description": "Concrete next step or handoff remaining after this update.",
                },
                "covers_turn": {
                    "type": "boolean",
                    "default": False,
                    "description": (
                        "True only when this report covers the current turn's completed work "
                        "result; false for intermediate findings or blockers."
                    ),
                },
            },
            "required": [],
        }

    async def execute(
        self,
        *,
        finding: str | None = None,
        blocker: str | None = None,
        question: str | None = None,
        permitted_evidence: list[str] | None = None,
        input_versions_used: list[str] | None = None,
        next_step: str | None = None,
        covers_turn: bool = False,
        **unexpected: Any,
    ) -> ToolResult:
        request_ctx = current_request_context()
        try:
            outcome = await commit_worker_report(
                self._store,
                request_ctx,
                finding=finding,
                blocker=blocker,
                question=question,
                permitted_evidence=permitted_evidence,
                input_versions_used=input_versions_used,
                next_step=next_step,
                covers_turn=covers_turn,
                home_session_key=self._resolve_home_session_key(),
                permitted_evidence_checker=self._permitted_evidence_checker,
                unexpected_fields=unexpected,
            )
        except (
            WorkerReportError,
            OperationPayloadConflictError,
            WorkStoreError,
            ValueError,
        ) as exc:
            return ToolResult.error(f"Error: {exc}")

        response_payload = {
            "status": "replayed" if outcome.replayed else "committed",
            "replayed": outcome.replayed,
            "operation_id": outcome.receipt.operation_id,
            "entry_id": outcome.receipt.entry_id,
            "assignment_id": outcome.assignment_id,
            "project_id": outcome.project_id,
            "outcome_id": outcome.outcome_id,
            "outcome_revision": outcome.outcome_revision,
            "kind": outcome.kind,
            "covers_turn": outcome.covers_turn,
            "tool_execution_id": outcome.receipt.tool_execution_id,
            "payload_digest": outcome.receipt.payload_digest,
        }
        return ToolResult(json.dumps(response_payload, ensure_ascii=False, sort_keys=True))


__all__ = [
    "MAX_BLOCKER_CHARS",
    "MAX_EVIDENCE_ITEMS",
    "MAX_EVIDENCE_REF_CHARS",
    "MAX_FINDING_CHARS",
    "MAX_INPUT_VERSION_CHARS",
    "MAX_INPUT_VERSION_ITEMS",
    "MAX_NEXT_STEP_CHARS",
    "MAX_QUESTION_CHARS",
    "PermittedEvidenceChecker",
    "REPORTING_TOOL_NAME",
    "ReportWorkUpdateTool",
    "WorkerReportEligibilityError",
    "WorkerReportError",
    "WorkerReportResult",
    "WorkerReportValidationError",
    "commit_worker_report",
    "derive_worker_report_operation_id",
    "is_reporting_context_eligible",
    "is_reporting_tool_eligible",
    "is_reporting_tool_eligible_in_tx",
    "reconcile_worker_tool_execution",
]
