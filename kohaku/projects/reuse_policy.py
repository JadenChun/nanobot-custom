"""Session reuse and live-linking policy checks before assignment admission."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Protocol, cast, runtime_checkable

from pydantic import BaseModel, ConfigDict, TypeAdapter, field_validator

from kohaku.projects.models import (
    AssignmentRecord,
    OutcomeDisposition,
    OutcomeRecord,
    ProjectRecord,
    SourceOrigin,
    SourceOriginLike,
)
from kohaku.projects.protocols import (
    ApprovalsReader,
    RunStateReader,
    SavedSourceMetadataLike,
    SavedSourceReader,
)
from kohaku.projects.store import WorkStore, WorkStoreError
from kohaku.security.workspace_policy import is_path_within

_STRING_LIST_ADAPTER = TypeAdapter(list[str])


def _decode_project_row(row: sqlite3.Row) -> ProjectRecord:
    return ProjectRecord(
        id=str(row["id"]),
        name=str(row["name"]),
        purpose=str(row["purpose"]),
        workspace_refs=_STRING_LIST_ADAPTER.validate_json(str(row["workspace_refs_json"])),
        archived=bool(int(row["archived"])),
        revision=int(row["revision"]),
        created_at=datetime.fromisoformat(str(row["created_at"])),
        updated_at=datetime.fromisoformat(str(row["updated_at"])),
    )


def _decode_outcome_row(row: sqlite3.Row) -> OutcomeRecord:
    raw_disp = str(row["disposition"])
    disp: OutcomeDisposition = (
        "accepted"
        if raw_disp == "accepted"
        else "cancelled"
        if raw_disp == "cancelled"
        else "open"
    )
    return OutcomeRecord(
        id=str(row["id"]),
        project_id=str(row["project_id"]),
        objective=str(row["objective"]),
        criteria=str(row["criteria"]),
        disposition=disp,
        held=bool(int(row["held"])),
        next_entry_id=str(row["next_entry_id"]) if row["next_entry_id"] is not None else None,
        next_action=str(row["next_action"]) if row["next_action"] is not None else None,
        revision=int(row["revision"]),
        created_at=datetime.fromisoformat(str(row["created_at"])),
        updated_at=datetime.fromisoformat(str(row["updated_at"])),
    )


def _decode_assignment_row(row: sqlite3.Row) -> AssignmentRecord:
    ended_raw = row["ended_at"]
    archived_raw = row["archived_at"]
    return AssignmentRecord(
        id=str(row["id"]),
        project_id=str(row["project_id"]),
        outcome_id=str(row["outcome_id"]) if row["outcome_id"] is not None else None,
        role=str(row["role"]),
        origin=SourceOrigin(
            store_identity=str(row["store_identity"]),
            session_key=str(row["session_key"]),
            incarnation=str(row["incarnation"]),
            generation=int(row["generation"]),
        ),
        started_source_revision=int(row["started_source_revision"]),
        ended_source_revision=(
            int(row["ended_source_revision"]) if row["ended_source_revision"] is not None else None
        ),
        active=bool(int(row["active"])),
        revision=int(row["revision"]),
        started_at=datetime.fromisoformat(str(row["started_at"])),
        ended_at=datetime.fromisoformat(str(ended_raw)) if ended_raw is not None else None,
        archived_at=(
            datetime.fromisoformat(str(archived_raw)) if archived_raw is not None else None
        ),
    )


@runtime_checkable
class SessionSnapshotReader(Protocol):
    """Optional detached session snapshot reader for inspecting retained history."""

    def read_session_snapshot(self, key: str) -> object | None: ...


class ReuseDecision(BaseModel):
    """Structured result of evaluating whether a session may be linked or reused."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    allowed: bool
    reason_code: str
    detail: str
    requires_fresh_session: bool = False

    @field_validator("reason_code", "detail")
    @classmethod
    def _require_non_empty(cls, value: str, info: object) -> str:
        field_name = getattr(info, "field_name", None) or "field"
        if not value.strip():
            raise ValueError(f"{field_name} must be a non-empty string")
        return value


def _deny(
    reason_code: str,
    detail: str,
    *,
    requires_fresh_session: bool = False,
) -> ReuseDecision:
    return ReuseDecision(
        allowed=False,
        reason_code=reason_code,
        detail=detail,
        requires_fresh_session=requires_fresh_session,
    )


def _allow(reason_code: str, detail: str) -> ReuseDecision:
    return ReuseDecision(
        allowed=True,
        reason_code=reason_code,
        detail=detail,
        requires_fresh_session=False,
    )


def extract_workspace_scope_fields(
    raw_scope: object,
) -> tuple[str | None, str | None]:
    if raw_scope is None:
        return None, None
    if isinstance(raw_scope, Mapping):
        mapping = cast(Mapping[str, object], raw_scope)
        raw_path = mapping.get("project_path") or mapping.get("path")
        raw_mode = mapping.get("access_mode")
        path_val = str(raw_path) if isinstance(raw_path, (str, Path)) and str(raw_path).strip() else None
        mode_val = raw_mode if isinstance(raw_mode, str) and raw_mode.strip() else None
        return path_val, mode_val
    path_attr = getattr(raw_scope, "project_path", None)
    mode_attr = getattr(raw_scope, "access_mode", None)
    path_val = str(path_attr) if isinstance(path_attr, (str, Path)) and str(path_attr).strip() else None
    mode_val = mode_attr if isinstance(mode_attr, str) and mode_attr.strip() else None
    return path_val, mode_val


def _inspect_session_snapshot(
    snapshot: object,
    *,
    allow_interrupted_recovery: bool = False,
) -> tuple[bool, bool, bool, bool, object | None]:
    """Return ``(has_history, has_summary, has_pending_effects, has_unsettled_turn, scope)``."""
    from kohaku.session.source_store import SourceSessionStore

    messages_obj = getattr(snapshot, "messages", None)
    metadata_obj = getattr(snapshot, "metadata", None)
    last_consolidated_obj = getattr(snapshot, "last_consolidated", 0)

    has_history = False
    has_unsettled_turn = False
    non_command: list[Mapping[str, Any]] = []
    if isinstance(messages_obj, Sequence) and not isinstance(messages_obj, (str, bytes)):
        pending_tool_call_ids: set[str] = set()
        for item in cast(Sequence[object], messages_obj):
            if not isinstance(item, Mapping):
                continue
            msg = cast(Mapping[str, Any], item)
            if msg.get("_command"):
                continue
            role = msg.get("role")
            if role in {"user", "assistant", "tool"}:
                non_command.append(msg)
                if role == "assistant":
                    raw_calls = msg.get("tool_calls")
                    if isinstance(raw_calls, list):
                        for call in cast(list[object], raw_calls):
                            if isinstance(call, Mapping):
                                call_id = cast(Mapping[str, Any], call).get("id")
                                if isinstance(call_id, str) and call_id:
                                    pending_tool_call_ids.add(call_id)
                elif role == "tool":
                    call_id = msg.get("tool_call_id")
                    if isinstance(call_id, str) and call_id:
                        pending_tool_call_ids.discard(call_id)
        if non_command:
            has_history = True
            if pending_tool_call_ids:
                if not (
                    allow_interrupted_recovery
                    and SourceSessionStore.can_settle_interrupted_events(non_command)
                ):
                    has_unsettled_turn = True

    has_summary = False
    if isinstance(last_consolidated_obj, int) and not isinstance(last_consolidated_obj, bool):
        if last_consolidated_obj > 0:
            has_summary = True

    has_pending_effects = False
    scope_obj: object | None = None
    if isinstance(metadata_obj, Mapping):
        meta = cast(Mapping[str, Any], metadata_obj)
        checkpoint = meta.get("context_checkpoint")
        if isinstance(checkpoint, Mapping) and cast(Mapping[str, Any], checkpoint).get("summary"):
            has_summary = True
        if meta.get("summary"):
            has_summary = True
        if (
            "execution_lease" in meta
            or "runtime_checkpoint" in meta
            or "pending_user_turn" in meta
        ):
            has_pending_effects = True
        elif meta.get("execution_recovery_required") is True:
            if not (
                allow_interrupted_recovery
                and SourceSessionStore.can_settle_interrupted_events(non_command)
            ):
                has_pending_effects = True
        scope_obj = meta.get("workspace_scope")

    return has_history, has_summary, has_pending_effects, has_unsettled_turn, scope_obj


class ReusePolicy:
    """Evaluates whether an existing session may be linked or reused for managed work."""

    def __init__(self, store: WorkStore) -> None:
        self._store = store

    async def evaluate(
        self,
        *,
        project_id: str,
        session_key: str,
        role: str,
        outcome_id: str | None = None,
        expected_origin: SourceOriginLike | None = None,
        owner_authorized: bool = True,
        actor_kind: str = "owner",
        explicit_reconnect: bool = False,
        source_reader: SavedSourceReader | None = None,
        run_state_reader: RunStateReader | None = None,
        approvals_reader: ApprovalsReader | None = None,
        session_reader: SessionSnapshotReader | None = None,
        saved_metadata: SavedSourceMetadataLike | None = None,
        origin: SourceOriginLike | None = None,
        run_state: Mapping[str, object] | None = None,
        session_snapshot: object | None = None,
        has_retained_history: bool | None = None,
        has_compacted_summary: bool | None = None,
        retained_history_compatible: bool | None = None,
        has_mixed_history: bool = False,
        pending_uncommitted_effects: bool = False,
        has_unsettled_turn: bool = False,
        default_workspace: Path | str | None = None,
        required_access_mode: Literal["restricted", "full"] | None = None,
        allow_role_change: bool = False,
        allow_interrupted_recovery: bool = False,
    ) -> ReuseDecision:
        """Evaluate session reuse / live-linking safety against WorkStore and runtime state."""
        if not owner_authorized or actor_kind != "owner":
            return _deny(
                "owner_authority_required",
                "Only the authorized owner may link or reuse a managed session.",
            )

        if not project_id.strip() or not role.strip() or not session_key.strip():
            return _deny(
                "invalid_reuse_request",
                "project_id, role, and session_key must be non-empty.",
            )

        resolved_meta = saved_metadata
        if resolved_meta is None and source_reader is not None:
            try:
                resolved_meta = await asyncio.to_thread(
                    source_reader.read_saved_source_metadata, session_key
                )
            except Exception:
                return _deny(
                    "source_metadata_unavailable",
                    "Could not verify saved session source metadata.",
                )

        raw_origin: SourceOriginLike | None = (
            resolved_meta.state if resolved_meta is not None else origin
        )
        if raw_origin is None:
            return _deny(
                "source_origin_unavailable",
                "Canonical session source origin is unavailable.",
                requires_fresh_session=True,
            )

        try:
            current_origin = SourceOrigin.from_origin(raw_origin)
        except ValueError as exc:
            return _deny(
                "invalid_source_origin",
                f"Session source origin is invalid: {exc}",
                requires_fresh_session=True,
            )

        if current_origin.session_key != session_key:
            return _deny(
                "origin_session_key_mismatch",
                "Source origin session_key does not match the target session_key.",
            )

        if expected_origin is not None and not current_origin.same_origin(expected_origin):
            return _deny(
                "origin_mismatch",
                "Current session origin does not match the expected origin.",
            )

        # Check live run state (reject running / waiting_approval / stopping)
        effective_run_state = run_state
        if effective_run_state is None and run_state_reader is not None:
            try:
                effective_run_state = run_state_reader.snapshot(session_key)
            except Exception:
                return _deny(
                    "run_state_unavailable",
                    "Live run state could not be verified.",
                )
        if effective_run_state is not None:
            snap_incarnation = effective_run_state.get("source_incarnation")
            if snap_incarnation is not None and snap_incarnation != current_origin.incarnation:
                return _deny(
                    "origin_mismatch",
                    "Live run incarnation does not match canonical source origin.",
                )
            live_state = effective_run_state.get("state")
            if live_state in {"running", "waiting_approval", "stopping"}:
                return _deny(
                    "active_turn_in_progress",
                    f"Session has an active turn ({live_state}) and is not at a turn boundary.",
                )

        # Check pending runtime approvals
        if approvals_reader is not None:
            try:
                approvals = approvals_reader.pending_approvals_for_key(session_key)
            except Exception:
                return _deny(
                    "approvals_unavailable",
                    "Pending runtime approvals could not be verified.",
                )
            if approvals:
                return _deny(
                    "pending_approvals_present",
                    "Session has pending runtime approvals that must be resolved first.",
                )

        # Check source turn boundary, crash leases, and settled disposition
        interrupted_recovery_pending = False
        if resolved_meta is not None:
            if resolved_meta.recovery_required:
                if not allow_interrupted_recovery:
                    return _deny(
                        "unverified_crash_lease",
                        "Session has an unverified crash lease requiring recovery before reuse.",
                    )
                interrupted_recovery_pending = True
            if resolved_meta.has_execution_lease:
                return _deny(
                    "active_execution_lease",
                    "Session holds an active execution lease and is not at a clean turn boundary.",
                )
            settled = resolved_meta.last_settled_turn
            if settled is not None:
                if not current_origin.same_origin(settled):
                    return _deny(
                        "unverified_turn_boundary",
                        "Latest settled turn origin does not match current source origin.",
                    )
                if settled.source_revision > resolved_meta.state.revision:
                    return _deny(
                        "unverified_turn_boundary",
                        "Settled turn revision exceeds current source revision.",
                    )
                if settled.disposition == "interrupted" and pending_uncommitted_effects:
                    return _deny(
                        "pending_uncommitted_effects",
                        "Interrupted turn has unresolved uncommitted effects.",
                    )

        # Inspect detached session snapshot if provided or readable
        effective_snapshot = session_snapshot
        if effective_snapshot is None and session_reader is not None:
            try:
                effective_snapshot = await asyncio.to_thread(
                    session_reader.read_session_snapshot, session_key
                )
            except Exception:
                return _deny(
                    "session_snapshot_unavailable",
                    "Session history could not be inspected safely.",
                )

        if interrupted_recovery_pending and effective_snapshot is None:
            return _deny(
                "unverified_crash_lease",
                "Session has an unverified crash lease requiring recovery before reuse.",
            )

        snap_history = False
        snap_summary = False
        snap_pending = False
        snap_unsettled = False
        snap_scope: object | None = None
        if effective_snapshot is not None:
            (
                snap_history,
                snap_summary,
                snap_pending,
                snap_unsettled,
                snap_scope,
            ) = _inspect_session_snapshot(
                effective_snapshot,
                allow_interrupted_recovery=allow_interrupted_recovery,
            )

        effective_has_history = (
            snap_history if has_retained_history is None else has_retained_history
        )
        effective_has_summary = (
            snap_summary if has_compacted_summary is None else has_compacted_summary
        )
        effective_pending_effects = pending_uncommitted_effects or snap_pending
        effective_unsettled = has_unsettled_turn or snap_unsettled

        if effective_unsettled:
            return _deny(
                "unverified_turn_boundary",
                "Session is not at a clean settled turn boundary.",
            )
        if effective_pending_effects:
            return _deny(
                "pending_uncommitted_effects",
                "Session has pending uncommitted effects or checkpoints.",
            )

        # Query WorkStore for project, outcome, prior assignments (active & historical), and exclusions
        try:
            (
                project,
                outcome,
                prior_assignments,
                exclusion_reasons,
            ) = await self._load_work_state(
                project_id=project_id,
                outcome_id=outcome_id,
                origin=current_origin,
            )
        except (WorkStoreError, sqlite3.Error, OSError) as exc:
            return _deny(
                "work_store_unavailable",
                f"WorkStore is unavailable for reuse verification: {exc}",
            )

        if project is None:
            return _deny("project_not_found", f"Project {project_id!r} was not found.")
        if project.archived:
            return _deny("project_archived", f"Project {project_id!r} is archived.")
        if outcome_id is not None:
            if outcome is None:
                return _deny("outcome_not_found", f"Outcome {outcome_id!r} was not found.")
            if outcome.project_id != project_id:
                return _deny(
                    "cross_project_outcome_mismatch",
                    "Target outcome belongs to a different project.",
                )
            if outcome.disposition != "open":
                return _deny(
                    "outcome_not_open",
                    f"Outcome {outcome_id!r} is {outcome.disposition} and cannot accept work.",
                )

        for excl_reason, excl_project_id in exclusion_reasons:
            if excl_reason == "home_session":
                return _deny(
                    "home_session_not_reusable",
                    "Kohaku Home cannot be linked or reused as a managed project worker.",
                    requires_fresh_session=True,
                )
            if excl_project_id is not None and excl_project_id != project_id:
                return _deny(
                    "cross_project_relabeling_rejected",
                    "Session has a memory exclusion bound to a different project.",
                    requires_fresh_session=True,
                )

        # Workspace scope compatibility
        raw_scope = (
            resolved_meta.workspace_scope
            if resolved_meta is not None and resolved_meta.workspace_scope is not None
            else snap_scope
        )
        scope_path, scope_mode = extract_workspace_scope_fields(raw_scope)
        if (
            required_access_mode is not None
            and scope_mode is not None
            and scope_mode != required_access_mode
        ):
            return _deny(
                "workspace_access_mode_mismatch",
                f"Session access mode {scope_mode!r} does not match required {required_access_mode!r}.",
                requires_fresh_session=True,
            )

        scope_decision = _check_workspace_scope(
            project=project,
            scope_path=scope_path,
            workspace_scope_present=(
                resolved_meta.workspace_scope_present
                if resolved_meta is not None
                else raw_scope is not None
            ),
            default_workspace=default_workspace,
        )
        if scope_decision is not None:
            return scope_decision

        # Prior assignment history (both active and historical active = 0)
        for prior in prior_assignments:
            if prior.project_id != project_id:
                return _deny(
                    "cross_project_relabeling_rejected",
                    "Session was previously or is currently linked to a different project "
                    "and cannot be relabeled, even if both projects share a folder.",
                    requires_fresh_session=True,
                )

        if has_mixed_history:
            return _deny(
                "mixed_history_rejected",
                "Session has mixed project or outcome history and cannot be reused.",
                requires_fresh_session=True,
            )

        if not prior_assignments:
            if effective_has_history or effective_has_summary:
                return _deny(
                    "unknown_prior_history_rejected",
                    "Untracked session contains retained history or compacted summaries; "
                    "start a fresh session for managed work.",
                    requires_fresh_session=True,
                )
            return _allow(
                "fresh_session_eligible",
                "Fresh untracked session at a clean boundary is eligible for linking.",
            )

        latest = prior_assignments[-1]

        # Reset or replaced session (incarnation / generation mismatch)
        if latest.origin.incarnation != current_origin.incarnation:
            return _deny(
                "session_replaced_requires_replacement",
                "Session incarnation changed (replaced or recreated); explicit replacement is required.",
                requires_fresh_session=True,
            )
        if latest.origin.generation != current_origin.generation:
            if not explicit_reconnect:
                return _deny(
                    "session_reset_requires_reconnect",
                    "Session generation changed after reset; explicit reconnect is required.",
                    requires_fresh_session=False,
                )
            if retained_history_compatible is False:
                return _deny(
                    "incompatible_retained_history",
                    "Retained history is incompatible with reconnecting this session.",
                    requires_fresh_session=True,
                )

        # Role compatibility
        if latest.role != role and not allow_role_change:
            return _deny(
                "incompatible_role",
                f"Session role {latest.role!r} is incompatible with requested role {role!r}.",
                requires_fresh_session=True,
            )

        # Same project + same outcome vs same project + new outcome
        if latest.outcome_id == outcome_id:
            if retained_history_compatible is False:
                return _deny(
                    "incompatible_retained_history",
                    "Retained history or compacted summary is incompatible with the outcome.",
                    requires_fresh_session=True,
                )
            if explicit_reconnect and latest.origin.generation != current_origin.generation:
                return _allow(
                    "explicit_reconnect_eligible",
                    "Reset session verified for explicit reconnect to the same project and outcome.",
                )
            return _allow(
                "same_outcome_compatible",
                "Existing session is compatible with the same project and outcome.",
            )

        # Same project + new outcome
        if retained_history_compatible is False:
            return _deny(
                "new_outcome_context_incompatible",
                "Retained history or compacted summaries do not fit the new outcome.",
                requires_fresh_session=True,
            )
        if (effective_has_history or effective_has_summary) and retained_history_compatible is not True:
            return _deny(
                "new_outcome_context_incompatible",
                "Retained history or compacted summaries are not verified to fit the new outcome; "
                "use a fresh session.",
                requires_fresh_session=True,
            )
        return _allow(
            "same_project_new_outcome_compatible",
            "Session is at a clean turn boundary and compatible with the new outcome in the same project.",
        )

    async def _load_work_state(
        self,
        *,
        project_id: str,
        outcome_id: str | None,
        origin: SourceOrigin,
    ) -> tuple[
        ProjectRecord | None,
        OutcomeRecord | None,
        list[AssignmentRecord],
        list[tuple[str, str | None]],
    ]:
        def _read(
            conn: sqlite3.Connection,
        ) -> tuple[
            ProjectRecord | None,
            OutcomeRecord | None,
            list[AssignmentRecord],
            list[tuple[str, str | None]],
        ]:
            proj_row = conn.execute(
                "SELECT * FROM projects WHERE id = ?", (project_id,)
            ).fetchone()
            project = _decode_project_row(proj_row) if proj_row is not None else None

            outcome: OutcomeRecord | None = None
            if outcome_id is not None:
                out_row = conn.execute(
                    "SELECT * FROM outcomes WHERE id = ?", (outcome_id,)
                ).fetchone()
                outcome = _decode_outcome_row(out_row) if out_row is not None else None

            asg_rows = conn.execute(
                """
                SELECT * FROM assignments
                WHERE store_identity = ? AND session_key = ?
                ORDER BY started_at ASC, id ASC
                """,
                (origin.store_identity, origin.session_key),
            ).fetchall()
            assignments = [_decode_assignment_row(row) for row in asg_rows]

            excl_rows = conn.execute(
                """
                SELECT reason, project_id FROM memory_exclusions
                WHERE store_identity = ? AND session_key = ?
                  AND (incarnation IS NULL OR incarnation = ?)
                  AND (generation IS NULL OR generation = ?)
                """,
                (
                    origin.store_identity,
                    origin.session_key,
                    origin.incarnation,
                    origin.generation,
                ),
            ).fetchall()
            exclusions: list[tuple[str, str | None]] = [
                (str(row["reason"]), str(row["project_id"]) if row["project_id"] is not None else None)
                for row in excl_rows
            ]
            return project, outcome, assignments, exclusions

        return await self._store.run_read(_read)


def _check_workspace_scope(
    *,
    project: ProjectRecord,
    scope_path: str | None,
    workspace_scope_present: bool,
    default_workspace: Path | str | None,
) -> ReuseDecision | None:
    if scope_path is None:
        return None
    normalized_scope = Path(scope_path).expanduser().resolve(strict=False)
    if project.workspace_refs:
        allowed_roots = [
            Path(ref).expanduser().resolve(strict=False)
            for ref in project.workspace_refs
        ]
        if not any(is_path_within(normalized_scope, root) for root in allowed_roots):
            return _deny(
                "workspace_scope_mismatch",
                "Session workspace scope lies outside the target project's configured folders.",
                requires_fresh_session=True,
            )
        return None

    # Folderless project: reject sessions explicitly attached to a non-default folder
    if default_workspace is not None:
        normalized_default = Path(default_workspace).expanduser().resolve(strict=False)
        if normalized_scope != normalized_default:
            return _deny(
                "workspace_scope_mismatch",
                "Folderless project cannot reuse a session attached to a specific workspace folder.",
                requires_fresh_session=True,
            )
    elif workspace_scope_present:
        return _deny(
            "workspace_scope_mismatch",
            "Folderless project cannot reuse a session with an attached workspace scope.",
            requires_fresh_session=True,
        )
    return None


async def evaluate_assignment_reuse(
    store: WorkStore,
    *,
    project_id: str,
    session_key: str,
    role: str,
    outcome_id: str | None = None,
    expected_origin: SourceOriginLike | None = None,
    owner_authorized: bool = True,
    actor_kind: str = "owner",
    explicit_reconnect: bool = False,
    source_reader: SavedSourceReader | None = None,
    run_state_reader: RunStateReader | None = None,
    approvals_reader: ApprovalsReader | None = None,
    session_reader: SessionSnapshotReader | None = None,
    saved_metadata: SavedSourceMetadataLike | None = None,
    origin: SourceOriginLike | None = None,
    run_state: Mapping[str, object] | None = None,
    session_snapshot: object | None = None,
    has_retained_history: bool | None = None,
    has_compacted_summary: bool | None = None,
    retained_history_compatible: bool | None = None,
    has_mixed_history: bool = False,
    pending_uncommitted_effects: bool = False,
    has_unsettled_turn: bool = False,
    default_workspace: Path | str | None = None,
    required_access_mode: Literal["restricted", "full"] | None = None,
    allow_role_change: bool = False,
) -> ReuseDecision:
    """Convenience entrypoint delegating to ``ReusePolicy(store).evaluate(...)``."""
    return await ReusePolicy(store).evaluate(
        project_id=project_id,
        session_key=session_key,
        role=role,
        outcome_id=outcome_id,
        expected_origin=expected_origin,
        owner_authorized=owner_authorized,
        actor_kind=actor_kind,
        explicit_reconnect=explicit_reconnect,
        source_reader=source_reader,
        run_state_reader=run_state_reader,
        approvals_reader=approvals_reader,
        session_reader=session_reader,
        saved_metadata=saved_metadata,
        origin=origin,
        run_state=run_state,
        session_snapshot=session_snapshot,
        has_retained_history=has_retained_history,
        has_compacted_summary=has_compacted_summary,
        retained_history_compatible=retained_history_compatible,
        has_mixed_history=has_mixed_history,
        pending_uncommitted_effects=pending_uncommitted_effects,
        has_unsettled_turn=has_unsettled_turn,
        default_workspace=default_workspace,
        required_access_mode=required_access_mode,
        allow_role_change=allow_role_change,
    )


__all__ = [
    "ReuseDecision",
    "ReusePolicy",
    "SessionSnapshotReader",
    "evaluate_assignment_reuse",
]
