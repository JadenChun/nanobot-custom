"""Project lookup and work proposals for the Home assistant."""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from kohaku.agent.tools.base import Tool, ToolResult
from kohaku.agent.tools.context import RequestContext, current_request_context
from kohaku.projects.context_provider import is_home_assistant_context
from kohaku.projects.model_routing import (
    ChoiceLifetime,
    ModelRoutingError,
    ResolvedModelChoice,
    resolve_routing_choice,
)
from kohaku.projects.models import (
    AssignmentRecord,
    OutcomeRecord,
    ProjectRecord,
    SourceOrigin,
    WorkEntryKind,
    WorkEntryPayload,
    WorkEntryRecord,
)
from kohaku.projects.presentations import PresentationItem, PresentationStore
from kohaku.projects.projection import (
    MAX_OVERVIEW_LIMIT,
    ModelLocality,
    ProjectDetailResponse,
    ProjectOverviewPayload,
    ProjectsReadProjection,
    SessionAssignmentRowPayload,
)
from kohaku.projects.protocols import (
    ApprovalsReader,
    RunStateReader,
    SavedSourceReader,
)
from kohaku.projects.reuse_policy import ReusePolicy, SessionSnapshotReader
from kohaku.projects.store import SchemaMigrationError, WorkStore, WorkStoreError

if TYPE_CHECKING:
    from kohaku.config.schema import Config
    from kohaku.projects.creation import ProjectCreation

LOOKUP_TOOL_NAME = "lookup_project_work"
PROPOSE_TOOL_NAME = "propose_work_action"
MANAGE_PROJECTS_TOOL_NAME = "manage_projects"
HOME_ASSISTANT_TOOL_NAMES: frozenset[str] = frozenset(
    {LOOKUP_TOOL_NAME, PROPOSE_TOOL_NAME, MANAGE_PROJECTS_TOOL_NAME}
)

ProposalMode = Literal[
    "read_only",
    "reuse_idle",
    "steer_active",
    "queue_next_turn",
    "start_fresh",
    "confirm_decision",
    "clarify",
]
EXECUTABLE_INC3_OWNER_ACTIONS: frozenset[str] = frozenset(
    {
        "projects.question.resolve",
        "projects.decision.correct",
        "projects.outcome.update",
        "projects.assignment.attach",
    }
)

_NEGATIVE_INSTRUCTION_RE = re.compile(
    r"(?:"
    r"\b(?:don['’]?t|do\s+not|never|avoid|exclude|reject|stop)\s+"
    r"(?:use|using|pick|picking|save|saving|set|setting|apply|applying|include|including|commit|committing|choose|choosing)"
    r"|"
    r"^\s*(?:don['’]?t|do\s+not|never|not)\b"
    r")",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"[a-z0-9_-]{2,}")


class ProposalSourceEvidence(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str
    entry_id: str
    label: str
    verified: bool


class ProposalModelChoice(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    preset: str
    provider: str
    model: str
    locality: ModelLocality
    reasoning_effort: str | None = None
    config_fingerprint: str
    scope: ChoiceLifetime
    locality_disclosure: str
    matches_requested_locality: bool


class ProposalWorkspaceScope(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    folder_path: str | None = None
    shared_context_summary: str
    grants_new_access: Literal[False] = False


class ProposalOwnerActionHint(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    action: str
    payload: dict[str, Any] = Field(default_factory=dict)


class _ProposalDispatchContext(BaseModel):
    """One complete, gateway-read dispatch snapshot; never model arguments."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    start_revision: int | None = None
    step_id: str
    step_revision: PositiveInt
    assignment_revision: PositiveInt
    required_inputs: dict[str, PositiveInt]
    expected_origin: SourceOrigin
    target_run_id: str | None = None
    target_turn_id: str | None = None
    predecessor_turn_id: str | None = None


class WorkspaceConflictNotice(BaseModel):
    scope: str | None
    label: str


class WorkProposalPayload(BaseModel):
    """Work proposal with gateway-verified dispatch fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    proposal_id: str
    start_revision: int | None = None
    managed: bool = False
    sending: bool = False
    delivery_unconfirmed: bool = False
    blocked_reason: str | None = None
    workspace_conflict: WorkspaceConflictNotice | None = None
    replacement: str | None = None
    presentation_id: str | None = None
    mode: ProposalMode
    executable_in_inc3: bool
    project_id: str | None = None
    project_name: str | None = None
    outcome_id: str | None = None
    outcome_objective: str | None = None
    destination_assignment_id: str | None = None
    destination_session_key: str | None = None
    destination_label: str | None = None
    role: str | None = None
    instruction: str | None = None
    work_summary: str | None = Field(default=None, max_length=160)
    source_evidence: list[ProposalSourceEvidence] = Field(default_factory=list)
    model_choice: ProposalModelChoice | None = None
    workspace_scope: ProposalWorkspaceScope
    fit_rationale: str
    warnings: list[str] = Field(default_factory=list)
    clarification_prompt: str | None = None
    owner_action_hint: ProposalOwnerActionHint | None = None
    step_id: str | None = None
    step_revision: PositiveInt | None = None
    assignment_revision: PositiveInt | None = None
    required_inputs: dict[str, PositiveInt] | None = None
    expected_origin: SourceOrigin | None = None
    target_run_id: str | None = None
    target_turn_id: str | None = None
    predecessor_turn_id: str | None = None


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


def _resolve_home_key(
    provider: str | Callable[[], str | None] | None,
) -> str | None:
    if provider is None:
        return None
    if callable(provider):
        try:
            return provider()
        except Exception:
            return None
    return provider


def _all_assignment_rows(
    project: ProjectOverviewPayload,
) -> list[SessionAssignmentRowPayload]:
    return [
        *[row for outcome in project.outcomes for row in outcome.sessions],
        *project.project_sessions,
    ]


def _project_matches_query(
    project: ProjectOverviewPayload,
    query: str,
) -> tuple[bool, int]:
    tokens = set(_TOKEN_RE.findall(query.lower()))
    haystack_parts = [
        project.id,
        project.name,
        project.purpose,
        project.summary,
        *(o.id for o in project.outcomes),
        *(o.objective for o in project.outcomes),
        *(r.assignment_id for r in _all_assignment_rows(project)),
        *(r.role for r in _all_assignment_rows(project)),
        *(r.title for r in _all_assignment_rows(project)),
        *(r.session_key for r in _all_assignment_rows(project)),
        *(a.id for a in project.attention_items),
        *(a.title for a in project.attention_items),
        *(a.prompt for a in project.attention_items),
    ]
    haystack = " ".join(haystack_parts).lower()
    if query.strip().lower() in haystack:
        return True, len(tokens) + 10
    if not tokens:
        return False, 0
    hits = sum(1 for tok in tokens if tok in haystack)
    return hits > 0, hits


def _serialize_project_match(
    project: ProjectOverviewPayload,
    detail: ProjectDetailResponse | None = None,
) -> dict[str, Any]:
    rows = _all_assignment_rows(project)
    result: dict[str, Any] = {
        "project_id": project.id,
        "name": project.name,
        "summary": project.summary,
        "workspace_refs": list(project.workspace_refs),
        "revision": project.revision,
        "counts": project.counts.model_dump(mode="json"),
        "outcomes": [
            {
                "outcome_id": o.id,
                "objective": o.objective,
                "disposition": o.disposition,
                "held": o.held,
                "readiness_label": o.readiness_label,
                "next_action": o.next_action,
                "revision": o.revision,
            }
            for o in project.outcomes
        ],
        "assignments": [
            {
                "assignment_id": r.assignment_id,
                "outcome_id": r.outcome_id,
                "role": r.role,
                "title": r.title,
                "session_key": r.session_key,
                "origin_status": r.origin_status,
                "live_state": r.live_activity.state,
                "is_running": r.live_activity.state == "running",
                "recovery_required": r.recovery_required,
                "working_direction": r.live_activity.direction,
                "dispatches": [
                    {"mode": item.mode, "status": item.status, "label": item.delivery_label}
                    for item in r.active_dispatches
                ],
                "settlement_status": r.progress.settlement_status,
                "last_settled_disposition": r.progress.last_settled_disposition,
                "last_settled_at": r.progress.last_settled_at,
                "last_result_summary": r.progress.last_result_summary,
                "external_wait": r.attention.external_wait,
                **(
                    {
                        "status_note": (
                            "Session is STOPPED (interrupted mid-tool). It is NOT running. "
                            "Propose mode='reuse_idle' to resume this session (confirming will "
                            "settle the interrupted tool call — remind the owner to check "
                            "external outputs first), or mode='start_fresh' for a replacement."
                        )
                    }
                    if r.recovery_required
                    else (
                        {
                            "status_note": (
                                "Kohaku cannot verify the current session state. "
                                "Check the session before proposing more work."
                            )
                        }
                        if r.live_activity.state == "unknown"
                        else {}
                    )
                ),
                "model_preset": r.model_preset,
                "model_locality": r.model_locality,
                "revision": r.assignment_revision,
            }
            for r in rows
        ],
        "attention_items": [
            {
                "id": a.id,
                "kind": a.kind,
                "title": a.title,
                "prompt": a.prompt,
                "question_entry_id": a.question_entry_id,
                "question_revision": a.question_revision,
                "assignment_id": a.assignment_id,
            }
            for a in project.attention_items
        ],
    }
    if detail is not None:
        # Hidden on the owner's Board, but still this project's history and reusable.
        result["archived_sessions"] = [
            {
                "assignment_id": r.assignment_id,
                "outcome_id": r.outcome_id,
                "role": r.role,
                "title": r.title,
                "session_key": r.session_key,
                "last_settled_at": r.progress.last_settled_at,
                "last_result_summary": r.progress.last_result_summary,
                "revision": r.assignment_revision,
            }
            for r in detail.archived_sessions[-20:]
        ]
        result["decisions"] = [d.model_dump(mode="json") for d in detail.decisions]
        result["flagged_results"] = [
            f.model_dump(mode="json") for f in detail.flagged_results
        ]
    return result


class LookupProjectWorkTool(Tool):
    """Read-only lookup tool for Kohaku Home to check omitted candidates and revalidate facts."""

    def __init__(
        self,
        *,
        work_store: WorkStore,
        projection: ProjectsReadProjection,
        home_session_key: str | Callable[[], str | None],
    ) -> None:
        self._store = work_store
        self._projection = projection
        self._home_session_key = home_session_key

    @property
    def name(self) -> str:
        return LOOKUP_TOOL_NAME

    @property
    def description(self) -> str:
        return (
            "Read-only lookup across non-archived Projects, outcomes, assignments, "
            "decisions, and open questions. Use this to check omitted candidates before "
            "claiming uniqueness or to revalidate stale facts. Never exposes hidden or archived projects."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Optional search string to find matching active projects or items.",
                },
                "project_id": {
                    "type": "string",
                    "description": "Optional project ID to inspect fresh details and decisions.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20,
                    "default": 10,
                    "description": "Maximum number of matching projects to return (1-20).",
                },
            },
            "additionalProperties": False,
        }

    async def execute(self, **kwargs: Any) -> Any:
        req_ctx = current_request_context()
        home_key = _resolve_home_key(self._home_session_key)
        if not is_home_assistant_context(req_ctx, home_session_key=home_key):
            return ToolResult.error(
                f"Tool '{LOOKUP_TOOL_NAME}' is only available to the Kohaku Home main assistant."
            )

        raw_project_id = kwargs.get("project_id")
        raw_query = kwargs.get("query")
        raw_limit = kwargs.get("limit", 10)
        limit = raw_limit if type(raw_limit) is int and 1 <= raw_limit <= 20 else 10

        try:
            if isinstance(raw_project_id, str) and raw_project_id.strip():
                pid = raw_project_id.strip()
                detail = await self._projection.detail(pid, include_history=False)
                if detail is None or detail.project.archived:
                    return json.dumps(
                        {
                            "found": False,
                            "matches": [],
                            "has_more": False,
                        },
                        ensure_ascii=False,
                    )
                return json.dumps(
                    {
                        "found": True,
                        "observed_at": detail.observed_at,
                        "matches": [_serialize_project_match(detail.project, detail)],
                        "has_more": False,
                    },
                    ensure_ascii=False,
                )

            all_visible: list[ProjectOverviewPayload] = []
            cursor: str | None = None
            observed_at = ""
            for _ in range(5):
                page = await self._projection.overview(
                    limit=MAX_OVERVIEW_LIMIT,
                    cursor=cursor,
                    include_archived=False,
                )
                observed_at = page.observed_at
                all_visible.extend(page.projects)
                if page.next_cursor is None:
                    break
                cursor = page.next_cursor

            query = raw_query.strip() if isinstance(raw_query, str) else ""
            if query:
                scored: list[tuple[int, ProjectOverviewPayload]] = []
                for proj in all_visible:
                    matched, score = _project_matches_query(proj, query)
                    if matched:
                        scored.append((score, proj))
                scored.sort(key=lambda pair: (-pair[0], pair[1].id))
                selected = [proj for _, proj in scored[:limit]]
                has_more = len(scored) > limit
            else:
                selected = all_visible[:limit]
                has_more = len(all_visible) > limit

            serialized: list[dict[str, Any]] = []
            for proj in selected:
                detail = await self._projection.detail(proj.id, include_history=False)
                serialized.append(_serialize_project_match(proj, detail))

            return json.dumps(
                {
                    "found": bool(serialized),
                    "observed_at": observed_at,
                    "matches": serialized,
                    "has_more": has_more,
                },
                ensure_ascii=False,
            )
        except (WorkStoreError, sqlite3.Error, OSError) as exc:
            return ToolResult.error(f"Projects lookup failed: {exc}")


def _check_negative_instruction(
    *texts: str | None,
) -> bool:
    for text in texts:
        if isinstance(text, str) and text.strip():
            if _NEGATIVE_INSTRUCTION_RE.search(text):
                return True
    return False


def _load_records_for_proposal_in_tx(
    conn: sqlite3.Connection,
    *,
    project_id: str | None,
    evidence_ids: Sequence[str],
    question_entry_id: str | None,
    decision_entry_id: str | None,
) -> dict[str, Any]:
    entries_by_id: dict[str, WorkEntryRecord] = {}
    artifacts_by_id: dict[str, tuple[str, str, str]] = {}

    query_ids = list(dict.fromkeys([
        *(eid.strip() for eid in evidence_ids if eid.strip()),
        *([question_entry_id.strip()] if question_entry_id and question_entry_id.strip() else []),
        *([decision_entry_id.strip()] if decision_entry_id and decision_entry_id.strip() else []),
    ]))
    if query_ids:
        placeholders = ",".join("?" for _ in query_ids)
        rows = conn.execute(
            f"SELECT * FROM work_entries WHERE id IN ({placeholders})",
            tuple(query_ids),
        ).fetchall()
        for row in rows:
            kind_raw = _col_str(row, "kind")
            if kind_raw not in {"result", "note", "decision", "question"}:
                continue
            payload = WorkEntryPayload.model_validate_json(_col_str(row, "payload_json"))
            entry = WorkEntryRecord(
                id=_col_str(row, "id"),
                project_id=_col_str(row, "project_id"),
                outcome_id=_col_opt_str(row, "outcome_id"),
                assignment_id=_col_opt_str(row, "assignment_id"),
                kind=cast(WorkEntryKind, kind_raw),
                actor_kind=_col_str(row, "actor_kind"),
                actor_id=_col_str(row, "actor_id"),
                operation_id=_col_opt_str(row, "operation_id"),
                subject=_col_opt_str(row, "subject"),
                prior_entry_id=_col_opt_str(row, "prior_entry_id"),
                revision=_col_int(row, "revision"),
                payload=payload,
                created_at=datetime.fromisoformat(_col_str(row, "created_at")),
            )
            entries_by_id[entry.id] = entry

        art_rows = conn.execute(
            f"SELECT id, project_id, label, status FROM shared_artifacts WHERE id IN ({placeholders})",
            tuple(query_ids),
        ).fetchall()
        for arow in art_rows:
            artifacts_by_id[_col_str(arow, "id")] = (
                _col_str(arow, "project_id"),
                _col_str(arow, "label"),
                _col_str(arow, "status"),
            )

    project: ProjectRecord | None = None
    outcomes: dict[str, OutcomeRecord] = {}
    assignments: dict[str, AssignmentRecord] = {}
    if project_id is not None:
        proj_row = conn.execute(
            "SELECT * FROM projects WHERE id = ?",
            (project_id,),
        ).fetchone()
        if proj_row is not None:
            raw_refs = json.loads(_col_str(proj_row, "workspace_refs_json"))
            refs = [
                str(r) for r in cast(list[object], raw_refs) if isinstance(r, str)
            ] if isinstance(raw_refs, list) else []
            project = ProjectRecord(
                id=_col_str(proj_row, "id"),
                name=_col_str(proj_row, "name"),
                purpose=_col_str(proj_row, "purpose"),
                workspace_refs=refs,
                archived=bool(_col_int(proj_row, "archived")),
                revision=_col_int(proj_row, "revision"),
                created_at=datetime.fromisoformat(_col_str(proj_row, "created_at")),
                updated_at=datetime.fromisoformat(_col_str(proj_row, "updated_at")),
            )
            for out_row in conn.execute(
                "SELECT * FROM outcomes WHERE project_id = ?", (project_id,)
            ).fetchall():
                disp_raw = _col_str(out_row, "disposition")
                disp = (
                    "accepted"
                    if disp_raw == "accepted"
                    else "cancelled"
                    if disp_raw == "cancelled"
                    else "open"
                )
                out_rec = OutcomeRecord(
                    id=_col_str(out_row, "id"),
                    project_id=_col_str(out_row, "project_id"),
                    objective=_col_str(out_row, "objective"),
                    criteria=_col_str(out_row, "criteria"),
                    disposition=disp,
                    held=bool(_col_int(out_row, "held")),
                    next_entry_id=_col_opt_str(out_row, "next_entry_id"),
                    next_action=_col_opt_str(out_row, "next_action"),
                    revision=_col_int(out_row, "revision"),
                    created_at=datetime.fromisoformat(_col_str(out_row, "created_at")),
                    updated_at=datetime.fromisoformat(_col_str(out_row, "updated_at")),
                )
                outcomes[out_rec.id] = out_rec
            for asg_row in conn.execute(
                "SELECT * FROM assignments WHERE project_id = ?", (project_id,)
            ).fetchall():
                ended_raw = _col_opt_str(asg_row, "ended_at")
                archived_raw = _col_opt_str(asg_row, "archived_at")
                asg_rec = AssignmentRecord(
                    id=_col_str(asg_row, "id"),
                    project_id=_col_str(asg_row, "project_id"),
                    outcome_id=_col_opt_str(asg_row, "outcome_id"),
                    role=_col_str(asg_row, "role"),
                    origin=SourceOrigin(
                        store_identity=_col_str(asg_row, "store_identity"),
                        session_key=_col_str(asg_row, "session_key"),
                        incarnation=_col_str(asg_row, "incarnation"),
                        generation=_col_int(asg_row, "generation"),
                    ),
                    started_source_revision=_col_int(asg_row, "started_source_revision"),
                    ended_source_revision=(
                        int(asg_row["ended_source_revision"])
                        if asg_row["ended_source_revision"] is not None
                        else None
                    ),
                    active=bool(_col_int(asg_row, "active")),
                    revision=_col_int(asg_row, "revision"),
                    started_at=datetime.fromisoformat(_col_str(asg_row, "started_at")),
                    ended_at=datetime.fromisoformat(ended_raw) if ended_raw else None,
                    archived_at=(
                        datetime.fromisoformat(archived_raw) if archived_raw is not None else None
                    ),
                )
                assignments[asg_rec.id] = asg_rec

    return {
        "project": project,
        "outcomes": outcomes,
        "assignments": assignments,
        "entries_by_id": entries_by_id,
        "artifacts_by_id": artifacts_by_id,
    }


def _to_proposal_model_choice(choice: ResolvedModelChoice | None) -> ProposalModelChoice | None:
    if choice is None:
        return None
    return ProposalModelChoice(
        preset=choice.preset,
        provider=choice.provider,
        model=choice.model,
        locality=choice.locality,
        reasoning_effort=choice.reasoning_effort,
        config_fingerprint=choice.config_fingerprint,
        scope=choice.scope,
        locality_disclosure=choice.locality_disclosure,
        matches_requested_locality=choice.matches_requested_locality,
    )


class ProposeWorkActionTool(Tool):
    """Offer a work action under the owner dispatch policy."""

    def __init__(
        self,
        *,
        work_store: WorkStore,
        projection: ProjectsReadProjection,
        home_session_key: str | Callable[[], str | None],
        config_provider: Callable[[], Config | None] | Config | None = None,
        presentations: PresentationStore | None = None,
        source_reader: SavedSourceReader | None = None,
        run_state_reader: RunStateReader | None = None,
        approvals_reader: ApprovalsReader | None = None,
        session_reader: SessionSnapshotReader | None = None,
        default_workspace: Path | str | None = None,
    ) -> None:
        self._store = work_store
        self._projection = projection
        self._home_session_key = home_session_key
        self._config_provider = config_provider
        self._presentations = presentations
        self._source_reader = source_reader
        self._run_state_reader = run_state_reader
        self._approvals_reader = approvals_reader
        self._session_reader = session_reader
        self._default_workspace = default_workspace
        self._reuse_policy = ReusePolicy(work_store)
        self.creation: ProjectCreation | None = None

    def _current_config(self) -> Config | None:
        if self._config_provider is None:
            return None
        if callable(self._config_provider):
            try:
                return self._config_provider()
            except Exception:
                return None
        return self._config_provider

    @property
    def name(self) -> str:
        return PROPOSE_TOOL_NAME

    @property
    def description(self) -> str:
        return (
            "Offer work to the owner or dismiss a pending proposal you previously offered. "
            "The gateway can automatically start a new session only under the owner policy. "
            "Check the receipt before you report delivery. "
            "When replacing a pending proposal (for example with a different model or permissions) "
            "or when the owner cancels it, call with mode='dismiss', proposal_id, and project_id "
            "so stale proposals do not linger in Work status. "
            "Returns mode='clarify' whenever targets are ambiguous, references are expired/prose, "
            "constraints conflict, or negative instructions appear."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "user_intent": {
                    "type": "string",
                    "description": "The user's request or instruction being interpreted.",
                },
                "mode": {
                    "type": "string",
                    "enum": [
                        "read_only",
                        "reuse_idle",
                        "steer_active",
                        "queue_next_turn",
                        "start_fresh",
                        "confirm_decision",
                        "clarify",
                        "dismiss",
                    ],
                    "description": "Proposed action mode. Use 'dismiss' with proposal_id to cancel a pending proposal.",
                },
                "proposal_id": {
                    "type": "string",
                    "description": "Pending proposal ID to cancel when mode='dismiss'.",
                },
                "project_id": {
                    "type": "string",
                    "description": "Target non-archived project ID.",
                },
                "outcome_id": {
                    "type": "string",
                    "description": "Target outcome ID within the project.",
                },
                "destination_assignment_id": {
                    "type": "string",
                    "description": "Target active worker assignment ID for reuse/steer/queue.",
                },
                "role": {
                    "type": "string",
                    "description": "Target role (e.g. planning, coding, research, writing).",
                },
                "session_title": {
                    "type": "string",
                    "description": "Short descriptive title for a new session when mode='start_fresh' (e.g. 'Sena Gate 1 story ideation'), never just the role name.",
                },
                "work_summary": {
                    "type": "string",
                    "maxLength": 160,
                    "description": (
                        "For dispatch, describe the proposed work in one short sentence for the owner. "
                        "Start with a verb. Include the goal and any approval boundary. "
                        "Keep technical steps in instruction."
                    ),
                },
                "instruction": {
                    "type": "string",
                    "description": "Complete instruction for the destination session.",
                },
                "card_reference": {
                    "type": "string",
                    "description": "Optional ordinal/ID reference to a delivered presentation card (e.g. 'the second one').",
                },
                "presentation_id": {
                    "type": "string",
                    "description": "Optional specific delivered presentation card ID.",
                },
                "message_id": {
                    "type": "string",
                    "description": "Optional delivered message ID containing the referenced card.",
                },
                "evidence_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Entry IDs or shared artifact IDs from the same project supporting this proposal.",
                },
                "model_preset": {
                    "type": "string",
                    "description": "Optional requested model preset name.",
                },
                "reasoning_effort": {
                    "type": "string",
                    "description": "Optional requested reasoning effort level.",
                },
                "model_scope": {
                    "type": "string",
                    "enum": ["this_action", "session_default", "role_default"],
                    "default": "this_action",
                    "description": "Lifetime scope for the model selection.",
                },
                "requested_locality": {
                    "type": "string",
                    "enum": ["local", "cloud"],
                    "description": "Optional user-requested execution locality constraint.",
                },
                "question_entry_id": {
                    "type": "string",
                    "description": "Open question entry ID for confirm_decision (projects.question.resolve).",
                },
                "decision_entry_id": {
                    "type": "string",
                    "description": "Existing decision entry ID for confirm_decision (projects.decision.correct).",
                },
                "decision_value": {
                    "type": "string",
                    "description": "Proposed answer or corrected decision value for owner confirmation.",
                },
                "owner_action": {
                    "type": "string",
                    "enum": [
                        "projects.question.resolve",
                        "projects.decision.correct",
                        "projects.outcome.update",
                        "projects.assignment.attach",
                    ],
                    "description": "Existing Increment-2 owner action for confirm_decision.",
                },
                "attach_session_key": {
                    "type": "string",
                    "description": "Target session key when owner_action is projects.assignment.attach.",
                },
                "record_presentation": {
                    "type": "boolean",
                    "default": True,
                    "description": "Whether to bind this emitted proposal in delivered_presentations.",
                },
            },
            "required": ["user_intent", "mode"],
            "additionalProperties": False,
        }

    async def execute(self, **kwargs: Any) -> Any:
        req_ctx = current_request_context()
        home_key = _resolve_home_key(self._home_session_key)
        if not is_home_assistant_context(req_ctx, home_session_key=home_key):
            return ToolResult.error(
                f"Tool '{PROPOSE_TOOL_NAME}' is only available to the Kohaku Home main assistant."
            )

        if kwargs.get("mode") == "dismiss":
            return await self._dismiss_proposal(kwargs)

        proposal = await self._build_validated_proposal(req_ctx=req_ctx, params=kwargs)
        if (self.creation and req_ctx and req_ctx.source_state and proposal.project_id
                and proposal.mode in {"reuse_idle", "steer_active", "queue_next_turn", "start_fresh"}):
            summary = " ".join((_opt_str(kwargs.get("work_summary")) or "").split())
            if summary and len(summary) <= 160 and summary != proposal.instruction:
                proposal = proposal.model_copy(update={"work_summary": summary})
            proposal = await self.creation.offer(proposal, SourceOrigin.from_origin(req_ctx.source_state))
        return json.dumps(proposal.model_dump(mode="json"), ensure_ascii=False)

    async def _dismiss_proposal(self, kwargs: dict[str, Any]) -> str | ToolResult:
        proposal_id = _opt_str(kwargs.get("proposal_id"))
        if not proposal_id:
            return ToolResult.error("mode='dismiss' requires proposal_id.")
        if self.creation is None:
            return ToolResult.error("Proposal dismissal is unavailable right now.")
        project_id = _opt_str(kwargs.get("project_id"))
        try:
            if not project_id:
                row = await self._store.run_read(
                    lambda c: c.execute(
                        "SELECT project_id FROM work_proposals WHERE id=?",
                        (proposal_id,),
                    ).fetchone()
                )
                if not row:
                    return ToolResult.error(f"Proposal '{proposal_id}' not found.")
                project_id = str(row["project_id"])
            result = await self.creation.decide(project_id, proposal_id, "dismiss")
        except Exception as exc:
            from kohaku.projects.lifecycle import LaunchHeldError

            if isinstance(exc, (LaunchHeldError, ValueError, WorkStoreError, sqlite3.Error, OSError)):
                return ToolResult.error(f"Could not dismiss proposal '{proposal_id}': {exc}")
            raise
        return json.dumps(result, ensure_ascii=False)

    async def _build_validated_proposal(
        self,
        *,
        req_ctx: RequestContext | None,
        params: Mapping[str, Any],
    ) -> WorkProposalPayload:
        proposal_id = f"prop_{uuid.uuid4().hex}"
        warnings: list[str] = []

        user_intent = str(params.get("user_intent") or "").strip()
        raw_mode = str(params.get("mode") or "clarify").strip()
        requested_mode: ProposalMode = (
            cast(ProposalMode, raw_mode)
            if raw_mode
            in {
                "read_only",
                "reuse_idle",
                "steer_active",
                "queue_next_turn",
                "start_fresh",
                "confirm_decision",
                "clarify",
            }
            else "clarify"
        )

        project_id = _opt_str(params.get("project_id"))
        outcome_id = _opt_str(params.get("outcome_id"))
        dest_assignment_id = _opt_str(params.get("destination_assignment_id"))
        role = _opt_str(params.get("role"))
        session_title_arg = _opt_str(params.get("session_title"))
        instruction = _opt_str(params.get("instruction"))
        card_reference = _opt_str(params.get("card_reference"))
        presentation_id_arg = _opt_str(params.get("presentation_id"))
        message_id_arg = _opt_str(params.get("message_id"))
        model_preset_arg = _opt_str(params.get("model_preset"))
        reasoning_effort_arg = _opt_str(params.get("reasoning_effort"))
        raw_scope = _opt_str(params.get("model_scope")) or "this_action"
        model_scope: ChoiceLifetime = (
            cast(ChoiceLifetime, raw_scope)
            if raw_scope in {"this_action", "session_default", "role_default"}
            else "this_action"
        )
        raw_loc = _opt_str(params.get("requested_locality"))
        requested_locality: ModelLocality | None = (
            cast(ModelLocality, raw_loc) if raw_loc in {"local", "cloud"} else None
        )
        question_entry_id = _opt_str(params.get("question_entry_id"))
        decision_entry_id = _opt_str(params.get("decision_entry_id"))
        decision_value = _opt_str(params.get("decision_value"))
        owner_action_arg = _opt_str(params.get("owner_action"))
        attach_session_key = _opt_str(params.get("attach_session_key"))
        record_presentation = bool(params.get("record_presentation", True))

        raw_evidence_ids = params.get("evidence_ids")
        evidence_ids = (
            [str(item).strip() for item in cast(list[object], raw_evidence_ids) if str(item).strip()]
            if isinstance(raw_evidence_ids, list)
            else []
        )

        # 1. Negative instructions must NEVER save or propose an affirmative commitment.
        if _check_negative_instruction(user_intent, decision_value):
            warnings.append("negative_instruction_requires_clarification")
            return await self._finalize(
                req_ctx=req_ctx,
                record_presentation=record_presentation,
                proposal_id=proposal_id,
                mode="clarify",
                executable_in_inc3=False,
                project_id=project_id,
                project_name=None,
                outcome_id=outcome_id,
                outcome_objective=None,
                dest_assignment_id=None,
                dest_session_key=None,
                dest_label=None,
                role=role,
                instruction=None,
                source_evidence=[],
                model_choice=None,
                folder_path=None,
                shared_context_summary="No affirmative commitment or context transfer proposed.",
                fit_rationale="Negative instruction detected; clarification is required before acting.",
                warnings=warnings,
                clarification_prompt=(
                    "You specified what NOT to use. No value was saved; please state the exact "
                    "value or action you want to confirm or send."
                ),
                owner_action_hint=None,
            )

        # 2. Resolve presentation card reference if provided.
        resolved_card_item: PresentationItem | None = None
        if card_reference is not None:
            if self._presentations is None or req_ctx is None or req_ctx.source_state is None:
                warnings.append("presentation_binding_unavailable")
                return await self._clarify_from_error(
                    req_ctx=req_ctx,
                    record_presentation=record_presentation,
                    proposal_id=proposal_id,
                    project_id=project_id,
                    role=role,
                    warnings=warnings,
                    prompt="Cannot verify the referenced card for this conversation origin; please name the project or item directly.",
                )
            res = await self._presentations.resolve_reference(
                card_reference,
                origin=req_ctx.source_state,
                audience="owner_home",
                presentation_id=presentation_id_arg,
                message_id=message_id_arg,
            )
            if res.needs_clarification or res.item is None:
                warnings.append(f"presentation_{res.status}")
                return await self._clarify_from_error(
                    req_ctx=req_ctx,
                    record_presentation=record_presentation,
                    proposal_id=proposal_id,
                    project_id=project_id,
                    role=role,
                    warnings=warnings,
                    prompt=res.message,
                )
            resolved_card_item = res.item
            if resolved_card_item.project_id is not None:
                if project_id is not None and project_id != resolved_card_item.project_id:
                    warnings.append("conflicting_project_target")
                    return await self._clarify_from_error(
                        req_ctx=req_ctx,
                        record_presentation=record_presentation,
                        proposal_id=proposal_id,
                        project_id=None,
                        role=role,
                        warnings=warnings,
                        prompt="The referenced card item belongs to a different project than the requested project_id.",
                    )
                project_id = resolved_card_item.project_id
            if resolved_card_item.item_type == "outcome" and outcome_id is None:
                outcome_id = resolved_card_item.item_id
            elif resolved_card_item.item_type == "assignment" and dest_assignment_id is None:
                dest_assignment_id = resolved_card_item.item_id
            elif resolved_card_item.item_type == "question" and question_entry_id is None:
                question_entry_id = resolved_card_item.item_id
            elif resolved_card_item.item_type == "decision" and decision_entry_id is None:
                decision_entry_id = resolved_card_item.item_id

        # 3. Resolve target project (non-archived only).
        visible_overview = await self._projection.overview(
            limit=MAX_OVERVIEW_LIMIT,
            include_archived=False,
        )
        projects_by_id = {p.id: p for p in visible_overview.projects}
        matched_project: ProjectOverviewPayload | None = None

        if project_id is not None:
            matched_project = projects_by_id.get(project_id)
            if matched_project is None:
                warnings.append("project_not_found")
                return await self._clarify_from_error(
                    req_ctx=req_ctx,
                    record_presentation=record_presentation,
                    proposal_id=proposal_id,
                    project_id=None,
                    role=role,
                    warnings=warnings,
                    prompt="The requested project could not be found among active projects.",
                )
        elif requested_mode != "read_only":
            scored_matches = [
                (score, proj)
                for proj in visible_overview.projects
                for matched, score in [_project_matches_query(proj, user_intent)]
                if matched
            ]
            scored_matches.sort(key=lambda pair: (-pair[0], pair[1].id))
            if not scored_matches:
                warnings.append("project_not_specified")
                return await self._clarify_from_error(
                    req_ctx=req_ctx,
                    record_presentation=record_presentation,
                    proposal_id=proposal_id,
                    project_id=None,
                    role=role,
                    warnings=warnings,
                    prompt="Which project should this action apply to?",
                )
            if len(scored_matches) > 1 and (
                scored_matches[0][0] == scored_matches[1][0]
                or scored_matches[1][0] > 0
            ):
                # Multiple matching projects (lookalikes) without explicit project_id -> clarify!
                top_names = ", ".join(p.name for _, p in scored_matches[:4])
                warnings.append("ambiguous_project_target")
                return await self._clarify_from_error(
                    req_ctx=req_ctx,
                    record_presentation=record_presentation,
                    proposal_id=proposal_id,
                    project_id=None,
                    role=role,
                    warnings=warnings,
                    prompt=f"Multiple active projects match ({top_names}); please specify which project you mean.",
                )
            matched_project = scored_matches[0][1]
            project_id = matched_project.id
        else:
            # read_only without explicit project_id: check if user_intent matches >1 lookalike project ambiguously
            scored_matches = [
                (score, proj)
                for proj in visible_overview.projects
                for matched, score in [_project_matches_query(proj, user_intent)]
                if matched
            ]
            scored_matches.sort(key=lambda pair: (-pair[0], pair[1].id))
            if len(scored_matches) == 1:
                matched_project = scored_matches[0][1]
                project_id = matched_project.id
            elif len(scored_matches) > 1 and scored_matches[0][0] == scored_matches[1][0]:
                top_names = ", ".join(p.name for _, p in scored_matches[:4])
                warnings.append("ambiguous_project_target")
                return await self._clarify_from_error(
                    req_ctx=req_ctx,
                    record_presentation=record_presentation,
                    proposal_id=proposal_id,
                    project_id=None,
                    role=role,
                    warnings=warnings,
                    prompt=f"Multiple active projects match ({top_names}); which one are you asking about?",
                )

        # Load authoritative WorkStore records for project + evidence/question/decision.
        db_state = await self._store.run_read(
            lambda conn: _load_records_for_proposal_in_tx(
                conn,
                project_id=project_id,
                evidence_ids=evidence_ids,
                question_entry_id=question_entry_id,
                decision_entry_id=decision_entry_id,
            )
        )
        project_rec: ProjectRecord | None = db_state["project"]
        outcomes_map: dict[str, OutcomeRecord] = db_state["outcomes"]
        assignments_map: dict[str, AssignmentRecord] = db_state["assignments"]
        entries_by_id: dict[str, WorkEntryRecord] = db_state["entries_by_id"]
        artifacts_by_id: dict[str, tuple[str, str, str]] = db_state["artifacts_by_id"]

        if project_id is not None and (project_rec is None or project_rec.archived):
            warnings.append("project_not_found")
            return await self._clarify_from_error(
                req_ctx=req_ctx,
                record_presentation=record_presentation,
                proposal_id=proposal_id,
                project_id=None,
                role=role,
                warnings=warnings,
                prompt="The requested project is unavailable or archived.",
            )

        # Re-verify presentation item revision against current WorkStore state.
        if resolved_card_item is not None:
            stale_rev = False
            if resolved_card_item.item_type == "project" and project_rec is not None:
                stale_rev = project_rec.revision != resolved_card_item.revision
            elif resolved_card_item.item_type == "outcome":
                out_rec = outcomes_map.get(resolved_card_item.item_id)
                stale_rev = out_rec is None or out_rec.revision != resolved_card_item.revision
            elif resolved_card_item.item_type == "assignment":
                asg_rec = assignments_map.get(resolved_card_item.item_id)
                stale_rev = asg_rec is None or not asg_rec.active or asg_rec.revision != resolved_card_item.revision
            elif resolved_card_item.item_type in {"question", "decision"}:
                ent_rec = entries_by_id.get(resolved_card_item.item_id)
                stale_rev = ent_rec is None or ent_rec.revision != resolved_card_item.revision
            if stale_rev:
                warnings.append("stale_presentation_revision")
                return await self._clarify_from_error(
                    req_ctx=req_ctx,
                    record_presentation=record_presentation,
                    proposal_id=proposal_id,
                    project_id=project_id,
                    project_name=project_rec.name if project_rec else None,
                    role=role,
                    warnings=warnings,
                    prompt=(
                        "The referenced item changed after the card was delivered. "
                        "Please review the updated project state and confirm."
                    ),
                )

        # Validate outcome if provided.
        matched_outcome: OutcomeRecord | None = None
        if outcome_id is not None:
            matched_outcome = outcomes_map.get(outcome_id)
            if matched_outcome is None or (
                project_id is not None and matched_outcome.project_id != project_id
            ):
                warnings.append("outcome_not_found_or_mismatch")
                return await self._clarify_from_error(
                    req_ctx=req_ctx,
                    record_presentation=record_presentation,
                    proposal_id=proposal_id,
                    project_id=project_id,
                    project_name=project_rec.name if project_rec else None,
                    role=role,
                    warnings=warnings,
                    prompt="Target outcome does not exist in the selected project.",
                )

        # Validate source evidence strictly within the same project.
        verified_evidence: list[ProposalSourceEvidence] = []
        has_invalid_evidence = False
        for eid in evidence_ids:
            entry = entries_by_id.get(eid)
            if entry is not None:
                same_project = project_id is not None and entry.project_id == project_id
                verified = same_project
                if not same_project:
                    has_invalid_evidence = True
                if same_project and entry.payload.needs_review:
                    warnings.append("evidence_flagged_for_review")
                label = (
                    f"{entry.subject}: {entry.payload.summary} (rev {entry.revision})"
                    if entry.subject
                    else f"{entry.payload.summary} (rev {entry.revision})"
                )
                verified_evidence.append(
                    ProposalSourceEvidence(
                        kind=entry.kind,
                        entry_id=entry.id,
                        label=label[:160] if same_project else "Cross-project or unverified reference",
                        verified=verified,
                    )
                )
                continue
            art = artifacts_by_id.get(eid)
            if art is not None:
                art_proj, art_label, art_status = art
                same_project = project_id is not None and art_proj == project_id and art_status == "active"
                if not same_project:
                    has_invalid_evidence = True
                verified_evidence.append(
                    ProposalSourceEvidence(
                        kind="shared_artifact",
                        entry_id=eid,
                        label=art_label if same_project else "Unavailable or cross-project artifact",
                        verified=same_project,
                    )
                )
                continue
            has_invalid_evidence = True
            verified_evidence.append(
                ProposalSourceEvidence(
                    kind="unknown",
                    entry_id=eid,
                    label="Referenced evidence not found",
                    verified=False,
                )
            )

        if has_invalid_evidence:
            warnings.append("unverified_source_evidence")
            return await self._clarify_from_error(
                req_ctx=req_ctx,
                record_presentation=record_presentation,
                proposal_id=proposal_id,
                project_id=project_id,
                project_name=project_rec.name if project_rec else None,
                outcome_id=outcome_id,
                outcome_objective=matched_outcome.objective if matched_outcome else None,
                role=role,
                warnings=warnings,
                source_evidence=verified_evidence,
                prompt="One or more cited source evidence items could not be verified within this project.",
            )

        # Resolve destination assignment row when applicable.
        dest_row: SessionAssignmentRowPayload | None = None
        if matched_project is not None:
            proj_rows = {r.assignment_id: r for r in _all_assignment_rows(matched_project)}
            if dest_assignment_id is not None:
                dest_row = proj_rows.get(dest_assignment_id)
                if dest_row is None:
                    warnings.append("destination_assignment_unavailable")
                    return await self._clarify_from_error(
                        req_ctx=req_ctx,
                        record_presentation=record_presentation,
                        proposal_id=proposal_id,
                        project_id=project_id,
                        project_name=project_rec.name if project_rec else None,
                        outcome_id=outcome_id,
                        outcome_objective=matched_outcome.objective if matched_outcome else None,
                        role=role,
                        warnings=warnings,
                        source_evidence=verified_evidence,
                        prompt="Target worker assignment is inactive or not found in this project.",
                    )
            elif requested_mode in {"reuse_idle", "steer_active", "queue_next_turn"}:
                candidates = list(proj_rows.values())
                if outcome_id is not None:
                    candidates = [r for r in candidates if r.outcome_id == outcome_id]
                if role is not None:
                    role_filtered = [r for r in candidates if r.role.lower() == role.lower()]
                    if role_filtered:
                        candidates = role_filtered
                if len(candidates) == 1:
                    dest_row = candidates[0]
                    dest_assignment_id = dest_row.assignment_id
                else:
                    warnings.append("ambiguous_destination_assignment")
                    return await self._clarify_from_error(
                        req_ctx=req_ctx,
                        record_presentation=record_presentation,
                        proposal_id=proposal_id,
                        project_id=project_id,
                        project_name=project_rec.name if project_rec else None,
                        outcome_id=outcome_id,
                        outcome_objective=matched_outcome.objective if matched_outcome else None,
                        role=role,
                        warnings=warnings,
                        source_evidence=verified_evidence,
                        prompt="Please specify which active worker session should receive this instruction.",
                    )

        if dest_row is not None:
            if outcome_id is None and dest_row.outcome_id is not None:
                outcome_id = dest_row.outcome_id
                matched_outcome = outcomes_map.get(outcome_id)
            if role is None:
                role = dest_row.role

        # Verify model choice + locality BEFORE returning any actionable or send proposal.
        config = self._current_config()
        resolved_model_choice: ResolvedModelChoice | None = None
        if config is not None:
            try:
                resolved_model_choice = resolve_routing_choice(
                    config,
                    preset_name=model_preset_arg,
                    role=role,
                    reasoning_effort=reasoning_effort_arg,
                    scope=model_scope,
                    requested_locality=requested_locality,
                    mode=requested_mode,
                    active_session_preset=dest_row.model_preset if dest_row else None,
                )
            except ModelRoutingError as exc:
                warnings.append(exc.error_code)
                return await self._clarify_from_error(
                    req_ctx=req_ctx,
                    record_presentation=record_presentation,
                    proposal_id=proposal_id,
                    project_id=project_id,
                    project_name=project_rec.name if project_rec else None,
                    outcome_id=outcome_id,
                    outcome_objective=matched_outcome.objective if matched_outcome else None,
                    role=role,
                    warnings=warnings,
                    source_evidence=verified_evidence,
                    prompt=str(exc),
                )
            if not resolved_model_choice.matches_requested_locality:
                warnings.append("locality_mismatch")
                return await self._finalize(
                    req_ctx=req_ctx,
                    record_presentation=record_presentation,
                    proposal_id=proposal_id,
                    mode="clarify",
                    executable_in_inc3=False,
                    project_id=project_id,
                    project_name=project_rec.name if project_rec else None,
                    outcome_id=outcome_id,
                    outcome_objective=matched_outcome.objective if matched_outcome else None,
                    dest_assignment_id=dest_assignment_id,
                    dest_session_key=dest_row.session_key if dest_row else None,
                    dest_label=dest_row.title if dest_row else None,
                    role=role,
                    instruction=None,
                    source_evidence=verified_evidence,
                    model_choice=_to_proposal_model_choice(resolved_model_choice),
                    folder_path=project_rec.workspace_refs[0] if (project_rec and project_rec.workspace_refs) else None,
                    shared_context_summary="Clarification required before sharing context due to locality constraint.",
                    fit_rationale="Requested locality conflicts with the resolved model endpoint.",
                    warnings=warnings,
                    clarification_prompt=(
                        f"Requested {requested_locality} execution, but the resolved model is "
                        f"{resolved_model_choice.locality} "
                        f"({resolved_model_choice.provider} / {resolved_model_choice.model}). "
                        "Choose a matching preset or relax the locality requirement."
                    ),
                    owner_action_hint=None,
                )
        elif requested_locality is not None:
            warnings.append("locality_unverified")
            return await self._clarify_from_error(
                req_ctx=req_ctx,
                record_presentation=record_presentation,
                proposal_id=proposal_id,
                project_id=project_id,
                project_name=project_rec.name if project_rec else None,
                outcome_id=outcome_id,
                outcome_objective=matched_outcome.objective if matched_outcome else None,
                role=role,
                warnings=warnings,
                source_evidence=verified_evidence,
                prompt="Model configuration is unavailable to verify the requested locality.",
            )

        proposal_model_choice = _to_proposal_model_choice(resolved_model_choice)
        folder_path = (
            project_rec.workspace_refs[0]
            if (project_rec is not None and project_rec.workspace_refs)
            else None
        )
        evidence_summary = ", ".join(ev.label for ev in verified_evidence[:3]) or "no external evidence"
        scope_summary = (
            f"Outcome objective + {evidence_summary} (no unrelated projects)"
            if matched_outcome is not None
            else f"Project summary + {evidence_summary} (no unrelated projects)"
        )

        # Mode-specific validation
        if requested_mode == "clarify":
            return await self._finalize(
                req_ctx=req_ctx,
                record_presentation=record_presentation,
                proposal_id=proposal_id,
                mode="clarify",
                executable_in_inc3=False,
                project_id=project_id,
                project_name=project_rec.name if project_rec else None,
                outcome_id=outcome_id,
                outcome_objective=matched_outcome.objective if matched_outcome else None,
                dest_assignment_id=dest_assignment_id,
                dest_session_key=dest_row.session_key if dest_row else None,
                dest_label=dest_row.title if dest_row else None,
                role=role,
                instruction=None,
                source_evidence=verified_evidence,
                model_choice=proposal_model_choice,
                folder_path=folder_path,
                shared_context_summary=scope_summary,
                fit_rationale="Clarification requested before proposing a work action.",
                warnings=warnings,
                clarification_prompt="Please clarify the target project, value, or action you would like to take.",
                owner_action_hint=None,
            )

        if requested_mode == "read_only":
            return await self._finalize(
                req_ctx=req_ctx,
                record_presentation=record_presentation,
                proposal_id=proposal_id,
                mode="read_only",
                executable_in_inc3=False,
                project_id=project_id,
                project_name=project_rec.name if project_rec else None,
                outcome_id=outcome_id,
                outcome_objective=matched_outcome.objective if matched_outcome else None,
                dest_assignment_id=dest_row.assignment_id if dest_row else None,
                dest_session_key=dest_row.session_key if dest_row else None,
                dest_label=dest_row.title if dest_row else None,
                role=role,
                instruction=None,
                source_evidence=verified_evidence,
                model_choice=proposal_model_choice,
                folder_path=folder_path,
                shared_context_summary="Read-only status query; no worker context shared.",
                fit_rationale="Status or progress question can be answered directly from authorized project state.",
                warnings=warnings,
                clarification_prompt=None,
                owner_action_hint=None,
            )

        if requested_mode == "confirm_decision":
            return await self._handle_confirm_decision(
                req_ctx=req_ctx,
                record_presentation=record_presentation,
                proposal_id=proposal_id,
                project_rec=project_rec,
                matched_outcome=matched_outcome,
                dest_row=dest_row,
                role=role,
                owner_action_arg=owner_action_arg,
                question_entry_id=question_entry_id,
                decision_entry_id=decision_entry_id,
                decision_value=decision_value,
                attach_session_key=attach_session_key,
                entries_by_id=entries_by_id,
                verified_evidence=verified_evidence,
                proposal_model_choice=proposal_model_choice,
                folder_path=folder_path,
                scope_summary=scope_summary,
                warnings=warnings,
            )

        # Routed send modes (suggest-only in Inc 3: executable_in_inc3 is ALWAYS False).
        if requested_mode == "start_fresh":
            if not instruction:
                warnings.append("missing_instruction")
                return await self._clarify_from_error(
                    req_ctx=req_ctx,
                    record_presentation=record_presentation,
                    proposal_id=proposal_id,
                    project_id=project_id,
                    project_name=project_rec.name if project_rec else None,
                    outcome_id=outcome_id,
                    outcome_objective=matched_outcome.objective if matched_outcome else None,
                    role=role,
                    warnings=warnings,
                    source_evidence=verified_evidence,
                    prompt="What instruction should the fresh worker session execute?",
                )
            fresh_label = session_title_arg
            if not fresh_label:
                candidate = (
                    (matched_outcome.objective if matched_outcome else None)
                    or user_intent
                    or (f"{project_rec.name} ({role})" if project_rec and role else None)
                    or (project_rec.name if project_rec else None)
                )
                if candidate:
                    clean = " ".join(candidate.split()).strip()
                    if len(clean) > 64:
                        clean = clean[:64].rsplit(" ", 1)[0].rstrip(" ,;:-") or clean[:64]
                    fresh_label = clean
            return await self._finalize(
                req_ctx=req_ctx,
                record_presentation=record_presentation,
                proposal_id=proposal_id,
                mode="start_fresh",
                executable_in_inc3=False,
                project_id=project_id,
                project_name=project_rec.name if project_rec else None,
                outcome_id=outcome_id,
                outcome_objective=matched_outcome.objective if matched_outcome else None,
                dest_assignment_id=None,
                dest_session_key=None,
                dest_label=fresh_label,
                role=role,
                instruction=instruction,
                source_evidence=verified_evidence,
                model_choice=proposal_model_choice,
                folder_path=folder_path,
                shared_context_summary=scope_summary,
                fit_rationale=(
                    f"New sandbox session for {project_rec.name if project_rec else 'project'}."
                ),
                warnings=warnings,
                clarification_prompt=None,
                owner_action_hint=None,
            )

        assert dest_row is not None and project_rec is not None
        if dest_row.origin_status != "verified":
            warnings.append(f"origin_{dest_row.origin_status}")
            return await self._clarify_from_error(
                req_ctx=req_ctx,
                record_presentation=record_presentation,
                proposal_id=proposal_id,
                project_id=project_id,
                project_name=project_rec.name,
                outcome_id=outcome_id,
                outcome_objective=matched_outcome.objective if matched_outcome else None,
                role=role,
                warnings=warnings,
                source_evidence=verified_evidence,
                prompt=(
                    f"Worker session {dest_row.title!r} origin status is {dest_row.origin_status}; "
                    "reconnect or inspect the session before routing work."
                ),
            )

        if not instruction:
            warnings.append("missing_instruction")
            return await self._clarify_from_error(
                req_ctx=req_ctx,
                record_presentation=record_presentation,
                proposal_id=proposal_id,
                project_id=project_id,
                project_name=project_rec.name,
                outcome_id=outcome_id,
                outcome_objective=matched_outcome.objective if matched_outcome else None,
                role=role,
                warnings=warnings,
                source_evidence=verified_evidence,
                prompt="Please provide the exact instruction to propose for the worker.",
            )

        if requested_mode == "reuse_idle":
            can_attempt_recovery_reuse = (
                dest_row.live_activity.state == "unknown"
                and dest_row.recovery_required
            )
            if dest_row.live_activity.state != "idle" and not can_attempt_recovery_reuse:
                if dest_row.live_activity.state == "unknown":
                    warnings.append("destination_not_idle:unknown")
                    clarify_prompt = (
                        f"{dest_row.title} is not at a clean idle turn boundary "
                        "(stopped / unverified state, not running). Inspect the session or "
                        "propose mode='start_fresh' to launch a replacement session."
                    )
                else:
                    warnings.append(f"destination_not_idle:{dest_row.live_activity.state}")
                    clarify_prompt = (
                        f"{dest_row.title} is currently {dest_row.live_activity.state}; "
                        "choose whether to steer the active turn or queue for the next turn."
                    )
                return await self._clarify_from_error(
                    req_ctx=req_ctx,
                    record_presentation=record_presentation,
                    proposal_id=proposal_id,
                    project_id=project_id,
                    project_name=project_rec.name,
                    outcome_id=outcome_id,
                    outcome_objective=matched_outcome.objective if matched_outcome else None,
                    role=role,
                    warnings=warnings,
                    source_evidence=verified_evidence,
                    prompt=clarify_prompt,
                )
            reuse_decision = await self._reuse_policy.evaluate(
                project_id=project_rec.id,
                session_key=dest_row.session_key,
                role=dest_row.role,
                outcome_id=outcome_id,
                expected_origin=dest_row.origin,
                source_reader=self._source_reader,
                run_state_reader=self._run_state_reader,
                approvals_reader=self._approvals_reader,
                session_reader=self._session_reader,
                default_workspace=self._default_workspace,
                origin=dest_row.origin if self._source_reader is None else None,
                allow_interrupted_recovery=can_attempt_recovery_reuse,
            )
            if not reuse_decision.allowed:
                if can_attempt_recovery_reuse:
                    warnings.append("session_recovery_required")
                warnings.append(reuse_decision.reason_code)
                return await self._clarify_from_error(
                    req_ctx=req_ctx,
                    record_presentation=record_presentation,
                    proposal_id=proposal_id,
                    project_id=project_id,
                    project_name=project_rec.name,
                    outcome_id=outcome_id,
                    outcome_objective=matched_outcome.objective if matched_outcome else None,
                    role=role,
                    warnings=warnings,
                    source_evidence=verified_evidence,
                    prompt=reuse_decision.detail,
                )
            if can_attempt_recovery_reuse:
                warnings.append(
                    "Previous turn was interrupted during a tool call. External effects may "
                    "have completed — check outputs before confirming."
                )
            rationale = (
                f"{dest_row.title} is idle on {project_rec.name}"
                + (f" / {matched_outcome.objective}" if matched_outcome else "")
                + " with compatible scope."
            )
        elif requested_mode == "steer_active":
            if dest_row.live_activity.state != "running":
                warnings.append(f"cannot_steer_{dest_row.live_activity.state}")
                steer_prompt = (
                    f"{dest_row.title} was interrupted mid-tool (it is stopped, not running). "
                    "Propose mode='reuse_idle' to resume after checking external outputs, "
                    "or mode='start_fresh' for a replacement session."
                    if dest_row.recovery_required
                    else (
                        f"{dest_row.title} is {dest_row.live_activity.state} and cannot be steered; "
                        "wait or propose reuse/next-turn instead."
                    )
                )
                return await self._clarify_from_error(
                    req_ctx=req_ctx,
                    record_presentation=record_presentation,
                    proposal_id=proposal_id,
                    project_id=project_id,
                    project_name=project_rec.name,
                    outcome_id=outcome_id,
                    outcome_objective=matched_outcome.objective if matched_outcome else None,
                    role=role,
                    warnings=warnings,
                    source_evidence=verified_evidence,
                    prompt=steer_prompt,
                )
            rationale = (
                f"{dest_row.title} is actively running on {project_rec.name}; "
                "send guidance to the active turn."
            )
        else:
            # queue_next_turn
            rationale = (
                f"Queue a follow-up turn for {dest_row.title} on {project_rec.name}."
            )

        return await self._finalize(
            req_ctx=req_ctx,
            record_presentation=record_presentation,
            proposal_id=proposal_id,
            mode=requested_mode,
            executable_in_inc3=False,
            project_id=project_rec.id,
            project_name=project_rec.name,
            outcome_id=outcome_id,
            outcome_objective=matched_outcome.objective if matched_outcome else None,
            dest_assignment_id=dest_row.assignment_id,
            dest_session_key=dest_row.session_key,
            dest_label=dest_row.title,
            role=role,
            instruction=instruction,
            source_evidence=verified_evidence,
            model_choice=proposal_model_choice,
            folder_path=folder_path,
            shared_context_summary=scope_summary,
            fit_rationale=rationale,
            warnings=warnings,
            clarification_prompt=None,
            owner_action_hint=None,
        )

    async def _handle_confirm_decision(
        self,
        *,
        req_ctx: RequestContext | None,
        record_presentation: bool,
        proposal_id: str,
        project_rec: ProjectRecord | None,
        matched_outcome: OutcomeRecord | None,
        dest_row: SessionAssignmentRowPayload | None,
        role: str | None,
        owner_action_arg: str | None,
        question_entry_id: str | None,
        decision_entry_id: str | None,
        decision_value: str | None,
        attach_session_key: str | None,
        entries_by_id: Mapping[str, WorkEntryRecord],
        verified_evidence: list[ProposalSourceEvidence],
        proposal_model_choice: ProposalModelChoice | None,
        folder_path: str | None,
        scope_summary: str,
        warnings: list[str],
    ) -> WorkProposalPayload:
        if project_rec is None:
            warnings.append("project_not_specified")
            return await self._clarify_from_error(
                req_ctx=req_ctx,
                record_presentation=record_presentation,
                proposal_id=proposal_id,
                project_id=None,
                role=role,
                warnings=warnings,
                source_evidence=verified_evidence,
                prompt="Please specify which project this confirmation applies to.",
            )

        action = owner_action_arg
        if action is None:
            if question_entry_id is not None:
                action = "projects.question.resolve"
            elif decision_entry_id is not None:
                action = "projects.decision.correct"
            elif attach_session_key is not None:
                action = "projects.assignment.attach"
            elif matched_outcome is not None:
                action = "projects.outcome.update"

        if action not in EXECUTABLE_INC3_OWNER_ACTIONS:
            warnings.append("unsupported_owner_action")
            return await self._clarify_from_error(
                req_ctx=req_ctx,
                record_presentation=record_presentation,
                proposal_id=proposal_id,
                project_id=project_rec.id,
                project_name=project_rec.name,
                outcome_id=matched_outcome.id if matched_outcome else None,
                outcome_objective=matched_outcome.objective if matched_outcome else None,
                role=role,
                warnings=warnings,
                source_evidence=verified_evidence,
                prompt="Please clarify which structured owner action you want to confirm.",
            )

        hint: ProposalOwnerActionHint | None = None
        if action == "projects.question.resolve":
            q_entry = entries_by_id.get(question_entry_id or "")
            if (
                q_entry is None
                or q_entry.project_id != project_rec.id
                or q_entry.kind != "question"
                or q_entry.payload.question_status == "resolved"
                or not decision_value
            ):
                warnings.append("invalid_question_confirmation")
                return await self._clarify_from_error(
                    req_ctx=req_ctx,
                    record_presentation=record_presentation,
                    proposal_id=proposal_id,
                    project_id=project_rec.id,
                    project_name=project_rec.name,
                    outcome_id=matched_outcome.id if matched_outcome else None,
                    outcome_objective=matched_outcome.objective if matched_outcome else None,
                    role=role,
                    warnings=warnings,
                    source_evidence=verified_evidence,
                    prompt="Cannot confirm question resolution without an open question and explicit answer value.",
                )
            hint = ProposalOwnerActionHint(
                action="projects.question.resolve",
                payload={
                    "project_id": project_rec.id,
                    "question_entry_id": q_entry.id,
                    "expected_revision": q_entry.revision,
                    "answer_value": decision_value,
                },
            )
        elif action == "projects.decision.correct":
            d_entry = entries_by_id.get(decision_entry_id or "")
            if (
                d_entry is None
                or d_entry.project_id != project_rec.id
                or d_entry.kind != "decision"
                or not decision_value
            ):
                warnings.append("invalid_decision_correction")
                return await self._clarify_from_error(
                    req_ctx=req_ctx,
                    record_presentation=record_presentation,
                    proposal_id=proposal_id,
                    project_id=project_rec.id,
                    project_name=project_rec.name,
                    outcome_id=matched_outcome.id if matched_outcome else None,
                    outcome_objective=matched_outcome.objective if matched_outcome else None,
                    role=role,
                    warnings=warnings,
                    source_evidence=verified_evidence,
                    prompt="Cannot confirm decision correction without an existing decision and explicit new value.",
                )
            hint = ProposalOwnerActionHint(
                action="projects.decision.correct",
                payload={
                    "project_id": project_rec.id,
                    "decision_entry_id": d_entry.id,
                    "expected_revision": d_entry.revision,
                    "new_value": decision_value,
                },
            )
        elif action == "projects.outcome.update":
            if matched_outcome is None:
                warnings.append("missing_outcome")
                return await self._clarify_from_error(
                    req_ctx=req_ctx,
                    record_presentation=record_presentation,
                    proposal_id=proposal_id,
                    project_id=project_rec.id,
                    project_name=project_rec.name,
                    role=role,
                    warnings=warnings,
                    source_evidence=verified_evidence,
                    prompt="Please specify which outcome to update.",
                )
            hint = ProposalOwnerActionHint(
                action="projects.outcome.update",
                payload={
                    "project_id": project_rec.id,
                    "outcome_id": matched_outcome.id,
                    "expected_revision": matched_outcome.revision,
                },
            )
        elif action == "projects.assignment.attach":
            if not attach_session_key or not role:
                warnings.append("missing_attach_parameters")
                return await self._clarify_from_error(
                    req_ctx=req_ctx,
                    record_presentation=record_presentation,
                    proposal_id=proposal_id,
                    project_id=project_rec.id,
                    project_name=project_rec.name,
                    outcome_id=matched_outcome.id if matched_outcome else None,
                    outcome_objective=matched_outcome.objective if matched_outcome else None,
                    role=role,
                    warnings=warnings,
                    source_evidence=verified_evidence,
                    prompt="Please specify the session_key and role to attach.",
                )
            reuse_decision = await self._reuse_policy.evaluate(
                project_id=project_rec.id,
                session_key=attach_session_key,
                role=role,
                outcome_id=matched_outcome.id if matched_outcome else None,
                source_reader=self._source_reader,
                run_state_reader=self._run_state_reader,
                approvals_reader=self._approvals_reader,
                session_reader=self._session_reader,
                default_workspace=self._default_workspace,
            )
            if not reuse_decision.allowed:
                warnings.append(reuse_decision.reason_code)
                return await self._clarify_from_error(
                    req_ctx=req_ctx,
                    record_presentation=record_presentation,
                    proposal_id=proposal_id,
                    project_id=project_rec.id,
                    project_name=project_rec.name,
                    outcome_id=matched_outcome.id if matched_outcome else None,
                    outcome_objective=matched_outcome.objective if matched_outcome else None,
                    role=role,
                    warnings=warnings,
                    source_evidence=verified_evidence,
                    prompt=reuse_decision.detail,
                )
            hint = ProposalOwnerActionHint(
                action="projects.assignment.attach",
                payload={
                    "project_id": project_rec.id,
                    "outcome_id": matched_outcome.id if matched_outcome else None,
                    "role": role,
                    "session_key": attach_session_key,
                },
            )

        assert hint is not None
        return await self._finalize(
            req_ctx=req_ctx,
            record_presentation=record_presentation,
            proposal_id=proposal_id,
            mode="confirm_decision",
            executable_in_inc3=True,
            project_id=project_rec.id,
            project_name=project_rec.name,
            outcome_id=matched_outcome.id if matched_outcome else None,
            outcome_objective=matched_outcome.objective if matched_outcome else None,
            dest_assignment_id=dest_row.assignment_id if dest_row else None,
            dest_session_key=dest_row.session_key if dest_row else None,
            dest_label=dest_row.title if dest_row else None,
            role=role,
            instruction=decision_value,
            source_evidence=verified_evidence,
            model_choice=proposal_model_choice,
            folder_path=folder_path,
            shared_context_summary=scope_summary,
            fit_rationale=f"Ready for owner confirmation via {hint.action}.",
            warnings=warnings,
            clarification_prompt=None,
            owner_action_hint=hint,
        )

    async def _clarify_from_error(
        self,
        *,
        req_ctx: RequestContext | None,
        record_presentation: bool,
        proposal_id: str,
        project_id: str | None,
        project_name: str | None = None,
        outcome_id: str | None = None,
        outcome_objective: str | None = None,
        role: str | None = None,
        warnings: list[str],
        prompt: str,
        source_evidence: list[ProposalSourceEvidence] | None = None,
    ) -> WorkProposalPayload:
        return await self._finalize(
            req_ctx=req_ctx,
            record_presentation=record_presentation,
            proposal_id=proposal_id,
            mode="clarify",
            executable_in_inc3=False,
            project_id=project_id,
            project_name=project_name,
            outcome_id=outcome_id,
            outcome_objective=outcome_objective,
            dest_assignment_id=None,
            dest_session_key=None,
            dest_label=None,
            role=role,
            instruction=None,
            source_evidence=source_evidence or [],
            model_choice=None,
            folder_path=None,
            shared_context_summary="No context shared until clarified.",
            fit_rationale="Clarification required before proposing work.",
            warnings=warnings,
            clarification_prompt=prompt,
            owner_action_hint=None,
        )

    async def _read_dispatch_context(
        self,
        *,
        proposal_id: str,
        mode: ProposalMode,
        project_id: str | None,
        outcome_id: str | None,
        assignment_id: str | None,
        session_key: str | None,
    ) -> _ProposalDispatchContext | None:
        if (not project_id or not assignment_id or not session_key
                or self._source_reader is None or self._run_state_reader is None):
            return None

        def read(c: sqlite3.Connection) -> _ProposalDispatchContext | None:
            if outcome_id:
                row = c.execute(
                    """SELECT a.revision AS assignment_revision, a.store_identity, a.session_key,
                        a.incarnation, a.generation
                    FROM assignments a JOIN projects p ON p.id=a.project_id
                    JOIN outcomes o ON o.project_id=p.id AND o.id=?
                    WHERE a.id=? AND a.project_id=? AND a.session_key=? AND a.active
                    AND NOT p.archived AND o.disposition='open' AND NOT o.held
                    AND (a.outcome_id IS NULL OR a.outcome_id=o.id)""",
                    (outcome_id, assignment_id, project_id, session_key),
                ).fetchone()
            else:
                row = c.execute(
                    """SELECT a.revision AS assignment_revision, a.store_identity, a.session_key,
                        a.incarnation, a.generation
                    FROM assignments a JOIN projects p ON p.id=a.project_id
                    WHERE a.id=? AND a.project_id=? AND a.session_key=? AND a.active
                    AND NOT p.archived""",
                    (assignment_id, project_id, session_key),
                ).fetchone()
            if row is None:
                return None
            # A Home proposal is an ad hoc send: the proposed action is its own
            # logical step (implementation plan, "bind the distinct proposed
            # action as its own logical step"). Devices confirming this proposal
            # share one claim; a delivered dispatch never blocks later proposals
            # for the same outcome.
            # Guard every current project decision: confirm checks the same
            # project-wide max revision by subject, including corrected decisions.
            inputs = c.execute(
                """SELECT subject, max(revision) AS revision FROM work_entries
                WHERE project_id=? AND kind='decision' AND subject IS NOT NULL
                GROUP BY subject""",
                (project_id,),
            ).fetchall()
            return _ProposalDispatchContext(
                step_id=proposal_id,
                step_revision=1,
                assignment_revision=_col_int(row, "assignment_revision"),
                required_inputs={_col_str(r, "subject"): _col_int(r, "revision") for r in inputs},
                expected_origin=SourceOrigin(
                    store_identity=_col_str(row, "store_identity"),
                    session_key=_col_str(row, "session_key"),
                    incarnation=_col_str(row, "incarnation"),
                    generation=_col_int(row, "generation"),
                ),
            )

        try:
            context = await self._store.run_read(read)
            meta = self._source_reader.read_saved_source_metadata(session_key)
            run = self._run_state_reader.snapshot(session_key)
            if (
                context is None
                or meta is None
                or not context.expected_origin.same_origin(meta.state)
            ):
                return None
            if meta.recovery_required:
                if mode != "reuse_idle" or run is not None or meta.has_execution_lease:
                    return None
                if self._session_reader is None:
                    return None
                snapshot = await asyncio.to_thread(
                    self._session_reader.read_session_snapshot, session_key
                )
                if snapshot is None:
                    return None
                from kohaku.session.source_store import SourceSessionStore

                raw_msgs = getattr(snapshot, "messages", None)
                if not isinstance(raw_msgs, Sequence) or isinstance(raw_msgs, (str, bytes)):
                    return None
                events = [
                    cast(Mapping[str, Any], m)
                    for m in cast(Sequence[object], raw_msgs)
                    if isinstance(m, Mapping) and not cast(Mapping[str, Any], m).get("_command")
                ]
                if not SourceSessionStore.can_settle_interrupted_events(events):
                    return None
            if run is not None and (
                run.get("source_incarnation") != meta.state.incarnation
                or run.get("state") not in {"running", "waiting_approval"}
            ):
                return None
            if mode == "reuse_idle":
                if run is None and not meta.has_execution_lease:
                    return context.model_copy(update={"start_revision": meta.state.revision})
                return None
            if run is not None:
                turn_id = _opt_str(run.get("turn_id"))
                run_id = _opt_str(run.get("run_id"))
                if not turn_id or not run_id:
                    return None
                if mode == "steer_active":
                    if run.get("state") != "running" or run.get("can_steer") is not True:
                        return None
                    return context.model_copy(update={
                        "target_run_id": run_id, "target_turn_id": turn_id,
                    })
                return context.model_copy(update={"predecessor_turn_id": turn_id})
            if mode == "queue_next_turn" and not meta.has_execution_lease:
                settled = meta.last_settled_turn
                if (settled is not None and settled.turn_id
                        and context.expected_origin.same_origin(settled)
                        and settled.source_revision <= meta.state.revision
                        and settled.disposition == "completed"):
                    return context.model_copy(update={"predecessor_turn_id": settled.turn_id})
        except Exception:
            # Readers are optional runtime boundaries. Failed reads must leave a
            # preview, never a partial or guessed dispatch request.
            return None
        return None

    async def _finalize(
        self,
        *,
        req_ctx: RequestContext | None,
        record_presentation: bool,
        proposal_id: str,
        mode: ProposalMode,
        executable_in_inc3: bool,
        project_id: str | None,
        project_name: str | None,
        outcome_id: str | None,
        outcome_objective: str | None,
        dest_assignment_id: str | None,
        dest_session_key: str | None,
        dest_label: str | None,
        role: str | None,
        instruction: str | None,
        source_evidence: list[ProposalSourceEvidence],
        model_choice: ProposalModelChoice | None,
        folder_path: str | None,
        shared_context_summary: str,
        fit_rationale: str,
        warnings: list[str],
        clarification_prompt: str | None,
        owner_action_hint: ProposalOwnerActionHint | None,
    ) -> WorkProposalPayload:
        # Enforce hard Inc 3 invariants.
        effective_executable = (
            bool(executable_in_inc3)
            and mode == "confirm_decision"
            and owner_action_hint is not None
            and owner_action_hint.action in EXECUTABLE_INC3_OWNER_ACTIONS
        )

        dispatch_context = None
        if mode in {"reuse_idle", "steer_active", "queue_next_turn"}:
            if instruction and model_choice and model_choice.scope == "this_action":
                dispatch_context = await self._read_dispatch_context(
                    proposal_id=proposal_id, mode=mode, project_id=project_id, outcome_id=outcome_id,
                    assignment_id=dest_assignment_id, session_key=dest_session_key,
                )
            if dispatch_context is None:
                warnings = [*warnings, (
                    "Dispatch context could not be verified. No verified predecessor turn is available. Check the session before queuing work."
                    if mode == "queue_next_turn" else
                    "Dispatch context could not be verified. Refresh and ask Home for a new proposal."
                )]

        presentation_id: str | None = None
        if (
            record_presentation
            and self._presentations is not None
            and req_ctx is not None
            and req_ctx.source_state is not None
        ):
            label = (
                f"{mode}: {project_name}"
                if project_name
                else f"{mode} proposal"
            )
            try:
                pres = await self._presentations.record_presentation(
                    origin=req_ctx.source_state,
                    message_id=req_ctx.message_id or f"msg_{proposal_id}",
                    audience="owner_home",
                    card_kind="work_proposal",
                    items=[
                        PresentationItem(
                            ordinal=1,
                            item_type="proposal",
                            item_id=proposal_id,
                            project_id=project_id,
                            revision=1,
                            label=label,
                        )
                    ],
                )
                presentation_id = pres.id
            except (WorkStoreError, sqlite3.Error, OSError, ValueError):
                presentation_id = None

        return WorkProposalPayload(
            proposal_id=proposal_id,
            presentation_id=presentation_id,
            mode=mode,
            executable_in_inc3=effective_executable,
            project_id=project_id,
            project_name=project_name,
            outcome_id=outcome_id,
            outcome_objective=outcome_objective,
            destination_assignment_id=dest_assignment_id,
            destination_session_key=dest_session_key,
            destination_label=dest_label,
            role=role,
            instruction=instruction,
            source_evidence=source_evidence,
            model_choice=model_choice,
            workspace_scope=ProposalWorkspaceScope(
                folder_path=folder_path,
                shared_context_summary=shared_context_summary,
                grants_new_access=False,
            ),
            fit_rationale=fit_rationale,
            warnings=warnings,
            clarification_prompt=clarification_prompt,
            owner_action_hint=owner_action_hint,
            **(dispatch_context.model_dump() if dispatch_context is not None else {}),
        )


def _opt_str(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


__all__ = [
    "EXECUTABLE_INC3_OWNER_ACTIONS",
    "HOME_ASSISTANT_TOOL_NAMES",
    "LOOKUP_TOOL_NAME",
    "LookupProjectWorkTool",
    "MANAGE_PROJECTS_TOOL_NAME",
    "PROPOSE_TOOL_NAME",
    "ProposalModelChoice",
    "ProposalMode",
    "ProposalOwnerActionHint",
    "ProposalSourceEvidence",
    "ProposalWorkspaceScope",
    "ProposeWorkActionTool",
    "WorkProposalPayload",
]
