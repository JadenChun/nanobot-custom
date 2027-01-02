"""Read-only projection joining ``WorkStore`` records with live runtime facts."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from ipaddress import ip_address
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast, runtime_checkable
from urllib.parse import unquote, urlsplit

from pydantic import BaseModel, ConfigDict, Field

from kohaku.projects.models import (
    AssignmentRecord,
    ProjectRecord,
    SourceOrigin,
    WorkEntryRecord,
    utc_now,
)
from kohaku.projects.protocols import (
    ApprovalKindLike,
    ApprovalsReader,
    PendingApprovalLike,
    RunStateReader,
    SavedSourceMetadataLike,
    SavedSourceReader,
    SettledTurnDispositionLike,
)
from kohaku.projects.shared_artifacts import ArtifactStatus, SharedArtifactStore
from kohaku.projects.store import WorkStore
from kohaku.webui.session_identity import webui_chat_id

if TYPE_CHECKING:
    from kohaku.config.schema import Config
    from kohaku.projects.dispatcher import ProjectsDispatcher

ModelLocality = Literal["local", "cloud", "unknown"]
OriginStatus = Literal["verified", "mismatch", "missing", "unknown"]
LiveActivityState = Literal["running", "waiting_approval", "stopping", "idle", "unknown"]
SettlementCoverageStatus = Literal[
    "covered",
    "unconfirmed",
    "failed",
    "stopped",
    "interrupted",
    "unknown",
    "none",
]
EvidenceAvailability = Literal["available", "unavailable", "none"]
AttentionKind = Literal["question", "approval"]

DEFAULT_OVERVIEW_LIMIT = 50
MAX_OVERVIEW_LIMIT = 100
_SUMMARY_MAX_CHARS = 600
_SNIPPET_MAX_CHARS = 72
_LOCAL_HOSTNAMES = frozenset({"localhost", "host.docker.internal"})


@runtime_checkable
class SessionMetadataReader(Protocol):
    """Non-creating header-only session metadata reader."""

    def read_session_metadata(self, key: str) -> Mapping[str, Any] | None: ...


@dataclass
class _RequestMetadata:
    """Metadata observations shared only within one overview or detail read."""

    saved: dict[
        str, tuple[OriginStatus, SavedSourceMetadataLike | None, str | None]
    ] = field(default_factory=dict)
    headers: dict[str, Mapping[str, Any] | None] = field(default_factory=dict)
    questions: Sequence[Mapping[str, Any]] | None = None


class ProjectsFreshnessPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    active_refresh_ms: int = 5000
    idle_refresh_ms: int = 30000
    active_stale_ms: int = 10000
    idle_stale_ms: int = 60000


class SourceOriginPayload(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    store_identity: str
    session_key: str
    incarnation: str
    generation: int


class ApprovalTargetPayload(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    approval_id: str
    control_session_key: str
    session_key: str
    session_incarnation: str | None = None
    run_id: str | None = None
    turn_id: str | None = None
    effect_id: str | None = None
    generation: int | None = None
    kind: ApprovalKindLike
    tool_name: str | None = None
    summary: str
    command: str | None = None
    save_exclusion_command: str | None = None
    child_id: str | None = None


class AttentionItemPayload(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    kind: AttentionKind
    project_id: str | None
    project_name: str
    assignment_id: str | None = None
    session_key: str | None = None
    chat_id: str | None = None
    title: str
    prompt: str
    created_at: str | None = None
    approval_target: ApprovalTargetPayload | None = None


class SessionLiveActivityPayload(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    state: LiveActivityState
    direction: str | None = None
    direction_sequence: int | None = None
    run_id: str | None = None
    turn_id: str | None = None
    started_at: float | None = None
    can_stop: bool = False


class SessionProgressPayload(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    last_result_summary: str | None = None
    last_result_at: str | None = None
    next_action: str | None = None
    settlement_status: SettlementCoverageStatus
    last_settled_at: str | None = None
    last_settled_disposition: SettledTurnDispositionLike | None = None
    evidence_status: EvidenceAvailability


class SessionAttentionPayload(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    external_wait: str | None = None
    open_questions: list[AttentionItemPayload] = Field(default_factory=list)
    pending_approvals: list[ApprovalTargetPayload] = Field(default_factory=list)


class DispatchCapabilitiesPayload(BaseModel):
    start: bool
    steer: bool
    next_turn: bool
    auto_approve: bool = False


class DispatchReceiptPayload(BaseModel):
    receipt_id: str
    admitted_turn_id: str | None
    followup_id: str | None


class DispatchStatusPayload(BaseModel):
    operation_id: str
    replayed: bool
    action_id: str
    project_id: str | None
    assignment_id: str
    session_key: str
    mode: Literal["start", "steer", "next_turn"]
    status: Literal[
        "pending_claim", "claimed", "queued", "authorized", "consumed",
        "held", "rejected", "unconfirmed", "withdrawn",
    ]
    delivery_label: str
    hold_reason: str | None
    destination_label: str
    model_label: str
    overlap_warning: str | None
    receipt: DispatchReceiptPayload | None


class SessionAssignmentRowPayload(BaseModel):
    dispatch_capabilities: DispatchCapabilitiesPayload | None = None
    active_dispatches: list[DispatchStatusPayload] = Field(default_factory=list)

    model_config = ConfigDict(frozen=True, extra="forbid")

    assignment_id: str
    project_id: str | None
    role: str
    session_key: str
    chat_id: str | None = None
    title: str
    origin: SourceOriginPayload
    origin_status: OriginStatus
    model_preset: str | None = None
    model_locality: ModelLocality
    live_activity: SessionLiveActivityPayload
    progress: SessionProgressPayload
    attention: SessionAttentionPayload
    assignment_revision: int = 1
    can_reconnect: bool = False
    recovery_required: bool = False
    current_live_origin: SourceOriginPayload | None = None


def _status_is_counted_running(
    live_activity: SessionLiveActivityPayload,
    attention: SessionAttentionPayload,
    recovery: bool,
) -> bool:
    return live_activity.state == "running" and not (
        recovery or attention.pending_approvals or attention.open_questions
    )


def _row_is_counted_running(row: SessionAssignmentRowPayload) -> bool:
    return _status_is_counted_running(row.live_activity, row.attention, row.recovery_required)


def _count_running_rows(rows: Sequence[SessionAssignmentRowPayload]) -> int:
    return sum(1 for row in rows if _row_is_counted_running(row))


class ProjectCountsPayload(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    active_runs: int
    needs_attention: int


class ProjectOverviewPayload(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    name: str
    purpose: str
    primary_workspace: str | None = None
    workspace_refs: list[str]
    archived: bool
    revision: int
    summary: str
    counts: ProjectCountsPayload
    attention_items: list[AttentionItemPayload] = Field(default_factory=list)
    project_sessions: list[SessionAssignmentRowPayload] = Field(default_factory=list)


class ProjectsOverviewResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    observed_at: str
    freshness: ProjectsFreshnessPolicy
    has_active_runs: bool
    active_run_count: int
    running_run_count: int | None = None
    needs_attention_count: int
    top_attention: AttentionItemPayload | None = None
    projects: list[ProjectOverviewPayload] = Field(default_factory=list)
    other_chats: list[SessionAssignmentRowPayload] = Field(default_factory=list)
    archived_other_chats: list[SessionAssignmentRowPayload] = Field(default_factory=list)
    other_attention: list[AttentionItemPayload] = Field(default_factory=list)
    next_cursor: str | None = None
    total_projects: int
    dispatch_capabilities: DispatchCapabilitiesPayload | None = None
    work_proposals: list[dict[str, Any]] = Field(default_factory=list)
    resolved_proposal_ids: list[str] = Field(default_factory=list)


class SharedArtifactSummaryPayload(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    target_assignment_id: str
    label: str
    byte_size: int
    media_type: str
    status: ArtifactStatus
    created_at: str


class ProjectActivityPayload(BaseModel):
    id: str
    assignment_id: str
    created_at: str
    kind: Literal["result", "note", "blocker"]
    summary: str
    next_action: str | None
    blocker: str | None


class ProjectDetailResponse(BaseModel):
    dispatch_capabilities: DispatchCapabilitiesPayload | None = None
    active_dispatches: list[DispatchStatusPayload] = Field(default_factory=list)

    model_config = ConfigDict(frozen=True, extra="forbid")

    observed_at: str
    freshness: ProjectsFreshnessPolicy
    project: ProjectOverviewPayload
    activity: list[ProjectActivityPayload] = Field(default_factory=list)
    historical_assignments: list[SessionAssignmentRowPayload] = Field(default_factory=list)
    archived_sessions: list[SessionAssignmentRowPayload] = Field(default_factory=list)
    shared_artifacts: list[SharedArtifactSummaryPayload] = Field(default_factory=list)
    mutations_enabled: bool = False


def _collapse_line(text: str, *, max_chars: int = _SNIPPET_MAX_CHARS) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 1].rstrip() + "…"


def _classify_api_base_locality(api_base: str) -> ModelLocality:
    raw = api_base.strip().lower()
    if not raw:
        return "unknown"
    parsed = urlsplit(raw if "://" in raw else f"//{raw}")
    try:
        host = parsed.hostname
    except ValueError:
        return "unknown"
    if not host:
        return "unknown"
    if host in _LOCAL_HOSTNAMES or host.endswith(".local"):
        return "local"
    try:
        addr = ip_address(host)
    except ValueError:
        return "cloud"
    return "local" if (addr.is_loopback or addr.is_private) else "cloud"


def resolve_model_locality_from_config(
    config: Config | None,
    model_preset: str | None,
    *,
    has_verified_metadata: bool = False,
) -> ModelLocality:
    """Resolve the configured provider/endpoint for ``model_preset`` without network I/O."""
    if config is None:
        return "unknown"
    if model_preset is None and not has_verified_metadata:
        return "unknown"

    from kohaku.providers.registry import find_by_name

    try:
        preset = config.resolve_preset(model_preset)
    except (KeyError, ValueError):
        return "unknown"

    provider_name = config.get_provider_name(preset.model, preset=preset)
    api_base = config.get_api_base(preset.model, preset=preset)
    spec = find_by_name(provider_name) if provider_name else None

    if api_base:
        return _classify_api_base_locality(api_base)
    if spec is not None:
        return "local" if spec.is_local else "cloud"
    return "unknown"


def _extract_session_title_and_preset(
    raw_snapshot: Mapping[str, Any] | None,
) -> tuple[str | None, str | None, bool]:
    if not isinstance(raw_snapshot, Mapping):
        return None, None, False
    raw_metadata = raw_snapshot.get("metadata")
    if not isinstance(raw_metadata, Mapping):
        return None, None, False
    metadata = cast(Mapping[str, Any], raw_metadata)

    from kohaku.session.model_selection import model_preset_from_metadata
    from kohaku.utils.helpers import strip_think

    title: str | None = None
    raw_title = metadata.get("title")
    if isinstance(raw_title, str) and raw_title.strip():
        cleaned = (
            raw_title.strip()
            if metadata.get("title_user_edited") is True
            else strip_think(raw_title).strip()
        )
        if cleaned:
            title = cleaned

    preset: str | None = None
    try:
        preset = model_preset_from_metadata(metadata)
    except ValueError:
        preset = None
    return title, preset, True


def _is_evidence_ref_readable(ref: str, workspace_refs: Sequence[str]) -> bool:
    stripped = ref.strip()
    if not stripped:
        return False
    if stripped.startswith("file://"):
        path_text = unquote(urlsplit(stripped).path)
        if not path_text:
            return False
        candidate = Path(path_text).expanduser()
        try:
            return candidate.is_file() and os.access(candidate, os.R_OK)
        except OSError:
            return False
    if "://" in stripped:
        return True
    candidate = Path(stripped).expanduser()
    if candidate.is_absolute():
        try:
            return candidate.is_file() and os.access(candidate, os.R_OK)
        except OSError:
            return False
    for workspace in workspace_refs:
        try:
            joined = Path(workspace).expanduser() / candidate
            if joined.is_file() and os.access(joined, os.R_OK):
                return True
        except OSError:
            continue
    return False


def _evidence_status(
    result_entry: WorkEntryRecord | None,
    workspace_refs: Sequence[str],
) -> EvidenceAvailability:
    if result_entry is None or not result_entry.payload.evidence_refs:
        return "none"
    for ref in result_entry.payload.evidence_refs:
        if not _is_evidence_ref_readable(ref, workspace_refs):
            return "unavailable"
    return "available"


def _encode_cursor(after_id: str, *, include_archived: bool) -> str:
    payload = json.dumps(
        {"after_id": after_id, "include_archived": include_archived},
        separators=(",", ":"),
    ).encode("utf-8")
    return base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")


def _decode_cursor(cursor: str, *, include_archived: bool) -> str:
    if not cursor or len(cursor) > 512:
        raise ValueError("invalid cursor")
    padding = "=" * (-len(cursor) % 4)
    try:
        raw = base64.urlsafe_b64decode(cursor + padding)
        parsed = json.loads(raw.decode("utf-8"))
    except (binascii.Error, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid cursor") from exc
    if not isinstance(parsed, dict):
        raise ValueError("invalid cursor")
    data = cast(dict[str, object], parsed)
    if set(data) != {"after_id", "include_archived"}:
        raise ValueError("invalid cursor")
    after_id = data.get("after_id")
    cursor_archived = data.get("include_archived")
    if (
        not isinstance(after_id, str)
        or not after_id.strip()
        or type(cursor_archived) is not bool
        or cursor_archived is not include_archived
    ):
        raise ValueError("invalid cursor")
    return after_id


def _attention_sort_key(item: AttentionItemPayload) -> tuple[int, str, str]:
    priority = {"approval": 0, "question": 1}[item.kind]
    return (priority, item.created_at or "", item.id)


def _build_project_summary(
    project: ProjectRecord,
    project_sessions: Sequence[SessionAssignmentRowPayload],
    attention_items: Sequence[AttentionItemPayload],
) -> str:
    parts: list[str] = []

    active_snippets: list[str] = []
    for row in project_sessions:
        state = row.live_activity.state
        if state in {"running", "waiting_approval", "stopping"}:
            label = row.live_activity.direction or state.replace("_", " ")
            active_snippets.append(f"{row.role}: {_collapse_line(label, max_chars=240)}")
            if len(active_snippets) == 2:
                break
    if active_snippets:
        parts.extend(active_snippets)

    if attention_items:
        top = attention_items[0]
        if top.kind == "approval":
            parts.append(f"Approval needed: {_collapse_line(top.prompt, max_chars=240)}")
        else:
            parts.append(f"Needs your answer: {_collapse_line(top.prompt, max_chars=240)}")

    if len(parts) < 2:
        results = [
            row.progress.last_result_summary
            for row in project_sessions
            if row.progress.last_result_summary
        ]
        for snippet in results[: 2 - len(parts)]:
            parts.append(_collapse_line(snippet, max_chars=280))

    if not parts:
        waits = [
            row.attention.external_wait
            for row in project_sessions
            if row.attention.external_wait
        ]
        if waits:
            parts.append(_collapse_line(waits[0], max_chars=280))

    if not parts:
        unconfirmed = [
            row for row in project_sessions if row.progress.settlement_status == "unconfirmed"
        ]
        if unconfirmed:
            parts.append("Latest run ended without a report")

    if not parts:
        if project.purpose.strip():
            parts.append(_collapse_line(project.purpose, max_chars=480))
        else:
            parts.append("No confirmed progress yet")

    return _collapse_line(" · ".join(parts), max_chars=_SUMMARY_MAX_CHARS)


class ProjectsReadProjection:
    """Read-only projection joining ``WorkStore`` records with runtime facts."""

    def __init__(
        self,
        store: WorkStore,
        *,
        home_key: Callable[[], str | None] | None = None,
        source_reader: SavedSourceReader | None = None,
        run_state_reader: RunStateReader | None = None,
        approvals_reader: ApprovalsReader | None = None,
        questions_reader: Callable[[], Sequence[Mapping[str, Any]]] | None = None,
        session_metadata_reader: SessionMetadataReader | None = None,
        config_provider: Callable[[], Config | None] | Config | None = None,
        model_locality_resolver: Callable[[str | None], ModelLocality] | None = None,
        freshness: ProjectsFreshnessPolicy | None = None,
        dispatcher: ProjectsDispatcher | None = None,
        mutations_enabled: bool = False,
    ) -> None:
        self._store = store
        self._home_key = home_key
        self._source_reader = source_reader
        self._run_state_reader = run_state_reader
        self._approvals_reader = approvals_reader
        self._questions_reader = questions_reader
        if session_metadata_reader is not None:
            self._metadata_reader: SessionMetadataReader | None = session_metadata_reader
        elif isinstance(source_reader, SessionMetadataReader):
            self._metadata_reader = source_reader
        else:
            self._metadata_reader = None
        self._config_provider = config_provider
        self._model_locality_resolver = model_locality_resolver
        self._freshness = freshness or ProjectsFreshnessPolicy()
        self._dispatcher = dispatcher
        self._capabilities = (
            DispatchCapabilitiesPayload.model_validate(dispatcher.capabilities, from_attributes=True)
            if dispatcher else None
        )
        self._mutations_enabled = mutations_enabled

    async def export(self, project_id: str) -> bytes:
        """Return a bounded owner archive without loading session or blob contents."""
        from kohaku.projects.export import export_project

        return await export_project(self._store, project_id)

    async def _proposals(
        self, projects: set[str], metadata: _RequestMetadata
    ) -> tuple[list[str], list[dict[str, Any]]]:
        current = None
        if self._home_key:
            home = self._home_key()
            if not home:
                return [], []
            _, current, _ = await self._read_saved_metadata(home)
            if not current:
                return [], []

        def read(conn: Any) -> tuple[list[str], list[dict[str, Any]]]:
            resolved: list[str] = []
            pending: list[dict[str, Any]] = []
            for row in conn.execute("""SELECT w.*, w.expires_at <= unixepoch() AS expired,
                    EXISTS(SELECT 1 FROM dispatch_attempts d WHERE d.step_id=w.id
                    AND d.project_id IS w.project_id AND d.status!='rejected') AS submitted
                    FROM work_proposals w WHERE w.expires_at > unixepoch() - 900
                    OR w.state IN ('sending','uncertain') ORDER BY w.rowid DESC"""):
                if row["project_id"] is not None and row["project_id"] not in projects:
                    continue
                if current and not SourceOrigin.model_validate_json(row["source"]).same_origin(current.state):
                    continue
                if row["submitted"] or row["state"] in ("accepted", "dismissed") or (
                    row["expired"] and row["state"] == "pending"
                ):
                    resolved.append(row["id"])
                    continue
                payload: dict[str, Any] = json.loads(row["payload"])
                if row["state"] == "uncertain":
                    payload["delivery_unconfirmed"] = True
                if row["state"] == "sending":
                    payload["sending"] = True
                if row["reason"]:
                    payload["blocked_reason"] = row["reason"]
                pending.append(payload)
            return resolved, pending

        resolved, pending = await self._store.run_read(read)
        config = self._current_config()
        for p in pending:
            if p.get("sending") or p.get("blocked_reason"):
                continue
            mode = {"steer_active": "steer", "queue_next_turn": "next_turn"}.get(p["mode"], "start")
            if config and p.get("model_choice"):
                from kohaku.projects.model_routing import ResolvedModelChoice, recheck_model_choice

                choice = ResolvedModelChoice.model_validate(p["model_choice"])
                if not recheck_model_choice(config, choice).ok:
                    p["blocked_reason"] = "The model changed. Ask for a new proposal."
                    continue
            if p["mode"] == "start_fresh":
                continue
            key = p["destination_session_key"]
            saved = metadata.saved.get(key)
            target = saved[1] if saved else None
            if p.get("timing") or p.get("chat_action"):
                if not target or not SourceOrigin.model_validate(p["expected_origin"]).same_origin(target.state):
                    p["blocked_reason"] = "The chat changed. Look it up again."
                continue
            if (not target or not SourceOrigin.model_validate(p["expected_origin"]).same_origin(target.state)
                    or (mode == "start" and (target.has_execution_lease
                                            or target.state.revision != p["start_revision"]))):
                p["blocked_reason"] = "The destination changed. Ask for a new proposal."
                continue
            if mode in {"steer", "next_turn"}:
                run = self._run_state_reader.snapshot(key) if self._run_state_reader else None
                if mode == "steer":
                    if (not run or run.get("run_id") != p["target_run_id"]
                            or run.get("turn_id") != p["target_turn_id"]
                            or run.get("state") != "running" or run.get("can_steer") is not True):
                        p["blocked_reason"] = "The run changed. Ask for a new proposal."
                else:
                    settled = target.last_settled_turn
                    prior = run.get("turn_id") if run else (
                        settled.turn_id if settled and settled.disposition == "completed" else None
                    )
                    if not prior or prior != p["predecessor_turn_id"]:
                        p["blocked_reason"] = "The previous turn changed. Ask for a new proposal."
        return resolved, pending

    def _current_capabilities(self) -> DispatchCapabilitiesPayload | None:
        if self._capabilities is None:
            return None
        cfg = self._current_config()
        if cfg is None:
            return self._capabilities
        return self._capabilities.model_copy(
            update={"auto_approve": cfg.superagent.dispatch.auto_approve_chats}
        )

    def _current_config(self) -> Config | None:
        if self._config_provider is None:
            return None
        if callable(self._config_provider):
            try:
                return self._config_provider()
            except Exception:
                return None
        return self._config_provider

    def _resolve_locality(
        self,
        model_preset: str | None,
        *,
        origin_status: OriginStatus,
        has_verified_metadata: bool,
    ) -> ModelLocality:
        if origin_status != "verified":
            return "unknown"
        if self._model_locality_resolver is not None:
            try:
                return self._model_locality_resolver(model_preset)
            except Exception:
                return "unknown"
        return resolve_model_locality_from_config(
            self._current_config(),
            model_preset,
            has_verified_metadata=has_verified_metadata,
        )

    def _pending_questions(self, metadata: _RequestMetadata) -> Sequence[Mapping[str, Any]]:
        """Open ``ask_user`` questions, read once per overview or detail request."""
        if metadata.questions is None:
            metadata.questions = self._questions_reader() if self._questions_reader else ()
        return metadata.questions

    async def _read_saved_metadata(
        self, session_key: str
    ) -> tuple[OriginStatus, SavedSourceMetadataLike | None, str | None]:
        """Return ``(origin_status_candidate, saved_meta, error_kind)`` without creating sessions."""
        if self._source_reader is None:
            return "unknown", None, "no_reader"
        try:
            meta = await asyncio.to_thread(
                self._source_reader.read_saved_source_metadata, session_key
            )
        except Exception:
            return "unknown", None, "read_failed"
        if meta is None:
            return "missing", None, None
        return "verified", meta, None

    async def _read_session_header_metadata(
        self, session_key: str
    ) -> Mapping[str, Any] | None:
        if self._metadata_reader is None:
            return None
        try:
            return await asyncio.to_thread(
                self._metadata_reader.read_session_metadata, session_key
            )
        except Exception:
            return None

    async def overview(
        self,
        *,
        limit: int = DEFAULT_OVERVIEW_LIMIT,
        cursor: str | None = None,
        include_archived: bool = False,
    ) -> ProjectsOverviewResponse:
        if isinstance(limit, bool) or limit < 1 or limit > MAX_OVERVIEW_LIMIT:
            raise ValueError(f"limit must be between 1 and {MAX_OVERVIEW_LIMIT}")

        all_projects = await self._store.list_projects(include_archived=include_archived)
        start_index = 0
        if cursor is not None:
            after_id = _decode_cursor(cursor, include_archived=include_archived)
            index = next(
                (idx for idx, proj in enumerate(all_projects) if proj.id == after_id),
                None,
            )
            if index is None:
                raise ValueError("cursor target not found")
            start_index = index + 1

        page_projects = all_projects[start_index : start_index + limit]
        page_ids = {project.id for project in page_projects}
        metadata = _RequestMetadata()
        page: list[ProjectOverviewPayload] = []
        active_run_count = 0
        running_run_count = 0
        needs_attention_count = 0
        top_attention: AttentionItemPayload | None = None
        for project in all_projects:
            if project.id in page_ids:
                payload, _historical = await self._project_payload(
                    project, include_history=False, metadata=metadata
                )
                page.append(payload)
                active_runs = payload.counts.active_runs
                running_runs = _count_running_rows(payload.project_sessions)
                attention = payload.attention_items
            else:
                active_runs, running_runs, attention = await self._project_aggregates(
                    project, metadata=metadata
                )
            active_run_count += active_runs
            running_run_count += running_runs
            needs_attention_count += len(attention)
            for item in attention:
                if top_attention is None or _attention_sort_key(item) < _attention_sort_key(top_attention):
                    top_attention = item

        other, archived, needs = await self._other_chats(metadata)
        active_run_count += sum(
            r.live_activity.state in {"running", "waiting_approval", "stopping"} for r in other
        )
        running_run_count += _count_running_rows(other)
        needs_attention_count += len(needs)
        if needs and (not top_attention or _attention_sort_key(needs[0]) < _attention_sort_key(top_attention)):
            top_attention = needs[0]

        has_more = start_index + len(page) < len(all_projects)
        next_cursor = (
            _encode_cursor(page[-1].id, include_archived=include_archived)
            if has_more and page
            else None
        )

        resolved_proposal_ids, proposals = await self._proposals(page_ids, metadata)
        return ProjectsOverviewResponse(
            observed_at=utc_now().isoformat(),
            freshness=self._freshness,
            has_active_runs=active_run_count > 0,
            active_run_count=active_run_count,
            running_run_count=running_run_count,
            needs_attention_count=needs_attention_count,
            top_attention=top_attention,
            projects=page,
            other_chats=other if not cursor else [],
            archived_other_chats=archived if not cursor else [],
            other_attention=needs if not cursor else [],
            next_cursor=next_cursor,
            total_projects=len(all_projects),
            dispatch_capabilities=self._current_capabilities(),
            resolved_proposal_ids=resolved_proposal_ids,
            work_proposals=proposals,
        )

    async def detail(
        self,
        project_id: str,
        *,
        include_history: bool = False,
    ) -> ProjectDetailResponse | None:
        project = await self._store.get_project(project_id)
        if project is None:
            return None
        activity: list[ProjectActivityPayload] = []
        (
            payload, historical, dispatches, archived_sessions,
        ) = await self._project_detail_parts(
            project, include_history=include_history, metadata=_RequestMetadata(),
            activity=activity if include_history else None,
        )
        artifacts = await SharedArtifactStore(self._store).list_artifacts(
            project_id=project.id,
            include_inactive=True,
        )
        shared_artifacts = [
            SharedArtifactSummaryPayload(
                id=art.id,
                target_assignment_id=art.target_assignment_id,
                label=art.label,
                byte_size=art.byte_size,
                media_type=art.media_type,
                status=art.status,
                created_at=art.created_at.isoformat(),
            )
            for art in artifacts
        ]
        return ProjectDetailResponse(
            observed_at=utc_now().isoformat(),
            freshness=self._freshness,
            project=payload,
            activity=sorted(activity, key=lambda item: (item.created_at, item.id), reverse=True),
            historical_assignments=historical,
            archived_sessions=archived_sessions,
            dispatch_capabilities=self._current_capabilities(),
            active_dispatches=dispatches,
            shared_artifacts=shared_artifacts,
            mutations_enabled=self._mutations_enabled,
        )

    async def _project_payload(
        self,
        project: ProjectRecord,
        *,
        include_history: bool,
        metadata: _RequestMetadata | None = None,
    ) -> tuple[ProjectOverviewPayload, list[SessionAssignmentRowPayload]]:
        payload, historical, _dispatches, _archived = await self._project_detail_parts(
            project, include_history=include_history, metadata=metadata or _RequestMetadata()
        )
        return payload, historical

    async def _project_detail_parts(
        self,
        project: ProjectRecord,
        *,
        include_history: bool,
        metadata: _RequestMetadata,
        activity: list[ProjectActivityPayload] | None = None,
    ) -> tuple[
        ProjectOverviewPayload,
        list[SessionAssignmentRowPayload],
        list[DispatchStatusPayload],
        list[SessionAssignmentRowPayload],
    ]:
        dispatches = [
            DispatchStatusPayload.model_validate(item)
            for item in await self._dispatcher.list_active_dispatches(project.id)
        ] if self._dispatcher else []
        by_assignment: dict[str, list[DispatchStatusPayload]] = {}
        for item in dispatches:
            by_assignment.setdefault(item.assignment_id, []).append(item)
        assignments = await self._store.list_assignments(
            project_id=project.id,
            active_only=not include_history,
        )
        entries = await self._store.list_work_entries(project_id=project.id)

        entries_by_assignment: dict[str, list[WorkEntryRecord]] = {}
        for entry in entries:
            if entry.project_id == project.id and entry.assignment_id is not None:
                entries_by_assignment.setdefault(entry.assignment_id, []).append(entry)

        project_sessions: list[SessionAssignmentRowPayload] = []
        historical_assignments: list[SessionAssignmentRowPayload] = []
        archived_sessions: list[SessionAssignmentRowPayload] = []
        project_attention: list[AttentionItemPayload] = []

        for assignment in assignments:
            if assignment.project_id != project.id:
                continue
            row, row_attention = await self._build_assignment_row(
                project=project,
                assignment=assignment,
                entries=entries_by_assignment.get(assignment.id, ()),
                activity=activity,
                metadata=metadata,
            )
            if self._dispatcher:
                row = row.model_copy(
                    update={
                        "dispatch_capabilities": self._current_capabilities(),
                        "active_dispatches": by_assignment.get(assignment.id, []),
                    }
                )
            waiting = any(
                item.status != "consumed" for item in by_assignment.get(assignment.id, ())
            )
            if assignment.active and assignment.archived_at and not waiting:
                _origin, saved_meta, _header = await self._assignment_metadata(assignment, metadata)
                if self._stays_archived(assignment, row.live_activity, saved_meta, row_attention):
                    archived_sessions.append(row)
                    continue
            if assignment.active:
                project_attention.extend(row_attention)
                project_sessions.append(row)
            elif include_history:
                historical_assignments.append(row)

        sorted_attention = sorted(project_attention, key=_attention_sort_key)
        active_runs = sum(
            1
            for row in project_sessions
            if row.live_activity.state in {"running", "waiting_approval", "stopping"}
        )
        counts = ProjectCountsPayload(
            active_runs=active_runs,
            needs_attention=len(sorted_attention),
        )
        summary = _build_project_summary(
            project,
            project_sessions,
            sorted_attention,
        )

        return (
            ProjectOverviewPayload(
                id=project.id,
                name=project.name,
                purpose=project.purpose,
                primary_workspace=project.resolved_primary_workspace,
                workspace_refs=list(project.workspace_refs),
                archived=project.archived,
                revision=project.revision,
                summary=summary,
                counts=counts,
                attention_items=sorted_attention,
                project_sessions=project_sessions,
            ),
            historical_assignments,
            dispatches,
            archived_sessions,
        )

    async def standalone_sessions(self) -> list[SessionAssignmentRowPayload]:
        rows, _, _ = await self._other_chats(_RequestMetadata())
        return rows

    async def _other_chats(self, metadata: _RequestMetadata) -> tuple[
        list[SessionAssignmentRowPayload], list[SessionAssignmentRowPayload], list[AttentionItemPayload]
    ]:
        assignments, entries = await self._store.standalone_work()
        if not assignments:
            return [], [], []
        sends: dict[str, list[DispatchStatusPayload]] = {}
        if self._dispatcher:
            for item in await self._dispatcher.list_active_dispatches(None):
                dispatch = DispatchStatusPayload.model_validate(item)
                sends.setdefault(dispatch.assignment_id, []).append(dispatch)
        by_chat: dict[str, list[WorkEntryRecord]] = {}
        for entry in entries:
            if entry.assignment_id:
                by_chat.setdefault(entry.assignment_id, []).append(entry)
        rows: list[SessionAssignmentRowPayload] = []
        archived: list[SessionAssignmentRowPayload] = []
        needs: list[AttentionItemPayload] = []
        for assignment in assignments:
            row, attention = await self._build_assignment_row(
                project=None, assignment=assignment,
                entries=by_chat.get(assignment.id, ()), metadata=metadata,
            )
            deliveries = sends.get(assignment.id, [])
            row = row.model_copy(update={
                "active_dispatches": deliveries, "dispatch_capabilities": self._current_capabilities(),
                "can_reconnect": False,
            })
            if assignment.archived_at and all(d.status == "consumed" for d in deliveries):
                _, saved, _ = await self._assignment_metadata(assignment, metadata)
                if self._stays_archived(assignment, row.live_activity, saved, attention):
                    archived.append(row)
                    continue
            rows.append(row)
            needs.extend(attention)
        return rows, archived, sorted(needs, key=_attention_sort_key)

    async def _assignment_metadata(
        self,
        assignment: AssignmentRecord,
        metadata: _RequestMetadata,
    ) -> tuple[OriginStatus, SavedSourceMetadataLike | None, Mapping[str, Any] | None]:
        session_key = assignment.origin.session_key
        if session_key not in metadata.saved:
            metadata.saved[session_key] = await self._read_saved_metadata(session_key)
        status_hint, saved_meta, _error_kind = metadata.saved[session_key]
        if status_hint == "verified" and saved_meta is not None:
            origin_status: OriginStatus = (
                "verified" if assignment.origin.same_origin(saved_meta.state) else "mismatch"
            )
        else:
            origin_status = status_hint
        header = None
        if origin_status == "verified":
            if session_key not in metadata.headers:
                metadata.headers[session_key] = await self._read_session_header_metadata(session_key)
            header = metadata.headers[session_key]
        return origin_status, saved_meta, header

    async def _project_aggregates(
        self, project: ProjectRecord, *, metadata: _RequestMetadata
    ) -> tuple[int, int, list[AttentionItemPayload]]:
        # Exact live/approval origin checks and attention titles still require metadata.
        # Skip progress/evidence, locality, dispatches, readiness and project summaries.
        assignments = await self._store.list_assignments(project_id=project.id, active_only=True)
        attention: list[AttentionItemPayload] = []
        active_runs = 0
        running_runs = 0
        for assignment in assignments:
            if assignment.project_id != project.id or not assignment.active:
                continue
            origin_status, saved_meta, header = await self._assignment_metadata(assignment, metadata)
            live_activity = self._derive_live_activity(
                assignment=assignment, origin_status=origin_status, saved_meta=saved_meta
            )
            active_runs += live_activity.state in {"running", "waiting_approval", "stopping"}
            recovery = bool(
                origin_status == "verified"
                and saved_meta is not None
                and saved_meta.recovery_required
            )
            title, _preset, _verified = _extract_session_title_and_preset(header)
            row_attention, items = self._derive_attention(
                project=project,
                assignment=assignment,
                row_title=title or assignment.role,
                chat_id=webui_chat_id(assignment.origin.session_key),
                origin_status=origin_status,
                saved_meta=saved_meta,
                matching_entries=(),
                questions=self._pending_questions(metadata),
            )
            if _status_is_counted_running(live_activity, row_attention, recovery):
                running_runs += 1
            if not self._stays_archived(assignment, live_activity, saved_meta, items):
                attention.extend(items)
        return active_runs, running_runs, attention

    @staticmethod
    def _stays_archived(
        assignment: AssignmentRecord,
        live_activity: SessionLiveActivityPayload,
        saved_meta: SavedSourceMetadataLike | None,
        attention: Sequence[AttentionItemPayload],
    ) -> bool:
        """An archived session comes back once anything happens after it was archived."""
        archived_at = assignment.archived_at
        if archived_at is None:
            return False
        if live_activity.state in {"running", "waiting_approval", "stopping"}:
            return False
        # Open approvals and questions always need the owner.
        if attention:
            return False
        settled = saved_meta.last_settled_turn if saved_meta is not None else None
        return not (
            settled is not None
            and assignment.origin.same_origin(settled)
            and datetime.fromisoformat(settled.settled_at) > archived_at
        )

    async def _build_assignment_row(
        self,
        *,
        project: ProjectRecord | None,
        assignment: AssignmentRecord,
        entries: Sequence[WorkEntryRecord],
        metadata: _RequestMetadata,
        activity: list[ProjectActivityPayload] | None = None,
    ) -> tuple[SessionAssignmentRowPayload, list[AttentionItemPayload]]:
        session_key = assignment.origin.session_key
        chat_id = webui_chat_id(session_key)

        origin_status, saved_meta, header_snapshot = await self._assignment_metadata(
            assignment, metadata
        )

        header_title: str | None = None
        model_preset: str | None = None
        has_verified_metadata = False
        if origin_status == "verified":
            header_title, model_preset, has_verified_metadata = _extract_session_title_and_preset(
                header_snapshot
            )
        row_title = header_title or assignment.role
        model_locality = self._resolve_locality(
            model_preset,
            origin_status=origin_status,
            has_verified_metadata=has_verified_metadata,
        )

        live_activity = self._derive_live_activity(
            assignment=assignment,
            origin_status=origin_status,
            saved_meta=saved_meta,
        )

        matching_entries = self._filter_matching_entries(assignment, entries)
        if activity is not None:
            for entry in matching_entries:
                report = entry.payload
                summary = report.summary.strip() or report.external_wait
                if summary:
                    activity.append(ProjectActivityPayload(
                        id=entry.id,
                        assignment_id=assignment.id,
                        created_at=entry.created_at.isoformat(),
                        kind="blocker" if report.external_wait else entry.kind,
                        summary=summary,
                        next_action=report.next_action,
                        blocker=report.external_wait if report.external_wait != summary else None,
                    ))
        progress = self._derive_progress(
            project=project,
            assignment=assignment,
            origin_status=origin_status,
            saved_meta=saved_meta,
            live_activity=live_activity,
            matching_entries=matching_entries,
        )
        attention, row_attention_items = self._derive_attention(
            project=project,
            assignment=assignment,
            row_title=row_title,
            chat_id=chat_id,
            origin_status=origin_status,
            saved_meta=saved_meta,
            matching_entries=matching_entries,
            questions=self._pending_questions(metadata),
        )

        can_reconnect = False
        current_live_origin: SourceOriginPayload | None = None
        if (
            assignment.active
            and origin_status == "mismatch"
            and saved_meta is not None
        ):
            live_state = saved_meta.state
            if (
                live_state.store_identity == assignment.origin.store_identity
                and live_state.session_key == assignment.origin.session_key
                and (
                    live_state.generation > assignment.origin.generation
                    or live_state.incarnation != assignment.origin.incarnation
                )
            ):
                can_reconnect = True
                current_live_origin = SourceOriginPayload(
                    store_identity=live_state.store_identity,
                    session_key=live_state.session_key,
                    incarnation=live_state.incarnation,
                    generation=live_state.generation,
                )

        row = SessionAssignmentRowPayload(
            assignment_id=assignment.id,
            project_id=assignment.project_id,
            role=assignment.role,
            session_key=session_key,
            chat_id=chat_id,
            title=row_title,
            origin=SourceOriginPayload(
                store_identity=assignment.origin.store_identity,
                session_key=assignment.origin.session_key,
                incarnation=assignment.origin.incarnation,
                generation=assignment.origin.generation,
            ),
            origin_status=origin_status,
            model_preset=model_preset,
            model_locality=model_locality,
            live_activity=live_activity,
            progress=progress,
            attention=attention,
            assignment_revision=assignment.revision,
            can_reconnect=can_reconnect,
            recovery_required=bool(
                origin_status == "verified"
                and saved_meta is not None
                and saved_meta.recovery_required
            ),
            current_live_origin=current_live_origin,
        )
        return row, row_attention_items

    def _derive_live_activity(
        self,
        *,
        assignment: AssignmentRecord,
        origin_status: OriginStatus,
        saved_meta: SavedSourceMetadataLike | None,
    ) -> SessionLiveActivityPayload:
        if not assignment.active:
            return SessionLiveActivityPayload(state="idle")
        if origin_status != "verified" or saved_meta is None:
            return SessionLiveActivityPayload(state="unknown")
        if saved_meta.recovery_required:
            return SessionLiveActivityPayload(state="unknown")
        if self._run_state_reader is None:
            return SessionLiveActivityPayload(state="unknown")

        try:
            raw_snap = self._run_state_reader.snapshot(assignment.origin.session_key)
        except Exception:
            return SessionLiveActivityPayload(state="unknown")

        if raw_snap is None:
            if saved_meta.has_execution_lease:
                return SessionLiveActivityPayload(state="unknown")
            return SessionLiveActivityPayload(state="idle")

        snap_incarnation = raw_snap.get("source_incarnation")
        if snap_incarnation != assignment.origin.incarnation:
            return SessionLiveActivityPayload(state="unknown")

        raw_state = raw_snap.get("state")
        if raw_state not in {"running", "waiting_approval", "stopping"}:
            return SessionLiveActivityPayload(state="unknown")
        state = cast(LiveActivityState, raw_state)

        raw_direction = raw_snap.get("working_direction")
        direction = (
            raw_direction.strip()
            if isinstance(raw_direction, str) and raw_direction.strip()
            else None
        )
        raw_seq = raw_snap.get("direction_sequence")
        direction_sequence = (
            raw_seq if type(raw_seq) is int and raw_seq >= 0 else None
        )
        raw_run_id = raw_snap.get("run_id")
        run_id = raw_run_id if isinstance(raw_run_id, str) and raw_run_id else None
        raw_turn_id = raw_snap.get("turn_id")
        turn_id = raw_turn_id if isinstance(raw_turn_id, str) and raw_turn_id else None
        raw_started = raw_snap.get("started_at")
        started_at = (
            float(raw_started)
            if isinstance(raw_started, (int, float)) and not isinstance(raw_started, bool)
            else None
        )
        can_stop = bool(raw_snap.get("can_stop", False)) if state != "stopping" else False

        return SessionLiveActivityPayload(
            state=state,
            direction=direction,
            direction_sequence=direction_sequence,
            run_id=run_id,
            turn_id=turn_id,
            started_at=started_at,
            can_stop=can_stop,
        )

    @staticmethod
    def _filter_matching_entries(
        assignment: AssignmentRecord,
        entries: Sequence[WorkEntryRecord],
    ) -> list[WorkEntryRecord]:
        matched: list[WorkEntryRecord] = []
        for entry in entries:
            if entry.project_id != assignment.project_id:
                continue
            if entry.assignment_id != assignment.id:
                continue
            if (
                entry.payload.source_origin is not None
                and not assignment.origin.same_origin(entry.payload.source_origin)
            ):
                continue
            rev = entry.payload.source_revision
            if rev is not None:
                if rev < assignment.started_source_revision:
                    continue
                if (
                    assignment.ended_source_revision is not None
                    and rev > assignment.ended_source_revision
                ):
                    continue
            matched.append(entry)
        return matched

    def _derive_progress(
        self,
        *,
        project: ProjectRecord | None,
        assignment: AssignmentRecord,
        origin_status: OriginStatus,
        saved_meta: SavedSourceMetadataLike | None,
        live_activity: SessionLiveActivityPayload,
        matching_entries: Sequence[WorkEntryRecord],
    ) -> SessionProgressPayload:
        result_entries = [e for e in matching_entries if e.kind == "result"]
        latest_result = result_entries[-1] if result_entries else None

        last_result_summary = (
            latest_result.payload.summary.strip() or None
            if latest_result is not None
            else None
        )
        last_result_at = (
            latest_result.created_at.isoformat() if latest_result is not None else None
        )
        next_action = (
            latest_result.payload.next_action.strip() or None
            if latest_result is not None and latest_result.payload.next_action is not None
            else None
        )
        evidence_status = _evidence_status(
            latest_result, project.workspace_refs if project else ()
        )

        if origin_status != "verified" or saved_meta is None:
            return SessionProgressPayload(
                last_result_summary=last_result_summary,
                last_result_at=last_result_at,
                next_action=next_action,
                settlement_status="unknown",
                last_settled_at=None,
                last_settled_disposition=None,
                evidence_status=evidence_status,
            )

        settled = saved_meta.last_settled_turn
        settled_in_scope = (
            settled is not None
            and assignment.origin.same_origin(settled)
            and settled.source_revision >= assignment.started_source_revision
            and (
                assignment.ended_source_revision is None
                or settled.source_revision <= assignment.ended_source_revision
            )
        )

        last_settled_at = settled.settled_at if settled_in_scope and settled is not None else None
        last_settled_disposition = (
            settled.disposition if settled_in_scope and settled is not None else None
        )

        if saved_meta.recovery_required or (
            assignment.active
            and saved_meta.has_execution_lease
            and live_activity.state == "unknown"
        ):
            settlement_status: SettlementCoverageStatus = "unknown"
        elif not settled_in_scope or settled is None:
            settlement_status = "none"
        elif settled.disposition == "completed":
            # Older worker reports stored the internal session clock ID. Only one
            # such trace may correspond to this exact run in the assignment.
            run_turns = {
                e.payload.source_turn_id for e in result_entries
                if e.payload.source_run_id == settled.run_id and e.payload.covers_turn
            }
            legacy = next(iter(run_turns)) if len(run_turns) == 1 else None
            trace = legacy and re.fullmatch(
                re.escape(assignment.origin.session_key) + r":[0-9]{19}", legacy
            )
            covered = any(
                entry.payload.covers_turn
                and entry.payload.source_origin is not None
                and assignment.origin.same_origin(entry.payload.source_origin)
                and entry.payload.source_run_id == settled.run_id
                and (
                    settled.turn_id is None
                    or entry.payload.source_turn_id == settled.turn_id
                    or (
                        bool(trace)
                        and entry.actor_kind == "worker"
                        and entry.actor_id == assignment.origin.session_key
                        and (entry.operation_id or "").startswith("op_wr_")
                        and entry.payload.source_revision is not None
                        and entry.created_at <= datetime.fromisoformat(settled.settled_at)
                    )
                )
                and (
                    entry.payload.source_revision is None
                    or entry.payload.source_revision <= settled.source_revision
                )
                for entry in result_entries
            )
            settlement_status = "covered" if covered else "unconfirmed"
        elif settled.disposition == "failed":
            settlement_status = "failed"
        elif settled.disposition == "stopped":
            settlement_status = "stopped"
        elif settled.disposition == "interrupted":
            settlement_status = "interrupted"
        else:
            settlement_status = "unknown"

        return SessionProgressPayload(
            last_result_summary=last_result_summary,
            last_result_at=last_result_at,
            next_action=next_action,
            settlement_status=settlement_status,
            last_settled_at=last_settled_at,
            last_settled_disposition=last_settled_disposition,
            evidence_status=evidence_status,
        )

    def _derive_attention(
        self,
        *,
        project: ProjectRecord | None,
        assignment: AssignmentRecord,
        row_title: str,
        chat_id: str | None,
        origin_status: OriginStatus,
        saved_meta: SavedSourceMetadataLike | None,
        matching_entries: Sequence[WorkEntryRecord],
        questions: Sequence[Mapping[str, Any]],
    ) -> tuple[SessionAttentionPayload, list[AttentionItemPayload]]:
        session_key = assignment.origin.session_key
        external_wait: str | None = None
        external_wait_entry: WorkEntryRecord | None = None
        for entry in matching_entries:
            if entry.kind == "result":
                raw_wait = entry.payload.external_wait
                cleaned_wait = raw_wait.strip() or None if isinstance(raw_wait, str) else None
                external_wait = cleaned_wait
                external_wait_entry = entry if cleaned_wait else None
            elif entry.kind == "note" and isinstance(entry.payload.external_wait, str):
                cleaned_wait = entry.payload.external_wait.strip()
                if cleaned_wait:
                    external_wait = cleaned_wait
                    external_wait_entry = entry

        if (
            external_wait is not None
            and external_wait_entry is not None
            and origin_status == "verified"
            and saved_meta is not None
        ):
            if saved_meta.recovery_required:
                external_wait = None
            else:
                settled = saved_meta.last_settled_turn
                entry_rev = external_wait_entry.payload.source_revision
                entry_run_id = external_wait_entry.payload.source_run_id
                if (
                    settled is not None
                    and assignment.origin.same_origin(settled)
                    and settled.disposition in {"interrupted", "failed", "stopped"}
                    and entry_rev is not None
                    and entry_run_id is not None
                    and settled.source_revision > entry_rev
                    and settled.run_id != entry_run_id
                ):
                    external_wait = None

        open_questions: list[AttentionItemPayload] = []
        if assignment.active and origin_status == "verified":
            open_questions = [
                AttentionItemPayload(
                    id=f"question:{pending['request_id']}",
                    kind="question",
                    project_id=assignment.project_id,
                    project_name=project.name if project else "",
                    assignment_id=assignment.id,
                    session_key=session_key,
                    chat_id=chat_id,
                    title=row_title,
                    prompt=" · ".join(q["prompt"] for q in pending["questions"]),
                    created_at=None,
                    approval_target=None,
                )
                for pending in questions
                if pending["session_key"] == session_key
            ]

        pending_approvals: list[ApprovalTargetPayload] = []
        approval_items: list[AttentionItemPayload] = []
        if (
            assignment.active
            and origin_status == "verified"
            and self._approvals_reader is not None
        ):
            try:
                live_approvals: Sequence[PendingApprovalLike] = (
                    self._approvals_reader.pending_approvals_for_key(session_key)
                )
            except Exception:
                live_approvals = ()
            for approval in live_approvals:
                if not self._approval_matches_origin(assignment, approval):
                    continue
                target = ApprovalTargetPayload(
                    approval_id=approval.approval_id,
                    control_session_key=approval.control_session_key,
                    session_key=approval.session_key,
                    session_incarnation=approval.session_incarnation,
                    run_id=approval.run_id,
                    turn_id=approval.turn_id,
                    effect_id=approval.effect_id,
                    generation=approval.generation,
                    kind=approval.kind,
                    tool_name=approval.tool_name,
                    summary=approval.summary,
                    command=approval.command,
                    save_exclusion_command=approval.save_exclusion_command,
                    child_id=approval.child_id,
                )
                pending_approvals.append(target)
                approval_items.append(
                    AttentionItemPayload(
                        id=f"approval:{approval.approval_id}",
                        kind="approval",
                        project_id=assignment.project_id,
                        project_name=project.name if project else "",
                        assignment_id=assignment.id,
                        session_key=session_key,
                        chat_id=chat_id,
                        title=row_title,
                        prompt=approval.summary,
                        created_at=None,
                        approval_target=target,
                    )
                )

        row_attention = SessionAttentionPayload(
            external_wait=external_wait,
            open_questions=open_questions,
            pending_approvals=pending_approvals,
        )
        return row_attention, [*approval_items, *open_questions]

    @staticmethod
    def _approval_matches_origin(
        assignment: AssignmentRecord,
        approval: PendingApprovalLike,
    ) -> bool:
        expected_key = assignment.origin.session_key
        if approval.control_session_key != expected_key and approval.session_key != expected_key:
            return False
        if approval.kind != "delegated_child":
            if approval.session_key != expected_key:
                return False
            if (
                approval.session_incarnation is not None
                and approval.session_incarnation != assignment.origin.incarnation
            ):
                return False
            if (
                approval.generation is not None
                and approval.generation != assignment.origin.generation
            ):
                return False
        elif approval.control_session_key != expected_key:
            return False
        return True


__all__ = [
    "ApprovalTargetPayload",
    "AttentionItemPayload",
    "AttentionKind",
    "DEFAULT_OVERVIEW_LIMIT",
    "EvidenceAvailability",
    "LiveActivityState",
    "MAX_OVERVIEW_LIMIT",
    "ModelLocality",
    "OriginStatus",
    "ProjectCountsPayload",
    "ProjectDetailResponse",
    "ProjectOverviewPayload",
    "ProjectsFreshnessPolicy",
    "ProjectsOverviewResponse",
    "ProjectsReadProjection",
    "SessionAssignmentRowPayload",
    "SessionAttentionPayload",
    "SessionLiveActivityPayload",
    "SessionMetadataReader",
    "SessionProgressPayload",
    "SettlementCoverageStatus",
    "SharedArtifactSummaryPayload",
    "SourceOriginPayload",
    "resolve_model_locality_from_config",
]
