"""Typed contracts shared by the canonical per-turn execution path.

This module intentionally has no imports from the runner, tool registry, or
session manager.  Those modules can depend on these small value/state objects
without creating an import cycle while the legacy execution entrypoints are
being migrated.
"""

from __future__ import annotations

import contextvars
import re
from asyncio import Lock
from collections.abc import Awaitable, Callable, Generator, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias, cast

from kohaku.attachments.models import AttachmentRecord

if TYPE_CHECKING:
    from kohaku.agent.child_backend import ChildTurnRequest
    from kohaku.agent.policy import ToolPolicy, ToolPolicyDecision
    from kohaku.agent.tools.artifact import ArtifactRetrievalReceipt
    from kohaku.agent.tools.base import ToolDenialKind
    from kohaku.agent.tools.filesystem_effect import FilesystemEffectFact
    from kohaku.agent.tools.read_provenance import FilesystemReadReceipt
    from kohaku.agent.tools.registry import CapturedToolBindings
    from kohaku.agent.turn_admission import EffectApprovalAuthority
    from kohaku.bus.events import OutboundMessage
    from kohaku.providers.base import LLMUsage, ToolCallRequest
    from kohaku.security.desktop_permissions import (
        WorkspaceFullAccessReference,
        WorkspaceTaskAccessReference,
    )
    from kohaku.session.artifact_grants import (
        ArtifactGrantSet,
        ArtifactHandoffReceipt,
        CanonicalChildArtifactInput,
    )
    from kohaku.session.artifact_reader import ArtifactReader
    from kohaku.session.execution_owner import ExecutionOwner
    from kohaku.session.input_attempt import InputAttemptAdmission
    from kohaku.session.source_request import SourceTranscript
    from kohaku.session.source_store import SourceState
    from kohaku.session.turn_writer import SourceToolIntentBinding, SourceTurnWriter

__all__ = [
    "ApprovalDecision",
    "ApprovalGrant",
    "Callback",
    "DelegationBudget",
    "DeliveryState",
    "DeliveryTarget",
    "HistoryMode",
    "RunPolicyContext",
    "RunRecord",
    "RunStatus",
    "ScheduledTurnLink",
    "SessionRunRef",
    "ToolOutcome",
    "TraceMode",
    "TurnCallbacks",
    "TurnContext",
    "TurnRequest",
    "TurnResult",
    "TurnSource",
    "sanitize_metadata",
]


class TurnSource(StrEnum):
    """Origin of a turn request."""

    GATEWAY = "gateway"
    DIRECT = "direct"
    SDK = "sdk"
    API = "api"
    CRON = "cron"
    HEARTBEAT = "heartbeat"
    SYSTEM_COMPAT = "system_compat"


class HistoryMode(StrEnum):
    """Whether a turn uses the existing session history or starts clean."""

    SESSION = "session"
    FRESH = "fresh"


class TraceMode(StrEnum):
    """Amount of execution detail retained for a run."""

    NONE = "none"
    SANITIZED = "sanitized"


class RunStatus(StrEnum):
    """Lifecycle and terminal states for one run."""

    RUNNING = "running"
    COMPLETED = "completed"
    APPROVAL_REQUIRED = "approval_required"
    POLICY_BLOCKED = "policy_blocked"
    TOOL_ERROR = "tool_error"
    MAX_ITERATIONS = "max_iterations"
    # The same tool call returned the same result repeatedly. Named separately
    # from MAX_ITERATIONS so a stall is distinguishable from a long task.
    REPEATED_NO_PROGRESS = "repeated_no_progress"
    CANCELLED = "cancelled"
    ERROR = "error"
    COMMAND = "command"


Callback: TypeAlias = Callable[..., Any] | Callable[..., Awaitable[Any]]


@dataclass(frozen=True, slots=True)
class DeliveryTarget:
    """A user-visible destination for a completed turn."""

    channel: str = ""
    chat_id: str | None = None
    to: str | None = None
    # ``recipient`` is an ergonomic alias for SDK callers.  ``to`` remains
    # compatible with the existing channel/cron destination terminology.
    recipient: str | None = None
    thread_id: str | None = None
    message_id: str | None = None

    def __post_init__(self) -> None:
        if self.chat_id is None and self.to is not None:
            object.__setattr__(self, "chat_id", self.to)
        elif self.chat_id is None and self.recipient is not None:
            object.__setattr__(self, "chat_id", self.recipient)
        if self.to is None and self.chat_id is not None:
            object.__setattr__(self, "to", self.chat_id)
        elif self.to is None and self.recipient is not None:
            object.__setattr__(self, "to", self.recipient)
        elif self.recipient is None and self.to is not None:
            object.__setattr__(self, "recipient", self.to)
        if self.recipient is None and self.chat_id is not None:
            object.__setattr__(self, "recipient", self.chat_id)


@dataclass(frozen=True, slots=True)
class ScheduledTurnLink:
    """Reference to the schedule occurrence that initiated a turn."""

    job_id: str | None = None
    job_name: str = ""
    instruction: str = ""
    visible_session_key: str = ""
    additional_destinations: tuple[DeliveryTarget, ...] = ()
    occurrence_id: str | None = None
    scheduled_at: str | datetime | None = None
    # Some schedulers use ``schedule_id`` for the same stable identifier.
    schedule_id: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.scheduled_at, datetime):
            object.__setattr__(self, "scheduled_at", self.scheduled_at.isoformat())
        if not isinstance(cast(object, self.additional_destinations), tuple):
            object.__setattr__(self, "additional_destinations", tuple(self.additional_destinations))
        if self.job_id is None and self.schedule_id is not None:
            object.__setattr__(self, "job_id", self.schedule_id)
        elif self.schedule_id is None and self.job_id is not None:
            object.__setattr__(self, "schedule_id", self.job_id)


@dataclass(frozen=True, slots=True)
class ApprovalGrant:
    """Approval evidence supplied when resuming a previously blocked turn."""

    approved: bool = False
    granted: bool | None = None
    grant_id: str | None = None
    resumed_run_id: str | None = None
    source: str = "none"
    scope: str | None = None
    granted_at: str | None = None
    expires_at: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict[str, Any])

    def __post_init__(self) -> None:
        if self.granted is None:
            object.__setattr__(self, "granted", self.approved)
        else:
            object.__setattr__(self, "approved", self.granted)


@dataclass(frozen=True, slots=True)
class ApprovalDecision:
    """Typed, single-use response to one server-owned approval request."""

    approval_id: str
    decision: str
    session_key: str | None = None
    session_incarnation: str | None = None
    run_id: str | None = None
    turn_id: str | None = None
    effect_id: str | None = None
    generation: int | None = None

    def __post_init__(self) -> None:
        if type(self.approval_id) is not str or not self.approval_id.strip():
            raise ValueError("approval decision requires an approval_id")
        if self.decision not in ("approve", "approve_and_save", "deny"):
            raise ValueError("Approval decision must be approve, approve_and_save, or deny")
        for name in (
            "session_key",
            "session_incarnation",
            "run_id",
            "turn_id",
            "effect_id",
        ):
            value = getattr(self, name)
            if value is not None and (type(value) is not str or not value):
                raise ValueError(f"approval decision {name} is invalid")
        if self.generation is not None and (
            type(self.generation) is not int or self.generation < 0
        ):
            raise ValueError("approval decision generation is invalid")

    @classmethod
    def from_mapping(cls, payload: Any) -> "ApprovalDecision":
        if not isinstance(payload, dict):
            raise ValueError("approval decision must be an object")
        data = cast(dict[str, Any], payload)
        approval_id = data.get("approval_id")
        decision = data.get("decision")
        if not isinstance(approval_id, str) or not isinstance(decision, str):
            raise ValueError("approval decision requires an approval_id and decision")
        return cls(
            approval_id=approval_id,
            decision=decision,
            session_key=cast(str | None, data.get("session_key")),
            session_incarnation=cast(str | None, data.get("session_incarnation")),
            run_id=cast(str | None, data.get("run_id")),
            turn_id=cast(str | None, data.get("turn_id")),
            effect_id=cast(str | None, data.get("effect_id")),
            generation=cast(int | None, data.get("generation")),
        )


@dataclass(frozen=True, slots=True)
class TurnCallbacks:
    """Optional callbacks owned by the caller of a turn."""

    on_progress: Callback | None = None
    on_stream: Callback | None = None
    on_stream_end: Callback | None = None
    on_complete: Callback | None = None
    on_error: Callback | None = None


@dataclass(frozen=True, slots=True, init=False)
class TurnRequest:
    """Immutable input contract for one turn."""

    prompt: str = ""
    content: str = ""
    source: TurnSource = TurnSource.DIRECT
    session_key: str | None = None
    route: DeliveryTarget | None = None
    sender_id: str = "user"
    attachments: tuple[AttachmentRecord, ...] = ()
    _media_paths: tuple[str, ...] = field(default=(), repr=False, compare=False, init=False)
    hooks: tuple[Any, ...] = ()
    history_mode: HistoryMode = HistoryMode.SESSION
    trace_mode: TraceMode = TraceMode.NONE
    delivery_target: DeliveryTarget | None = None
    scheduled_link: ScheduledTurnLink | None = None
    approval_grant: ApprovalGrant | None = None
    approval: ApprovalGrant = field(default_factory=ApprovalGrant)
    approval_decision: ApprovalDecision | None = None
    callbacks: TurnCallbacks = field(default_factory=TurnCallbacks)
    metadata: Mapping[str, Any] = field(default_factory=dict[str, Any])
    run_id: str | None = None
    tool_names: tuple[str, ...] | None = None
    scheduled: ScheduledTurnLink | None = None
    # ``message`` keeps construction convenient for API callers that use the
    # channel-layer name while ``prompt`` remains the canonical field.
    message: str | None = None
    expected_source_state: SourceState | None = None
    cron_model_preset: str | None = None

    def __init__(
        self,
        prompt: str = "",
        content: str = "",
        source: TurnSource | str = TurnSource.DIRECT,
        session_key: str | None = None,
        route: DeliveryTarget | None = None,
        sender_id: str = "user",
        media: tuple[str, ...] | list[str] | None = None,
        attachments: tuple[AttachmentRecord, ...] = (),
        hooks: tuple[Any, ...] = (),
        history_mode: HistoryMode | str = HistoryMode.SESSION,
        trace_mode: TraceMode | str = TraceMode.NONE,
        delivery_target: DeliveryTarget | None = None,
        scheduled_link: ScheduledTurnLink | None = None,
        approval_grant: ApprovalGrant | None = None,
        approval: ApprovalGrant | None = None,
        approval_decision: ApprovalDecision | None = None,
        callbacks: TurnCallbacks | None = None,
        metadata: Mapping[str, Any] | None = None,
        run_id: str | None = None,
        tool_names: tuple[str, ...] | None = None,
        scheduled: ScheduledTurnLink | None = None,
        message: str | None = None,
        expected_source_state: SourceState | None = None,
        *,
        cron_model_preset: str | None = None,
    ) -> None:
        if content and prompt and content != prompt:
            raise ValueError("prompt and content must match when both are supplied")
        canonical_content = content or prompt or message or ""
        if message is not None and canonical_content and canonical_content != message:
            raise ValueError("prompt and message must match when both are supplied")
        object.__setattr__(self, "prompt", canonical_content)
        object.__setattr__(self, "content", canonical_content)
        object.__setattr__(
            self, "source",
            source if isinstance(source, TurnSource) else TurnSource(str(source)),
        )
        object.__setattr__(self, "session_key", session_key)
        if expected_source_state is not None:
            from kohaku.session.source_store import SourceState

            if not isinstance(cast(object, expected_source_state), SourceState):
                raise TypeError("source condition requires a trusted SourceState")
        object.__setattr__(self, "expected_source_state", expected_source_state)
        if cron_model_preset is not None and self.source is not TurnSource.CRON:
            raise ValueError("a cron model preset requires a scheduled turn")
        object.__setattr__(self, "cron_model_preset", cron_model_preset)
        object.__setattr__(self, "route", route)
        object.__setattr__(self, "sender_id", sender_id)
        object.__setattr__(self, "attachments", tuple(attachments))
        media_paths = tuple(str(path) for path in (media or ()) if path)
        if not media_paths:
            media_paths = tuple(
                record.storage_key
                for record in self.attachments
                if record.storage_key
            )
        object.__setattr__(self, "_media_paths", media_paths)
        object.__setattr__(self, "hooks", tuple(hooks))
        object.__setattr__(
            self,
            "history_mode",
            history_mode if isinstance(history_mode, HistoryMode) else HistoryMode(str(history_mode)),
        )
        object.__setattr__(
            self,
            "trace_mode",
            trace_mode if isinstance(trace_mode, TraceMode) else TraceMode(str(trace_mode)),
        )
        object.__setattr__(self, "delivery_target", delivery_target)
        object.__setattr__(self, "scheduled_link", scheduled_link)
        object.__setattr__(self, "approval_grant", approval_grant)
        object.__setattr__(self, "approval", approval or ApprovalGrant())
        object.__setattr__(self, "approval_decision", approval_decision)
        object.__setattr__(self, "callbacks", callbacks or TurnCallbacks())
        object.__setattr__(self, "metadata", metadata or {})
        object.__setattr__(self, "run_id", run_id)
        object.__setattr__(
            self, "tool_names",
            tuple(tool_names) if tool_names is not None else None,
        )
        object.__setattr__(self, "scheduled", scheduled)
        object.__setattr__(self, "message", canonical_content)
        if self._media_paths:
            self._adopt_media()
        object.__setattr__(self, "message", self.content)
        if self.route is None and self.delivery_target is not None:
            object.__setattr__(self, "route", self.delivery_target)
        elif self.delivery_target is None and self.route is not None:
            object.__setattr__(self, "delivery_target", self.route)
        if self.approval_grant is None and self.approval.granted:
            object.__setattr__(self, "approval_grant", self.approval)
        elif self.approval_grant is not None and not self.approval.granted:
            object.__setattr__(self, "approval", self.approval_grant)
        if self.scheduled is None and self.scheduled_link is not None:
            object.__setattr__(self, "scheduled", self.scheduled_link)
        elif self.scheduled_link is None and self.scheduled is not None:
            object.__setattr__(self, "scheduled_link", self.scheduled)

    def _adopt_media(self) -> None:
        from kohaku.attachments.adoption import adopt_media_paths

        result = adopt_media_paths(
            list(self._media_paths),
            source=self.source.value,
            existing=self.attachments,
        )
        if result.records:
            object.__setattr__(self, "attachments", (*self.attachments, *result.records))
        content = self.content
        for original, canonical in result.replacements:
            content = content.replace(original, canonical)
            for marker in (
                "image", "file", "video", "animation", "voice", "audio", "Attachment",
            ):
                content = content.replace(f"[{marker}: {canonical}]", "")
        for path in self._media_paths:
            name = Path(path).name
            for marker in (
                "image", "file", "video", "animation", "voice", "audio", "attachment",
            ):
                content = content.replace(f"[{marker}: {name}]", "")
            content = content.replace(f"[attachment: {name} — saved to {path}]", "")
        if content != self.content:
            object.__setattr__(self, "content", content)
            object.__setattr__(self, "prompt", content)

    @property
    def media(self) -> tuple[str, ...]:
        """Compatibility view of adapter acquisition paths."""
        return self._media_paths

    @property
    def delivery(self) -> DeliveryTarget | None:
        """Alias for the delivery target."""

        return self.delivery_target


@dataclass(slots=True)
class DelegationBudget:
    """Mutable per-run budget for optional foreground delegation calls."""

    max_calls: int = 6
    max_worker_corrections: int = 2
    calls_used: int = 0
    worker_corrections_used: int = 0
    # Canonical names used by the orchestrator contract.  The *_used fields
    # above remain descriptive aliases for callers that track corrections.
    max_worker_calls: int | None = None
    calls: int | None = None
    worker_calls: int | None = None

    def __post_init__(self) -> None:
        if self.max_worker_calls is None:
            self.max_worker_calls = self.max_worker_corrections
        else:
            self.max_worker_corrections = self.max_worker_calls
        if self.calls is None:
            self.calls = self.calls_used
        else:
            self.calls_used = self.calls
        if self.worker_calls is None:
            self.worker_calls = self.worker_corrections_used
        else:
            self.worker_corrections_used = self.worker_calls

    @property
    def calls_remaining(self) -> int:
        return max(0, self.max_calls - self.calls_used)

    @property
    def worker_corrections_remaining(self) -> int:
        return max(0, self.max_worker_corrections - self.worker_corrections_used)

    # Descriptive aliases for integrations that name these limits explicitly.
    @property
    def max_total_calls(self) -> int:
        return self.max_calls

    @property
    def corrections_used(self) -> int:
        return self.worker_corrections_used

    def consume_call(self) -> bool:
        """Consume one role call if budget remains."""

        if self.calls_remaining <= 0:
            return False
        self.calls_used += 1
        self.calls = self.calls_used
        return True

    def consume_worker_correction(self) -> bool:
        """Consume one worker correction allowance if budget remains."""

        if self.worker_corrections_remaining <= 0:
            return False
        self.worker_corrections_used += 1
        self.worker_calls = self.worker_corrections_used
        return True


@dataclass(slots=True)
class RunPolicyContext:
    """Mutable policy inputs and observations for a run."""

    approval_grant: ApprovalGrant | None = None
    workspace: Path | None = None
    approval_granted: bool | None = None
    source: TurnSource | None = None
    context_manager: Any | None = None
    allow_side_effects: bool = True
    allow_external: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)
    # Only typed owner admission installs this volatile capability. Public
    # ApprovalGrant values and saved metadata remain descriptive evidence.
    effect_authority: EffectApprovalAuthority | None = field(
        default=None, init=False, repr=False, compare=False,
    )

    def __post_init__(self) -> None:
        if self.approval_granted is None:
            self.approval_granted = bool(self.approval_grant and self.approval_grant.granted)


@dataclass(slots=True)
class DeliveryState:
    """Mutable delivery bookkeeping for a turn."""

    primary: DeliveryTarget | None = None
    sent_messages: list[OutboundMessage] = field(default_factory=list)
    target: DeliveryTarget | None = None
    delivered: bool = False
    progress_sent: bool = False
    streaming: bool = False
    message_id: str | None = None
    last_error: str | None = None
    message_send_lock: Lock = field(default_factory=Lock, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.primary is None:
            self.primary = self.target
        elif self.target is None:
            self.target = self.primary


@dataclass(slots=True)
class TurnContext:
    """Mutable execution context explicitly passed to context-aware tools."""

    request: TurnRequest | None = None
    run_id: str = ""
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    session_key: str | None = None
    iteration: int = 0
    delegation_budget: DelegationBudget = field(default_factory=DelegationBudget)
    policy: RunPolicyContext = field(default_factory=RunPolicyContext)
    delivery: DeliveryState = field(default_factory=DeliveryState)
    messages: list[dict[str, Any]] = field(default_factory=list)
    sanitized_messages: list[dict[str, Any]] | None = None
    tool_results: list[Any] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    cancelled: bool = False
    explicit_stop_requested: Callable[[], bool] | None = field(default=None, repr=False)
    request_live_approval: Callable[
        [ToolPolicyDecision, ToolCallRequest], Awaitable[EffectApprovalAuthority | None]
    ] | None = field(default=None, repr=False)
    auto_review_approval: Callable[
        [ToolPolicyDecision, ToolCallRequest], Awaitable[EffectApprovalAuthority | None]
    ] | None = field(default=None, repr=False)
    live_effect_approvals: dict[str, EffectApprovalAuthority] = field(default_factory=dict, repr=False)
    request_live_folder_access: Callable[
        [ToolOutcome], Awaitable[dict[str, object]]
    ] | None = field(default=None, repr=False)
    lock_owner: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    execution_owner: ExecutionOwner | None = field(default=None, repr=False)
    source_writer: SourceTurnWriter | None = field(default=None, repr=False)
    artifact_read_allowed: bool = False
    is_user_turn: bool = True
    artifact_reader: ArtifactReader | None = field(default=None, repr=False)
    artifact_grants: ArtifactGrantSet | None = field(default=None, repr=False)
    artifact_handoff_notices: list[str] = field(default_factory=list, repr=False)
    source_history: SourceTranscript | None = field(default=None, repr=False)
    source_input_event_id: str | None = field(default=None, repr=False)
    input_attempt_admission: InputAttemptAdmission | None = field(default=None, repr=False)
    workspace_task_reference: WorkspaceTaskAccessReference | None = field(
        default=None, repr=False,
    )
    workspace_full_reference: WorkspaceFullAccessReference | None = field(
        default=None, repr=False,
    )
    internal_system_instructions: str | None = field(default=None, repr=False)
    internal_system_prompt: str | None = field(default=None, repr=False)
    internal_include_skill_context: bool = True
    internal_tool_policy: ToolPolicy | None = field(default=None, repr=False)
    internal_max_iterations: int | None = field(default=None, repr=False)
    internal_max_continuations: int = field(default=0, repr=False)
    external_child: ChildTurnRequest | None = field(default=None, repr=False)
    managed_webui_origin: bool = False
    persistent_root_session: bool | None = None
    active_tool_bindings: CapturedToolBindings | None = field(default=None, repr=False)
    _active_tool_intent_binding_var: contextvars.ContextVar[
        SourceToolIntentBinding | None
    ] = field(
        default_factory=lambda: contextvars.ContextVar(
            "turn_active_tool_intent_binding",
            default=None,
        ),
        init=False,
        repr=False,
        compare=False,
    )
    request_boundary_validator: Callable[[], bool] | None = field(default=None, repr=False)
    followup_boundary_validator: Callable[[], bool] | None = field(default=None, repr=False)
    followup_request_acknowledged: Callable[[tuple[str, ...]], None] | None = field(
        default=None, repr=False,
    )
    pending_followup_acknowledgments: list[str] = field(default_factory=list, repr=False)
    child_followup_continuation: bool = field(default=False, repr=False)
    forwarded_child_approval_id: str | None = field(default=None, repr=False)
    forwarded_child_id: str | None = field(default=None, repr=False)
    canonical_child_artifact_input: CanonicalChildArtifactInput | None = field(
        default=None, repr=False,
    )

    def __post_init__(self) -> None:
        if self.request is not None:
            if not self.run_id and self.request.run_id:
                self.run_id = self.request.run_id
            if self.session_key is None:
                self.session_key = self.request.session_key
            if self.delivery.target is None:
                self.delivery.target = self.request.delivery_target
            if self.policy.approval_grant is None:
                self.policy.approval_grant = self.request.approval_grant
            if self.policy.source is None:
                self.policy.source = self.request.source
            if self.policy.approval_granted is None:
                self.policy.approval_granted = bool(
                    self.request.approval and self.request.approval.granted
                )

    @property
    def policy_context(self) -> RunPolicyContext:
        """Alias retained for code that spells out the context role."""

        return self.policy

    @property
    def source(self) -> TurnSource | None:
        return self.request.source if self.request is not None else None

    @property
    def active_tool_intent_binding(self) -> SourceToolIntentBinding | None:
        return self._active_tool_intent_binding_var.get()

    @active_tool_intent_binding.setter
    def active_tool_intent_binding(self, value: SourceToolIntentBinding | None) -> None:
        self._active_tool_intent_binding_var.set(value)

    @contextmanager
    def bind_tool_intent(
        self,
        binding: SourceToolIntentBinding | None,
    ) -> Generator[None]:
        token = self._active_tool_intent_binding_var.set(binding)
        try:
            yield
        finally:
            self._active_tool_intent_binding_var.reset(token)


@dataclass(frozen=True, slots=True)
class SessionRunRef:
    """Reference connecting a run record to detailed session messages."""

    session_key: str = ""
    run_id: str = ""

    @property
    def key(self) -> str:
        """Alias for the session key."""

        return self.session_key


_SENSITIVE_METADATA_PARTS = frozenset({
    "api_key",
    "apikey",
    "args",
    "argument",
    "arguments",
    "audio",
    "context",
    "content",
    "credential",
    "credentials",
    "detail",
    "image",
    "media",
    "password",
    "prompt",
    "raw",
    "request",
    "response",
    "reasoning",
    "secret",
    "token",
    "trace",
    "tool_call",
    "tool_calls",
})
_KEY_PART_RE = re.compile(r"[a-z0-9]+")


def _metadata_key_is_safe(key: str) -> bool:
    lowered = key.lower()
    normalized = re.sub(r"[^a-z0-9]+", "_", lowered).strip("_")
    if lowered.startswith("_"):
        return False
    if normalized in _SENSITIVE_METADATA_PARTS:
        return False
    return not any(part in _SENSITIVE_METADATA_PARTS for part in _KEY_PART_RE.findall(lowered))


def _sanitize_metadata_value(value: object, *, depth: int = 0) -> object:
    """Return a bounded JSON-compatible value without sensitive/raw fields."""

    if depth > 4:
        return "[truncated]"
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Mapping):
        result: dict[str, object] = {}
        # Container validation does not promise anything about raw key/value types.
        items = cast(Mapping[object, object], value).items()
        for raw_key, raw_value in list(items)[:64]:
            key = str(raw_key)
            if _metadata_key_is_safe(key):
                result[key] = _sanitize_metadata_value(raw_value, depth=depth + 1)
        return result
    if isinstance(value, (list, tuple, set, frozenset)):
        items = list(cast(Iterable[object], value))[:64]
        return [_sanitize_metadata_value(item, depth=depth + 1) for item in items]
    # Avoid repr() for arbitrary objects: it can contain credentials or raw
    # request details.  A type marker is sufficient for sanitized metadata.
    return f"<{type(value).__name__}>"


def sanitize_metadata(metadata: object) -> dict[str, Any]:
    """Sanitize user/runtime metadata before it is placed in a run record."""

    if not isinstance(metadata, Mapping):
        return {}
    sanitized = _sanitize_metadata_value(cast(Mapping[object, object], metadata))
    # The mapping branch above constructs only string keys and sanitized values.
    return cast(dict[str, Any], sanitized) if isinstance(sanitized, dict) else {}


def _normalize_usage(value: object) -> dict[str, int]:
    if not isinstance(value, Mapping):
        return {}
    items = cast(Mapping[object, object], value).items()
    return {str(key): int(count) for key, count in items if isinstance(count, (int, float))}


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _timestamp_value(value: str | datetime | None) -> str | None:
    if value is None:
        return None
    return value.isoformat() if isinstance(value, datetime) else str(value)


@dataclass(slots=True)
class RunRecord:
    """Sanitized durable summary of one turn execution.

    Detailed prompts, tool arguments, reasoning, media, and raw trace remain
    in the session JSONL file.  A record only points to that detail via
    ``session_ref`` and contains bounded metadata suitable for indexing.
    """

    schema_version: int = 1
    run_id: str = ""
    status: RunStatus = RunStatus.RUNNING
    source: TurnSource = TurnSource.DIRECT
    detail_ref: SessionRunRef | None = None
    visible_session_key: str | None = None
    scheduled_job_id: str | None = None
    resumed_run_id: str | None = None
    tools_used: tuple[str, ...] = ()
    usage: Mapping[str, int] = field(default_factory=dict[str, int])
    error_type: str | None = None
    session_ref: SessionRunRef | None = None
    started_at: str | datetime = field(default_factory=_utc_timestamp)
    updated_at: str | datetime = field(default_factory=_utc_timestamp)
    completed_at: str | datetime | None = None
    stop_reason: str | None = None
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    delivery_target: DeliveryTarget | None = None
    scheduled_link: ScheduledTurnLink | None = None
    # Convenience constructor field; it is folded into ``session_ref`` and
    # never persisted as a duplicate reference.
    session_key: str | None = None

    def __post_init__(self) -> None:
        if not self.run_id:
            if self.detail_ref is not None:
                self.run_id = self.detail_ref.run_id
            else:
                raise ValueError("run record must include a run_id")
        if not isinstance(cast(object, self.status), RunStatus):
            self.status = RunStatus(str(self.status))
        if not isinstance(cast(object, self.source), TurnSource):
            self.source = TurnSource(str(self.source))
        if self.detail_ref is None and self.session_ref is not None:
            self.detail_ref = self.session_ref
        elif self.session_ref is None and self.detail_ref is not None:
            self.session_ref = self.detail_ref
        if isinstance(self.detail_ref, Mapping):
            self.detail_ref = SessionRunRef(
                session_key=str(cast(Mapping[object, object], self.detail_ref).get("session_key", "")),
                run_id=str(cast(Mapping[object, object], self.detail_ref).get("run_id", self.run_id)),
            )
        if isinstance(self.session_ref, Mapping):
            self.session_ref = SessionRunRef(
                session_key=str(cast(Mapping[object, object], self.session_ref).get("session_key", "")),
                run_id=str(cast(Mapping[object, object], self.session_ref).get("run_id", self.run_id)),
            )
        if self.detail_ref is None and self.session_ref is not None:
            self.detail_ref = self.session_ref
        elif self.session_ref is None and self.detail_ref is not None:
            self.session_ref = self.detail_ref
        if self.session_ref is None and self.session_key is not None:
            self.session_ref = SessionRunRef(session_key=self.session_key, run_id=self.run_id)
        elif self.session_ref is not None:
            self.session_key = self.session_ref.session_key
        if self.detail_ref is None and self.session_ref is not None:
            self.detail_ref = self.session_ref
        elif self.session_ref is None and self.detail_ref is not None:
            self.session_ref = self.detail_ref
        if isinstance(self.delivery_target, Mapping):
            self.delivery_target = DeliveryTarget(**dict(cast(Mapping[Any, Any], self.delivery_target)))
        if isinstance(self.scheduled_link, Mapping):
            self.scheduled_link = ScheduledTurnLink(**dict(cast(Mapping[Any, Any], self.scheduled_link)))
        if not isinstance(cast(object, self.tools_used), tuple):
            self.tools_used = tuple(self.tools_used)
        self.usage = _normalize_usage(self.usage)
        if self.scheduled_job_id is None and self.scheduled_link is not None:
            self.scheduled_job_id = self.scheduled_link.job_id
        if self.error_type is None and self.error is not None:
            self.error_type = str(self.error)
        self.metadata = sanitize_metadata(self.metadata)

    @property
    def session(self) -> SessionRunRef | None:
        """Alias for the detail-session reference."""

        return self.session_ref

    @property
    def trace_ref(self) -> SessionRunRef | None:
        """Alias used by trace readers."""

        return self.session_ref

    def to_dict(self) -> dict[str, Any]:
        """Serialize only the intentionally small, sanitized record schema."""

        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "status": self.status.value,
            "source": self.source.value,
            "started_at": _timestamp_value(self.started_at),
            "updated_at": _timestamp_value(self.updated_at),
            "metadata": sanitize_metadata(self.metadata),
            "tools_used": list(self.tools_used),
            "usage": dict(self.usage),
        }
        detail_ref = self.detail_ref or self.session_ref
        if detail_ref is not None:
            payload["detail_ref"] = {
                "session_key": detail_ref.session_key,
                "run_id": detail_ref.run_id,
            }
        if self.visible_session_key is not None:
            payload["visible_session_key"] = self.visible_session_key
        if self.scheduled_job_id is not None:
            payload["scheduled_job_id"] = self.scheduled_job_id
        if self.resumed_run_id is not None:
            payload["resumed_run_id"] = self.resumed_run_id
        if self.completed_at is not None:
            payload["completed_at"] = _timestamp_value(self.completed_at)
        if self.stop_reason is not None:
            payload["stop_reason"] = str(self.stop_reason)
        if self.error_type is not None:
            payload["error_type"] = str(self.error_type)
        if self.delivery_target is not None:
            payload["delivery_target"] = {
                "channel": self.delivery_target.channel,
                "chat_id": self.delivery_target.chat_id,
                "thread_id": self.delivery_target.thread_id,
                "message_id": self.delivery_target.message_id,
            }
        if self.scheduled_link is not None:
            payload["scheduled_link"] = {
                "job_id": self.scheduled_link.job_id,
                "job_name": self.scheduled_link.job_name,
                "visible_session_key": self.scheduled_link.visible_session_key,
                "occurrence_id": self.scheduled_link.occurrence_id,
                "scheduled_at": _timestamp_value(self.scheduled_link.scheduled_at),
            }
        return payload

    as_dict = to_dict

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RunRecord":
        """Load a record while ignoring unknown/non-schema fields."""

        if not isinstance(cast(object, payload), Mapping) or not payload.get("run_id"):
            raise ValueError("run record must include a run_id")
        return cls(
            schema_version=int(payload.get("schema_version", 1)),
            run_id=str(payload["run_id"]),
            status=RunStatus(str(payload.get("status", RunStatus.RUNNING.value))),
            source=TurnSource(str(payload.get("source", TurnSource.DIRECT.value))),
            detail_ref=payload.get("detail_ref", payload.get("session_ref")),
            session_ref=payload.get("session_ref"),
            visible_session_key=payload.get("visible_session_key"),
            scheduled_job_id=payload.get("scheduled_job_id"),
            resumed_run_id=payload.get("resumed_run_id"),
            tools_used=tuple(payload.get("tools_used") or ()),
            usage=_normalize_usage(payload.get("usage")),
            started_at=payload.get("started_at") or _utc_timestamp(),
            updated_at=payload.get("updated_at") or _utc_timestamp(),
            completed_at=payload.get("completed_at"),
            stop_reason=payload.get("stop_reason"),
            error=payload.get("error"),
            error_type=payload.get("error_type", payload.get("error")),
            metadata=sanitize_metadata(payload.get("metadata")),
            delivery_target=payload.get("delivery_target"),
            scheduled_link=payload.get("scheduled_link"),
        )


@dataclass(slots=True)
class TurnResult:
    """Value returned by a canonical turn execution."""

    run_id: str | None = None
    status: RunStatus = RunStatus.COMPLETED
    content: Any = None
    final_content: Any = None
    stop_reason: str | None = None
    error: str | None = None
    usage: Mapping[str, int] = field(default_factory=dict[str, int])
    tools_used: list[str] = field(default_factory=list)
    outbound: Any | None = None
    sent_messages: tuple[Any, ...] = ()
    record: RunRecord | None = None
    policy_metadata: Mapping[str, Any] = field(default_factory=dict[str, Any])
    messages: list[dict[str, Any]] | None = None
    llm_usage: LLMUsage | None = None
    artifact_handoff_receipt: ArtifactHandoffReceipt | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(cast(object, self.status), RunStatus):
            self.status = RunStatus(str(self.status))
        if self.content is None and self.final_content is not None:
            self.content = self.final_content
        elif self.final_content is None and self.content is not None:
            self.final_content = self.content
        if not isinstance(cast(object, self.tools_used), list):
            self.tools_used = list(self.tools_used)
        if self.messages is not None and not isinstance(cast(object, self.messages), list):
            self.messages = list(self.messages)

    def to_dict(self) -> dict[str, Any]:
        """Return the non-trace result fields for lightweight callers."""

        payload: dict[str, Any] = {
            "run_id": self.run_id,
            "status": self.status.value,
            "content": self.content,
            "stop_reason": self.stop_reason,
            "error": self.error,
            "usage": dict(self.usage),
            "tools_used": list(self.tools_used),
            "policy_metadata": sanitize_metadata(self.policy_metadata),
        }
        return {key: value for key, value in payload.items() if value is not None}


@dataclass(frozen=True, slots=True)
class ToolOutcome:
    """Normalized result from a tool execution.

    Legacy registry callers still receive ``content`` directly.  Context-aware
    calls receive this envelope so stop and policy information can travel with
    the result without changing existing tool implementations.
    """

    content: Any = None
    stop_reason: str | None = None
    policy_metadata: Mapping[str, Any] = field(default_factory=dict[str, Any])
    # Immutable references to media produced by this call. These travel with the
    # result event so the WebUI can group assets without parsing tool text.
    media_artifacts: tuple[Mapping[str, Any], ...] = ()
    producer_receipt: FilesystemReadReceipt | None = None
    retrieval_receipt: ArtifactRetrievalReceipt | None = None
    handoff_receipt: ArtifactHandoffReceipt | None = field(default=None, repr=False, compare=False)
    # Private recovery classification.  It is never persisted, serialized, or
    # exposed as policy authority; message text alone cannot set it.
    recovery_kind: ToolDenialKind | None = field(default=None, repr=False, compare=False)
    # None means no trusted evidence; () proves a concrete pre-effect refusal.
    filesystem_effects: tuple[FilesystemEffectFact, ...] | None = field(default=None, repr=False)
    session_artifacts: tuple[Mapping[str, Any], ...] = ()

    @property
    def result(self) -> Any:
        """Alias for callers that call the payload a result."""

        return self.content
