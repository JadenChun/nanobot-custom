"""Typed outbound events carried by :class:`OutboundMessage`.

The message bus still transports :class:`kohaku.bus.events.OutboundMessage`
because channels need chat routing fields. Runtime/UI semantics live on the
message's explicit ``event`` field rather than in reserved metadata flags.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypedDict

from kohaku.bus.events import CommittedUserInput, OutboundMessage
from kohaku.events import AgentEvent
from kohaku.events import ContextCompactionEvent as ContextCompactionEvent
from kohaku.events import RecoveryStateEvent as RecoveryStateEvent
from kohaku.events import RetryStatusEvent as RetryStatusEvent
from kohaku.events import RetryWaitEvent as RetryWaitEvent
from kohaku.providers.base import ContextUsageSnapshot, LLMUsage
from kohaku.session.input_attempt import InputAttemptProof

if TYPE_CHECKING:
    from kohaku.agent.tools.exec_session import ContinuationState, ProcessSnapshot, ProcessState
    from kohaku.harness.backend import PendingExternalApproval
    from kohaku.security.desktop_permissions import WorkspacePermissionProjection
    from kohaku.session.harness_binding import HarnessBindingPayload
    from kohaku.workspace_access_recovery import FolderAccessRequest, WorkspaceScopePayload


RunLifecycleState = Literal["running", "waiting_approval", "stopping"]


class RunState(TypedDict):
    state: RunLifecycleState
    turn_id: str | None
    run_id: str | None
    source_incarnation: str | None
    started_at: float | None
    can_stop: bool
    can_steer: bool
    working_direction: NotRequired[str | None]
    direction_sequence: NotRequired[int]


@dataclass(frozen=True)
class ProgressEvent(AgentEvent):
    content: str = ""
    tool_hint: bool = False
    reasoning: bool = False
    reasoning_delta: bool = False
    reasoning_end: bool = False
    stream_id: str | None = None
    tool_events: list[dict[str, Any]] | None = None
    file_edit_events: list[dict[str, Any]] | None = None


@dataclass(frozen=True)
class FileEditEvent(ProgressEvent):
    """File activity whose snapshot collection requires an interested consumer."""


@dataclass(frozen=True)
class StreamDeltaEvent(AgentEvent):
    content: str = ""
    stream_id: str | None = None


@dataclass(frozen=True)
class StreamEndEvent(AgentEvent):
    content: str = ""
    stream_id: str | None = None
    resuming: bool = False
    merge_next: bool = False
    source_event_id: str | None = None


@dataclass(frozen=True)
class StreamedResponseEvent(AgentEvent):
    pass


@dataclass(frozen=True)
class ContextUsageEvent(AgentEvent):
    context_usage: ContextUsageSnapshot


@dataclass(frozen=True)
class TurnEndEvent(AgentEvent):
    latency_ms: int | None = None
    goal_state: dict[str, Any] | None = None
    usage: LLMUsage | None = None
    round_usages: tuple[LLMUsage, ...] = ()
    context_window_tokens: int | None = None
    outcome: str = "completed"
    failure_kind: str | None = None
    failure_error_kind: str | None = None
    failure_attempts: int | None = None
    failure_message: str | None = None
    context_usage: ContextUsageSnapshot | None = None


@dataclass(frozen=True)
class GoalStatusEvent(AgentEvent):
    status: str
    started_at: float | None = None


@dataclass(frozen=True)
class GoalStateSyncEvent(AgentEvent):
    goal_state: dict[str, Any]


class ProcessPayload(TypedDict):
    process_id: str
    session_key: str
    command: str
    summary: str | None
    cwd: str
    state: ProcessState
    started_at_ms: int
    ended_at_ms: int | None
    exit_code: int | None
    notify_on_exit: bool
    continuation_state: ContinuationState | None
    continuation_reason: str | None
    has_output: bool


def process_payload(snapshot: ProcessSnapshot) -> ProcessPayload:
    return ProcessPayload(
        process_id=snapshot.process_id, session_key=snapshot.session_key,
        command=snapshot.command, summary=snapshot.summary, cwd=snapshot.cwd, state=snapshot.state,
        started_at_ms=snapshot.started_at_ms, ended_at_ms=snapshot.ended_at_ms,
        exit_code=snapshot.exit_code, notify_on_exit=snapshot.notify_on_exit,
        continuation_state=snapshot.continuation_state, continuation_reason=snapshot.continuation_reason,
        has_output=snapshot.has_output,
    )


@dataclass(frozen=True)
class ProcessStateEvent(AgentEvent):
    process: ProcessPayload


@dataclass(frozen=True)
class MessageAdmittedEvent(AgentEvent):
    """The session owner committed one submitted input attempt."""

    turn_id: str | None = None
    attempt_id: str | None = None
    session_key: str | None = None
    session_incarnation: str | None = None
    active_turn_id: str | None = None
    starts_turn: bool = True
    input_attempt_proof: InputAttemptProof | None = None
    input: CommittedUserInput | None = None


@dataclass(frozen=True)
class DelegatedChildEvent(AgentEvent):
    """Typed, durable reference from a parent activity row to one child."""

    parent_session_key: str = ""
    child_session_key: str = ""
    child_id: str = ""
    profile: str = "delegated"
    state: str = ""
    outcome: str | None = None
    runtime_generation: int = 0
    turn_id: str | None = None
    task_label: str = ""
    task_label_truncated: bool = False
    result_summary: str | None = None
    result_summary_truncated: bool = False
    # Totals of the finished run. Absent while live and on older records.
    duration_ms: int | None = None
    step_count: int | None = None
    parent_run_id: str | None = None
    child_run_id: str | None = None
    parent_store_identity: str | None = None
    parent_incarnation: str | None = None
    parent_generation: int = 0
    root_key: str | None = None
    root_store_identity: str | None = None
    root_incarnation: str | None = None
    root_generation: int = 0
    child_store_identity: str | None = None
    child_incarnation: str | None = None
    child_generation: int = 0
    run_sequence: int = 0
    state_sequence: int = 0
    control_epoch: int = 0
    holds_capacity: bool = False
    can_stop: bool = False
    owned_work: bool = False
    pending_approval_id: str | None = None
    blocked_run_id: str | None = None
    result_disposition: str | None = None
    harness: str | None = None
    spawn_call_id: str | None = None
    model: str | None = None
    reasoning_effort: str | None = None


DelegatedChildStreamKind = Literal[
    "delta", "stream_end", "reasoning_delta", "reasoning_end", "progress",
]


@dataclass(frozen=True)
class DelegatedChildStreamEvent(AgentEvent):
    """Live, display-only output of a running child, relayed to its root chat.

    The child's own channel output stays suppressed; this copy lets the root
    chat's read-only child view stream the run. Nothing here is persisted: the
    child's canonical history remains the record.
    """

    child_session_key: str = ""
    child_id: str = ""
    child_run_id: str | None = None
    kind: DelegatedChildStreamKind = "progress"
    content: str = ""
    tool_hint: bool = False
    tool_events: list[dict[str, Any]] | None = None
    file_edit_events: list[dict[str, Any]] | None = None


@dataclass(frozen=True)
class ExternalApprovalEvent(AgentEvent):
    approval_id: str
    approval: PendingExternalApproval | None = None
    child_id: str | None = None


@dataclass(frozen=True)
class SessionUpdatedEvent(AgentEvent):
    scope: str | None = None
    workspace_scope: WorkspaceScopePayload | None = None
    workspace_access_request: FolderAccessRequest | None = None
    workspace_permissions: WorkspacePermissionProjection | None = None
    harness_binding: HarnessBindingPayload | None = None


@dataclass(frozen=True)
class UserInputEvent(AgentEvent):
    """A user-input row projected by an edge adapter."""

    content: str
    created_at_ms: int
    provenance: dict[str, Any]
    input: CommittedUserInput | None = None


@dataclass(frozen=True)
class WebUIAdmissionRejectedEvent(AgentEvent):
    """A previously acknowledged WebUI request lost its turn before injection."""

    detail: str
    reason: str
    turn_id: str | None = None


@dataclass(frozen=True)
class StopTargetEvent(AgentEvent):
    """Transient server-derived original-chat Stop target for current views."""

    stop_target: dict[str, object] | None


@dataclass(frozen=True)
class RunStateEvent(AgentEvent):
    """Transient lifecycle and control identity for one admitted run."""

    run_state: RunState | None


@dataclass(frozen=True)
class RuntimeModelUpdatedEvent(AgentEvent):
    model: str | None
    model_preset: str | None = None


@dataclass(frozen=True)
class TurnModelUpdatedEvent(AgentEvent):
    """The canonical preset and concrete model handling one chat turn."""

    model: str
    model_preset: str | None = None
    context_window_tokens: int | None = None
    fallback: bool = False


def outbound_message_for_event(
    *,
    channel: str,
    chat_id: str,
    event: AgentEvent,
    content: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> OutboundMessage:
    """Build an :class:`OutboundMessage` for a typed event."""

    return OutboundMessage(
        channel=channel,
        chat_id=chat_id,
        content=_event_content(event) if content is None else content,
        event=event,
        metadata=dict(metadata or {}),
    )


def replace_outbound_event(
    msg: OutboundMessage,
    event: AgentEvent,
    *,
    content: str | None = None,
) -> OutboundMessage:
    """Return *msg* with a new event and optional content."""

    return replace(
        msg,
        content=_event_content(event) if content is None else content,
        event=event,
    )


def _event_content(event: AgentEvent) -> str:
    if isinstance(
        event,
        ProgressEvent | RetryWaitEvent | StreamDeltaEvent | StreamEndEvent | UserInputEvent,
    ):
        return event.content
    if isinstance(event, ContextCompactionEvent):
        if event.phase == "started":
            return "Compressing context…"
        if event.phase == "failed":
            return "Unable to compact context."
        if event.phase == "cancelled":
            return "Context compaction cancelled."
        return "Context compacted."
    return ""
