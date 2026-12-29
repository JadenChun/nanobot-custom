"""Encode typed outbound events for the WebUI wire protocol."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, NotRequired, TypeAlias, TypedDict, cast

from kohaku.bus.outbound_events import (
    ContextCompactionEvent,
    ContextUsageEvent,
    DelegatedChildEvent,
    DelegatedChildStreamEvent,
    DelegatedChildStreamKind,
    ExternalApprovalEvent,
    ProcessPayload,
    ProcessStateEvent,
    RecoveryStateEvent,
    RetryStatusEvent,
    RunState,
    RunStateEvent,
    StopTargetEvent,
    TurnEndEvent,
)
from kohaku.events import AgentEvent
from kohaku.providers.base import ContextUsagePayload, ContextUsageSnapshot
from kohaku.session.harness_binding import is_external_harness
from kohaku.webui.metadata import WEBUI_TURN_METADATA_KEY


class _ChatWirePayload(TypedDict):
    chat_id: str
    turn_id: NotRequired[str]


class RecoveryStateWirePayload(_ChatWirePayload):
    event: Literal["recovery_state"]
    status: str
    recovery_id: str
    attempts: int
    reason: NotRequired[str]
    can_continue: NotRequired[bool]


class RetryStatusWirePayload(_ChatWirePayload):
    event: Literal["retry_status"]
    state: str
    attempt: int
    max_attempts: NotRequired[int]
    error_kind: str
    retry_after_s: NotRequired[float]


class TurnEndWirePayload(_ChatWirePayload):
    event: Literal["turn_end"]
    latency_ms: NotRequired[int]
    goal_state: NotRequired[dict[str, Any]]
    usage: NotRequired[dict[str, int]]
    round_usages: NotRequired[list[dict[str, int]]]
    context_window_tokens: NotRequired[int]
    context_usage: NotRequired[ContextUsagePayload]
    outcome: NotRequired[str]
    failure_kind: NotRequired[str]
    failure_error_kind: NotRequired[str]
    failure_attempts: NotRequired[int]
    failure_message: NotRequired[str]


class ContextCompactionWirePayload(_ChatWirePayload):
    event: Literal["context_compaction"]
    compaction_id: str
    phase: Literal["started", "succeeded", "failed", "cancelled"]


class ContextUsageWirePayload(_ChatWirePayload):
    event: Literal["context_usage"]
    context_usage: ContextUsagePayload


class DelegatedChildWirePayload(TypedDict):
    event: Literal["delegated_child"]
    chat_id: str
    parent_session_key: str
    child_session_key: str
    child_id: str
    profile: str
    state: str
    runtime_generation: int
    turn_id: str | None
    task_label: str
    task_label_truncated: bool
    result_summary: str | None
    result_summary_truncated: bool
    outcome: str | None
    parent_run_id: str | None
    child_run_id: str | None
    parent_store_identity: str | None
    parent_incarnation: str | None
    parent_generation: int
    root_key: str | None
    root_store_identity: str | None
    root_incarnation: str | None
    root_generation: int
    child_store_identity: str | None
    child_incarnation: str | None
    child_generation: int
    run_sequence: int
    state_sequence: int
    control_epoch: int
    holds_capacity: bool
    can_stop: bool
    owned_work: bool
    pending_approval_id: str | None
    blocked_run_id: str | None
    result_disposition: str | None
    spawn_call_id: str | None
    duration_ms: NotRequired[int]
    step_count: NotRequired[int]
    harness: NotRequired[str]
    model: NotRequired[str]
    reasoning_effort: NotRequired[str]


class StopTargetWirePayload(TypedDict):
    event: Literal["stop_target"]
    chat_id: str
    stop_target: dict[str, object] | None


class RunStateWirePayload(TypedDict):
    event: Literal["run_state"]
    chat_id: str
    run_state: RunState | None


class ProcessStateWirePayload(TypedDict):
    event: Literal["process_state"]
    chat_id: str
    process: ProcessPayload


class ExternalApprovalPayload(TypedDict):
    session_key: str
    session_incarnation: str
    run_id: str
    generation: int
    effect_id: str
    summary: str
    command: str | None
    save_exclusion_command: str | None


class ExternalApprovalWirePayload(_ChatWirePayload):
    event: Literal["external_approval"]
    approval_id: str
    approval: ExternalApprovalPayload | None
    child_id: NotRequired[str]


def encode_external_approval(chat_id: str, event: ExternalApprovalEvent) -> ExternalApprovalWirePayload:
    pending = event.approval
    approval: ExternalApprovalPayload | None = None
    if pending is not None:
        raw: object = json.loads(pending.arguments_json)
        args = cast(dict[object, object], raw) if isinstance(raw, dict) else {}
        command = args.get("command")
        approval = {
            "session_key": pending.session_key, "session_incarnation": pending.session_incarnation,
            "run_id": pending.run_id, "generation": pending.runtime_generation,
            "effect_id": pending.tool_call_id, "summary": pending.reason,
            "command": command if isinstance(command, str) else None,
            "save_exclusion_command": pending.save_exclusion_command,
        }
    payload: ExternalApprovalWirePayload = {
        "event": "external_approval", "chat_id": chat_id,
        "approval_id": event.approval_id, "approval": approval,
    }
    if event.child_id is not None:
        payload["child_id"] = event.child_id
    return payload


class DelegatedChildStreamWirePayload(TypedDict):
    event: Literal["delegated_child_stream"]
    chat_id: str
    child_session_key: str
    child_id: str
    child_run_id: str | None
    kind: DelegatedChildStreamKind
    text: NotRequired[str]
    tool_hint: NotRequired[bool]
    tool_events: NotRequired[list[dict[str, Any]]]
    file_edit_events: NotRequired[list[dict[str, Any]]]


def encode_delegated_child_stream(
    chat_id: str,
    event: DelegatedChildStreamEvent,
) -> DelegatedChildStreamWirePayload:
    """Project one live child output frame; absent fields carry no meaning."""
    payload: DelegatedChildStreamWirePayload = {
        "event": "delegated_child_stream",
        "chat_id": chat_id,
        "child_session_key": event.child_session_key,
        "child_id": event.child_id,
        "child_run_id": event.child_run_id,
        "kind": event.kind,
    }
    if event.content:
        payload["text"] = event.content
    if event.tool_hint:
        payload["tool_hint"] = True
    if event.tool_events:
        payload["tool_events"] = event.tool_events
    if event.file_edit_events:
        payload["file_edit_events"] = event.file_edit_events
    return payload


WebUIWirePayload: TypeAlias = (
    RetryStatusWirePayload
    | ContextCompactionWirePayload
    | ContextUsageWirePayload
    | RecoveryStateWirePayload
    | TurnEndWirePayload
    | DelegatedChildWirePayload
    | DelegatedChildStreamWirePayload
    | StopTargetWirePayload
    | RunStateWirePayload
    | ProcessStateWirePayload
    | ExternalApprovalWirePayload
)
WebUIWirePersistence: TypeAlias = Literal[
    "transient",
    "turn_activity",
    "turn_complete",
]


def encode_recovery_state(
    chat_id: str,
    event: RecoveryStateEvent,
) -> RecoveryStateWirePayload:
    """Project one transient recovery transition onto its stable wire shape."""
    payload: RecoveryStateWirePayload = {
        "event": "recovery_state",
        "chat_id": chat_id,
        "status": event.status,
        "recovery_id": event.recovery_id,
        "attempts": event.attempts,
    }
    if event.reason:
        payload["reason"] = event.reason
    if event.can_continue is not None:
        payload["can_continue"] = event.can_continue
    return payload


def encode_context_compaction(
    chat_id: str,
    event: ContextCompactionEvent,
) -> ContextCompactionWirePayload:
    """Project one summary-free compaction transition onto its stable wire shape."""
    payload: ContextCompactionWirePayload = {
        "event": "context_compaction",
        "chat_id": chat_id,
        "compaction_id": event.compaction_id,
        "phase": event.phase,
    }
    return payload


DELEGATED_CHILD_RUN_TOTAL_FIELDS = ("duration_ms", "step_count")
DELEGATED_CHILD_RUN_TOTAL_STATES = frozenset({"completed", "failed", "stopped"})


def delegated_child_run_total(value: object) -> int | None:
    """Validate a run total that can be represented exactly in the WebUI."""
    return value if type(value) is int and 0 <= value < 2**53 else None


DELEGATED_CHILD_DISPLAY_TEXT_LIMITS = {"model": 200, "reasoning_effort": 32}


def delegated_child_display_fields(source: Mapping[str, object]) -> dict[str, str]:
    """The child's model and reasoning effort, when known and bounded."""
    return {
        name: value
        for name, limit in DELEGATED_CHILD_DISPLAY_TEXT_LIMITS.items()
        if isinstance(value := source.get(name), str) and 0 < len(value) <= limit
    }


def encode_delegated_child(
    chat_id: str,
    event: DelegatedChildEvent,
) -> DelegatedChildWirePayload:
    """Project one child activity snapshot with explicit nullable facts and counters."""
    payload: DelegatedChildWirePayload = {
        "event": "delegated_child",
        "chat_id": chat_id,
        "parent_session_key": event.parent_session_key,
        "child_session_key": event.child_session_key,
        "child_id": event.child_id,
        "profile": event.profile,
        "state": event.state,
        "runtime_generation": event.runtime_generation,
        "turn_id": event.turn_id,
        "task_label": event.task_label,
        "task_label_truncated": event.task_label_truncated,
        "result_summary": event.result_summary,
        "result_summary_truncated": event.result_summary_truncated,
        "outcome": event.outcome,
        "parent_run_id": event.parent_run_id,
        "child_run_id": event.child_run_id,
        "parent_store_identity": event.parent_store_identity,
        "parent_incarnation": event.parent_incarnation,
        "parent_generation": event.parent_generation,
        "root_key": event.root_key,
        "root_store_identity": event.root_store_identity,
        "root_incarnation": event.root_incarnation,
        "root_generation": event.root_generation,
        "child_store_identity": event.child_store_identity,
        "child_incarnation": event.child_incarnation,
        "child_generation": event.child_generation,
        "run_sequence": event.run_sequence,
        "state_sequence": event.state_sequence,
        "control_epoch": event.control_epoch,
        "holds_capacity": event.holds_capacity,
        "can_stop": event.can_stop,
        "owned_work": event.owned_work,
        "pending_approval_id": event.pending_approval_id,
        "blocked_run_id": event.blocked_run_id,
        "result_disposition": event.result_disposition,
        "spawn_call_id": event.spawn_call_id,
    }
    if event.state in DELEGATED_CHILD_RUN_TOTAL_STATES:
        if (duration_ms := delegated_child_run_total(event.duration_ms)) is not None:
            payload["duration_ms"] = duration_ms
        if (step_count := delegated_child_run_total(event.step_count)) is not None:
            payload["step_count"] = step_count
    if is_external_harness(event.harness) and event.harness is not None:
        payload["harness"] = event.harness
    display = delegated_child_display_fields(
        {"model": event.model, "reasoning_effort": event.reasoning_effort},
    )
    if "model" in display:
        payload["model"] = display["model"]
    if "reasoning_effort" in display:
        payload["reasoning_effort"] = display["reasoning_effort"]
    return payload


def encode_stop_target(chat_id: str, event: StopTargetEvent) -> StopTargetWirePayload:
    """Encode a live Stop target as a transient, allowlisted event."""
    return {
        "event": "stop_target",
        "chat_id": chat_id,
        "stop_target": event.stop_target,
    }


def encode_run_state(chat_id: str, event: RunStateEvent) -> RunStateWirePayload:
    """Encode one transient active-run projection for WebUI control."""
    raw = event.run_state
    if raw is None:
        return {
            "event": "run_state",
            "chat_id": chat_id,
            "run_state": None,
        }
    encoded: RunState = {
        "state": raw["state"],
        "turn_id": raw["turn_id"],
        "run_id": raw["run_id"],
        "source_incarnation": raw["source_incarnation"],
        "started_at": raw["started_at"],
        "can_stop": raw["can_stop"],
        "can_steer": raw["can_steer"],
    }
    if "working_direction" in raw:
        direction = raw["working_direction"]
        if direction is None or direction:
            encoded["working_direction"] = direction
    if "direction_sequence" in raw:
        seq = raw["direction_sequence"]
        if seq >= 0:
            encoded["direction_sequence"] = seq
    return {
        "event": "run_state",
        "chat_id": chat_id,
        "run_state": encoded,
    }


def encode_process_state(chat_id: str, event: ProcessStateEvent) -> ProcessStateWirePayload:
    return {"event": "process_state", "chat_id": chat_id, "process": event.process}


@dataclass(frozen=True)
class NotificationProjection:
    """Allowlisted public payload and its durability policy."""

    payload: WebUIWirePayload
    persistence: WebUIWirePersistence = "transient"
    deliver_offline: bool = False
    attach_turn_metadata: bool = False


def project_notification(
    chat_id: str, event: AgentEvent | None, metadata: Mapping[str, object] | None = None,
) -> NotificationProjection | None:
    """Keep notification serialization and persistence decisions at one boundary."""
    if isinstance(event, ContextCompactionEvent):
        return NotificationProjection(
            encode_context_compaction(chat_id, event),
            persistence="transient" if event.phase == "started" else "turn_activity",
            deliver_offline=True,
            attach_turn_metadata=True,
        )
    if isinstance(event, ContextUsageEvent):
        return NotificationProjection(
            {"event": "context_usage", "chat_id": chat_id,
             "context_usage": event.context_usage.to_dict()},
            persistence="turn_activity",
            deliver_offline=True,
            attach_turn_metadata=True,
        )
    if isinstance(event, RetryStatusEvent):
        return NotificationProjection(encode_retry_status(chat_id, event, metadata))
    if isinstance(event, RecoveryStateEvent):
        return NotificationProjection(
            encode_recovery_state(chat_id, event), deliver_offline=True, attach_turn_metadata=True,
        )
    return None


def encode_retry_status(
    chat_id: str,
    event: RetryStatusEvent,
    metadata: Mapping[str, object] | None = None,
) -> RetryStatusWirePayload:
    """Project one transient retry transition onto its stable wire shape."""
    payload: RetryStatusWirePayload = {
        "event": "retry_status",
        "chat_id": chat_id,
        "state": event.state,
        "attempt": event.attempt,
        "error_kind": event.error_kind,
    }
    turn_id = (metadata or {}).get(WEBUI_TURN_METADATA_KEY)
    if isinstance(turn_id, str) and turn_id:
        payload["turn_id"] = turn_id
    if event.max_attempts is not None:
        payload["max_attempts"] = event.max_attempts
    if event.next_retry_at is not None:
        payload["retry_after_s"] = max(0.0, event.next_retry_at - time.time())
    return payload
def encode_turn_end(
    chat_id: str,
    event: TurnEndEvent,
    metadata: Mapping[str, object] | None = None,
) -> TurnEndWirePayload:
    """Project a completed turn without leaking internal metadata onto the wire."""
    payload: TurnEndWirePayload = {
        "event": "turn_end",
        "chat_id": chat_id,
    }
    turn_id = (metadata or {}).get(WEBUI_TURN_METADATA_KEY)
    if isinstance(turn_id, str) and turn_id:
        payload["turn_id"] = turn_id
    if event.latency_ms is not None:
        payload["latency_ms"] = int(event.latency_ms)
    if event.goal_state is not None:
        payload["goal_state"] = event.goal_state
    if event.usage is not None:
        payload["usage"] = event.usage.to_turn_dict()
    if event.round_usages:
        payload["round_usages"] = [item.to_turn_dict() for item in event.round_usages]
    if event.context_window_tokens is not None:
        payload["context_window_tokens"] = int(event.context_window_tokens)
    if event.context_usage is not None:
        payload["context_usage"] = ContextUsageSnapshot.from_value(event.context_usage).to_dict()
    if event.outcome != "completed":
        payload["outcome"] = event.outcome
    if event.failure_kind is not None:
        payload["failure_kind"] = event.failure_kind
    if event.failure_error_kind is not None:
        payload["failure_error_kind"] = event.failure_error_kind
    if event.failure_attempts is not None:
        payload["failure_attempts"] = int(event.failure_attempts)
    if event.failure_message is not None:
        payload["failure_message"] = event.failure_message
    return payload
