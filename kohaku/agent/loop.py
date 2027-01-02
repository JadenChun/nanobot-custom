"""Agent loop: the core processing engine."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
import time
import uuid
import weakref
from collections.abc import AsyncGenerator, Coroutine, Iterable, Mapping
from contextlib import (
    AbstractAsyncContextManager,
    AbstractContextManager,
    ExitStack,
    asynccontextmanager,
    nullcontext,
    suppress,
)
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Awaitable, Callable, TypeVar, Unpack, cast

from loguru import logger

from kohaku.agent import context as agent_context
from kohaku.agent import model_presets as preset_helpers
from kohaku.agent.approvals import AuthoritativeLiveApproval
from kohaku.agent.automation_turns import (
    ProcessContinuationCancelledError,
    publish_next_deferred_turn,
)
from kohaku.agent.browser_host import close_browser_host
from kohaku.agent.child_backend import ChildApprovalResume, ChildTurnRequest
from kohaku.agent.child_sessions import (
    STOP_SETTLE_TIMEOUT,
    ChildAdmission,
    ChildControlState,
    DelegationTree,
    OriginalChatStopAdmission,
)
from kohaku.agent.context import ContextBuilder, PersistedPromptContextResolver, TranscriptInput
from kohaku.agent.context_governance import SourceCompactionUnavailableError
from kohaku.agent.cron_turns import CronTurnCoordinator
from kohaku.agent.delegation import reset_current_turn_context, set_current_turn_context
from kohaku.agent.direct_execution import DirectExecutionOptions
from kohaku.agent.foreground import build_foreground_dependencies, validate_foreground_dependencies
from kohaku.agent.hook import AgentHook, AgentTurnHookFactory
from kohaku.agent.memory import Consolidator, MemoryStore
from kohaku.agent.model_runtime import ModelRuntimeResolver
from kohaku.agent.policy import (
    CompositeToolPolicy,
    RiskyActionPolicy,
    ToolPolicy,
    ToolPolicyDecision,
)
from kohaku.agent.run_control import (
    ActiveRunHandle,
    ExternalTaskRunControlAdapter,
    RunStateSnapshot,
    RunStopTarget,
    SessionRunController,
    TaskRunControlAdapter,
)
from kohaku.agent.run_direction import RunDirectionOrigin
from kohaku.agent.run_store import RunStore
from kohaku.agent.runner import (
    _MAX_INJECTIONS_PER_TURN,
    AgentRunner,
    AgentRunResult,
    AgentRunSpec,
)
from kohaku.agent.stop_target import (
    MAX_STOP_TARGET_CHILDREN,
    MAX_STOP_TARGET_PENDING_RECORDS,
    MAX_STOP_TARGET_SOURCE_EVENTS,
    StopChildExpectation,
    StopExpectation,
    StopSourceOrigin,
    StopTargetUnavailableError,
    parse_stop_expectation,
    pending_work_digest,
)
from kohaku.agent.subagent import RetiredSubagentAuthority, SubagentManager
from kohaku.agent.tools.computer_use import close_computer_use, end_computer_use_session
from kohaku.agent.tools.context import (
    ForkToolDependencies,
    RequestContext,
    bind_request_context,
    current_request_context,
    request_context,
    reset_request_context,
)
from kohaku.agent.tools.exec_session import ExecCompletionSink, ExecSessionManager
from kohaku.agent.tools.file_state import FileStateStore, bind_file_states, reset_file_states
from kohaku.agent.tools.message import capture_message_deliveries
from kohaku.agent.tools.registry import (
    PolicyToolView,
    ToolRegistry,
)
from kohaku.agent.tools.runtime_control import AgentRuntimeControl
from kohaku.agent.trace import sanitize_trace
from kohaku.agent.turn import (
    ApprovalDecision,
    DeliveryState,
    DeliveryTarget,
    HistoryMode,
    RunPolicyContext,
    RunRecord,
    RunStatus,
    SessionRunRef,
    ToolOutcome,
    TraceMode,
    TurnCallbacks,
    TurnRequest,
    TurnResult,
    TurnSource,
)
from kohaku.agent.turn import TurnContext as RunTurnContext
from kohaku.agent.turn_admission import (
    ApprovalAdmission,
    ApprovalProvenance,
    ApprovalSnapshot,
    EffectApprovalAuthority,
    PendingApproval,
)
from kohaku.agent.turn_delivery import (
    TurnDelivery,
    TurnDeliveryFactory,
)
from kohaku.agent.turn_delivery import TurnRoute as TurnRoute
from kohaku.agent.turn_hooks import AgentTurnHookSpec, build_agent_turn_hook
from kohaku.bus.events import (
    INBOUND_META_RUN_STOP_TARGET,
    INBOUND_META_STOP_CLIENT,
    INBOUND_META_USER_SHELL,
    CommittedUserInput,
    InboundMessage,
    OutboundMessage,
)
from kohaku.bus.outbound_events import (
    DelegatedChildEvent,
    DelegatedChildStreamEvent,
    DelegatedChildStreamKind,
    ExternalApprovalEvent,
    ProgressEvent,
    RunStateEvent,
    SessionUpdatedEvent,
    StopTargetEvent,
    StreamDeltaEvent,
    StreamedResponseEvent,
    StreamEndEvent,
    WebUIAdmissionRejectedEvent,
)
from kohaku.bus.queue import MessageBus
from kohaku.bus.runtime_events import PlanStateChanged
from kohaku.command import CommandContext, CommandRouter, register_builtin_commands
from kohaku.command.builtin import USER_SHELL_COMMAND
from kohaku.command.router import normalize_command_text
from kohaku.config.schema import AgentDefaults, ModelPresetConfig, SuperAgentModelRoutingConfig
from kohaku.context.compiler import PromptCompiler
from kohaku.context.memory_pipeline import (
    MemoryEligibilityChecker,
    MemoryPipeline,
    MemorySearchTool,
)
from kohaku.context.project_docs import discover_project_instructions
from kohaku.context.tool_search import ToolSearchTool
from kohaku.context.tool_surface import ACTIVATED_TOOLS_METADATA, ToolSurface, ToolSurfaceState
from kohaku.context.types import TurnKind
from kohaku.context.workspace_guidance import build_workspace_continuity_block
from kohaku.cron.session_turns import cron_trigger
from kohaku.cron.types import CRON_MODEL_PRESET_UNAVAILABLE, cron_model_preset_unavailable
from kohaku.events import NO_EVENTS, AgentEvent, EventSink
from kohaku.harness.antigravity_acp import AntigravityACPBackend
from kohaku.harness.backend import (
    ExternalApprovalRegistry,
    ExternalApprovalSaveError,
    ExternalToolPolicy,
    HarnessCapabilityError,
)
from kohaku.harness.claude_sdk import ClaudeSDKBackend
from kohaku.harness.direct import run_direct_turn, start_bridge
from kohaku.harness.registry import get_harness_spec, resolve_turn_execution
from kohaku.harness.runner import ExternalHarnessRunner
from kohaku.llm_usage.context import source_from_request
from kohaku.providers.base import LLMProvider, LLMUsage, ToolCallRequest
from kohaku.providers.factory import ProviderSnapshot
from kohaku.providers.openai_responses.reasoning_replay import REASONING_REPLAY_KEY
from kohaku.providers.registry import reasoning_effort_values_for
from kohaku.runtime_context import (
    RUNTIME_CONTEXT_HISTORY_META,
    RUNTIME_CONTEXT_MESSAGE_META,
    RuntimeContextBlock,
    RuntimeContextProvider,
    append_runtime_context,
    detach_runtime_context,
    merge_runtime_history_markers,
    public_history_message,
    resolve_runtime_context,
    routing_runtime_context,
    runtime_context_blocks_from_metadata,
    runtime_history_metadata,
    runtime_metadata_value,
    wrap_runtime_context_lines,
)
from kohaku.security.desktop_permissions import (
    SESSION_PERMISSION_MODE_METADATA_KEY,
    PermissionRetirementReason,
    PermissionSourceBinding,
    WorkspaceFullAccessReference,
    copy_full_permission_message_reference,
    full_permission_from_message,
    persisted_permission_mode_from_metadata,
)
from kohaku.security.network import bind_network_policy_for_cidrs
from kohaku.security.workspace_access import (
    WORKSPACE_SCOPE_METADATA_KEY,
    WorkspaceScopeError,
    WorkspaceScopeResolver,
    bind_workspace_scope,
    build_workspace_scope,
    current_workspace_focus,
    reset_workspace_scope,
)
from kohaku.session import turn_continuation
from kohaku.session.automation_turns import automation_history_overrides
from kohaku.session.execution_owner import ExecutionOwner, acquire_execution
from kohaku.session.goal_state import (
    active_goal_runtime_lines,
    active_plan_runtime_lines,
    explicit_goal_requested,
    plan_state_items,
    runner_wall_llm_timeout_s,
    sustained_goal_active,
    sustained_goal_turn,
)
from kohaku.session.harness_binding import (
    EXTERNAL_LAST_SLOT_KEY,
    EXTERNAL_RESUME_KEY,
    SessionHarnessBinding,
    external_binding,
    is_external_harness,
    read_external_resume,
    updated_external_resume,
)
from kohaku.session.history_visibility import HIDDEN_HISTORY_META
from kohaku.session.input_attempt import (
    INPUT_ATTEMPT_METADATA_KEY,
    InputAttempt,
    InputAttemptAdmission,
    InputAttemptConflictError,
    InputAttemptSource,
    find_input_attempt,
)
from kohaku.session.keys import UNIFIED_SESSION_KEY, remember_last_channel
from kohaku.session.live_folder_access import LiveFolderAccess, LiveFolderSelection
from kohaku.session.manager import SESSION_CACHE_MAX_SIZE, Session, SessionManager
from kohaku.session.model_selection import (
    SESSION_MODEL_PRESET_METADATA_KEY,
    SESSION_REASONING_EFFORT_METADATA_KEY,
    model_preset_from_metadata,
    reasoning_effort_from_metadata,
)
from kohaku.session.pending_followups import (
    ROUTED_STEER_SENDER,
    PendingFollowupRecord,
    PendingFollowupStopError,
    copy_pending_followup_proof,
    mint_pending_followup_id,
    parse_pending_followup_records,
    pending_background_result,
    pending_child_followup,
    pending_followup_id,
    restore_pending_child_followup,
)
from kohaku.session.pending_followups import (
    record_pending_followup as source_pending_followup_record,
)
from kohaku.session.persistence_metadata import SOURCE_PENDING_FOLLOWUPS_METADATA_KEY
from kohaku.session.provider_records import attach_payloads
from kohaku.session.recovery import (
    PENDING_FOLLOWUP_ID_KEY,
    RECOVERY_INBOUND_METADATA_KEY,
    RecoveryAdmission,
    acknowledge_pending_followups,
    record_pending_followup,
    restore_pending_interruption,
    restore_runtime_checkpoint,
)
from kohaku.session.session_messages import session_message_envelope
from kohaku.session.source import validate_execution_links
from kohaku.session.source_projection import RuntimeNode, SourceNode, source_nodes
from kohaku.session.source_request import SourceTranscript
from kohaku.session.source_store import (
    SettledTurnDisposition,
    SourceOriginMismatchError,
    SourceSnapshot,
    SourceState,
)
from kohaku.session.summary import (
    SessionSummary,
    SessionSummaryCheckpoint,
    session_summary_from_metadata,
)
from kohaku.session.turn_writer import SourceInjectionBinding, SourceTurnWriter
from kohaku.session.workspace_access_continuation import (
    WorkspaceAccessContinuationReference,
    WorkspaceAccessContinuationRejectedError,
    copy_workspace_access_continuation,
    workspace_access_continuation,
)
from kohaku.triggers.local_session_turns import local_trigger
from kohaku.triggers.local_turns import LocalTriggerTurnCoordinator
from kohaku.utils.cancellation import task_is_cancelling
from kohaku.utils.document import reference_non_image_attachments
from kohaku.utils.helpers import image_placeholder_text, strip_checkpoint_reasoning_replay
from kohaku.utils.llm_runtime import LLMRuntime
from kohaku.utils.progress_events import output_events
from kohaku.utils.prompt_templates import render_template
from kohaku.utils.runtime import (
    EMPTY_FINAL_RESPONSE_MESSAGE,
)
from kohaku.webui.metadata import (
    WEBSOCKET_TURN_OWNER_METADATA_KEY,
    WEBUI_DISPLAY_ON_COMMIT_KEY,
    WEBUI_DISPLAY_SOURCE_KEY,
    WEBUI_REQUEST_INTENT_METADATA_KEY,
    WEBUI_SYSTEM_COMMAND_TURN_PREFIX,
    WEBUI_TARGET_TURN_METADATA_KEY,
    WEBUI_TURN_METADATA_KEY,
)
from kohaku.webui.session_identity import (
    is_webui_session_key,
    webui_chat_id,
    webui_session_key,
)

if TYPE_CHECKING:
    from kohaku.agent.tools.filesystem import ReadFileTool
    from kohaku.config.schema import (
        ChannelsConfig,
        Config,
        ProviderConfig,
        ToolsConfig,
    )
    from kohaku.cron.service import CronService
    from kohaku.security.desktop_permissions import (
        WorkspaceFullAccessReference,
        WorkspaceTaskAccessReference,
    )
    from kohaku.session.artifact_grants import CanonicalChildArtifactInput
    from kohaku.session.artifact_reader import ArtifactReader
    from kohaku.session.manager import JsonlSessionStore
    from kohaku.session.next_turn_preferences import NextTurnPreferences
    from kohaku.session.routed_queue import OneActionModelBinding
    from kohaku.session.source_store import SourceSnapshot
    from kohaku.session.workspace_focus import WorkspaceFocusOwner
    from kohaku.triggers.local_store import LocalTriggerStore

_T = TypeVar("_T")
_SUBAGENT_TERMINAL_WAIT_SECONDS = 300.0
_BUS_CLEANUP_TIMEOUT_SECONDS = 5.0
@dataclass
class TurnContext:
    msg: InboundMessage
    session_key: str
    turn_id: str
    runtime: LLMRuntime | None
    kind: TurnKind
    delivery: TurnDelivery
    one_action_model_binding: OneActionModelBinding | None = field(default=None, kw_only=True)
    routed_turn: bool = field(default=False, kw_only=True)
    routed_committed: Callable[[], None] | None = field(default=None, kw_only=True)
    original_user_text: str | None = None
    session: Session | None = None

    history: list[dict[str, Any]] = field(default_factory=list)
    transcript_input: TranscriptInput | None = None
    request_context: RequestContext | None = None
    runtime_context_blocks: list[RuntimeContextBlock] = field(default_factory=list)
    attributes: dict[str, Any] = field(default_factory=dict)

    run_context: RunTurnContext | None = None
    run_result: AgentRunResult | None = None
    sent_messages: list[OutboundMessage] = field(default_factory=list)
    final_content: str | None = None
    all_messages: list[dict[str, Any]] = field(default_factory=list)
    stop_reason: str = ""
    failure_error_kind: str | None = None
    streamed_content: bool = False

    input_persisted_early: bool = False
    trace_input_message: dict[str, Any] | None = None
    trace_detail_messages: list[dict[str, Any]] = field(default_factory=list)
    source_metadata_base: dict[str, Any] = field(default_factory=dict)
    save_skip: int = 0

    outbound: OutboundMessage | None = None
    suppress_response: bool = False

    events: EventSink = NO_EVENTS
    streaming: bool = False
    on_runtime_admitted: Callable[[LLMRuntime], Awaitable[None]] | None = None

    pending_queue: asyncio.Queue[InboundMessage] | None = None
    pending_summary: SessionSummary | None = None
    summary_checkpoint: SessionSummaryCheckpoint | None = None

    ephemeral: bool = False
    run_extra_hooks_for_ephemeral: bool = False
    hooks: list[AgentHook] = field(default_factory=list)
    hook_factories: list[AgentTurnHookFactory] = field(default_factory=list)
    turn_scopes: list[AbstractContextManager[Any]] = field(default_factory=list)
    tools: ToolRegistry | None = None
    tool_surface: ToolSurface | None = None

    turn_wall_started_at: float = field(default_factory=time.time)
    visible_run_started_at: float | None = None
    turn_latency_ms: int | None = None
    usage: LLMUsage | None = None

    @property
    def fresh_history(self) -> bool:
        request = self.run_context.request if self.run_context is not None else None
        return request is not None and request.history_mode is HistoryMode.FRESH

    def require_runtime(self) -> LLMRuntime:
        """Return the runtime established by the BUILD stage."""
        if self.runtime is None:
            raise RuntimeError("turn runtime is not initialized; BUILD must run before this stage")
        return self.runtime

    def require_session(self) -> Session:
        """Return the session established by the RESTORE stage."""
        if self.session is None:
            raise RuntimeError("turn session is not initialized; RESTORE must run before this stage")
        return self.session


@dataclass
class _AdmittedTurnIO:
    pending_queue: asyncio.Queue[InboundMessage] | None = None
    delivery: TurnDelivery | None = None
    result: TurnResult | None = None
    delivery_error: str | None = None
    message: InboundMessage | None = None


@dataclass
class _ActivityAdmissionRequest:
    message: InboundMessage | None
    result: asyncio.Future[_ForegroundActivityResult]
    followup_id: str | None = None
    discard_followups: bool = False
    expected_followup_records: tuple[PendingFollowupRecord, ...] | None = None


@dataclass(frozen=True)
class _ForegroundActivityResult:
    callback_error: BaseException | None = None
    followup_pending: bool | None = None
    followup_duplicate: bool = False
    discarded_followup_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _ActiveRootBinding:
    """Private proof joining one live canonical run to its executing task."""

    session_key: str
    task: asyncio.Task[Any]
    run_id: str
    stream_id: str
    source_state: SourceState
    unique_run_id: bool
    model_control: bool = False


@dataclass
class _SourceActivityAdmission:
    queue: asyncio.Queue[_ActivityAdmissionRequest | None]
    task: asyncio.Task[None]
    session_key: str
    source_state: SourceState
    root_task: asyncio.Task[Any]
    run_id: str
    root_queue: asyncio.Queue[InboundMessage] | None = None
    closed: bool = False
    followup_stop_admission: OriginalChatStopAdmission | None = None
    followup_records: dict[str, PendingFollowupRecord] = field(default_factory=dict)
    followup_status: dict[str, str] = field(default_factory=dict)
    followup_submissions: dict[
        str, tuple[PendingFollowupRecord, asyncio.Future[_ForegroundActivityResult]]
    ] = field(default_factory=dict)
    followup_queued: set[str] = field(default_factory=set)

    def bind_root_queue(
        self,
        queue: asyncio.Queue[InboundMessage],
        *,
        root_task: asyncio.Task[Any],
        run_id: str,
        source_state: SourceState,
    ) -> bool:
        """Bind the exact bus queue after the root has established its source owner."""
        if (
            self.root_task is not root_task
            or self.run_id != run_id
            or not self.source_state.same_origin(source_state)
            or self.source_state.session_key != source_state.session_key
        ):
            return False
        if self.root_queue is not None and self.root_queue is not queue:
            return False
        self.root_queue = queue
        return True

    def can_fence_followups(
        self,
        *,
        parent_key: str,
        parent_incarnation: str | None,
        parent_source_state: SourceState | None,
        pending_queue: asyncio.Queue[InboundMessage] | None,
        control_epoch: int,
    ) -> bool:
        """Check the source and queue bindings without installing a Stop fence."""
        current = self.followup_stop_admission
        return (
            not self.closed
            and self.session_key == parent_key
            and self.root_queue is pending_queue
            and parent_source_state is not None
            and self.source_state.same_origin(parent_source_state)
            and self.source_state.incarnation == parent_incarnation
            and (current is None or current.control_epoch < control_epoch)
        )

    async def submit(
        self,
        message: InboundMessage,
        *,
        followup_id: str | None = None,
    ) -> _ForegroundActivityResult:
        """Admit one queued message and wait for its durable side effect."""

        if self.closed:
            raise RuntimeError("Source activity admission is closed")
        record: PendingFollowupRecord | None = None
        if followup_id is not None:
            record = source_pending_followup_record(message)
            if record.identifier != followup_id:
                raise RuntimeError("Source follow-up identity changed before submission")
            known = self.followup_records.get(followup_id)
            if known is not None:
                if known != record:
                    raise RuntimeError("Conflicting pending follow-up retry")
                existing = self.followup_submissions.get(followup_id)
                if existing is not None and not existing[1].done():
                    outcome = await asyncio.shield(existing[1])
                    return dataclasses.replace(outcome, followup_duplicate=True)
                pending = self.followup_status.get(followup_id) == "queued"
                return _ForegroundActivityResult(
                    followup_pending=pending,
                    followup_duplicate=True,
                )
        if followup_id is not None and self.followup_stop_admission is not None:
            return _ForegroundActivityResult(followup_pending=False)
        result = asyncio.get_running_loop().create_future()
        if followup_id is not None and record is not None:
            self.followup_records[followup_id] = record
            self.followup_submissions[followup_id] = (record, result)
        self.queue.put_nowait(_ActivityAdmissionRequest(
            message=message,
            result=result,
            followup_id=followup_id,
        ))
        try:
            return await asyncio.shield(result)
        except asyncio.CancelledError:
            # The worker establishes the marker before resolving this result.
            # Do not let bus cleanup republish against an unfinished proof.
            while not result.done():
                try:
                    await asyncio.shield(result)
                except asyncio.CancelledError:
                    pass
            raise

    def mark_followup_consumed(self, followup_id: str) -> None:
        """Record durable source input without claiming model application."""
        if followup_id in self.followup_records:
            self.followup_status[followup_id] = "recorded"

    def acknowledge_followup_request(self, identifiers: tuple[str, ...]) -> None:
        """Mark only inputs included in a successful model request as applied."""
        for identifier in identifiers:
            if identifier in self.followup_records:
                self.followup_status[identifier] = "applied"

    def mark_followup_enqueued(self, followup_id: str) -> None:
        """Record one queue insertion for this owner and follow-up identity."""
        self.followup_queued.add(followup_id)

    async def discard_pending_followups(
        self,
        stop_admission: OriginalChatStopAdmission | None = None,
        *,
        expected_records: tuple[PendingFollowupRecord, ...] | None = None,
    ) -> tuple[str, ...]:
        """Fence stop disposition through the existing owner-registered worker."""
        if self.closed:
            raise RuntimeError("Source activity admission is closed")
        if stop_admission is not None and not self.fence_followups(stop_admission):
            raise RuntimeError("Stop does not match the active source follow-up owner")
        result = asyncio.get_running_loop().create_future()
        self.queue.put_nowait(_ActivityAdmissionRequest(
            message=None,
            result=result,
            discard_followups=True,
            expected_followup_records=expected_records,
        ))
        outcome = await asyncio.shield(result)
        if outcome.callback_error is not None:
            raise outcome.callback_error
        return outcome.discarded_followup_ids

    def fence_followups(self, stop_admission: OriginalChatStopAdmission) -> bool:
        """Reject new follow-ups for the exact source lifetime and Stop epoch."""
        if (
            stop_admission.parent_key != self.session_key
            or stop_admission.pending_queue is not self.root_queue
            or stop_admission.parent_source_state is None
            or not self.source_state.same_origin(stop_admission.parent_source_state)
            or self.source_state.incarnation != stop_admission.parent_incarnation
        ):
            return False
        current = self.followup_stop_admission
        if current is not None and current.control_epoch > stop_admission.control_epoch:
            return False
        self.followup_stop_admission = stop_admission
        return True

    def release_followup_fence(self, stop_admission: OriginalChatStopAdmission) -> None:
        """Release only the fence installed by this rejected Stop admission."""
        if self.followup_stop_admission is stop_admission:
            self.followup_stop_admission = None

    async def close(self) -> None:
        """Drain admitted work and stop the owner-registered worker."""

        if self.closed:
            return
        self.closed = True
        self.queue.put_nowait(None)
        interrupted = False
        while not self.task.done():
            try:
                await asyncio.shield(self.task)
            except asyncio.CancelledError:
                interrupted = True
        self.task.result()
        if interrupted:
            raise asyncio.CancelledError


class _SourceSessionRecoveryRequiredError(RuntimeError):
    """The saved session needs recovery before it can accept another turn."""

    def __init__(self) -> None:
        super().__init__("Source session requires recovery before execution")


@dataclass(frozen=True)
class _TurnExecutionOptions:
    """Trusted adapter options; never reconstructed from inbound metadata."""

    ephemeral: bool = False
    run_extra_hooks_for_ephemeral: bool = False
    hook_factories: tuple[AgentTurnHookFactory, ...] = ()
    runtime: LLMRuntime | None = None
    on_runtime_admitted: Callable[[LLMRuntime], Awaitable[None]] | None = None
    attributes: Mapping[str, Any] = field(default_factory=dict[str, object])
    raise_errors: bool = False
    on_admission_end: Callable[[str], Awaitable[None]] | None = None
    admission_scope: Callable[[str], AbstractAsyncContextManager[_AdmittedTurnIO]] | None = None
    inbound: InboundMessage | None = None
    approval_provenance: ApprovalProvenance | None = None
    pending_followup_record: PendingFollowupRecord | None = None
    pending_followup_records: tuple[PendingFollowupRecord, ...] = ()
    pending_followup_records_to_admit: tuple[PendingFollowupRecord, ...] = ()
    pending_followup_records_to_discard: tuple[PendingFollowupRecord, ...] = ()
    request_boundary_validator: Callable[[], bool] | None = field(default=None, repr=False)
    followup_boundary_validator: Callable[[], bool] | None = field(default=None, repr=False)
    followup_request_acknowledged: Callable[[tuple[str, ...]], None] | None = field(
        default=None, repr=False,
    )
    silent_output: bool = False
    suppress_channel_output: bool = False
    persist_approval_request: bool = True
    approval_target: DeliveryTarget | None = None
    internal_system_instructions: str | None = None
    internal_system_prompt: str | None = None
    internal_include_skill_context: bool = True
    internal_tool_policy: ToolPolicy | None = None
    internal_max_iterations: int | None = None
    internal_max_continuations: int = 0
    external_child: ChildTurnRequest | None = None
    managed_webui_origin: bool = False
    persistent_root_session: bool | None = None
    # Display-only copy of a suppressed turn's live output (delegated children).
    live_events: EventSink | None = field(default=None, repr=False)
    approval_authority_check: Callable[[RunTurnContext], bool] | None = field(
        default=None, repr=False,
    )
    on_approval_consumed: Callable[[RunTurnContext, str], Awaitable[bool]] | None = field(
        default=None, repr=False,
    )
    preserve_workspace_task_reference_on_approval: bool = False
    workspace_access_continuation: WorkspaceAccessContinuationReference | None = field(
        default=None, repr=False,
    )
    workspace_task_reference: WorkspaceTaskAccessReference | None = field(
        default=None, repr=False,
    )
    workspace_full_reference: WorkspaceFullAccessReference | None = field(
        default=None, repr=False,
    )
    delegated_full_root_key: str | None = None
    canonical_child_artifact_input: CanonicalChildArtifactInput | None = field(
        default=None, repr=False,
    )


@dataclass(eq=False)
class _CompactDispatchSettlement:
    """One trusted enqueue's detached message and exclusive completion owner."""

    message: InboundMessage
    key: str
    claimed: bool = False
    completion: asyncio.Task[None] | None = None


def _build_cross_backend_handoff(
    source_history: Any,
    current_message: str,
    *,
    max_chars: int = 16000,
) -> str:
    """Compile recent canonical turns for a fresh external harness turn."""
    if source_history is None or not hasattr(source_history, "messages"):
        return current_message
    raw_messages = source_history.messages()
    if not isinstance(raw_messages, list):
        return current_message
    turns: list[str] = []
    for raw in cast(list[object], raw_messages):
        if not isinstance(raw, dict):
            continue
        msg = cast(dict[object, object], raw)
        role = msg.get("role")
        if role not in ("user", "assistant"):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            text = content.strip()
        elif isinstance(content, list):
            parts: list[str] = []
            for block in cast(list[object], content):
                if isinstance(block, dict):
                    b_text = cast(dict[object, object], block).get("text")
                    if isinstance(b_text, str):
                        parts.append(b_text)
            text = "\n".join(parts).strip()
        else:
            continue
        if not text:
            continue
        label = "User" if role == "user" else "Assistant"
        turns.append(f"{label}: {text}")
    if turns and current_message.strip() and turns[-1] == f"User: {current_message.strip()}":
        turns.pop()
    if not turns:
        return current_message
    selected: list[str] = []
    used = 0
    for entry in reversed(turns):
        size = len(entry) + 2
        if selected and used + size > max_chars:
            break
        selected.append(entry[:max_chars] if not selected and len(entry) > max_chars else entry)
        used += size
    selected.reverse()
    context_block = "\n\n".join(selected)
    return f"## Prior conversation context\n\n{context_block}\n\n## Current request\n\n{current_message}"


def _build_cross_backend_delta_handoff(
    source_history: Any,
    *,
    since_event_id: str,
    current_message: str,
    max_chars: int = 12000,
) -> str | None:
    """Compile only canonical turns added since ``since_event_id`` for slot resume.

    Returns ``None`` when ``since_event_id`` is no longer present in ``source_history``
    so callers fall back cleanly to a fresh session with full handoff.
    """
    nodes = getattr(source_history, "nodes", None)
    if not isinstance(nodes, tuple):
        return None
    node_list = cast(tuple[object, ...], nodes)
    anchor_index: int | None = None
    for idx, node in enumerate(node_list):
        if getattr(node, "event_id", None) == since_event_id:
            anchor_index = idx
    if anchor_index is None:
        return None
    turns: list[str] = []
    for node in node_list[anchor_index + 1 :]:
        raw = getattr(node, "message", None)
        if not isinstance(raw, dict):
            continue
        cleaned = public_history_message(cast(dict[str, Any], raw))
        msg = cast(dict[object, object], cleaned)
        role = msg.get("role")
        if role not in ("user", "assistant"):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            text = content.strip()
        elif isinstance(content, list):
            parts: list[str] = []
            for block in cast(list[object], content):
                if isinstance(block, dict):
                    b_text = cast(dict[object, object], block).get("text")
                    if isinstance(b_text, str):
                        parts.append(b_text)
            text = "\n".join(parts).strip()
        else:
            continue
        if not text:
            continue
        label = "User" if role == "user" else "Assistant"
        turns.append(f"{label}: {text}")
    if turns and current_message.strip() and turns[-1] == f"User: {current_message.strip()}":
        turns.pop()
    if not turns:
        return current_message
    selected: list[str] = []
    used = 0
    for entry in reversed(turns):
        size = len(entry) + 2
        if selected and used + size > max_chars:
            break
        selected.append(entry[:max_chars] if not selected and len(entry) > max_chars else entry)
        used += size
    selected.reverse()
    context_block = "\n\n".join(selected)
    return (
        "## Intervening conversation context (since last turn in this harness)\n\n"
        f"{context_block}\n\n## Current request\n\n{current_message}"
    )


def _last_history_event_id(source_history: Any) -> str | None:
    nodes = getattr(source_history, "nodes", None)
    if not isinstance(nodes, tuple):
        return None
    for node in reversed(cast(tuple[object, ...], nodes)):
        event_id = getattr(node, "event_id", None)
        if isinstance(event_id, str) and event_id:
            return event_id
    return None


def _last_snapshot_event_id(events: object) -> str | None:
    if not isinstance(events, (list, tuple)):
        return None
    for raw in reversed(cast(list[object] | tuple[object, ...], events)):
        if isinstance(raw, Mapping):
            event_id = cast(Mapping[object, object], raw).get("_event_id")
            if isinstance(event_id, str) and event_id:
                return event_id
    return None


class AgentLoop:
    """
    The agent loop is the core processing engine.

    It:
    1. Receives messages from the bus
    2. Builds context with history, memory, skills
    3. Calls the LLM
    4. Executes tool calls
    5. Sends responses back
    """

    # Class-level defaults keep loops built without ``__init__`` (tests, partial
    # fixtures) on the ordinary chat path.
    #
    # ``projects_observation_enabled`` gates the SuperAgent Projects observation
    # surface: run state for non-steerable roots, per-run note/plan direction
    # tracking and the direction fields on run snapshots, the unregistered
    # model-picker run, and durable settled-turn summaries.  The gateway enables
    # it only when ``superagent.enabled`` is configured; with it off, published
    # run lifecycle events match the pre-SuperAgent runtime exactly.
    projects_observation_enabled: bool = False
    on_turn_settled: Callable[[str, str | None, bool], None] | None = None
    on_followups_consumed: Callable[[str, tuple[str, ...]], None] | None = None
    _memory_eligibility_checker: MemoryEligibilityChecker | None = None
    _plan_state_unsubscribe: Callable[[], None] | None = None

    @property
    def tool_names(self) -> list[str]:
        return self.tools.tool_names

    @property
    def provider(self) -> LLMProvider:
        """Provider selected for future turn admissions."""
        return self.runtime_resolver.runtime.provider

    @property
    def model(self) -> str:
        """Model selected for future turn admissions."""
        return self.runtime_resolver.runtime.model

    @property
    def context_window_tokens(self) -> int:
        """Context limit selected for future turn admissions."""
        return self.runtime_resolver.runtime.context_window_tokens

    @property
    def model_presets(self) -> Mapping[str, ModelPresetConfig]:
        """Configured model presets exposed for selection and display."""
        return self.runtime_resolver.model_presets

    @property
    def model_preset(self) -> str | None:
        return self.runtime_resolver.model_preset

    @model_preset.setter
    def model_preset(self, name: str | None) -> None:
        self.set_model_preset(name)

    def llm_runtime(self) -> LLMRuntime:
        """Resolve the immutable default used to admit the next turn."""
        previous = self.runtime_resolver.runtime
        runtime = self.runtime_resolver.admit()
        if (
            runtime.model != previous.model
            or runtime.model_preset != previous.model_preset
            or runtime.snapshot_signature != previous.snapshot_signature
        ):
            self._publish_runtime_selection(runtime)
        return runtime

    def dream_runtime(self) -> LLMRuntime | None:
        """Resolve the optional preset used for Dream without changing defaults."""
        if not self.dream_model_preset:
            return None
        return self.runtime_resolver.resolve_preset(self.dream_model_preset)

    _RUNTIME_CHECKPOINT_KEY = "runtime_checkpoint"
    _PENDING_USER_TURN_KEY = "pending_user_turn"

    def __init__(
        self,
        bus: MessageBus,
        provider: LLMProvider,
        workspace: Path,
        model: str | None = None,
        max_iterations: int | None = None,
        max_concurrent_subagents: int | None = None,
        context_window_tokens: int | None = None,
        max_tool_result_chars: int | None = None,
        provider_retry_mode: str = "standard",
        tool_hint_max_length: int | None = None,
        cron_service: CronService | None = None,
        restrict_to_workspace: bool = False,
        session_manager: SessionManager | None = None,
        sessions_root: Path | None = None,
        tool_registry: ToolRegistry | None = None,
        channels_config: ChannelsConfig | None = None,
        timezone: str | None = None,
        hooks: list[AgentHook] | None = None,
        hook_factories: list[AgentTurnHookFactory] | None = None,
        unified_session: bool = False,
        disabled_skills: list[str] | None = None,
        tools_config: ToolsConfig | None = None,
        image_generation_provider_config: ProviderConfig | None = None,
        image_generation_provider_configs: dict[str, ProviderConfig] | None = None,
        provider_snapshot_loader: Callable[..., ProviderSnapshot] | None = None,
        provider_signature: tuple[object, ...] | None = None,
        model_presets: dict[str, ModelPresetConfig] | None = None,
        preset_catalog_loader: preset_helpers.PresetCatalogLoader | None = None,
        model_preset: str | None = None,
        model_routing: SuperAgentModelRoutingConfig | None = None,
        dream_model_preset: str | None = None,
        preset_snapshot_loader: preset_helpers.PresetSnapshotLoader | None = None,
        turn_delivery_factory: TurnDeliveryFactory | None = None,
        runtime_model_publisher: Callable[[str, str | None], None] | None = None,
        restart_mode: str = "auto",
        local_trigger_store: LocalTriggerStore | None = None,
        source_compaction_idle_timeout_seconds: float = 45.0,
        source_compaction_overall_timeout_seconds: float = 120.0,
        source_compaction_pressure_trigger_ratio: float = 0.80,
        source_compaction_target_ratio: float = 0.50,
        source_compaction_summary_generation_tokens: int | None = None,
        source_compaction_max_append_segments: int = 3,
        compaction_model: str | None = None,
        memory_phase2_threshold: int = 5,
        max_rollout_summaries: int = 200,
        recovery_admission: RecoveryAdmission | None = None,
        fork_dependencies: ForkToolDependencies | None = None,
        _owns_fork_dependencies: bool = False,
        artifact_reader_factory: Callable[
            [SourceTurnWriter, bool, ReadFileTool], ArtifactReader | None
        ] | None = None,
        media_root: Path | None = None,
        config_path: Path | None = None,
        exec_session_manager: ExecSessionManager | None = None,
        memory_eligibility_checker: MemoryEligibilityChecker | None = None,
    ):
        from kohaku.config.paths import get_default_sessions_root

        canonical_workspace = Path(workspace).expanduser().resolve(strict=False)
        effective_root = (Path(sessions_root).expanduser().resolve(strict=False)
                          if sessions_root is not None else get_default_sessions_root())
        if session_manager is not None:
            if session_manager.workspace != canonical_workspace:
                raise ValueError("session manager workspace must match agent workspace")
            if sessions_root is not None and session_manager.sessions_root != effective_root:
                raise ValueError("session manager sessions root must match explicit root")
            effective_root = session_manager.sessions_root
        from kohaku.config.schema import ToolsConfig

        _tc = tools_config or ToolsConfig()
        defaults = AgentDefaults()
        self.bus = bus
        self._recovery_admission = recovery_admission
        if turn_delivery_factory is not None:
            if turn_delivery_factory.bus is not bus:
                raise ValueError("turn delivery factory must use the agent message bus")
            self.turn_delivery_factory = turn_delivery_factory
        else:
            self.turn_delivery_factory = TurnDeliveryFactory(bus)
        self.runtime_event_publisher = self.turn_delivery_factory.runtime_event_publisher
        self.channels_config = channels_config
        self.restart_mode = restart_mode
        self._runtime_model_publisher = runtime_model_publisher
        self.workspace = workspace
        initial_model = model or provider.get_default_model()
        self.max_iterations = (
            max_iterations if max_iterations is not None else defaults.max_tool_iterations
        )
        initial_context_window = (
            context_window_tokens
            if context_window_tokens is not None
            else defaults.context_window_tokens
        )
        configured_presets = model_presets or {}
        self.runtime_resolver = ModelRuntimeResolver(
            LLMRuntime.capture(
                provider,
                initial_model,
                context_window_tokens=initial_context_window,
                snapshot_signature=provider_signature,
            ),
            model_presets=configured_presets,
            preset_catalog_loader=preset_catalog_loader,
            configured_default_preset=model_preset,
            provider_snapshot_loader=provider_snapshot_loader,
            preset_snapshot_loader=preset_snapshot_loader,
        )
        self.dream_model_preset = dream_model_preset
        self.max_tool_result_chars = (
            max_tool_result_chars
            if max_tool_result_chars is not None
            else defaults.max_tool_result_chars
        )
        self.provider_retry_mode = provider_retry_mode
        self.tool_hint_max_length = (
            tool_hint_max_length if tool_hint_max_length is not None
            else defaults.tool_hint_max_length
        )
        self.tools_config = _tc
        self.web_config = _tc.web
        self.exec_config = _tc.exec
        self._image_generation_provider_configs = dict(image_generation_provider_configs or {})
        if (
            image_generation_provider_config is not None
            and "openrouter" not in self._image_generation_provider_configs
        ):
            self._image_generation_provider_configs["openrouter"] = image_generation_provider_config
        self.cron_service = cron_service
        self.local_trigger_store = local_trigger_store
        self.restrict_to_workspace = restrict_to_workspace
        self._start_time = time.time()
        self._extra_hooks: list[AgentHook] = hooks or []
        self._hook_factories: list[AgentTurnHookFactory] = hook_factories or []
        self._project_root_resolver: Callable[[RequestContext, Path], Awaitable[Path | None]] | None = None

        if fork_dependencies is None:
            fork_dependencies = build_foreground_dependencies(
                workspace=workspace, runtime=self.runtime_resolver.runtime,
                tools_config=_tc, restrict_to_workspace=restrict_to_workspace,
                sessions_root=effective_root,
                disabled_skills=disabled_skills,
                refresh_web_fetch_config=provider_snapshot_loader is not None)
            _owns_fork_dependencies = True
        validate_foreground_dependencies(fork_dependencies, workspace=workspace,
                                         restrict_to_workspace=restrict_to_workspace)
        self._fork_dependencies = fork_dependencies
        fork_dependencies.foreground_manager.set_child_event_sink(
            self._publish_delegated_child,
        )
        folder_grants = fork_dependencies.resource_policy.folder_grants
        self.workspace_scopes = WorkspaceScopeResolver(
            default_workspace=workspace,
            default_restrict_to_workspace=restrict_to_workspace,
            managed_state=(
                (
                    lambda: fork_dependencies.resource_policy.sandbox_default
                    or fork_dependencies.resource_policy.managed_mode
                    or folder_grants.is_managed
                )
                if folder_grants is not None
                else None
            ),
        )
        self._owned_foreground_manager = fork_dependencies.foreground_manager if _owns_fork_dependencies else None
        self.context = ContextBuilder(
            workspace,
            timezone=timezone,
            disabled_skills=disabled_skills,
            context_manager=fork_dependencies.resource_policy.context_manager,
            sessions_root=effective_root,
            resource_policy=fork_dependencies.resource_policy,
            folder_grants=fork_dependencies.resource_policy.folder_grants,
        )
        self.sessions = session_manager or SessionManager(workspace, sessions_root=effective_root)
        fork_dependencies.foreground_manager.bind_session_owner(self.sessions)
        fork_dependencies.foreground_manager.bind_child_turn_executor(self)
        self._model_routing: SuperAgentModelRoutingConfig = (
            model_routing.model_copy(deep=True)
            if model_routing is not None
            else SuperAgentModelRoutingConfig()
        )
        fork_dependencies.foreground_manager.bind_preset_resolver(
            self.runtime_resolver.resolve_preset,
        )
        fork_dependencies.foreground_manager.bind_role_defaults_resolver(
            self._resolve_foreground_role_default,
        )
        fork_dependencies.foreground_manager.set_background_result_sink(
            self.bus.publish_inbound,
        )
        self.approval_admission = ApprovalAdmission()
        fork_dependencies.foreground_manager.set_child_approval_revoker(
            self.approval_admission.revoke,
        )
        self.run_store = RunStore(workspace, self.sessions)
        self.run_control = SessionRunController()
        self.external_harness = ExternalHarnessRunner(
            {
                "claude_sdk": ClaudeSDKBackend(start_bridge, state_dir=effective_root / ".claude-sdk"),
                "antigravity_acp": AntigravityACPBackend(),
            },
            approvals=ExternalApprovalRegistry(self._save_sandbox_exclusion),
        )
        # One file-read/write tracker per logical session. The tool registry is
        # shared by this loop, so tools resolve the active state via contextvars.
        self._file_state_store = FileStateStore(max_sessions=SESSION_CACHE_MAX_SIZE)
        # SessionManager owns every durable deletion entrypoint, including the
        # WebUI and fork rollback paths.  Observe that boundary once instead of
        # duplicating cleanup in each consumer.
        self.sessions.set_delete_observer(self._on_session_deleted)
        self._plan_state_unsubscribe = self.bus.subscribe(
            self._handle_plan_state_changed,
            PlanStateChanged,
        )
        self.tools = tool_registry if tool_registry is not None else ToolRegistry()
        self._exec_session_manager = exec_session_manager or ExecSessionManager(
            background_timeout=_tc.exec.background_timeout,
        )
        self.media_root = (
            Path(media_root).expanduser().resolve(strict=False)
            if media_root is not None else None
        )
        self._config_path = (
            Path(config_path).expanduser().resolve(strict=False)
            if config_path is not None else None
        )
        self._artifact_reader_factory = artifact_reader_factory
        self.runner = AgentRunner(artifact_reader_factory=artifact_reader_factory)
        # Background subagents are retired. The durable delegated child owner
        # (A3-5) is the only live child authority. Keep one inert compatibility
        # surface for status, cancellation and shutdown callers.
        self.subagents: SubagentManager | RetiredSubagentAuthority = RetiredSubagentAuthority(
            max_iterations=self.max_iterations,
            disabled_skills=set(disabled_skills or ()),
        )
        self._unified_session = unified_session
        self._running = False
        self._closing = False
        self._closed = False
        self._loop_task: asyncio.Task[Any] | None = None
        self._close_task: asyncio.Task[None] | None = None
        self._close_initiator: asyncio.Task[Any] | None = None
        self._close_draining_tasks: set[asyncio.Task[Any]] = set()
        self._runtime_context_providers: list[RuntimeContextProvider] = []
        self._active_tasks: dict[str, set[asyncio.Task[Any]]] = {}
        self._active_root_bindings: dict[asyncio.Task[Any], _ActiveRootBinding] = {}
        self._compact_dispatches: dict[asyncio.Task[None], _CompactDispatchSettlement] = {}
        self._discarding_sessions: set[str] = set()
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._background_results_reconciled = False
        self._uncertain_children_reconciled = False
        self._close_lock = asyncio.Lock()
        self._session_locks: weakref.WeakValueDictionary[str, asyncio.Lock] = (
            weakref.WeakValueDictionary()
        )
        # Per-session pending queues for mid-turn message injection.
        # When a session has an active task, new messages for that session
        # are routed here instead of creating a new task.
        self._pending_queues: dict[str, asyncio.Queue[InboundMessage]] = {}
        self._source_activity_admissions: dict[str, _SourceActivityAdmission] = {}
        self._pending_republish: dict[str, list[InboundMessage]] = {}
        self.on_turn_settled = None
        self.on_followups_consumed = None
        self._stopped_pending_followup_ids: dict[str, set[str]] = {}
        self._bus_cleanup_tasks: dict[str, set[asyncio.Future[Any]]] = {}
        self._preserve_inflight_turns_on_shutdown = False
        self._deferred_automation_turns: dict[str, list[InboundMessage]] = {}
        self._cron_turns = CronTurnCoordinator(
            publish_inbound=self._publish_automation_turn,
            dispatch=self._dispatch_automation_turn,
            is_running=lambda: self._running,
            deferred_queues=self._deferred_automation_turns,
        )
        self._local_trigger_turns = LocalTriggerTurnCoordinator(
            publish_inbound=self._publish_automation_turn,
            dispatch=self._dispatch_automation_turn,
            is_running=lambda: self._running,
            deferred_queues=self._deferred_automation_turns,
        )
        self._automation_turn_coordinators = (
            ("cron", self._cron_turns),
            ("local trigger", self._local_trigger_turns),
        )
        self.consolidator = Consolidator(
            store=self.context.memory,
            sessions=self.sessions,
            build_messages=self.context.build_messages,
            get_tool_definitions=self.tools.get_definitions,
            resolve_prompt_context=PersistedPromptContextResolver(
                workspace_scopes=self.workspace_scopes,
                unified_session=unified_session,
            ),
        )
        self.compaction_model = compaction_model
        self._memory_eligibility_checker = memory_eligibility_checker
        self.memory_pipeline = MemoryPipeline(
            self.context.memory,
            threshold=memory_phase2_threshold,
            max_rollouts=max_rollout_summaries,
            eligibility_checker=memory_eligibility_checker,
        )
        self._source_compaction_idle_timeout_seconds = source_compaction_idle_timeout_seconds
        self._source_compaction_overall_timeout_seconds = source_compaction_overall_timeout_seconds
        self._source_compaction_pressure_trigger_ratio = source_compaction_pressure_trigger_ratio
        self._source_compaction_target_ratio = source_compaction_target_ratio
        self._source_compaction_summary_generation_tokens = (
            source_compaction_summary_generation_tokens
        )
        self._source_compaction_max_append_segments = source_compaction_max_append_segments
        if model_preset:
            self.set_model_preset(model_preset, publish_update=False)
        self._register_default_tools(provider_snapshot_loader=provider_snapshot_loader)
        self.commands = CommandRouter()
        register_builtin_commands(self.commands)

    def _ensure_lifecycle_state(self) -> None:
        """Lazily supply lifecycle fields for compatibility test hosts."""

        if not hasattr(self, "_closing"):
            self._closing = False
        if not hasattr(self, "_closed"):
            self._closed = False
        if not hasattr(self, "_loop_task"):
            self._loop_task = None
        if not hasattr(self, "_close_task"):
            self._close_task = None
        if not hasattr(self, "_close_initiator"):
            self._close_initiator = None
        if not hasattr(self, "_close_draining_tasks"):
            self._close_draining_tasks = set()

    def _lifecycle_is_closing(self) -> bool:
        """Read the close fence safely on legacy/object-constructed hosts."""

        close_task = getattr(self, "_close_task", None)
        return bool(
            getattr(self, "_closing", False)
            or getattr(self, "_closed", False)
            or (close_task is not None and not close_task.done())
        )

    @classmethod
    def from_config(
        cls,
        config: Config,
        bus: MessageBus | None = None,
        *,
        tool_registry: ToolRegistry,
        **extra: Any,
    ) -> AgentLoop:
        """Create an AgentLoop from config with the common parameter set.

        The tool registry is caller-owned so application composition can share
        it with infrastructure such as an ``MCPProvider``.

        Extra keyword arguments are forwarded to ``AgentLoop.__init__``,
        allowing callers to override or extend the standard config-derived
        parameters (e.g. ``cron_service``, ``session_manager``).
        """
        from kohaku.config.paths import get_default_sessions_root, get_media_dir
        from kohaku.providers.factory import make_provider
        from kohaku.runtime_composition import runtime_preflight

        canonical_workspace = config.workspace_path.expanduser().resolve(strict=False)
        data_dir = config.runtime_data_dir
        media_root = data_dir / "media" if data_dir is not None else get_media_dir()
        effective_root = ((data_dir / "sessions").expanduser().resolve(strict=False)
                          if data_dir is not None else get_default_sessions_root())
        manager = extra.get("session_manager")
        if manager is not None:
            if not isinstance(manager, SessionManager):
                raise TypeError("session_manager must be a SessionManager")
            if manager.workspace != canonical_workspace:
                raise ValueError("session manager workspace must match agent workspace")
            if "sessions_root" in extra and Path(extra["sessions_root"]).expanduser().resolve(strict=False) != manager.sessions_root:
                raise ValueError("session manager sessions root must match explicit root")
            effective_root = manager.sessions_root
        elif "sessions_root" in extra:
            explicit_root = Path(extra["sessions_root"]).expanduser().resolve(strict=False)
            if explicit_root != effective_root:
                raise ValueError("configured sessions root must match explicit root")
        runtime_preflight(config, sessions_root=effective_root)
        extra["sessions_root"] = effective_root

        if bus is None:
            bus = MessageBus()
        defaults = config.agents.defaults
        if "session_manager" not in extra:
            extra["session_manager"] = SessionManager(
                config.workspace_path, sessions_root=effective_root,
            )
        provider = extra.pop("provider", None) or make_provider(config)
        resolved = config.resolve_preset()
        model = extra.pop("model", None) or resolved.model
        context_window_tokens = extra.pop("context_window_tokens", None) or resolved.context_window_tokens
        provider_snapshot_loader = extra.pop("provider_snapshot_loader", None)
        preset_snapshot_loader = extra.pop("preset_snapshot_loader", None) or preset_helpers.make_preset_snapshot_loader(
            config,
            provider_snapshot_loader,
        )
        if extra.get("fork_dependencies") is None:
            session_owner = extra.get("session_manager")
            extra["fork_dependencies"] = build_foreground_dependencies(
                workspace=config.workspace_path,
                runtime=LLMRuntime.capture(provider, model, context_window_tokens=context_window_tokens),
                tools_config=config.tools, restrict_to_workspace=config.tools.restrict_to_workspace,
                config=config,
                sessions_root=effective_root,
                sessions=(
                    session_owner
                    if isinstance(session_owner, SessionManager) else None
                ),
                disabled_skills=defaults.disabled_skills,
                refresh_web_fetch_config=provider_snapshot_loader is not None,
            )
            extra["_owns_fork_dependencies"] = True
        if config.artifacts.enabled and extra.get("artifact_reader_factory") is None:
            from kohaku.session.artifact import ArtifactValidationError
            from kohaku.session.artifact_factory import ConfiguredArtifactReaderFactory

            root = config.artifacts.root
            if root is None:
                root = str((data_dir or effective_root.parent) / "context-artifacts")
            dependencies = extra["fork_dependencies"]
            manager = dependencies.resource_policy.context_manager
            sessions = extra["session_manager"]
            session_roots: list[Path] = []
            sessions_dir = getattr(sessions, "sessions_dir", None)
            if isinstance(sessions_dir, Path):
                session_roots.extend((sessions_dir, sessions_dir.parent))
            static_roots = [
                config.workspace_path,
                *session_roots,
                *manager.read_roots(),
                *manager.write_roots(),
                *(path for path in (target.path for target in manager.target_repos())
                  if path is not None),
            ]
            try:
                extra["artifact_reader_factory"] = ConfiguredArtifactReaderFactory(
                    root=root,
                    max_blob_bytes=config.artifacts.max_blob_bytes,
                    max_namespace_bytes=config.artifacts.max_namespace_bytes,
                    static_roots=static_roots,
                    media_root=media_root,
                )
            except ArtifactValidationError:
                if config.artifacts.root is not None:
                    raise
                logger.debug("The default artifact directory is unavailable.")
        return cls(
            bus=bus,
            provider=provider,
            workspace=config.workspace_path,
            model=model,
            max_iterations=defaults.max_tool_iterations,
            max_concurrent_subagents=defaults.max_concurrent_subagents,
            context_window_tokens=context_window_tokens,
            max_tool_result_chars=defaults.max_tool_result_chars,
            provider_retry_mode=defaults.provider_retry_mode,
            tool_hint_max_length=defaults.tool_hint_max_length,
            restrict_to_workspace=config.tools.restrict_to_workspace,
            channels_config=config.channels,
            timezone=defaults.timezone,
            unified_session=defaults.unified_session,
            disabled_skills=defaults.disabled_skills,
            source_compaction_idle_timeout_seconds=(
                defaults.source_compaction.idle_timeout_seconds
            ),
            source_compaction_overall_timeout_seconds=(
                defaults.source_compaction.overall_timeout_seconds
            ),
            source_compaction_pressure_trigger_ratio=(
                defaults.source_compaction.pressure_trigger_ratio
            ),
            source_compaction_target_ratio=defaults.source_compaction.target_ratio,
            source_compaction_summary_generation_tokens=(
                defaults.source_compaction.summary_generation_tokens
            ),
            source_compaction_max_append_segments=(
                defaults.source_compaction.max_append_segments
            ),
            compaction_model=defaults.compaction_model,
            memory_phase2_threshold=defaults.dream.phase2_threshold,
            max_rollout_summaries=defaults.dream.max_rollout_summaries,
            tools_config=config.tools,
            model_presets=preset_helpers.configured_model_presets(config),
            model_preset=defaults.model_preset,
            model_routing=config.superagent.model_routing,
            dream_model_preset=defaults.dream.model_override,
            restart_mode=config.gateway.restart_mode,
            provider_snapshot_loader=provider_snapshot_loader,
            preset_snapshot_loader=preset_snapshot_loader,
            tool_registry=tool_registry,
            media_root=media_root,
            config_path=getattr(config, "_source_path", None),
            **extra,
        )

    def _sync_subagent_runtime_limits(self) -> None:
        """Keep subagent runtime limits aligned with mutable loop settings."""
        self.subagents.max_iterations = self.max_iterations

    def compaction_runtime(self, runtime: LLMRuntime) -> LLMRuntime:
        selected = getattr(self, "compaction_model", None)
        if selected and selected != runtime.model:
            if selected in self.runtime_resolver.model_presets:
                runtime = self.runtime_resolver.resolve_preset(selected, exact=True)
            else:
                runtime = runtime.with_route_identity(
                    model=selected, context_window_tokens=runtime.context_window_tokens,
                    capability_generation=runtime.capability_generation,
                )
        return replace(runtime, generation=replace(runtime.generation, reasoning_effort="none"))

    async def consolidate_rollouts(self) -> str | None:
        async def run(prompt: str, operation: str) -> object:
            runtime = self.dream_runtime() or self.compaction_runtime(self.llm_runtime())
            return await self.process_direct(
                prompt, session_key=MemoryStore.dream_session_key(), ephemeral=True,
                tools=self.context.memory.build_dream_tools(operation_id=operation),
                runtime=runtime,
            )

        result = await self.memory_pipeline.consolidate_memories(run)
        search = self.tools.get("memory_search")
        if result is not None and isinstance(search, MemorySearchTool):
            try:
                await search.refresh_dream_index()
            except Exception:
                logger.exception("Could not refresh the Dream search index.")
        return result

    def queue_memory_rollout(self, session: Session, runtime: LLMRuntime) -> None:
        pipeline = getattr(self, "memory_pipeline", None)
        if pipeline is None or (rollout := pipeline.capture_rollout(session)) is None:
            return

        async def extract() -> None:
            try:
                pending = await pipeline.extract_session_rollout(rollout, runtime)
                if pending >= pipeline.threshold:
                    await self.consolidate_rollouts()
            except Exception:
                logger.exception("Workspace memory extraction failed.")

        self.schedule_background(extract())

    async def compact_owned_source(
        self, writer: SourceTurnWriter, session: Session,
        *, tools: ToolRegistry, events: EventSink = NO_EVENTS, force: bool = True,
    ) -> bool:
        from kohaku.agent.tools.artifact import ReadArtifactTool
        from kohaku.agent.tools.filesystem import ReadFileTool
        from kohaku.config.schema import SourceCompactionConfig

        runtime = self.compaction_runtime(self.runtime_for_session(session))
        compaction_tools = ToolRegistry()
        factory = self._artifact_reader_factory or self.runner.artifact_reader_factory
        read_file = tools.get("read_file")
        if (
            factory is not None and type(read_file) is ReadFileTool
            and "read_artifact" not in session.policy.disabled_tools
        ):
            reader = factory(writer, False, read_file)
            if reader is not None:
                compaction_tools.register(ReadArtifactTool(reader))
        settings = SourceCompactionConfig(
            idle_timeout_seconds=self._source_compaction_idle_timeout_seconds,
            overall_timeout_seconds=self._source_compaction_overall_timeout_seconds,
            pressure_trigger_ratio=self._source_compaction_pressure_trigger_ratio,
            target_ratio=self._source_compaction_target_ratio,
            summary_generation_tokens=self._source_compaction_summary_generation_tokens,
            max_append_segments=self._source_compaction_max_append_segments,
        )
        compacted = await self.runner.context_governor.compact_now(
            session.key, writer=writer, runtime=runtime, tools=compaction_tools,
            settings=settings, events=events, force=force,
            max_tool_result_chars=self.max_tool_result_chars,
        )
        if compacted:
            self.context.refresh_prompt_snapshot(session.key)
        self.queue_memory_rollout(writer.owner.read_snapshot().to_session(), runtime)
        return compacted

    async def compact_idle_source(self, key: str, before: datetime, min_messages: int) -> bool:
        backend = self.sessions.source_backend(key)
        if backend is None or self._has_active_turn_for_session(key):
            return False
        run_id = f"idle-compact-{time.time_ns()}"
        async with acquire_execution(backend, key, run_id=run_id) as owner:
            session = owner.read_snapshot().to_session()
            updated = session.updated_at.astimezone(timezone.utc)
            if updated > before or len(session.messages) < min_messages:
                return False
            writer = SourceTurnWriter(backend.source, owner, run_id=run_id)
            await self.compact_owned_source(writer, session, tools=self.tools, force=False)
            return True

    def invalidate_runtime_config(self) -> None:
        """Invalidate runtime config for lazy refresh at the next admission."""
        self.runtime_resolver.invalidate()

    def set_model_routing(self, routing: SuperAgentModelRoutingConfig) -> None:
        """Update in-memory role routing defaults used by foreground delegation."""
        self._model_routing = routing.model_copy(deep=True)

    def _resolve_foreground_role_default(self, role: str) -> tuple[str | None, str | None]:
        from kohaku.projects.model_routing import resolve_foreground_role_default

        routing = getattr(self, "_model_routing", None)
        if routing is None:
            return None, None
        return resolve_foreground_role_default(routing, role)

    def refresh_runtime_config(self) -> LLMRuntime:
        """Refresh runtime config now and publish the canonical selection."""
        self.runtime_resolver.invalidate()
        config_path = getattr(self, "_config_path", None)
        if config_path is not None:
            try:
                from kohaku.config.loader import load_config

                self.set_model_routing(load_config(config_path).superagent.model_routing)
            except Exception as exc:
                logger.warning("Could not refresh model routing defaults from {}: {}", config_path, exc)
        runtime = self.runtime_resolver.admit()
        self._publish_runtime_selection(runtime)
        return runtime

    def runtime_for_session(
        self,
        session: Session,
        *,
        recover_removed: bool = True,
    ) -> LLMRuntime:
        """Resolve the immutable runtime selected by one session."""
        name = model_preset_from_metadata(session.metadata)
        try:
            runtime = self.llm_runtime() if name is None else self.runtime_resolver.resolve_preset(name)
        except KeyError:
            if name is None or not recover_removed or name in self.runtime_resolver.model_presets:
                raise
            logger.warning(
                "Session '{}' references removed model preset '{}'; falling back to default",
                session.key,
                name,
            )
            if session.policy.persist and not self.sessions.upsert_session_metadata(
                session.key, {}, removals=(
                    SESSION_MODEL_PRESET_METADATA_KEY, SESSION_REASONING_EFFORT_METADATA_KEY,
                ),
                create_if_absent=True,
            ):
                raise RuntimeError("could not persist session model selection")
            session.metadata.pop(SESSION_MODEL_PRESET_METADATA_KEY, None)
            session.metadata.pop(SESSION_REASONING_EFFORT_METADATA_KEY, None)
            return self.llm_runtime()
        effort = reasoning_effort_from_metadata(session.metadata)
        if effort and effort in reasoning_effort_values_for(runtime.provider.provider_name, runtime.model):
            return replace(runtime, generation=replace(runtime.generation, reasoning_effort=effort))
        return runtime

    def delegated_writer_roots(self) -> frozenset[str] | None:
        """Include delegated writers even after the foreground run has ended."""
        tree = self._fork_dependencies.foreground_manager._delegation_tree
        return tree.writer_roots() if tree is not None else frozenset()

    def _has_active_turn_for_session(self, session_key: str) -> bool:
        """Return whether an admitted turn is actively executing for *session_key*."""
        try:
            current = asyncio.current_task()
        except RuntimeError:
            current = None
        current_owns_root = (
            current is not None
            and (binding := self._active_root_bindings.get(current)) is not None
            and binding.session_key == session_key
        )
        if any(
            binding.session_key == session_key and task is not current and not task.done()
            for task, binding in self._active_root_bindings.items()
        ):
            return True
        chat_id = webui_chat_id(session_key)
        if chat_id is not None:
            from kohaku.session.webui_turns import websocket_turn_wall_started_at

            if websocket_turn_wall_started_at(chat_id) is not None:
                return True
        if not current_owns_root:
            backend = self.sessions.source_backend(session_key)
            if backend is not None:
                try:
                    header_state = backend.source.read_source_header_state(session_key)
                    if header_state is not None and "execution_lease" in header_state[1]["metadata"]:
                        return True
                except Exception:
                    pass
        return False

    def set_session_model_preset(
        self,
        session_key: str,
        name: str,
        *,
        reasoning_effort: str | None = None,
        temporary_session: Session | None = None,
        next_turn: bool = False,
    ) -> LLMRuntime:
        """Validate and persist one session's preset selection."""
        runtime = self.runtime_resolver.resolve_preset(name)
        metadata = {SESSION_MODEL_PRESET_METADATA_KEY: runtime.model_preset}
        if reasoning_effort is not None:
            levels = reasoning_effort_values_for(runtime.provider.provider_name, runtime.model)
            if not reasoning_effort or reasoning_effort not in levels:
                raise ValueError("Reasoning effort is unavailable for this model.")
            metadata[SESSION_REASONING_EFFORT_METADATA_KEY] = reasoning_effort
            runtime = replace(runtime, generation=replace(runtime.generation, reasoning_effort=reasoning_effort))
        if temporary_session is None and (
            next_turn or self._has_active_turn_for_session(session_key)
        ):
            prefs = self.set_next_turn_model_preset(
                session_key, name, reasoning_effort=reasoning_effort,
            )
            if prefs is not None:
                return runtime
        session = temporary_session or self.sessions.get_or_create(session_key)
        removals = (SESSION_REASONING_EFFORT_METADATA_KEY,) if reasoning_effort is None else ()
        if session.policy.persist and not self.sessions.upsert_session_metadata(
            session_key, metadata, removals=removals,
            create_if_absent=True,
        ):
            raise RuntimeError("could not persist session model selection")
        if session.policy.persist:
            self.sessions.update_next_turn_preferences(
                session_key, {}, removals=("model_preset", "reasoning_effort"),
            )
        # Publish only after commit. Temporary sessions never acquire durable
        # authority; existing references still observe the selected value.
        session.metadata.update(metadata)
        for key in removals:
            session.metadata.pop(key, None)
        return runtime

    def set_next_turn_model_preset(
        self,
        session_key: str,
        name: str,
        *,
        reasoning_effort: str | None = None,
    ) -> "NextTurnPreferences | None":
        """Record a validated model/effort choice for the *next* turn only.

        The admitted turn keeps the runtime it started with and the session
        header (confirmed selection) is untouched; the write is O(1) in history.
        Returns ``None`` when the chat has no canonical source yet, in which case
        the caller uses :meth:`set_session_model_preset`.
        """
        runtime = self.runtime_resolver.resolve_preset(name)
        updates: dict[str, Any] = {"model_preset": runtime.model_preset}
        removals: tuple[str, ...] = ("reasoning_effort",)
        if reasoning_effort is not None:
            levels = reasoning_effort_values_for(runtime.provider.provider_name, runtime.model)
            if not reasoning_effort or reasoning_effort not in levels:
                raise ValueError("Reasoning effort is unavailable for this model.")
            updates["reasoning_effort"] = reasoning_effort
            removals = ()
        return self.sessions.update_next_turn_preferences(
            session_key, updates, removals=removals,
        )

    def admit_next_turn_model(self, session: Session) -> bool:
        """Apply the validated next-turn model choice at a new-turn admission.

        Only this admission promotes the choice into the confirmed selection, and
        it retires exactly what it applied, so a choice made meanwhile survives.
        An unavailable choice is dropped with a warning (never applied silently).
        """
        if not session.policy.persist:
            return False
        prefs = self.sessions.read_next_turn_preferences(session.key)
        if prefs is None:
            return False
        name, effort = prefs.get("model_preset"), prefs.get("reasoning_effort")
        if name is None and effort is None:
            return False
        consumed = {k: v for k, v in (("model_preset", name), ("reasoning_effort", effort))
                    if v is not None}
        try:
            runtime = (
                self.runtime_resolver.resolve_preset(name) if name is not None
                else self.runtime_for_session(session, recover_removed=False)
            )
            if effort is not None and effort not in reasoning_effort_values_for(
                runtime.provider.provider_name, runtime.model,
            ):
                raise ValueError("Reasoning effort is unavailable for this model.")
        except (KeyError, ValueError):
            logger.warning("Dropping unavailable next-turn model choice for '{}'", session.key)
            self.sessions.consume_next_turn_preferences(session.key, consumed)
            return False
        metadata: dict[str, Any] = {}
        removals: tuple[str, ...] = ()
        if name is not None:
            metadata[SESSION_MODEL_PRESET_METADATA_KEY] = runtime.model_preset
            if effort is None:
                removals = (SESSION_REASONING_EFFORT_METADATA_KEY,)
        if effort is not None:
            metadata[SESSION_REASONING_EFFORT_METADATA_KEY] = effort
        if not self.sessions.upsert_session_metadata(
            session.key, metadata, removals=removals, create_if_absent=True,
        ):
            raise RuntimeError("could not persist session model selection")
        session.metadata.update(metadata)
        for key in removals:
            session.metadata.pop(key, None)
        self.sessions.consume_next_turn_preferences(session.key, consumed)
        return True

    def _admit_turn_preferences(self, ctx: TurnContext) -> None:
        """Trusted admission only. The release gate verifies locality and config fingerprint."""
        binding = ctx.one_action_model_binding
        if binding is None:
            if ctx.routed_turn:
                ctx.runtime = self.runtime_for_session(ctx.require_session(), recover_removed=False)
            else:
                self.admit_next_turn_workspace_scope(ctx)
            return
        runtime = self.runtime_resolver.resolve_preset(binding.preset, exact=True)
        if runtime.model != binding.model or runtime.provider.provider_name != binding.provider:
            raise ValueError("Routed model binding changed")
        effort = binding.reasoning_effort
        if effort is not None:
            if effort not in reasoning_effort_values_for(binding.provider, binding.model):
                raise ValueError("Routed reasoning effort unavailable")
            runtime = replace(runtime, generation=replace(runtime.generation, reasoning_effort=effort))
        ctx.runtime = runtime

    def admit_next_turn_workspace_scope(self, ctx: TurnContext) -> None:
        """Apply and validate a persisted next-turn workspace scope at new-turn admission."""
        if ctx.kind is not TurnKind.USER or ctx.ephemeral:
            return
        session = ctx.require_session()
        if not session.policy.persist:
            return
        binding = external_binding(session.metadata)
        if binding is not None and binding.locked_workspace is not None:
            return
        if (
            ctx.msg.workspace_scope is not None
            or WORKSPACE_SCOPE_METADATA_KEY in (ctx.msg.metadata or {})
        ):
            return
        prefs = self.sessions.read_next_turn_preferences(session.key)
        if prefs is None or "workspace_scope" not in prefs.values:
            return
        next_raw = prefs.get("workspace_scope")
        self._retire_workspace_task_before_input(
            session.key, reason="task_replaced", active_turn=False,
        )
        from kohaku.security.workspace_access import (
            WorkspaceScopeError,
            validate_workspace_scope_payload,
        )

        scope = validate_workspace_scope_payload(
            next_raw,
            default_workspace=self.workspace_scopes.default_workspace,
            default_restrict_to_workspace=self.workspace_scopes.default_restrict_to_workspace,
            source_channel=ctx.delivery.route.channel,
        )
        focus_owner = self._workspace_focus_owner()
        if focus_owner is not None and focus_owner.managed:
            if (
                focus_owner.grants.is_private_path(scope.project_path)
                and scope.project_path != focus_owner.agent_home
            ):
                raise WorkspaceScopeError("folder_access_required", status=403)
            focus_owner.validate_scope(scope)
        scope_meta = scope.metadata()
        if not self.sessions.upsert_session_metadata(
            session.key,
            {WORKSPACE_SCOPE_METADATA_KEY: scope_meta},
            create_if_absent=True,
        ):
            raise RuntimeError("could not persist session workspace scope")
        session.metadata[WORKSPACE_SCOPE_METADATA_KEY] = deepcopy(scope_meta)
        ctx.source_metadata_base[WORKSPACE_SCOPE_METADATA_KEY] = deepcopy(scope_meta)
        self.sessions.consume_next_turn_preferences(
            session.key, {"workspace_scope": next_raw},
        )

    def _publish_runtime_selection(
        self,
        runtime: LLMRuntime,
        *,
        publish_update: bool = True,
    ) -> None:
        if not publish_update:
            return
        if self._runtime_model_publisher is not None:
            self._runtime_model_publisher(runtime.model, runtime.model_preset)
        self.runtime_event_publisher.runtime_model_changed(
            runtime.model,
            runtime.model_preset,
        )

    def set_model_preset(
        self,
        name: str | None,
        *,
        publish_update: bool = True,
    ) -> LLMRuntime:
        """Select a named default runtime for future turns."""
        old_model = self.model
        runtime = self.runtime_resolver.select_preset(name)
        self._publish_runtime_selection(runtime, publish_update=publish_update)
        logger.info(
            "Runtime model switched for next turn: {} -> {}",
            old_model,
            runtime.model,
        )
        return runtime

    def set_runtime_model(self, model: str) -> LLMRuntime:
        """Select a model on the current provider for future turns."""
        return self.runtime_resolver.select_model(model)

    def set_runtime_context_window(self, context_window_tokens: int) -> LLMRuntime:
        """Select a context limit for future turns."""
        return self.runtime_resolver.select_context_window(context_window_tokens)

    def _register_default_tools(
        self,
        *,
        provider_snapshot_loader: Callable[..., ProviderSnapshot] | None,
    ) -> None:
        """Register the default set of tools via plugin loader."""
        from kohaku.agent.tools.context import ToolContext
        from kohaku.agent.tools.loader import ToolLoader

        ctx = ToolContext(
            config=self.tools_config,
            workspace=str(self.workspace),
            bus=self.bus,
            subagent_manager=self.subagents,
            cron_service=self.cron_service,
            exec_session_manager=self._exec_session_manager,
            sessions=self.sessions,
            provider_snapshot_loader=provider_snapshot_loader,
            image_generation_provider_configs=self._image_generation_provider_configs,
            media_root=self.media_root,
            timezone=self.context.timezone or "UTC",
            workspace_sandbox=self.workspace_scopes.sandbox_status,
            runtime_control=AgentRuntimeControl(self),
            fork_dependencies=self._fork_dependencies,
            workspace_focus_owner=self._workspace_focus_owner(),
        )
        loader = ToolLoader()
        registered = loader.load(ctx, self.tools)
        search = self.tools.get("memory_search")
        if isinstance(search, MemorySearchTool) and self._memory_eligibility_checker is not None:
            search.set_eligibility_checker(self._memory_eligibility_checker)

        logger.info("Registered {} tools: {}", len(registered), registered)

    def set_memory_eligibility_checker(
        self,
        checker: MemoryEligibilityChecker | None,
    ) -> None:
        """Install or replace the memory eligibility callback across pipeline and search."""
        self._memory_eligibility_checker = checker
        self.memory_pipeline.set_eligibility_checker(checker)
        search = self.tools.get("memory_search")
        if isinstance(search, MemorySearchTool):
            search.set_eligibility_checker(checker)

    async def control_delegated_child(
        self,
        parent_key: str,
        child_id: str,
        action: str,
        content: str | None = None,
        runtime_generation: int | None = None,
        expected_state: ChildControlState | None = None,
    ) -> dict[str, Any]:
        """Route one authenticated child control to the delegation owner."""
        return await self._fork_dependencies.foreground_manager.control_child(
            parent_key=parent_key,
            child_id=child_id,
            action=action,
            content=content,
            runtime_generation=runtime_generation,
            expected_state=expected_state,
        )

    async def execute_child_turn(
        self,
        request: ChildTurnRequest,
        *,
        approval_resume: ChildApprovalResume | None = None,
    ) -> TurnResult:
        """Admit one trusted child through the normal canonical turn pipeline."""
        admission = request.admission
        source_state = admission.source_state
        if (
            source_state is None
            or source_state.session_key != admission.session_key
            or request.run_id != admission.current_run_id
        ):
            raise RuntimeError("canonical child source or run admission is unavailable")
        followup_records = request.followup_records
        if not followup_records and request.followup_record is not None:
            followup_records = (request.followup_record,)
        full_ref = request.workspace_full_reference
        full_active = (
            full_ref is not None
            and self.sessions.desktop_permissions.is_current_full_reference(full_ref)
        )
        child_workspace_scope = None
        child_project: Path | None = None
        if is_external_harness(admission.harness):
            project = admission.policy_facts.get("workspace")
            if (
                not isinstance(project, str) or request.external_policy is None
                or request.external_authority is None or approval_resume is not None
            ):
                spec = get_harness_spec(admission.harness)
                label = spec.display_name if spec is not None else "External harness"
                raise RuntimeError(f"The {label} child has no current execution authority.")
            child_project = Path(project)
        elif request.workspace is not None:
            child_project = request.workspace
        elif full_active or request.managed_webui_origin:
            child_project = self.workspace
        if child_project is not None:
            child_workspace_scope = build_workspace_scope(
                child_project,
                "full" if full_active else "restricted",
                source_channel="websocket" if request.managed_webui_origin else "system",
                selection_source=(
                    request.workspace_selection_source
                    if request.managed_webui_origin
                    else "tool"
                ),
            )
        initial_record = followup_records[0] if followup_records else None
        assignment = initial_record.content if initial_record is not None else request.assignment
        inbound = InboundMessage(
            channel="system",
            sender_id="subagent",
            chat_id=admission.session_key,
            content=assignment,
            media=list(initial_record.media) if initial_record is not None else None,
            metadata=dict(initial_record.metadata) if initial_record is not None else {},
            session_key_override=admission.session_key,
            workspace_scope=child_workspace_scope,
            input_role="user",
        )
        if initial_record is not None:
            child_followup = initial_record.child_followup
            if child_followup is None:
                raise RuntimeError("canonical child follow-up record is missing its intent")
            restore_pending_child_followup(
                inbound,
                initial_record.identifier,
                child_followup,
            )

        def child_admission_scope(key: str) -> AbstractAsyncContextManager[_AdmittedTurnIO]:
            return self._bus_turn_scope(
                inbound,
                key,
                suppress_channel_output=True,
            )

        turn_request = TurnRequest(
            content=assignment,
            session_key=admission.session_key,
            source=TurnSource.SYSTEM_COMPAT,
            route=DeliveryTarget(channel="system", chat_id=admission.session_key),
            sender_id="subagent",
            hooks=(request.hook,),
            run_id=request.run_id,
            expected_source_state=source_state,
            approval_decision=(
                approval_resume.decision
                if approval_resume is not None
                else request.approval_decision
            ),
        )
        approval_authority_check: Callable[[RunTurnContext], bool] | None = None
        on_approval_consumed: Callable[[RunTurnContext, str], Awaitable[bool]] | None = None
        if approval_resume is not None:
            manager = self._fork_dependencies.foreground_manager
            approval_authority_check = partial(
                manager.child_approval_authority_is_current,
                approval_resume,
            )

            approval_route = current_request_context()

            async def activate_resume(context: RunTurnContext, action: str) -> bool:
                # The approval hook runs inside the child's turn context.
                with request_context(approval_route) if approval_route else nullcontext():
                    return await manager.activate_child_approval_resume(
                        approval_resume, context, action,
                    )

            on_approval_consumed = activate_resume
        if (
            approval_resume is not None
            and request.artifact_input is not None
            and request.artifact_input.references
        ):
            raise RuntimeError(
                "Artifact input cannot survive child approval resume; delegate again"
            )
        try:
            result = await self.execute_turn(
                turn_request,
                _tools=request.tools,
                _options=_TurnExecutionOptions(
                    runtime=request.runtime,
                    suppress_channel_output=True,
                    admission_scope=child_admission_scope,
                    inbound=inbound,
                    pending_followup_records=followup_records,
                    pending_followup_records_to_admit=request.followup_records_to_admit,
                    pending_followup_records_to_discard=request.followup_records_to_discard,
                    request_boundary_validator=request.request_boundary_validator,
                    followup_boundary_validator=request.followup_boundary_validator,
                    followup_request_acknowledged=request.followup_request_acknowledged,
                    approval_target=request.approval_target,
                    workspace_task_reference=request.workspace_task_reference,
                    workspace_full_reference=full_ref if full_active else None,
                    delegated_full_root_key=admission.root_key if full_active else None,
                    internal_system_instructions=request.instructions,
                    internal_system_prompt=request.system_prompt,
                    internal_include_skill_context=request.include_skill_context,
                    internal_tool_policy=request.policy,
                    internal_max_iterations=request.max_iterations,
                    internal_max_continuations=request.max_continuations,
                    external_child=request if is_external_harness(admission.harness) else None,
                    managed_webui_origin=request.managed_webui_origin,
                    persistent_root_session=request.persistent_root_session,
                    live_events=self._delegated_child_live_events(request),
                    approval_authority_check=approval_authority_check,
                    on_approval_consumed=on_approval_consumed,
                    preserve_workspace_task_reference_on_approval=(
                        request.workspace_task_reference is not None
                    ),
                    canonical_child_artifact_input=(
                        request.artifact_input if approval_resume is None else None
                    ),
                ),
            )
        except asyncio.CancelledError:
            if self._cancelled_child_run_is_settled(request):
                return TurnResult(
                    run_id=request.run_id,
                    status=RunStatus.CANCELLED,
                    stop_reason="cancelled",
                )
            raise
        self._seal_child_artifact_handoff(request, result)
        if (
            request.background_delivery is not None
            and result.status is not RunStatus.APPROVAL_REQUIRED
        ):
            recorded = await self._fork_dependencies.foreground_manager.record_background_result(
                child_id=request.admission.child_id,
                run_id=request.run_id,
                result=result,
                delivery=request.background_delivery,
            )
            if not recorded:
                raise RuntimeError("Background child result could not be persisted")
            self._background_results_reconciled = False
            self.schedule_background(
                self._fork_dependencies.foreground_manager.reconcile_background_results()
            )
        return result

    def _claude_child_workspace_is_authorized(self, child: ChildTurnRequest) -> bool:
        authority = child.external_authority
        if authority is None or not authority() or child.external_policy is None:
            return False
        project = child.admission.policy_facts.get("workspace")
        if not isinstance(project, str):
            return False
        permissions = self.sessions.desktop_permissions
        full = child.workspace_full_reference
        if full is not None and not permissions.is_current_full_reference(full):
            return False
        task = child.workspace_task_reference
        if task is not None and not permissions.is_current_task_reference(task):
            return False
        permission_ref = full if full is not None else task
        policy = self._fork_dependencies.resource_policy
        try:
            path = Path(project)
            if path.resolve(strict=True) != path:
                return False
            policy.validate_path(
                path, "read", permission_owner=permissions, permission_reference=permission_ref,
            )
            child_spec = get_harness_spec(child.admission.harness)
            allows_exec = (
                child_spec.allows_exec(child.external_policy.allowed_tools)
                if child_spec is not None
                else "exec" in (child.external_policy.allowed_tools or ())
            )
            if child.external_policy.write_scope and allows_exec:
                policy.validate_path(
                    path, "exec", permission_owner=permissions, permission_reference=permission_ref,
                )
                # The harness shell sandbox can write inside the workspace.
                policy.validate_path(
                    path, "write", permission_owner=permissions, permission_reference=permission_ref,
                )
            for scope in child.external_policy.write_scope or ():
                policy.validate_path(
                    scope, "write", permission_owner=permissions, permission_reference=permission_ref,
                )
        except (OSError, ValueError):
            return False
        return True

    def _authorize_claude_child_tool(
        self, child: ChildTurnRequest, workspace: Path, name: str, arguments: dict[str, object],
    ) -> bool:
        spec = get_harness_spec(child.admission.harness)
        if spec is None:
            return False
        if name not in spec.native_to_canonical and name not in spec.non_path_read_tools:
            return False
        native_name = spec.canonical_tool_name(name)
        validate_capability = child.external_tool_is_current
        if validate_capability is None:
            return False
        if name in spec.non_path_read_tools:
            return validate_capability(native_name)
        if not validate_capability(native_name):
            return False
        permissions = self.sessions.desktop_permissions
        full = child.workspace_full_reference
        if full is not None and not permissions.is_current_full_reference(full):
            return False
        permission_ref = full if full is not None else child.workspace_task_reference
        policy = self._fork_dependencies.resource_policy
        if native_name == "exec":
            command = spec.extract_command_arg(arguments)
            return bool(command) and policy.validate_exec(
                command, workspace, extra_private_path_checks=[],
            ) is None
        _path_key, path = spec.extract_path_arg(
            name, arguments, default_workspace=workspace,
        )
        if not isinstance(path, str):
            return False
        try:
            target = workspace / path
            policy.validate_path(
                target,
                "write" if native_name in {"write_file", "edit_file"} else "read",
                permission_owner=permissions,
                permission_reference=permission_ref,
            )
        except (OSError, ValueError):
            return False
        return True

    async def submit_child_followup(
        self,
        admission: Any,
        record: PendingFollowupRecord,
        message: InboundMessage,
    ) -> str:
        """Commit one busy-child follow-up through its registered source owner."""
        intent = record.child_followup
        if (
            intent is None
            or intent.child_id != admission.child_id
            or intent.child_key != admission.session_key
            or pending_followup_id(message) != record.identifier
            or pending_child_followup(message) != intent
        ):
            logger.debug("Busy child follow-up admission reference is stale")
            return "refused"
        tree = self._fork_dependencies.foreground_manager._delegation_tree
        if tree is None:
            return "refused"
        current = tree.child(admission.child_id)
        if (
            current is None
            or current.state != "active"
            or not current.holds_capacity
            or current.current_run_id != intent.child_run_id
            or current.state_sequence != intent.child_state_sequence
            or current.control_epoch != intent.child_control_epoch
            or tree.is_stopping(admission.child_id)
        ):
            logger.debug("Busy child follow-up source lifetime changed")
            return "refused"
        backend = self.sessions.source_backend(admission.session_key)
        if backend is None or current.source_state is None:
            return "refused"
        try:
            snapshot = backend.source.load_source_snapshot(admission.session_key)
        except Exception:
            return "refused"
        if (
            not snapshot.state.same_origin(current.source_state)
            or snapshot.state.store_identity != intent.child_store_identity
            or snapshot.state.incarnation != intent.child_incarnation
            or snapshot.state.generation != intent.child_generation
        ):
            return "refused"
        source_admission = self._source_activity_admissions.get(admission.session_key)
        queue = self._pending_queues.get(admission.session_key)
        if source_admission is None:
            # The runner may have closed its source owner while the exact
            # backend handle is still finalizing. The caller can serialize a
            # new same-source run after that handle settles.
            logger.debug("Child follow-up arrived during backend settlement")
            return "settling"
        outcome = await source_admission.submit(message, followup_id=record.identifier)
        if outcome.callback_error is not None and outcome.followup_pending is not True:
            logger.debug("Busy child follow-up owner admission failed: {}", outcome.callback_error)
            return "refused"
        if outcome.followup_pending is False:
            return (
                "applied"
                if source_admission.followup_status.get(record.identifier) == "applied"
                else "recorded"
            )
        if outcome.followup_duplicate and record.identifier in source_admission.followup_queued:
            return "queued"
        if queue is not None:
            latest = tree.child(admission.child_id)
            if (
                latest is not None
                and latest.state == "active"
                and latest.current_run_id == intent.child_run_id
                and latest.state_sequence == intent.child_state_sequence
                and latest.control_epoch == intent.child_control_epoch
                and not tree.is_stopping(admission.child_id)
            ):
                try:
                    queue.put_nowait(message)
                except asyncio.QueueFull:
                    pass
                else:
                    source_admission.mark_followup_enqueued(record.identifier)
        return "queued"

    def _pending_child_followup_admission_is_current(
        self,
        key: str,
        record: PendingFollowupRecord,
    ) -> bool:
        """Recheck source and Stop authority immediately before the journal write."""
        intent = record.child_followup
        if intent is None or intent.child_key != key:
            return False
        tree = self._fork_dependencies.foreground_manager._delegation_tree
        current = tree.child(intent.child_id) if tree is not None else None
        if (
            tree is None
            or current is None
            or current.parent_key != intent.parent_key
            or current.parent_incarnation != intent.parent_incarnation
            or current.state != "active"
            or not current.holds_capacity
            or current.current_run_id != intent.child_run_id
            or current.state_sequence != intent.child_state_sequence
            or current.control_epoch != intent.child_control_epoch
            or tree.is_stopping(intent.child_id)
        ):
            logger.debug("Child follow-up intent no longer matches the live run")
            return False

        def current_source(
            source_key: str,
            store_identity: str,
            incarnation: str,
            generation: int,
        ) -> SourceSnapshot | None:
            backend = self.sessions.source_backend(source_key)
            if backend is None:
                return None
            snapshot = backend.source.load_source_snapshot(source_key)
            state = snapshot.state
            if (
                state.store_identity != store_identity
                or state.incarnation != incarnation
                or state.generation != generation
            ):
                return None
            return snapshot

        try:
            child_snapshot = current_source(
                key,
                intent.child_store_identity,
                intent.child_incarnation,
                intent.child_generation,
            )
            parent_snapshot = current_source(
                intent.parent_key,
                intent.parent_store_identity,
                intent.parent_incarnation,
                intent.parent_generation,
            )
            if child_snapshot is None or parent_snapshot is None:
                logger.debug("Child follow-up parent or child source lifetime changed")
                return False
            parent_child = tree.child_for_session(intent.parent_key)
            if parent_child is not None and (
                parent_child.state != "active"
                or not parent_child.holds_capacity
                or tree.is_stopping(parent_child.child_id)
            ):
                return False
            root_state = current.root_source_state
            if root_state is None:
                return False
            root_snapshot = current_source(
                current.root_key,
                root_state.store_identity,
                root_state.incarnation,
                root_state.generation,
            )
            if root_snapshot is None:
                logger.debug("Child follow-up root source lifetime changed")
                return False
            parent_events = [
                event for event in parent_snapshot.events
                if event.get("_event_id") == intent.parent_tool_event_id
            ]
            if len(parent_events) != 1:
                logger.debug("Child follow-up parent tool intent event is missing")
                return False
            parent_event = parent_events[0]
            execution_ids_value: object = parent_event.get("_execution_ids")
            calls_value: object = parent_event.get("tool_calls")
            if (
                parent_event.get("role") != "assistant"
                or parent_event.get("_run_id") != intent.parent_run_id
                or not isinstance(execution_ids_value, list)
                or not isinstance(calls_value, list)
            ):
                logger.debug("Child follow-up parent tool intent execution changed")
                return False
            execution_ids = cast(list[object], execution_ids_value)
            calls = cast(list[object], calls_value)
            if (
                intent.parent_dispatch_ordinal >= len(execution_ids)
                or execution_ids[intent.parent_dispatch_ordinal] != intent.parent_execution_id
                or intent.parent_dispatch_ordinal >= len(calls)
            ):
                return False
            call_value = calls[intent.parent_dispatch_ordinal]
            if not isinstance(call_value, dict):
                return False
            call = cast(dict[str, object], call_value)
            function_value = call.get("function")
            if not isinstance(function_value, dict):
                logger.debug("Child follow-up parent tool call is malformed")
                return False
            function = cast(dict[str, object], function_value)
            arguments: object = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = cast(object, json.loads(arguments))
                except (TypeError, ValueError):
                    logger.debug("Child follow-up parent tool arguments are malformed")
                    return False
            if not isinstance(arguments, dict):
                return False
            arguments_dict = cast(dict[str, object], arguments)
            matches = (
                function.get("name") == "followup_child"
                and arguments_dict.get("child_id") == intent.child_id
                and arguments_dict.get("content") == record.content
            )
            if not matches:
                logger.debug("Child follow-up parent tool arguments changed")
            return matches
        except Exception:
            logger.debug("Child follow-up owner validation failed")
            return False

    def _child_followup_is_current_for_consumption(
        self,
        key: str,
        record: PendingFollowupRecord,
    ) -> bool:
        """Reject stored child input after Stop or any source replacement."""
        intent = record.child_followup
        tree = self._fork_dependencies.foreground_manager._delegation_tree
        child = tree.child(intent.child_id) if tree is not None and intent is not None else None
        if (
            intent is None
            or tree is None
            or child is None
            or intent.child_key != key
            or child.child_id != intent.child_id
            or child.session_key != intent.child_key
            or child.parent_key != intent.parent_key
            or child.parent_incarnation != intent.parent_incarnation
            or child.state != "active"
            or not child.holds_capacity
            or child.control_epoch != intent.child_control_epoch
            or tree.is_stopping(intent.child_id)
        ):
            return False

        def source_is_current(
            source_key: str,
            store_identity: str,
            incarnation: str,
            generation: int,
        ) -> bool:
            backend = self.sessions.source_backend(source_key)
            if backend is None:
                return False
            state = backend.source.load_source_snapshot(source_key).state
            return (
                state.store_identity == store_identity
                and state.incarnation == incarnation
                and state.generation == generation
            )

        try:
            root_state = child.root_source_state
            return (
                source_is_current(
                    key,
                    intent.child_store_identity,
                    intent.child_incarnation,
                    intent.child_generation,
                )
                and source_is_current(
                    intent.parent_key,
                    intent.parent_store_identity,
                    intent.parent_incarnation,
                    intent.parent_generation,
                )
                and root_state is not None
                and source_is_current(
                    child.root_key,
                    root_state.store_identity,
                    root_state.incarnation,
                    root_state.generation,
                )
            )
        except Exception:
            return False

    def _seal_child_artifact_handoff(
        self,
        request: ChildTurnRequest,
        result: TurnResult,
    ) -> None:
        """Seal one prepared child receipt only on exact completed settlement."""
        receipt = result.artifact_handoff_receipt
        if receipt is None:
            return
        from kohaku.session.artifact import ArtifactValidationError

        if result.status is not RunStatus.COMPLETED or result.stop_reason != "completed":
            raise ArtifactValidationError(
                "Artifact handoff requires a completed child run"
            )
        backend = self.sessions.source_backend(request.admission.session_key)
        if backend is None:
            raise ArtifactValidationError("Artifact handoff child source is unavailable")
        receipt.seal_after_settlement(
            run_store=self.run_store,
            source_store=backend.source,
        )

    async def _reconcile_background_results_once(self) -> None:
        """Retry durable child result delivery after tree restore or a new turn."""
        if self._background_results_reconciled and self._uncertain_children_reconciled:
            return
        manager = self._fork_dependencies.foreground_manager
        if not self._uncertain_children_reconciled:
            try:
                _settled, remaining = await manager.reconcile_uncertain_children(
                    self.run_store,
                )
            except Exception:
                logger.exception("Uncertain child reconciliation failed")
            else:
                self._uncertain_children_reconciled = remaining == 0
        if self._background_results_reconciled:
            return
        try:
            await manager.recover_missing_background_results(self.run_store)
            _delivered, _stale, pending = await manager.reconcile_background_results()
        except Exception:
            logger.exception("Background child result reconciliation failed")
            return
        self._background_results_reconciled = pending == 0

    def _cancelled_child_run_is_settled(self, request: ChildTurnRequest) -> bool:
        """Require a terminal run and a healthy closed source before releasing capacity."""
        admission = request.admission
        if admission.source_state is None or request.run_id != admission.current_run_id:
            return False
        record = self.run_store.load(request.run_id)
        if (
            record is None
            or record.status is not RunStatus.CANCELLED
            or record.session_ref is None
            or record.session_ref.session_key != admission.session_key
            or record.session_ref.run_id != request.run_id
        ):
            return False
        stream_id = record.metadata.get("source_stream_id")
        if not isinstance(stream_id, str) or not stream_id:
            return False
        backend = self.sessions.source_backend(admission.session_key)
        if backend is None:
            return False
        try:
            snapshot = backend.source.load_source_snapshot(admission.session_key)
            checkpoint = backend.get_runtime_checkpoint_path(admission.session_key)
            metadata = snapshot.header["metadata"]
            return (
                snapshot.state.same_origin(admission.source_state)
                and "execution_lease" not in metadata
                and "execution_recovery_required" not in metadata
                and not checkpoint.exists()
                and not checkpoint.is_symlink()
                and not validate_execution_links(snapshot.events)
                and any(
                    event.get("_stream_id") == stream_id
                    and event.get("_run_id") == request.run_id
                    for event in snapshot.events
                )
            )
        except Exception:
            logger.exception(
                "Cancelled child run {} did not retain healthy owner evidence",
                request.run_id,
            )
            return False

    @staticmethod
    def _delegated_child_route(child: Any) -> tuple[str, str, dict[str, Any]] | None:
        """Return the root chat that displays *child*, with its display metadata."""
        request = current_request_context()
        if request is None or not request.chat_id:
            return None
        root_source = child.root_source_state
        route_channel = request.channel
        route_chat_id = request.chat_id
        if child.parent_key != child.root_key or request.channel == "delegated":
            root_key = child.root_key or child.parent_key
            if isinstance(root_key, str) and ":" in root_key:
                route_channel, route_chat_id = root_key.split(":", 1)
        outbound_metadata = dict(request.metadata or {})
        outbound_metadata.pop(WEBUI_DISPLAY_SOURCE_KEY, None)
        if (
            route_channel == "websocket"
            and root_source is not None
            and root_source.session_key == webui_session_key(route_chat_id)
        ):
            outbound_metadata[WEBUI_DISPLAY_SOURCE_KEY] = root_source
        return route_channel, route_chat_id, outbound_metadata

    def _delegated_child_live_events(self, request: ChildTurnRequest) -> EventSink | None:
        """Relay a child's live output to the root chat's read-only child view.

        The child's own channel output stays suppressed. The relay reaches the
        same WebUI audience that already receives the child's activity rows and
        may read its history, and it carries no persistence authority.
        """
        admission = request.admission
        route = self._delegated_child_route(admission)
        if route is None or route[0] != "websocket":
            return None
        channel, chat_id, _metadata = route
        bus = self.bus

        def frame(kind: DelegatedChildStreamKind, **fields: Any) -> DelegatedChildStreamEvent:
            return DelegatedChildStreamEvent(
                child_session_key=admission.session_key,
                child_id=admission.child_id,
                child_run_id=request.run_id,
                kind=kind,
                **fields,
            )

        async def publish(event: AgentEvent) -> None:
            relayed: DelegatedChildStreamEvent | None = None
            if isinstance(event, StreamDeltaEvent):
                if event.content:
                    relayed = frame("delta", content=event.content)
            elif isinstance(event, StreamEndEvent):
                relayed = frame("stream_end")
            elif isinstance(event, ProgressEvent):
                if event.reasoning_delta:
                    if event.content:
                        relayed = frame("reasoning_delta", content=event.content)
                elif event.reasoning_end:
                    relayed = frame("reasoning_end")
                elif event.tool_events or event.file_edit_events or event.tool_hint:
                    relayed = frame(
                        "progress",
                        content=event.content if event.tool_hint else "",
                        tool_hint=event.tool_hint,
                        tool_events=event.tool_events,
                        file_edit_events=event.file_edit_events,
                    )
            if relayed is None:
                return
            try:
                await bus.publish_event(relayed, channel=channel, chat_id=chat_id)
            except Exception:
                # Display relay only: the child's run must never fail on it.
                logger.debug("Delegated child {} live output was not relayed", admission.child_id)

        def accepts(event_type: type[AgentEvent]) -> bool:
            return issubclass(event_type, ProgressEvent | StreamDeltaEvent | StreamEndEvent)

        return EventSink(publish, accepts)

    async def _publish_delegated_child(self, child: Any) -> None:
        """Project one typed child reference into the parent chat activity."""
        request = current_request_context()
        route = self._delegated_child_route(child)
        if request is None or route is None:
            return
        parent_source = child.parent_source_state
        root_source = child.root_source_state
        child_source = child.source_state
        dependencies = getattr(self, "_fork_dependencies", None)
        tree = (
            dependencies.foreground_manager._delegation_tree
            if dependencies is not None else None
        )
        can_stop = False
        if child.live and tree is not None and not tree.is_stopping(child.child_id):
            try:
                current_parent = tree.source_state(child.parent_key)
                current_root = tree.source_state(child.root_key)
                can_stop = bool(
                    parent_source is not None
                    and current_parent is not None
                    and current_parent.same_origin(parent_source)
                    and root_source is not None
                    and current_root is not None
                    and current_root.same_origin(root_source)
                )
            except Exception:
                can_stop = False
        route_channel, route_chat_id, outbound_metadata = route
        await self.bus.publish_outbound(OutboundMessage(
            channel=route_channel,
            chat_id=route_chat_id,
            content="",
            event=DelegatedChildEvent(
                parent_session_key=child.parent_key,
                child_session_key=child.session_key,
                child_id=child.child_id,
                profile=child.profile,
                state=child.state,
                outcome=child.outcome,
                runtime_generation=child.runtime_generation,
                turn_id=(
                    str(request.metadata.get(WEBUI_TURN_METADATA_KEY))
                    if isinstance(request.metadata.get(WEBUI_TURN_METADATA_KEY), str)
                    else None
                ),
                task_label=child.task_label,
                task_label_truncated=child.task_label_truncated,
                result_summary=child.result_summary,
                result_summary_truncated=child.result_summary_truncated,
                duration_ms=child.duration_ms,
                step_count=child.step_count,
                parent_run_id=child.attempt_id,
                spawn_call_id=child.spawn_call_id,
                child_run_id=child.current_run_id,
                parent_store_identity=(
                    parent_source.store_identity if parent_source is not None else None
                ),
                parent_incarnation=(
                    parent_source.incarnation if parent_source is not None else None
                ),
                parent_generation=(
                    parent_source.generation if parent_source is not None else 0
                ),
                root_key=child.root_key,
                root_store_identity=(
                    root_source.store_identity if root_source is not None else None
                ),
                root_incarnation=(
                    root_source.incarnation if root_source is not None else None
                ),
                root_generation=(
                    root_source.generation if root_source is not None else 0
                ),
                child_store_identity=(
                    child_source.store_identity if child_source is not None else None
                ),
                child_incarnation=(
                    child_source.incarnation if child_source is not None else None
                ),
                child_generation=(
                    child_source.generation if child_source is not None else 0
                ),
                run_sequence=child.run_sequence,
                state_sequence=child.state_sequence,
                control_epoch=child.control_epoch,
                holds_capacity=child.holds_capacity,
                can_stop=can_stop,
                owned_work=child.holds_capacity,
                pending_approval_id=child.pending_approval_id,
                harness="claude_sdk" if child.harness == "claude_sdk" else None,
                model=child.model,
                reasoning_effort=child.reasoning_effort,
                blocked_run_id=child.blocked_run_id,
                result_disposition=(
                    child.background_result.state
                    if child.background_result is not None
                    else None
                ),
            ),
            metadata=outbound_metadata,
        ))
        await self._publish_stop_target_for_key(child.root_key)

    def run_state_for_key(self, key: str) -> RunStateSnapshot | None:
        """Return the same-process lifecycle state for one admitted root run."""
        if self.projects_observation_enabled:
            # Projects observation also reports non-steerable roots (cron,
            # heartbeat, /compact, SDK) so a project view sees every run.
            return self.run_control.snapshot(key)
        handle = self.run_control.active_run(key)
        return self.run_control.snapshot(key) if handle is not None and handle.steer_mailbox is not None else None

    async def _publish_run_state_for_key(self, key: str) -> None:
        """Publish the current run identity or an idle state to the WebUI bus."""
        chat_id = webui_chat_id(key)
        if chat_id is None:
            return
        if not self.projects_observation_enabled:
            handle = self.run_control.active_run(key)
            if handle is not None and handle.steer_mailbox is None:
                return
        try:
            await self.bus.publish_event(
                RunStateEvent(run_state=self.run_state_for_key(key)),
                channel="websocket",
                chat_id=chat_id,
            )
        except Exception:
            logger.debug("Run lifecycle event could not be queued for {}", key)

    async def _handle_plan_state_changed(self, event: PlanStateChanged) -> None:
        session_key = event.context.session_key
        if (
            not session_key
            or not event.store_identity
            or not event.incarnation
            or event.generation is None
            or not event.run_id
        ):
            return
        origin = RunDirectionOrigin(
            store_identity=event.store_identity,
            session_key=session_key,
            incarnation=event.incarnation,
            generation=event.generation,
            turn_id=event.turn_id,
            run_id=event.run_id,
        )
        if self.run_control.observe_plan(session_key, origin, event.items) is not None:
            await self._publish_run_state_for_key(session_key)

    async def _update_run_approval_state(self, key: str, run_id: str, waiting: bool) -> None:
        state = "waiting_approval" if waiting else "running"
        if self.run_control.set_state(key, run_id, state) is not None:
            await self._publish_run_state_for_key(key)

    def resolve_run_approval(self, key: str, decision: ApprovalDecision) -> bool:
        """Resolve an exact decision from an authenticated control route."""
        return self.external_harness.approvals.resolve(decision, control_session_key=key)

    def pending_approvals_for_key(self, session_key: str) -> tuple[AuthoritativeLiveApproval, ...]:
        """Aggregate live pending approvals for *session_key* from authoritative owners."""
        if not isinstance(cast(object, session_key), str) or not session_key:
            return ()
        tree = self._fork_dependencies.foreground_manager._delegation_tree
        results: list[AuthoritativeLiveApproval] = []
        seen_ids: set[str] = set()

        for live in self.external_harness.approvals.pending_for_session(session_key):
            if live.approval_id in seen_ids:
                continue
            child = tree.child_for_session(live.session_key) if tree is not None else None
            if child is not None and (tree is not None and tree.is_stopping(child.child_id)):
                continue
            active = self.run_control.active_run(live.session_key)
            is_child = child is not None or live.control_session_key != live.session_key
            if is_child:
                kind = "delegated_child"
            elif active is not None and active.run_id == live.run_id and active.harness_kind == "native":
                kind = "native"
            else:
                kind = "external_harness"
            turn_id = active.turn_id if active is not None and active.run_id == live.run_id else None
            seen_ids.add(live.approval_id)
            results.append(AuthoritativeLiveApproval(
                approval_id=live.approval_id,
                control_session_key=live.control_session_key,
                session_key=live.session_key,
                session_incarnation=live.session_incarnation,
                run_id=live.run_id,
                effect_id=live.effect_id,
                generation=live.generation,
                summary=live.summary,
                kind=kind,
                turn_id=turn_id,
                tool_name=live.tool_name,
                command=live.command,
                save_exclusion_command=live.save_exclusion_command,
                child_id=child.child_id if child is not None else None,
            ))

        for pending in self.approval_admission.pending_for_key(session_key):
            if pending.approval_id in seen_ids:
                continue
            active = self.run_control.active_run(pending.session_key)
            if active is not None and active.run_id == pending.run_id and active.cancel_requested:
                continue
            child = tree.child_for_session(pending.session_key) if tree is not None else None
            if child is not None:
                if (
                    child.state != "waiting_approval"
                    or not child.holds_capacity
                    or child.pending_approval_id != pending.approval_id
                    or (pending.run_id is not None and child.blocked_run_id != pending.run_id)
                    or (tree is not None and tree.is_stopping(child.child_id))
                ):
                    continue
                kind = "delegated_child"
                control_key = child.root_key
                child_id: str | None = child.child_id
            elif pending.session_key != session_key:
                kind = "delegated_child"
                control_key = session_key
                child_id = None
            else:
                kind = "native"
                control_key = session_key
                child_id = None
            seen_ids.add(pending.approval_id)
            results.append(AuthoritativeLiveApproval(
                approval_id=pending.approval_id,
                control_session_key=control_key,
                session_key=pending.session_key,
                session_incarnation=pending.session_incarnation,
                run_id=pending.run_id,
                effect_id=pending.effect_id,
                generation=pending.generation,
                summary=pending.summary,
                kind=kind,
                turn_id=pending.turn_id,
                save_exclusion_command=pending.saveable_command(),
                child_id=child_id,
            ))

        if tree is not None and tree._recovery_error is None:
            for child in tuple(tree._children.values()):
                if child.root_key != session_key and child.session_key != session_key:
                    continue
                if (
                    child.state != "waiting_approval"
                    or not child.holds_capacity
                    or not child.pending_approval_id
                    or child.pending_approval_id in seen_ids
                    or tree.is_stopping(child.child_id)
                ):
                    continue
                seen_ids.add(child.pending_approval_id)
                source_state = child.source_state
                results.append(AuthoritativeLiveApproval(
                    approval_id=child.pending_approval_id,
                    control_session_key=child.root_key,
                    session_key=child.session_key,
                    session_incarnation=source_state.incarnation if source_state is not None else None,
                    run_id=child.blocked_run_id or child.current_run_id,
                    effect_id=child.pending_effect_id,
                    generation=(
                        source_state.generation if source_state is not None else child.runtime_generation
                    ),
                    summary=child.pending_summary or "risky action",
                    kind="delegated_child",
                    child_id=child.child_id,
                ))

        return tuple(results)

    async def steer_run_target(self, target: RunStopTarget, prompt: str) -> bool:
        """Route an authenticated Steer request to the exact session run."""
        key = webui_session_key(target.chat_id)
        handle = self.run_control.active_run(key)
        if handle is None:
            return False
        metadata: dict[str, Any] = {
            "webui": True,
            WEBUI_REQUEST_INTENT_METADATA_KEY: "steer",
            WEBUI_TARGET_TURN_METADATA_KEY: target.turn_id,
            WEBUI_DISPLAY_ON_COMMIT_KEY: True,
        }
        if handle.workspace_scope is not None:
            metadata[WORKSPACE_SCOPE_METADATA_KEY] = handle.workspace_scope
        message = InboundMessage(
            channel="websocket", sender_id="webui", chat_id=target.chat_id,
            content=prompt, metadata=metadata,
        )
        return await self.run_control.enqueue_steer(
            key, message, turn_id=target.turn_id, exact_target=target,
        )

    def _has_current_steer_full_reference(self, key: str, message: InboundMessage) -> bool:
        """Return whether a steer message carries a live Full-access grant for *key*."""
        steer_full_ref = full_permission_from_message(message)
        if steer_full_ref is None or steer_full_ref.session_key != key:
            return False
        permission_owner = getattr(self.sessions, "desktop_permissions", None)
        return (
            permission_owner is not None
            and permission_owner.is_current_full_reference(steer_full_ref)
        )

    async def _admit_run_steer(
        self, key: str, run_id: str, message: InboundMessage,
    ) -> bool:
        """Save guidance with the active source owner before putting it in the mailbox."""
        handle = self.run_control.active_run(key)
        if handle is None or handle.run_id != run_id:
            return False
        async with handle.steer_admission:
            if self.run_control.active_run(key) is not handle or handle.cancel_requested or not handle.can_steer:
                return False
            mailbox = handle.steer_mailbox
            if mailbox is None or mailbox.full():
                return False
            upgraded_scope: dict[str, object] | None = None
            if handle.workspace_scope is not None:
                scope = message.metadata.get(WORKSPACE_SCOPE_METADATA_KEY)
                if scope is not None and scope != handle.workspace_scope:
                    scope_dict = (
                        cast(dict[str, object], scope)
                        if isinstance(scope, dict)
                        else None
                    )
                    is_same_project_full_upgrade = (
                        scope_dict is not None
                        and scope_dict.get("access_mode") == "full"
                        and handle.workspace_scope.get("access_mode") == "restricted"
                        and scope_dict.get("project_path") == handle.workspace_scope.get("project_path")
                        and self._has_current_steer_full_reference(key, message)
                    )
                    if not is_same_project_full_upgrade or scope_dict is None:
                        return False
                    upgraded_scope = dict[str, object](scope_dict)
                    message.metadata[WORKSPACE_SCOPE_METADATA_KEY] = dict(upgraded_scope)
                else:
                    message.metadata[WORKSPACE_SCOPE_METADATA_KEY] = dict(handle.workspace_scope)
            admission = self._source_activity_admissions.get(key)
            identifier: str | None = None
            if admission is not None:
                from kohaku.webui.metadata import WEBUI_SOURCE_TOKEN_METADATA_KEY

                token = message.metadata.get(WEBUI_SOURCE_TOKEN_METADATA_KEY)
                if token is not None and token != InputAttemptSource.from_state(admission.source_state).token:
                    return False
                identifier = mint_pending_followup_id(message)
                try:
                    outcome = await self._admit_pending_activity(key, message, followup_id=identifier)
                except Exception:
                    logger.exception("Steer admission failed for {}", key)
                    return False
                if outcome.followup_pending is not True:
                    return False
                if outcome.followup_duplicate and identifier in admission.followup_queued:
                    if upgraded_scope is not None:
                        handle.workspace_scope = upgraded_scope
                    return True
            if self.run_control.active_run(key) is not handle or handle.cancel_requested:
                return False
            try:
                mailbox.put_nowait(message)
            except asyncio.QueueFull:
                if admission is not None:
                    self._pending_republish.setdefault(key, []).append(message)
                    if upgraded_scope is not None:
                        handle.workspace_scope = upgraded_scope
                    return True
                return False
            if upgraded_scope is not None:
                handle.workspace_scope = upgraded_scope
            if admission is not None and identifier is not None:
                admission.mark_followup_enqueued(identifier)
            return True

    async def stop_run_target(self, target: RunStopTarget) -> bool:
        """Route an authenticated WebUI identity through the existing Stop owner."""
        key = webui_session_key(target.chat_id)
        handle = self.run_control.active_run(key)
        if (
            handle is None
            or handle.state == "stopping"
            or handle.source_incarnation != target.source_incarnation
            or handle.turn_id != target.turn_id
            or handle.run_id != target.run_id
        ):
            return False
        current_target = self.stop_target_for_key(key)
        try:
            expectation = parse_stop_expectation(current_target) if current_target is not None else None
        except (TypeError, ValueError):
            expectation = None
        transient_session = self.sessions.get_cached(key)
        transient_identity = (
            current_target is None
            and transient_session is not None
            and not transient_session.policy.persist
            and transient_session.incarnation == target.source_incarnation
        )
        if expectation is None:
            if not transient_identity:
                return False
        elif (
            not expectation.active_root_present
            or expectation.active_turn_id != target.turn_id
            or expectation.active_root_run_ids != (target.run_id,)
            or expectation.source.incarnation != target.source_incarnation
        ):
            return False
        from kohaku.bus.events import INBOUND_META_STOP_EXPECTATION
        from kohaku.command.builtin import cmd_stop

        metadata: dict[str, object] = {
            WEBUI_TURN_METADATA_KEY: target.turn_id,
            WEBUI_TARGET_TURN_METADATA_KEY: target.turn_id,
            INBOUND_META_RUN_STOP_TARGET: target,
        }
        if expectation is not None:
            metadata[INBOUND_META_STOP_CLIENT] = True
            metadata[INBOUND_META_STOP_EXPECTATION] = expectation
        message = InboundMessage(
            channel="websocket",
            sender_id="webui",
            chat_id=target.chat_id,
            content="/stop",
            metadata=metadata,
        )
        response = await cmd_stop(CommandContext(
            msg=message,
            session=None,
            key=key,
            raw="/stop",
            loop=self,
        ))
        return response.metadata.get("webui_run_stop_status") == "accepted"

    def _workspace_focus_owner(self) -> WorkspaceFocusOwner | None:
        from kohaku.context_repo.catalog import RepositoryCatalog
        from kohaku.session.workspace_focus import WorkspaceFocusOwner

        grants = self._fork_dependencies.resource_policy.folder_grants
        if grants is None:
            return None
        return WorkspaceFocusOwner(
            sessions=self.sessions,
            agent_home=self.workspace,
            grants=grants,
            policy=self._fork_dependencies.resource_policy,
            catalog=RepositoryCatalog.for_workspace(
                self.workspace,
                sessions_root=self.sessions.sessions_root,
            ),
            bus=self.bus,
            run_control=self.run_control,
        )

    def set_project_root_resolver(
        self,
        resolver: Callable[[RequestContext, Path], Awaitable[Path | None]] | None,
    ) -> None:
        """Configure the async resolver that maps a linked session + folder to its project root."""
        self._project_root_resolver = resolver

    def register_runtime_context_provider(
        self,
        provider: RuntimeContextProvider,
    ) -> Callable[[], None]:
        """Register a per-turn context provider and return an unsubscribe callback."""
        if provider in self._runtime_context_providers:
            return lambda: None
        self._runtime_context_providers.append(provider)

        def _unsubscribe() -> None:
            with suppress(ValueError):
                self._runtime_context_providers.remove(provider)

        return _unsubscribe

    async def submit_cron_turn(self, msg: InboundMessage) -> OutboundMessage | None:
        return await self._cron_turns.submit(msg)

    async def submit_local_trigger_turn(self, msg: InboundMessage) -> OutboundMessage | None:
        return await self._local_trigger_turns.submit(msg)

    def restore_process_continuation_full_access(
        self,
        session_key: str,
        source_state: SourceState,
    ) -> WorkspaceFullAccessReference | None:
        """Rehydrate a WebUI session's saved Full access for a process continuation when safe."""
        if webui_chat_id(session_key) is None:
            return None
        current = self.sessions.read_existing_canonical_source(session_key)
        if current is None or not current[1].state.same_origin(source_state):
            return None
        state = current[1].state
        source_binding: PermissionSourceBinding = {
            "store_identity": state.store_identity,
            "incarnation": state.incarnation,
            "generation": state.generation,
        }
        metadata = current[1].header.get("metadata")
        if not isinstance(metadata, Mapping):
            return None
        resolved_metadata = cast(Mapping[object, object], metadata)
        if (
            resolved_metadata.get("webui") is not True
            or persisted_permission_mode_from_metadata(
                resolved_metadata,
                expected_source=source_binding,
            )
            != "full"
        ):
            return None
        if self.exec_config.sandbox:
            return None
        from kohaku.agent.tools.native_process import native_supervisor_available
        from kohaku.security.folder_grants import FolderGrantsUnavailableError

        if not native_supervisor_available():
            return None
        grants = self._fork_dependencies.resource_policy.folder_grants
        if grants is None:
            return None
        try:
            grants.snapshot()
        except FolderGrantsUnavailableError:
            return None

        def full_process_counts() -> tuple[int, int]:
            return grants.session_native_process_counts(
                session_key=session_key,
                kind="chat_full",
            )

        return self.sessions.desktop_permissions.restore_full(
            session_key=session_key,
            source_binding=source_binding,
            persistent=True,
            configured_sandbox=False,
            supervisor_available=True,
            stores_healthy=True,
            process_counts=full_process_counts,
        )

    def install_process_completion_sink(self, sink: ExecCompletionSink) -> None:
        """Attach the gateway-owned process edge; direct SDK use stays explicit."""
        self._exec_session_manager.install_completion_sink(sink)

    async def _publish_automation_turn(self, msg: InboundMessage) -> None:
        await self.bus.publish_inbound(msg)

    async def _dispatch_automation_turn(self, msg: InboundMessage) -> None:
        await self._dispatch(msg)

    def pending_cron_job_ids_for_session(self, session_key: str) -> set[str]:
        return self._cron_turns.pending_job_ids_for_session(session_key)

    def pending_local_trigger_ids_for_session(self, session_key: str) -> set[str]:
        return self._local_trigger_turns.pending_trigger_ids_for_session(session_key)

    async def _publish_next_deferred_automation_turn(self, session_key: str) -> None:
        await publish_next_deferred_turn(
            deferred_queues=self._deferred_automation_turns,
            publish_inbound=self.bus.publish_inbound,
            session_key=session_key,
        )

    def _cancel_deferred_process_turns(
        self,
        session_key: str,
        *,
        process_id: str | None = None,
        reason: str = "owner_cancelled",
    ) -> int:
        """Cancel queued or deferred background-process continuations for *session_key*."""
        cancelled: list[InboundMessage] = []
        queue = self._deferred_automation_turns.get(session_key)
        if queue:
            kept: list[InboundMessage] = []
            for item in queue:
                matches = item.sender_id == "system:process" and (
                    process_id is None or item.metadata.get("process_id") == process_id
                )
                if matches:
                    cancelled.append(item)
                else:
                    kept.append(item)
            if kept:
                self._deferred_automation_turns[session_key] = kept
            else:
                self._deferred_automation_turns.pop(session_key, None)
        pending = self._pending_queues.get(session_key)
        if pending is not None and not pending.empty():
            pending_kept: list[InboundMessage] = []
            while not pending.empty():
                item = pending.get_nowait()
                matches = item.sender_id == "system:process" and (
                    process_id is None or item.metadata.get("process_id") == process_id
                )
                if matches:
                    cancelled.append(item)
                else:
                    pending_kept.append(item)
            for item in pending_kept:
                pending.put_nowait(item)
        if not cancelled:
            return 0
        error = ProcessContinuationCancelledError(reason)
        for item in cancelled:
            self._local_trigger_turns.complete(item, error=error)
        return len(cancelled)

    def cancel_deferred_process_turn(
        self,
        session_key: str,
        process_id: str,
        *,
        reason: str = "consumed_by_foreground",
    ) -> bool:
        """Drop a pending background wakeup for *process_id* after foreground consumption."""
        return self._cancel_deferred_process_turns(
            session_key, process_id=process_id, reason=reason,
        ) > 0

    def _try_inject_busy_process_completion(
        self, msg: InboundMessage, effective_key: str,
    ) -> bool:
        """Inject a background process completion directly into an active native turn."""
        if msg.sender_id != "system:process":
            return False
        queue = self._pending_queues.get(effective_key)
        if queue is None:
            return False
        handle = self.run_control.active_run(effective_key)
        if handle is None or handle.harness_kind != "native" or handle.cancel_requested:
            return False
        if msg.source_state is not None:
            current_source = self.sessions.read_existing_canonical_source(effective_key)
            if current_source is None or not current_source[1].state.same_origin(msg.source_state):
                return False
        if msg.workspace_scope is not None:
            active_scope = handle.workspace_scope
            if active_scope is None:
                session = self.sessions.get_cached(effective_key)
                raw_scope = (
                    session.metadata.get(WORKSPACE_SCOPE_METADATA_KEY)
                    if session is not None
                    else None
                )
                active_scope = (
                    cast(dict[str, object], raw_scope)
                    if isinstance(raw_scope, dict)
                    else None
                )
            active_project = (
                active_scope["project_path"]
                if active_scope is not None and isinstance(active_scope.get("project_path"), str)
                else str(self.workspace)
            )
            active_access = (
                active_scope["access_mode"]
                if active_scope is not None and isinstance(active_scope.get("access_mode"), str)
                else (
                    "restricted"
                    if self.workspace_scopes.default_restrict_to_workspace
                    else "full"
                )
            )
            if (
                active_project != str(msg.workspace_scope.project_path)
                or active_access != msg.workspace_scope.access_mode
            ):
                return False
        try:
            queue.put_nowait(msg)
        except asyncio.QueueFull:
            return False
        logger.info(
            "Injected background process completion into active session {}",
            effective_key,
        )
        return True

    def _persist_user_message_early(
        self,
        msg: InboundMessage,
        session: Session,
        runtime_context_blocks: list[RuntimeContextBlock] | None = None,
        *,
        run_id: str | None = None,
        trace_owner: TurnContext | None = None,
        **kwargs: Any,
    ) -> bool:
        """Persist the triggering user message before the turn starts.

        Returns True if the message was persisted.
        """
        run_context = trace_owner.run_context if trace_owner is not None else None
        if not turn_continuation.should_persist_user_message(msg.metadata):
            return False
        media_paths = [
            path
            for path in (msg.media or [])
            if isinstance(cast(object, path), str) and path
        ]
        content_value = cast(object, msg.content)
        has_text = isinstance(content_value, str) and content_value.strip()
        runtime_context_meta = runtime_history_metadata(runtime_context_blocks or ())
        if has_text or media_paths or runtime_context_meta:
            extra: dict[str, Any] = ({"media": list(media_paths)} if media_paths else {}) | agent_context.session_extra(msg.metadata)
            extra.update(kwargs)
            if msg.metadata.get("webui") is True and msg.metadata.get("approval_decision") is not None:
                extra[HIDDEN_HISTORY_META] = {"kind": "approval_decision"}
            text = content_value if isinstance(content_value, str) else ""
            text_override, automation_extra = automation_history_overrides(msg.metadata)
            if text_override is not None:
                text = text_override
            extra.update(automation_extra)
            if runtime_context_meta is not None:
                extra[RUNTIME_CONTEXT_HISTORY_META] = runtime_context_meta
            extra.pop("_run_id", None)
            if run_id:
                extra["_run_id"] = run_id
            attachments = getattr(msg, "attachments", ()) or ()
            if attachments:
                extra["attachments"] = [record.to_dict() for record in attachments]
                extra.pop("media", None)
            run_context = trace_owner.run_context if trace_owner is not None else None
            writer = run_context.source_writer if run_context is not None else None
            if writer is not None and run_context is not None:
                request = run_context.request
                # Approval expansion/runtime instructions stay in the projection.
                original = request.content if request is not None else text
                if request is not None and msg.content.startswith(request.content):
                    # Preserve normalized document references added during restore.
                    original = msg.content
                _, automation = automation_history_overrides(msg.metadata)
                source_extra = {key: value for key, value in extra.items()
                                if key not in {"_run_id", "media"}}
                retained_media = (
                    list(request.media)
                    if request is not None and request.media
                    else media_paths
                )
                if msg.is_user_input and retained_media:
                    # Normalize the original input, not its approval/runtime expansion.
                    original, retained_media = reference_non_image_attachments(original, retained_media)
                if pending_followup_id(msg) is not None and request is not None:
                    child_followup = pending_child_followup(msg)
                    if (
                        child_followup is not None
                        and not self._child_followup_is_current_for_consumption(
                            session.key,
                            source_pending_followup_record(msg),
                        )
                    ):
                        raise RuntimeError(
                            "Canonical child follow-up was fenced before source consumption"
                        )
                    if child_followup is not None:
                        run_context.child_followup_continuation = True
                    original_message = dataclasses.replace(
                        msg, content=request.content,
                        attachments=getattr(msg, "attachments", ()),
                        metadata=dict(request.metadata),
                    )
                    copy_pending_followup_proof(msg, original_message)
                    binding = writer.consume_pending_followup(
                        source_pending_followup_record(original_message),
                        {"role": "user", "content": original},
                        runtime_history=runtime_context_meta,
                    )
                    activity_admission = self._source_activity_admissions.get(session.key)
                    if activity_admission is not None and binding.followup_id is not None:
                        activity_admission.mark_followup_consumed(binding.followup_id)
                    entry = next(event for event in writer.committed_events
                                 if event["_event_id"] == binding.event_id)
                else:
                    source_input = {**source_extra, "role": "user", "content": original,
                        **({"media": retained_media} if retained_media and not attachments else {}),
                        **automation,
                        **({"_command": True} if kwargs.get("_command") else {})}
                    attempt = request.metadata.get(INPUT_ATTEMPT_METADATA_KEY) if request else None
                    if type(attempt) is InputAttempt:
                        admission = writer.admit_input(source_input, attempt)
                        if admission.disposition != "committed":
                            raise InputAttemptConflictError("Input attempt changed during admission")
                        run_context.input_attempt_admission = admission
                        entry = next(event for event in writer.committed_events
                                     if event["_event_id"] == admission.proof.event_id)
                    else:
                        entry = writer.append_message(source_input)
                run_context.source_input_event_id = entry["_event_id"]
                self._capture_trace_row(trace_owner, entry, is_input=True)
                return True
            session.add_message("user", text, **extra)
            self._capture_trace_row(trace_owner, session.messages[-1], is_input=True)
            self._mark_pending_user_turn(session)
            followup_id = msg.metadata.get(PENDING_FOLLOWUP_ID_KEY)
            if isinstance(followup_id, str) and followup_id:
                acknowledge_pending_followups(session, [followup_id])
            self.sessions.save(session)
            return True
        return False

    def _build_transcript_input(self, ctx: TurnContext) -> TranscriptInput:
        """Capture the persisted history and fresh input as separate transcript parts."""
        assert ctx.session is not None
        return TranscriptInput(
            history=ctx.history,
            current_message=ctx.msg.content,
            media=ctx.msg.media if ctx.kind is TurnKind.USER and ctx.msg.media else None,
            session_summary=ctx.pending_summary,
            runtime_context_blocks=ctx.runtime_context_blocks,
            include_skill_context=False,
        )

    def _request_context_for_turn(self, ctx: TurnContext) -> RequestContext:
        assert ctx.session is not None
        scope = ctx.msg.workspace_scope or self.workspace_scopes.for_turn(
            channel=ctx.delivery.route.channel,
            message_metadata=ctx.msg.metadata,
            session_metadata=ctx.session.metadata,
        )
        route_source = ctx.delivery.route.metadata.get(WEBUI_DISPLAY_SOURCE_KEY)
        source_state = (
            ctx.run_context.execution_owner.read_snapshot().state
            if ctx.run_context is not None and ctx.run_context.execution_owner is not None
            else (route_source if isinstance(route_source, SourceState) else None)
        )
        managed_webui_origin = bool(
            ctx.run_context is not None and ctx.run_context.managed_webui_origin
        )
        persistent_session = ctx.session.policy.persist and not ctx.ephemeral
        if ctx.run_context is not None and ctx.run_context.persistent_root_session is not None:
            persistent_session = persistent_session and ctx.run_context.persistent_root_session
        return RequestContext(
            channel=ctx.delivery.route.channel,
            chat_id=ctx.delivery.route.chat_id,
            message_id=ctx.msg.metadata.get("message_id"),
            session_key=ctx.session_key,
            original_user_text=ctx.original_user_text,
            runtime=ctx.runtime,
            metadata=dict(ctx.msg.metadata or {}),
            attributes=dict(ctx.attributes),
            sender_id=ctx.msg.sender_id,
            turn_id=ctx.turn_id,
            workspace=scope.project_path,
            workspace_scope=scope,
            persistent_session=persistent_session,
            managed_webui_origin=managed_webui_origin,
            source_state=source_state,
            media_root=self.media_root,
        )

    async def _resolve_runtime_context_for_turn(
        self,
        ctx: TurnContext,
    ) -> list[RuntimeContextBlock]:
        assert ctx.request_context is not None
        if ctx.run_context is not None and ctx.run_context.internal_system_prompt is not None:
            return [routing_runtime_context(None, None, self.context.timezone)]
        if ctx.kind is TurnKind.SYSTEM:
            return []
        normal_input = not turn_continuation.internal_continuation_inbound(ctx.msg.metadata)
        blocks = await self._resolve_runtime_context_for_request(
            ctx.request_context,
            ctx.tools if ctx.tools is not None else self.tools,
            include_routing_context=normal_input,
            include_skill_context=(
                normal_input
                and (ctx.run_context is None or ctx.run_context.internal_include_skill_context)
            ),
        )
        surface = ctx.tool_surface
        if surface is not None and normal_input:
            if explicit_goal_requested(ctx.msg.metadata):
                surface.activate(["create_goal", "update_goal", "update_plan"])
            self._activate_request_tools(surface, ctx.request_context, blocks)
        task_reference = (
            ctx.run_context.workspace_task_reference
            if ctx.run_context is not None
            else None
        )
        if (
            task_reference is not None
            and task_reference.roots
            and self.sessions.desktop_permissions.is_current_task_reference(task_reference)
        ):
            lines = [
                (
                    "One-time folder access granted for this task: "
                    f"{runtime_metadata_value(root.path)} "
                    f"(file_access={root.file_access}, "
                    f"commands={'allowed' if root.commands else 'denied'}). "
                    "Use explicit paths inside this folder; the chat's Working in workspace is unchanged."
                )
                for root in task_reference.roots
            ]
            blocks.append(
                RuntimeContextBlock("workspace_task_access", wrap_runtime_context_lines(lines))
            )
        return blocks

    @staticmethod
    def _activate_request_tools(
        surface: ToolSurface, request: RequestContext, blocks: list[RuntimeContextBlock],
    ) -> None:
        if any(block.source == "cli_apps" for block in blocks):
            surface.activate(["run_cli_app"])
        presets: object = request.metadata.get("mcp_presets")
        if not isinstance(presets, list):
            return
        for item in cast(list[object], presets)[:8]:
            if isinstance(item, dict):
                name = cast(dict[object, object], item).get("name")
                if isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", name):
                    surface.requested_namespaces.add(f"mcp:{name.lower()}")
        if hints := surface.activate_requested_namespaces():
            blocks.append(RuntimeContextBlock("tool_discovery", wrap_runtime_context_lines([
                f'MCP preset attached. Use tool_search with namespace="{runtime_metadata_value(name)}".'
                for name in hints
            ])))

    async def _resolve_project_root(
        self,
        request: RequestContext,
        active_folder: Path,
    ) -> Path | None:
        resolved_active = active_folder.expanduser().resolve(strict=False)
        scope = request.workspace_scope
        if scope is not None and scope.project_root is not None:
            candidate = scope.project_root.expanduser().resolve(strict=False)
            if candidate != resolved_active and resolved_active.is_relative_to(candidate):
                return candidate
        resolver = getattr(self, "_project_root_resolver", None)
        if resolver is None:
            return None
        try:
            candidate = await resolver(request, resolved_active)
        except Exception:
            return None
        if candidate is None:
            return None
        resolved_candidate = candidate.expanduser().resolve(strict=False)
        if resolved_candidate != resolved_active and resolved_active.is_relative_to(resolved_candidate):
            return resolved_candidate
        return None

    def _discover_external_parent_instructions(
        self,
        active_folder: Path,
        project_root: Path | None,
    ) -> str:
        if project_root is None or not active_folder.is_dir():
            return ""
        policy_obj = self._fork_dependencies.resource_policy
        managed = bool(policy_obj.managed_mode)

        def _validate(path: Path) -> None:
            resolved = path.resolve()
            if not resolved.is_relative_to(path.parent.resolve()):
                raise PermissionError("Prompt file resolves outside its source folder.")
            if managed:
                policy_obj.validate_path(
                    resolved,
                    "read",
                    managed=True,
                    allow_folder_grants=policy_obj.folder_grants_allowed,
                )

        return discover_project_instructions(
            self.workspace,
            active_folder,
            project_root=project_root,
            exclude_leaf=True,
            validator=_validate,
        )

    async def _resolve_runtime_context_for_request(
        self,
        request: RequestContext,
        tools: ToolRegistry,
        *,
        include_skill_context: bool = True,
        include_routing_context: bool = True,
        include_external_parent_instructions: bool = False,
        resolved_project_root: Path | None = None,
    ) -> list[RuntimeContextBlock]:
        providers = [
            *tools.get_runtime_context_providers(),
            *self._runtime_context_providers,
        ]
        blocks: list[RuntimeContextBlock] = []
        if include_routing_context:
            blocks.append(routing_runtime_context(request.channel, request.chat_id, self.context.timezone))
            if hint := render_template(
                "agent/_snippets/format_hint.md", channel=request.channel
            ).strip():
                blocks.append(RuntimeContextBlock("channel_format", hint, "persist_compact"))
            active_folder = (
                request.workspace_scope.project_path
                if request.workspace_scope is not None
                else request.workspace
            )
            if active_folder is not None:
                project_root = resolved_project_root
                if project_root is None:
                    project_root = await self._resolve_project_root(request, active_folder)
                parent_instructions = (
                    self._discover_external_parent_instructions(active_folder, project_root)
                    if include_external_parent_instructions
                    else ""
                )
                blocks.append(build_workspace_continuity_block(
                    active_folder,
                    project_root=project_root,
                    parent_instructions=parent_instructions,
                ))
        blocks.extend(runtime_context_blocks_from_metadata(request.metadata))
        blocks.extend(await resolve_runtime_context(providers, request))
        envelope = PromptCompiler.build_turn_envelope(
            blocks, turn_kind=TurnKind.USER, include_skill_context=include_skill_context,
            user_text=request.original_user_text or "",
            explicit_skill=self.context.skills.build_explicit_skill_runtime_context,
        )
        return list(envelope.blocks)

    async def _dispatch_command_inline(
        self,
        msg: InboundMessage,
        key: str,
        raw: str,
        dispatch_fn: Callable[[CommandContext], Awaitable[OutboundMessage | None]],
    ) -> None:
        """Dispatch a command directly from the run() loop and publish the result."""
        if normalize_command_text(raw).lower() == "/compact":
            # Compaction must wait for the active turn to commit its session.
            self._enqueue_bus_dispatch(msg, key)
            # Enter dispatch's cancellation handler before consuming a queued /stop.
            await asyncio.sleep(0)
            return

        async def dispatch_and_publish() -> None:
            ctx = CommandContext(msg=msg, session=None, key=key, raw=raw, loop=self)
            result = await dispatch_fn(ctx)
            if result:
                await self.bus.publish_outbound(result)
            else:
                logger.warning("Command '{}' matched but dispatch returned None", raw)

        # A shell command may run for up to the configured exec timeout. Keep
        # the inbound consumer responsive when it runs beside an active turn.
        if (msg.metadata or {}).get(INBOUND_META_USER_SHELL) is True:
            self.schedule_background(dispatch_and_publish())
            return
        await dispatch_and_publish()

    async def execute_user_shell_command(self, ctx: CommandContext) -> OutboundMessage:
        """Execute one trusted user command with the active workspace policy."""
        metadata = dict(ctx.msg.metadata or {})
        tool = self.tools.get("exec")
        if tool is None:
            content = "Shell execution is disabled in this nanobot configuration."
        else:
            session = ctx.session or self.sessions.get_or_create(ctx.key)
            scope = self.workspace_scopes.for_turn(
                channel=ctx.msg.channel,
                message_metadata=metadata,
                session_metadata=session.metadata,
            )
            request_token = bind_request_context(RequestContext(
                channel=ctx.msg.channel,
                chat_id=ctx.msg.chat_id,
                message_id=metadata.get("message_id"),
                session_key=ctx.key,
                original_user_text=f"!{ctx.args.strip()}",
                runtime=ctx.runtime,
                metadata=metadata,
                sender_id=ctx.msg.sender_id,
                turn_id=metadata.get("webui_turn_id"),
                workspace=scope.project_path,
                media_root=self.media_root,
            ))
            workspace_token = bind_workspace_scope(scope)
            turn_scope_stack = ExitStack()
            try:
                for turn_scope in ctx.turn_scopes:
                    turn_scope_stack.enter_context(turn_scope)
                result = await tool.execute(
                    command=ctx.args.strip(),
                    working_dir=str(scope.project_path),
                )
                content = str(result)
            finally:
                turn_scope_stack.close()
                reset_workspace_scope(workspace_token)
                reset_request_context(request_token)
        return OutboundMessage(
            channel=ctx.msg.channel,
            chat_id=ctx.msg.chat_id,
            content=content,
            metadata={**metadata, "render_as": "text"},
        )

    def _track_active_task(self, key: str, task: asyncio.Task[Any]) -> None:
        """Track active session work until its task group becomes empty."""
        tasks = self._active_tasks.setdefault(key, set())
        tasks.add(task)
        task.add_done_callback(partial(self._active_task_done, key, tasks))

    def _enqueue_bus_dispatch(self, msg: InboundMessage, key: str) -> asyncio.Task[None]:
        """Bind compact settlement before the task's first coroutine execution."""
        settlement = None
        if normalize_command_text(msg.content).lower() == "/compact":
            original = msg
            msg = dataclasses.replace(msg, session_key_override=key, metadata=deepcopy(msg.metadata))
            copy_workspace_access_continuation(original, msg)
            copy_full_permission_message_reference(original, msg)
            settlement = _CompactDispatchSettlement(msg, key)
        task = asyncio.create_task(self._dispatch(msg, _compact_settlement=settlement))
        if settlement is not None:
            self._compact_dispatches[task] = settlement
        self._track_active_task(key, task)
        return task

    def _active_task_done(
        self,
        key: str,
        tasks: set[asyncio.Task[Any]],
        task: asyncio.Task[Any],
    ) -> None:
        tasks.discard(task)
        if not tasks and self._active_tasks.get(key) is tasks:
            self._active_tasks.pop(key, None)
        settlements = getattr(self, "_compact_dispatches", {})
        settlement = settlements.get(task)
        if settlement is not None and (settlement.claimed or not task.cancelled()):
            settlements.pop(task, None)

    async def _settle_queued_compact(
        self, task: asyncio.Task[None], settlement: _CompactDispatchSettlement,
    ) -> None:
        if settlement.claimed or not task.cancelled():
            return
        if self._compact_dispatches.get(task) is not settlement:
            return
        if settlement.completion is None:
            async def publish() -> None:
                delivery = self.turn_delivery_factory.unrouted(settlement.message, settlement.key)
                await delivery.complete(None, publish_completion=True)

            settlement.completion = asyncio.create_task(publish())
        completion = settlement.completion
        cancelled = False
        try:
            while not completion.done():
                try:
                    await asyncio.shield(completion)
                except asyncio.CancelledError:
                    cancelled = True
            completion.result()
        finally:
            if self._compact_dispatches.get(task) is settlement:
                self._compact_dispatches.pop(task)
        if cancelled:
            raise asyncio.CancelledError

    def _active_root_task_identity(self, key: str) -> tuple[asyncio.Task[Any], ...]:
        """Return root tasks and unsettled compact receipts that Stop can target."""
        current = asyncio.current_task()
        tasks = {
            task for task in self._active_tasks.get(key, set())
            if task is not current and not task.done()
        }
        for task, settlement in getattr(self, "_compact_dispatches", {}).items():
            if (
                settlement.key == key
                and not settlement.claimed
                and task.cancelled()
            ):
                tasks.add(task)
        tasks.update(
            task for task, binding in self._active_root_bindings.items()
            if binding.session_key == key and not task.done()
        )
        tasks.difference_update(
            task for task, binding in self._active_root_bindings.items()
            if binding.model_control
        )
        return tuple(sorted(
            tasks,
            key=id,
        ))

    @staticmethod
    def _stop_target_matches(
        expected: StopExpectation,
        current: StopExpectation | None,
    ) -> bool:
        """Fence the same admitted root without binding mutable inventory projections."""
        if current is None or expected.active_root_present != current.active_root_present:
            return False
        if expected.source.session_key != current.source.session_key:
            return False
        if (
            expected.source.store_identity != current.source.store_identity
            or expected.source.incarnation != current.source.incarnation
        ):
            return False
        if expected.active_root_present:
            return (
                expected.active_turn_id == current.active_turn_id
                and expected.active_root_run_ids == current.active_root_run_ids
            )
        return current == expected

    def _stop_pending_inventory(
        self,
        key: str,
        root_source: SourceState,
        descendants: tuple[ChildAdmission, ...],
        *,
        include_fenced_evidence: bool = False,
        root_snapshot: SourceSnapshot | None = None,
    ) -> tuple[tuple[SourceState, tuple[PendingFollowupRecord, ...]], ...]:
        """Read a bounded, complete inventory under the existing source owners."""
        sources = [(key, root_source)]
        for child in descendants:
            if child.source_state is None:
                raise StopTargetUnavailableError("child source identity is unavailable")
            sources.append((child.session_key, child.source_state))
        pending_sources: list[tuple[SourceState, tuple[PendingFollowupRecord, ...]]] = []
        children = {child.session_key: child for child in descendants}
        tree = self._fork_dependencies.foreground_manager._delegation_tree
        total = 0
        for session_key, expected in sources:
            if session_key == key and root_snapshot is not None:
                snapshot = root_snapshot
            else:
                backend = self.sessions.source_backend(session_key)
                if backend is None:
                    raise StopTargetUnavailableError("pending source owner is unavailable")
                snapshot = backend.source.load_source_snapshot(session_key)
            if (
                len(snapshot.events) > MAX_STOP_TARGET_SOURCE_EVENTS
                or not snapshot.state.same_origin(expected)
            ):
                raise StopTargetUnavailableError("pending source inventory changed")
            raw_pending: object = snapshot.header["metadata"].get(
                SOURCE_PENDING_FOLLOWUPS_METADATA_KEY, [],
            )
            if not isinstance(raw_pending, list):
                raise StopTargetUnavailableError("pending source inventory is malformed")
            pending_values = cast(list[object], raw_pending)
            total += len(pending_values)
            if total > MAX_STOP_TARGET_PENDING_RECORDS:
                raise StopTargetUnavailableError("pending source inventory exceeds its safe budget")
            records = tuple(parse_pending_followup_records(pending_values))
            child = children.get(session_key)
            if child is not None:
                if tree is None:
                    raise StopTargetUnavailableError("pending child owner is unavailable")
                current_records = tree.current_pending_followups_for_stop(child, snapshot.state, records)
                if not include_fenced_evidence:
                    records = current_records
            pending_sources.append((snapshot.state, records))
        return tuple(pending_sources)

    def _stop_descendants_for_key(
        self,
        tree: DelegationTree,
        key: str,
        root_source_state: SourceState,
        root_source: StopSourceOrigin,
    ) -> tuple[ChildAdmission, ...] | None:
        """Return this chat's child inventory, fencing only chats it can affect.

        A malformed durable child record fences child admission for the whole
        tree. Treating that as "no Stop anywhere" would disable Stop in every
        unrelated chat, so a chat whose inventory the failure cannot reach keeps
        a real target. A chat that could own the unreadable record stays fenced.
        """
        if tree.recovery_error is None:
            return tree.original_chat_stop_descendants(
                key, root_source_state, max_entries=MAX_STOP_TARGET_CHILDREN,
            )
        failing_roots = tree.recovery_error_child_keys()
        if failing_roots is None or key in failing_roots:
            return None
        try:
            return tree.original_chat_stop_descendants(
                key, root_source_state, max_entries=MAX_STOP_TARGET_CHILDREN,
            )
        except ValueError:
            return None

    def stop_target_for_key(
        self, key: str, *, source_snapshot: SourceSnapshot | None = None,
    ) -> dict[str, object] | None:
        """Return the complete live original-chat Stop target, or unavailable."""
        if not is_webui_session_key(key):
            return None
        try:
            manager = self._fork_dependencies.foreground_manager
            tree = manager._delegation_tree
            if tree is None:
                return None
            if source_snapshot is None:
                # Idle-chat fast path: avoid loading and deepcopying multi-MB
                # canonical logs when there are no active tasks, children, or
                # header-recorded pending followups to stop.
                if not self._active_root_task_identity(key):
                    header_source = self.sessions.read_existing_canonical_source(
                        key, header_only=True,
                    )
                    if header_source is None:
                        return None
                    header_snapshot = header_source[1]
                    header_state = header_snapshot.state
                    header_descendants = self._stop_descendants_for_key(
                        tree, key, header_state, StopSourceOrigin.from_source_state(header_state),
                    )
                    if header_descendants is None:
                        return None
                    raw_pending = header_snapshot.header["metadata"].get(
                        SOURCE_PENDING_FOLLOWUPS_METADATA_KEY, [],
                    )
                    if (
                        not header_descendants
                        and isinstance(raw_pending, list)
                        and not raw_pending
                    ):
                        return None
                source = self.sessions.read_existing_canonical_source(key)
                if source is None:
                    return None
                _, source_snapshot = source
            if (
                source_snapshot.state.session_key != key
                or len(source_snapshot.events) > MAX_STOP_TARGET_SOURCE_EVENTS
            ):
                return None
            root_source_state = source_snapshot.state
            root_source = StopSourceOrigin.from_source_state(root_source_state)
            descendants = self._stop_descendants_for_key(
                tree, key, root_source_state, root_source,
            )
            if descendants is None:
                return None

            active_tasks = self._active_root_task_identity(key)
            source_admission = self._source_activity_admissions.get(key)
            current_queue = self._pending_queues.get(key)
            if active_tasks and (
                source_admission is None
                or not source_admission.can_fence_followups(
                    parent_key=key,
                    parent_incarnation=root_source_state.incarnation,
                    parent_source_state=root_source_state,
                    pending_queue=current_queue,
                    control_epoch=tree.original_chat_control_epoch(key) + 1,
                )
            ):
                raise StopTargetUnavailableError("active root queue binding is unavailable")
            bindings: list[_ActiveRootBinding] = []
            for task in active_tasks:
                binding = self._active_root_bindings.get(task)
                if (
                    binding is None
                    or binding.task is not task
                    or binding.session_key != key
                    or not binding.unique_run_id
                    or not binding.source_state.same_origin(root_source_state)
                    or not binding.run_id
                    or not binding.stream_id
                    or source_admission is None
                    or source_admission.root_task is not task
                    or source_admission.run_id != binding.run_id
                ):
                    raise StopTargetUnavailableError("active root invocation is unproven")
                bindings.append(binding)
            run_ids = tuple(sorted(binding.run_id for binding in bindings))
            if len(run_ids) > 64 or len(run_ids) != len(set(run_ids)):
                raise StopTargetUnavailableError("active root run identity is ambiguous")

            # A cancelled pre-admission compact dispatch may still own one
            # unclaimed completion receipt. That receipt has no canonical run
            # identity, so it cannot safely be represented by a typed target.
            if any(
                settlement.key == key
                and not settlement.claimed
                and task.cancelled()
                for task, settlement in getattr(self, "_compact_dispatches", {}).items()
            ):
                raise StopTargetUnavailableError("compact completion receipt is unsettled")

            active_turn_id: str | None = None
            chat_id = webui_chat_id(key)
            if chat_id is not None:
                from kohaku.session.webui_turns import websocket_turn_id

                active_turn_id = websocket_turn_id(chat_id)

            children: list[StopChildExpectation] = []
            pending_sources = self._stop_pending_inventory(
                key, root_source_state, descendants, root_snapshot=source_snapshot,
            )
            for child in descendants:
                if child.source_state is None:
                    raise StopTargetUnavailableError("child source identity is unavailable")
                child_backend = self.sessions.source_backend(child.session_key)
                if child_backend is None:
                    raise StopTargetUnavailableError("child source owner is unavailable")
                child_snapshot = child_backend.source.load_source_snapshot(child.session_key)
                if (
                    len(child_snapshot.events) > MAX_STOP_TARGET_SOURCE_EVENTS
                    or not child_snapshot.state.same_origin(child.source_state)
                ):
                    raise StopTargetUnavailableError("child source inventory changed")
                child_source = StopSourceOrigin.from_source_state(child_snapshot.state)
                if child.holds_capacity:
                    children.append(StopChildExpectation(
                        child_id=child.child_id,
                        source=child_source,
                        child_run_id=child.current_run_id,
                        run_sequence=child.run_sequence,
                        control_epoch=child.control_epoch,
                    ))

            digest = pending_work_digest([
                (StopSourceOrigin.from_source_state(state), records)
                for state, records in pending_sources
            ])
            if not active_tasks and not children and not any(rows for _, rows in pending_sources):
                return None
            expectation = StopExpectation(
                version=1,
                source=root_source,
                control_epoch=tree.original_chat_control_epoch(key),
                active_root_present=bool(active_tasks),
                active_turn_id=active_turn_id if active_tasks else None,
                active_root_run_ids=run_ids,
                children=tuple(sorted(children, key=lambda child: child.child_id)),
                pending_work_digest=digest,
            )
            return parse_stop_expectation(expectation.to_dict()).to_dict()
        except Exception as exc:
            logger.debug("Original-chat Stop target unavailable for {}: {}", key, exc)
            return None

    async def _publish_stop_target_for_key(self, key: str) -> None:
        """Send the current live target as a transient WebUI event."""
        chat_id = webui_chat_id(key)
        if chat_id is None:
            return
        try:
            await self.bus.publish_event(
                StopTargetEvent(stop_target=self.stop_target_for_key(key)),
                channel="websocket",
                chat_id=chat_id,
            )
        except Exception:
            logger.debug("Original-chat Stop target event could not be queued for {}", key)

    async def _publish_stop_target_for_session(self, key: str) -> None:
        """Refresh the parent-chat target after one root or child owner changes."""
        tree = self._fork_dependencies.foreground_manager._delegation_tree
        child = tree.child_for_session(key) if tree is not None else None
        root_key = child.root_key if child is not None else key
        await self._publish_stop_target_for_key(root_key)

    def _capture_original_chat_stop(
        self,
        key: str,
        target_turn_id: str | None,
        *,
        require_root_only: bool = False,
    ) -> OriginalChatStopAdmission | None:
        """Capture the existing root Stop target before its first await."""
        manager = self._fork_dependencies.foreground_manager
        tree = manager._delegation_tree
        if tree is None:
            if require_root_only:
                raise StopTargetUnavailableError("root-only Stop inventory is unavailable")
            return None
        try:
            parent = self.sessions.read_session_snapshot(key)
            parent_source_state = tree.source_state(key)
        except Exception as exc:
            raise RuntimeError("The original chat source is unavailable") from exc
        current_queue = self._pending_queues.get(key)
        if require_root_only and (
            parent_source_state is None or (current_queue is not None and not current_queue.empty())
        ):
            raise StopTargetUnavailableError("root-only Stop has unproven or queued work")
        followup_admission = getattr(self, "_source_activity_admissions", {}).get(key)
        if followup_admission is not None and not followup_admission.can_fence_followups(
            parent_key=key,
            parent_incarnation=parent.incarnation if parent is not None else None,
            parent_source_state=parent_source_state,
            pending_queue=current_queue,
            control_epoch=tree.original_chat_control_epoch(key) + 1,
        ):
            raise RuntimeError("The original chat queue or source owner changed before Stop")
        descendants = (
            tree.original_chat_stop_descendants(
                key, parent_source_state, max_entries=MAX_STOP_TARGET_CHILDREN,
            ) if parent_source_state is not None else ()
        )
        pending_sources = (
            self._stop_pending_inventory(
                key, parent_source_state, descendants,
                include_fenced_evidence=True,
            )
            if parent_source_state is not None else ()
        )
        if require_root_only:
            if any(child.holds_capacity for child in descendants):
                raise StopTargetUnavailableError("root-only Stop has held descendants")
            children = {child.session_key: child for child in descendants}
            for state, records in pending_sources:
                child = children.get(state.session_key)
                current_records = (
                    tree.current_pending_followups_for_stop(child, state, records)
                    if child is not None else records
                )
                if current_records:
                    raise StopTargetUnavailableError("root-only Stop has durable pending work")
        admission = manager.begin_original_chat_stop(
            key,
            active_root_identity=self._active_root_task_identity(key),
            target_turn_id=target_turn_id,
            pending_queue=current_queue,
            pending_sources=pending_sources,
        )
        if admission is None:
            raise RuntimeError("The original chat source changed before Stop admission")
        if followup_admission is not None:
            if not followup_admission.fence_followups(admission):
                manager.abort_original_chat_stop(admission)
                raise RuntimeError("The original chat queue changed before Stop admission")
        return admission

    def _release_original_chat_stop_followups(
        self,
        key: str,
        admission: OriginalChatStopAdmission,
    ) -> None:
        followup_admission = getattr(self, "_source_activity_admissions", {}).get(key)
        if followup_admission is not None:
            followup_admission.release_followup_fence(admission)

    def _validate_original_chat_stop(
        self,
        key: str,
        admission: OriginalChatStopAdmission,
    ) -> bool:
        """Check the captured root Stop against the current source and task set."""
        manager = self._fork_dependencies.foreground_manager
        current_queue = self._pending_queues.get(key)
        if (
            current_queue is not None
            and current_queue is not admission.pending_queue
        ):
            return False
        if (
            current_queue is None
            and admission.pending_queue is not None
            and any(not task.done() for task in admission.active_root_identity)
        ):
            return False
        return manager.validate_original_chat_stop(admission, self._active_root_task_identity(key))

    def _original_chat_stop_has_live_owner(
        self,
        key: str,
        admission: OriginalChatStopAdmission,
    ) -> bool:
        """Keep Stop visible while a captured root or child owner still holds work."""
        if any(not task.done() for task in admission.active_root_identity):
            return True
        manager = self._fork_dependencies.foreground_manager
        tree = manager._delegation_tree
        if tree is not None and any(
            (child := tree.child_for_session(session_key)) is not None
            and child.holds_capacity
            for session_key in manager.child_session_keys_for_stop(admission)
        ):
            return True
        return self.subagents.get_running_count_by_session(key) > 0

    async def _cancel_active_tasks(
        self,
        key: str,
        *,
        _stop_admission: OriginalChatStopAdmission | None = None,
        _explicit_stop: bool = False,
    ) -> int:
        """Cancel and await all active work for *key*.

        Returns the total number of cancelled tasks, subagents, and exec sessions.
        """
        manager = self._fork_dependencies.foreground_manager
        if _stop_admission is not None:
            active_identity = self._active_root_task_identity(key)
            if not self._validate_original_chat_stop(key, _stop_admission):
                manager.abort_original_chat_stop(_stop_admission)
                self._release_original_chat_stop_followups(key, _stop_admission)
                return 0
            if not await manager.fence_children_for_stop(_stop_admission, active_identity):
                manager.abort_original_chat_stop(_stop_admission)
                self._release_original_chat_stop_followups(key, _stop_admission)
                return 0
            await self.approval_admission.revoke(key)
            await manager.revoke_child_approvals_for_stop(
                manager.child_session_keys_for_stop(_stop_admission),
            )
        try:
            captured_pending = {
                state.session_key: (state, records)
                for state, records in _stop_admission.pending_sources
            } if _stop_admission is not None else {}
            root_pending = captured_pending.get(key)
            await self.discard_pending_followups_for_stop(
                key, _stop_admission,
                expected_records=root_pending[1] if root_pending is not None else None,
                expected_source_state=root_pending[0] if root_pending is not None else None,
            )
            if _stop_admission is not None:
                # The subtree fence is already durable. Drain each exact child
                # source owner's activity journal before the tree cancels its
                # runner, so no queued row can be replayed after Stop.
                for child_key in manager.child_session_keys_for_stop(_stop_admission):
                    child_pending = captured_pending.get(child_key)
                    await self.discard_pending_followups_for_stop(
                        child_key,
                        expected_records=child_pending[1] if child_pending is not None else None,
                        expected_source_state=child_pending[0] if child_pending is not None else None,
                    )
        except Exception as exc:
            raise PendingFollowupStopError("Could not save pending-input stop disposition") from exc
        if _stop_admission is not None and not self._validate_original_chat_stop(
            key,
            _stop_admission,
        ):
            manager.abort_original_chat_stop(_stop_admission)
            self._release_original_chat_stop_followups(key, _stop_admission)
            return 0
        # Drop deferred process continuations before cancelling/awaiting the active
        # root task so its turn-scope cleanup cannot auto-launch them on Stop.
        deferred_process_cancelled = self._cancel_deferred_process_turns(key)
        controller_cancelled = 0
        control_stop_task: asyncio.Task[None] | None = None
        if _explicit_stop:
            handle = self.run_control.active_run(key)
            if (
                handle is not None
                and handle.active_task is not None
                and (
                    _stop_admission is None
                    or handle.active_task in _stop_admission.active_root_identity
                )
            ):
                stopped = await self.run_control.request_stop(
                    key,
                    expected_incarnation=handle.source_incarnation,
                    expected_turn_id=handle.turn_id,
                    expected_run_id=handle.run_id,
                    on_state_change=lambda: self._publish_run_state_for_key(key),
                )
                if not stopped:
                    if _stop_admission is not None:
                        manager.abort_original_chat_stop(_stop_admission)
                        self._release_original_chat_stop_followups(key, _stop_admission)
                    return 0
                controller_cancelled = 1
                adapter_stop_task = getattr(handle.adapter, "stop_task", None)
                if isinstance(adapter_stop_task, asyncio.Task):
                    control_stop_task = cast(asyncio.Task[None], adapter_stop_task)
        settlements = tuple(
            (task, state) for task, state in getattr(self, "_compact_dispatches", {}).items()
            if state.key == key
            and (
                _stop_admission is None
                or task in _stop_admission.active_root_identity
            )
        )
        if _stop_admission is None:
            tasks = tuple(self._active_tasks.pop(key, set()) | {task for task, _ in settlements})
        else:
            selected = set(_stop_admission.active_root_identity)
            tasks = tuple(selected | {task for task, _ in settlements})
        settle_deadline = (
            asyncio.get_running_loop().time() + STOP_SETTLE_TIMEOUT
            if _stop_admission is not None
            else None
        )
        cancelled = controller_cancelled + sum(
            1 for t in tasks if not t.done() and not t.cancelling() and t.cancel()
        )

        async def join_and_settle() -> int:
            errors: list[BaseException] = []
            child_cancelled: int | None = None
            settled_root_count = cancelled
            if _stop_admission is not None:
                child_cancelled = await manager.stop_children(
                    key,
                    admission=_stop_admission,
                    active_root_identity=_stop_admission.active_root_identity,
                    fenced=True,
                    deadline=settle_deadline,
                )
                pending = {task for task in tasks if not task.done()}
                if pending:
                    assert settle_deadline is not None
                    remaining = max(0.0, settle_deadline - asyncio.get_running_loop().time())
                    done, _pending = await asyncio.wait(pending, timeout=remaining)
                else:
                    done = set(tasks)
                settled_root_count = len(done)
                for task in done:
                    with suppress(asyncio.CancelledError, Exception):
                        await task
                if control_stop_task is not None and not control_stop_task.done():
                    assert settle_deadline is not None
                    remaining = max(0.0, settle_deadline - asyncio.get_running_loop().time())
                    await asyncio.wait({control_stop_task}, timeout=remaining)
                if control_stop_task is not None and control_stop_task.done():
                    with suppress(asyncio.CancelledError, Exception):
                        await control_stop_task
            else:
                for task in tasks:
                    with suppress(asyncio.CancelledError, Exception):
                        await task
            for task, state in settlements:
                if _stop_admission is not None and not task.done():
                    continue
                try:
                    await self._settle_queued_compact(task, state)
                except BaseException as exc:
                    errors.append(exc)
            still_current = (
                _stop_admission is None
                or self._validate_original_chat_stop(key, _stop_admission)
            )
            sub_cancelled = await self.subagents.cancel_by_session(key) if still_current else 0
            if child_cancelled is None:
                child_cancelled = await manager.stop_children(key)
            exec_cancelled = (
                await self._exec_session_manager.terminate_by_owner(key)
                if still_current
                else 0
            )
            process_continuations_cancelled = deferred_process_cancelled
            if still_current:
                process_continuations_cancelled += self._cancel_deferred_process_turns(key)
                process_continuations_cancelled += (
                    await self._exec_session_manager.cancel_pending_continuations(
                        key, reason="owner_cancelled",
                    )
                )
            if still_current:
                await end_computer_use_session(key)
            if errors:
                for error in errors[1:]:
                    logger.warning("Additional queued completion failed: {}", type(error).__name__)
                raise errors[0]
            return (
                settled_root_count
                + sub_cancelled
                + child_cancelled
                + exec_cancelled
                + process_continuations_cancelled
            )

        cleanup = asyncio.create_task(join_and_settle())
        owner_cancelled = False
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                owner_cancelled = True
        result = cleanup.result()
        if owner_cancelled:
            raise asyncio.CancelledError
        return result

    async def discard_session(self, key: str) -> None:
        """Stop active work for *key* and forget its cached session."""
        self._discarding_sessions.add(key)
        try:
            self.sessions.invalidate(key)
            await self.approval_admission.revoke(key)
            await self._cancel_active_tasks(key)
        finally:
            self.discard_session_file_state(key)
            self.context.refresh_prompt_snapshot(key)
            self._discarding_sessions.discard(key)

    def _on_session_deleted(self, key: str) -> None:
        self._file_state_store.discard(key)
        if self.projects_observation_enabled:
            self.run_control.retire_session(key)

    def discard_session_file_state(self, key: str) -> None:
        """Forget ephemeral file-read and settled-process state for a reset or removed session."""
        self._file_state_store.discard(key)
        self._exec_session_manager.clear_settled_history(key)
        # Run directions are tracked only under Projects observation.
        if self.projects_observation_enabled:
            self.run_control.retire_session(key)

    def _effective_session_key(self, msg: InboundMessage) -> str:
        """Return the session key used for task routing and mid-turn injections."""
        if self._unified_session and not msg.session_key_override:
            return UNIFIED_SESSION_KEY
        return msg.session_key

    def _retire_workspace_task_before_input(
        self,
        session_key: str,
        *,
        reason: PermissionRetirementReason,
        active_turn: bool,
    ) -> None:
        """Fence live Once authority before accepting a competing user input."""
        backend = self.sessions.source_backend(session_key)
        if backend is None:
            return
        header_state = backend.source.read_source_header_state(session_key)
        if header_state is None:
            return
        state, _ = header_state
        self.sessions.desktop_permissions.retire_tasks_for_source(
            session_key=session_key,
            source_binding={
                "store_identity": state.store_identity,
                "incarnation": state.incarnation,
                "generation": state.generation,
            },
            reason=reason,
            active_turn=active_turn,
        )

    def retire_workspace_task_after_stop_admission(
        self,
        session_key: str,
        *,
        active_turn: bool,
    ) -> None:
        """Retire Once authority after the command owner admits the exact Stop."""
        self._retire_workspace_task_before_input(
            session_key, reason="task_cancelled", active_turn=active_turn,
        )

    @staticmethod
    def _inbound_turn_source(msg: InboundMessage) -> TurnSource:
        """Classify trusted bus provenance without treating system input as gateway input."""

        if cron_trigger(msg.metadata):
            return TurnSource.CRON
        if local_trigger(msg.metadata) is not None:
            return TurnSource.SYSTEM_COMPAT
        if msg.channel == "system" or not msg.is_user_input:
            return TurnSource.SYSTEM_COMPAT
        return TurnSource.GATEWAY

    @staticmethod
    def _trusted_foreground_inbound(msg: InboundMessage) -> bool:
        """Accept foreground activity only from trusted external user ingress."""

        return (
            msg.channel != "system"
            and msg.input_role != "system"
            and msg.is_user_input
            and not cron_trigger(msg.metadata)
            and local_trigger(msg.metadata) is None
            and RECOVERY_INBOUND_METADATA_KEY not in msg.metadata
            and msg.sender_id != "subagent"
            and not msg.sender_id.startswith("system:")
        )

    @staticmethod
    def _approval_provenance(msg: InboundMessage) -> ApprovalProvenance:
        """Classify bus ingress before a typed approval decision can consume it."""

        if local_trigger(msg.metadata) is not None:
            return ApprovalProvenance.LOCAL_TRIGGER
        if cron_trigger(msg.metadata):
            return ApprovalProvenance.AUTOMATION
        if msg.sender_id == "subagent":
            return ApprovalProvenance.SUBAGENT
        if RECOVERY_INBOUND_METADATA_KEY in msg.metadata:
            return ApprovalProvenance.RECOVERY
        if msg.channel == "system" or msg.input_role == "system":
            return ApprovalProvenance.SYSTEM
        if AgentLoop._trusted_foreground_inbound(msg):
            return ApprovalProvenance.TRUSTED_FOREGROUND
        return ApprovalProvenance.UNTRUSTED

    def _retain_pending_for_republish(
        self,
        session_key: str,
        msg: InboundMessage,
    ) -> None:
        """Queue the pending message for another delivery attempt."""

        followup_id = pending_followup_id(msg)
        if followup_id in self._stopped_pending_followup_ids.get(session_key, set()):
            return

        pending_republish = getattr(self, "_pending_republish", None)
        if pending_republish is None:
            pending_republish = self._pending_republish = {}
        items = pending_republish.setdefault(session_key, [])
        if not any(item is msg for item in items):
            items.append(msg)

    async def _admit_pending_activity(
        self,
        key: str,
        msg: InboundMessage,
        *,
        followup_id: str | None = None,
    ) -> _ForegroundActivityResult:
        """Use the active source owner to admit one queued user message."""

        admissions = getattr(self, "_source_activity_admissions", {})
        admission = admissions.get(key)
        if admission is None:
            raise RuntimeError("Source follow-up admission is unavailable")
        return await admission.submit(msg, followup_id=followup_id)

    async def discard_pending_followups_for_stop(
        self,
        key: str,
        stop_admission: OriginalChatStopAdmission | None = None,
        *,
        expected_records: tuple[PendingFollowupRecord, ...] | None = None,
        expected_source_state: SourceState | None = None,
    ) -> tuple[str, ...]:
        """Commit stop disposition under the active source owner before cancellation."""
        admission = getattr(self, "_source_activity_admissions", {}).get(key)
        if admission is None:
            if expected_source_state is None or not expected_records:
                return ()
            backend = self.sessions.source_backend(key)
            if backend is None:
                raise RuntimeError("Pending-input Stop source owner is unavailable")

            def validate_pending(snapshot: SourceSnapshot) -> None:
                if not snapshot.state.same_origin(expected_source_state):
                    raise RuntimeError("Pending-input Stop source changed")
                records = tuple(parse_pending_followup_records(
                    snapshot.header["metadata"].get(SOURCE_PENDING_FOLLOWUPS_METADATA_KEY, []),
                ))
                if records != expected_records:
                    raise RuntimeError("Pending-input Stop inventory changed")
                if stop_admission is not None and not self._validate_original_chat_stop(
                    key, stop_admission,
                ):
                    raise RuntimeError("Pending-input Stop owner changed")

            # This is an idle journal maintenance lease, not a new canonical
            # run. It is acquired only for the exact rows captured before Stop.
            async with acquire_execution(
                backend, key, run_id=f"stop-input:{uuid.uuid4().hex}",
                expected_source={
                    "store_identity": expected_source_state.store_identity,
                    "incarnation": expected_source_state.incarnation,
                    "generation": expected_source_state.generation,
                },
                wait_for_lock=False, validate_snapshot=validate_pending,
            ) as owner:
                records_to_discard = expected_records
                tree = self._fork_dependencies.foreground_manager._delegation_tree
                child = tree.child_for_session(key) if tree is not None else None
                if child is not None and not child.holds_capacity and tree is not None:
                    # The child owner already fenced typed rows by advancing
                    # its epoch. Retain that evidence until fresh admission.
                    records_to_discard = tree.current_pending_followups_for_stop(
                        child, owner.read_snapshot().state, expected_records,
                    )
                identifiers = backend.source.discard_pending_followups(
                    key, owner, expected_records=records_to_discard,
                )
            self.sessions.invalidate(key)
            await self._publish_stop_target_for_session(key)
            return identifiers
        if expected_source_state is not None and not admission.source_state.same_origin(
            expected_source_state,
        ):
            raise RuntimeError("Pending-input Stop activity owner changed")
        if stop_admission is None:
            identifiers = await admission.discard_pending_followups(
                expected_records=expected_records,
            )
        else:
            identifiers = await admission.discard_pending_followups(
                stop_admission,
                expected_records=expected_records,
            )
        if identifiers:
            self._stopped_pending_followup_ids.setdefault(key, set()).update(identifiers)
        return identifiers

    def _apply_tool_surface(
        self, tools: ToolRegistry, ctx: TurnContext,
    ) -> tuple[ToolRegistry, ToolSurface | None]:
        """Attach a per-session surface so deferred tools stay out of turn 1.

        Activation persists on the session so a discovered tool stays visible for
        later turns without reordering the stable direct prefix.
        """
        if not self.tools_config.mcp_servers and all(
            tool.exposure == "direct" for tool in tools.iter_tools()
        ):
            return tools, None
        session = ctx.require_session()
        registered = PolicyToolView(tools, lambda tool: True)
        saved: object = session.metadata.get(ACTIVATED_TOOLS_METADATA)
        permissions = self.tools_config.permissions
        deny_checker: Callable[[str], bool] | None = None
        if permissions.rules:
            from kohaku.agent.permission_rules import match_explicit_rule

            workspace = self.workspace

            def _is_explicitly_denied(tool_name: str) -> bool:
                return (
                    match_explicit_rule(
                        permissions,
                        ToolCallRequest(id="", name=tool_name, arguments={}),
                        workspace=workspace,
                    )
                    == "deny"
                )

            deny_checker = _is_explicitly_denied
        surface = ToolSurface(
            registered,
            ToolSurfaceState.from_metadata(saved) if not ctx.fresh_history else ToolSurfaceState(),
            deny_checker=deny_checker,
        )
        if self.tools_config.plan.mode == "on" and session.policy.persist and not ctx.ephemeral:
            surface.activate(["update_plan"])
        if sustained_goal_turn(session.metadata, message_metadata=ctx.msg.metadata):
            surface.activate(["create_goal", "update_goal", "update_plan"])
        search = ToolSearchTool(surface)
        registered.register(search)
        return registered, surface

    def _remember_session_route(
        self,
        session: Session,
        msg: InboundMessage,
        *,
        delivery: TurnDelivery,
        is_user_turn: bool,
    ) -> None:
        """Remember the latest user-facing destination, including channel threads."""
        if (
            not is_user_turn
            or delivery.silent
            or msg.channel in {"cli", "system"}
            or msg.sender_id == "subagent"
        ):
            return
        _, automation_metadata = automation_history_overrides(msg.metadata)
        if automation_metadata:
            return
        delivery.remember_session_route(session.metadata)
        if self._unified_session and session.key == UNIFIED_SESSION_KEY:
            remember_last_channel(session.metadata, msg.channel, msg.chat_id)

    def _build_live_pending_approval(
        self,
        context: RunTurnContext,
        decision: ToolPolicyDecision,
    ) -> tuple[str, ActiveRunHandle, PendingApproval, Callable[[], bool]] | None:
        key = context.session_key
        owner = context.execution_owner
        if key is None or owner is None:
            return None
        run = self.run_control.active_run(key)
        if run is None or run.run_id != context.run_id:
            return None
        effect = decision.metadata.get("effect_id")
        summary = decision.metadata.get("summary")
        if not isinstance(effect, str) or not isinstance(summary, str):
            return None
        source = owner.read_snapshot().state
        pending = PendingApproval(
            summary=summary,
            created_at=time.time(),
            session_key=key,
            approval_id=uuid.uuid4().hex,
            session_incarnation=source.incarnation,
            run_id=context.run_id,
            turn_id=run.turn_id,
            effect_id=effect,
            generation=source.generation,
            source_state=source,
            save_exclusion_command=decision.metadata.get("save_exclusion_command")
            if isinstance(decision.metadata.get("save_exclusion_command"), str) else None,
        )

        def current_run() -> bool:
            return (
                self.run_control.active_run(key) is run
                and not run.cancel_requested
                and not context.cancelled
                and not self._lifecycle_is_closing()
            )

        return key, run, pending, current_run

    async def _auto_review_tool_approval(
        self,
        context: RunTurnContext,
        decision: ToolPolicyDecision,
        call: ToolCallRequest,
        *,
        runtime: LLMRuntime | None = None,
        user_prompt: str = "",
        active_goal: str | None = None,
        prepared: tuple[str, ActiveRunHandle, PendingApproval, Callable[[], bool]] | None = None,
    ) -> EffectApprovalAuthority | None:
        if (
            not self.tools_config.permissions.sandbox_auto_review
            or decision.metadata.get("private_network_exception")
            or decision.metadata.get("skip_auto_review")
        ):
            return None
        resolved = prepared or self._build_live_pending_approval(context, decision)
        if resolved is None:
            return None
        key, _run, pending, current_run = resolved
        if not current_run():
            return None
        from kohaku.agent.auto_review import (
            MCPAutoReviewInfo,
            build_auto_review_context,
            review_sandbox_escalation,
        )

        raw_mcp = decision.metadata.get("mcp_tool")
        mcp_info: MCPAutoReviewInfo | None = None
        if isinstance(raw_mcp, dict):
            mcp_meta = cast(dict[str, Any], raw_mcp)
            server_name = mcp_meta.get("server_name")
            original_name = mcp_meta.get("original_tool_name")
            if isinstance(server_name, str) and isinstance(original_name, str):
                raw_desc = mcp_meta.get("tool_description")
                raw_ro = mcp_meta.get("read_only_hint")
                raw_dest = mcp_meta.get("destructive_hint")
                mcp_info = MCPAutoReviewInfo(
                    server_name=server_name,
                    original_tool_name=original_name,
                    tool_description=raw_desc if isinstance(raw_desc, str) else "",
                    read_only_hint=raw_ro if isinstance(raw_ro, bool) else None,
                    destructive_hint=raw_dest if isinstance(raw_dest, bool) else None,
                )

        review_workspace = context.policy.workspace or self.workspace
        history_messages = (
            context.source_history.messages()
            if context.source_history is not None
            else None
        )
        review_context = build_auto_review_context(
            history_messages,
            current_user_prompt=user_prompt,
            active_goal=active_goal,
            tools_used=context.tools_used,
        )
        review = await review_sandbox_escalation(
            runtime=runtime,
            permissions=self.tools_config.permissions,
            workspace=review_workspace,
            call=call,
            summary=pending.summary,
            user_prompt=user_prompt,
            review_context=review_context,
            mcp_info=mcp_info,
        )
        if review.decision == "approve" and current_run():
            logger.info(
                "Sandbox auto-review approved escalation for session={} summary={!r} reason={!r}",
                key,
                pending.summary,
                review.reason,
            )
            return self.approval_admission.issue_live_effect(pending, context, current_run)
        logger.info(
            "Sandbox auto-review deferred to user for session={} stage={} summary={!r} reason={!r}",
            key,
            review.stage,
            pending.summary,
            review.reason,
        )
        return None

    async def _await_live_tool_approval(
        self,
        context: RunTurnContext,
        events: EventSink,
        decision: ToolPolicyDecision,
        call: ToolCallRequest,
        *,
        runtime: LLMRuntime | None = None,
        user_prompt: str = "",
        active_goal: str | None = None,
    ) -> EffectApprovalAuthority | None:
        from kohaku.agent.approvals import PendingTurnApproval
        from kohaku.agent.auto_review import sanitize_tool_arguments

        resolved = self._build_live_pending_approval(context, decision)
        if resolved is None:
            return None
        key, run, pending, current_run = resolved
        auto_approved = await self._auto_review_tool_approval(
            context,
            decision,
            call,
            runtime=runtime,
            user_prompt=user_prompt,
            active_goal=active_goal,
            prepared=resolved,
        )
        if auto_approved is not None:
            return auto_approved
        if call.name == "exec":
            command = call.arguments.get("command")
            serialized_arguments = json.dumps({"command": command} if isinstance(command, str) else {})
        else:
            serialized_arguments = json.dumps(
                sanitize_tool_arguments(call.arguments),
                ensure_ascii=False,
            )
        source = pending.source_state
        if source is None or pending.effect_id is None:
            return None
        approval = PendingTurnApproval(
            pending.approval_id, key, source.incarnation, context.run_id, source.generation,
            pending.effect_id, call.name,
            serialized_arguments,
            pending.summary, pending.saveable_command(),
        )

        async def requested(approval: PendingTurnApproval) -> None:
            self.run_control.set_state(key, run.run_id, "waiting_approval")
            await self._publish_run_state_for_key(key)
            await events.emit(ExternalApprovalEvent(approval_id=approval.approval_id, approval=approval))

        async def closed(approval_id: str) -> None:
            await events.emit(ExternalApprovalEvent(approval_id=approval_id))
            if not self.external_harness.approvals.pending_tool_calls(run.run_id):
                self.run_control.set_state(key, run.run_id, "running")
                await self._publish_run_state_for_key(key)

        action = await self.external_harness.approvals.wait_for_decision(
            approval, is_authorized=current_run, control_session_key=key,
            on_approval=requested, on_closed=closed, require_exact_identity=True,
        )
        if action == "deny":
            return None
        return self.approval_admission.issue_live_effect(pending, context, current_run)

    async def _run_agent_loop(
        self,
        transcript_input: TranscriptInput,
        events: EventSink = NO_EVENTS,
        streaming: bool = False,
        *,
        runtime: LLMRuntime,
        session: Session | None = None,
        pending_queue: asyncio.Queue[InboundMessage] | None = None,
        ephemeral: bool = False,
        run_extra_hooks_for_ephemeral: bool = False,
        hooks: list[AgentHook] | None = None,
        hook_factories: list[AgentTurnHookFactory] | None = None,
        turn_scopes: list[AbstractContextManager[Any]] | None = None,
        tools: ToolRegistry | None = None,
        tool_surface: ToolSurface | None = None,
        request_context: RequestContext | None = None,
        run_context: RunTurnContext | None = None,
        allow_pre_dispatch_recovery: bool = False,
        context_usage_hook: AgentHook | None = None,
        delivery: TurnDelivery | None = None,
    ) -> AgentRunResult:
        """Run the agent iteration loop.

        *events*: scoped operation and output events.
        *streaming*: request incremental output from the runner.
        ``resuming=True`` means the active turn continues. ``merge_next=True`` means
        the next text segment belongs to the same user-visible assistant message.

        Returns the complete result produced by ``AgentRunner``.
        """
        if run_context is None:
            raise ValueError("canonical run context is required for tool authorization")
        if run_context.policy.workspace is None or run_context.policy.context_manager is None:
            raise ValueError("canonical run context is missing workspace policy dependencies")
        fresh_history = (run_context.request is not None
                         and run_context.request.history_mode is HistoryMode.FRESH)
        source_writer = run_context.source_writer
        if fresh_history:
            pending_queue = None
        risky_policy = RiskyActionPolicy(
            workspace=run_context.policy.workspace,
            approval_granted=bool(run_context.policy.approval_granted),
            context_manager=run_context.policy.context_manager,
            effect_authority=run_context.policy.effect_authority,
            permissions=self.tools_config.permissions,
            sandbox_active=self._fork_dependencies.resource_policy.sandbox_active,
        )
        request = run_context.request
        live_controls = request.metadata.get("live_turn_controls") if request is not None else None
        gateway_turn = (
            request is not None
            and (
                request.source is TurnSource.GATEWAY
                or local_trigger(request.metadata) is not None
            )
            and source_writer is not None
        )
        live_approval_enabled = (
            gateway_turn
            and (live_controls is True or live_controls == "approval")
            and webui_chat_id(run_context.session_key or "") is not None
        )
        if live_approval_enabled or (
            gateway_turn and self.tools_config.permissions.sandbox_auto_review
        ):
            user_prompt = (
                (request_context.original_user_text if request_context is not None else None)
                or (transcript_input.current_message if transcript_input.current_role == "user" else None)
                or ""
            )
            active_goal_text: str | None = None
            if session is not None:
                from kohaku.session.goal_state import goal_state_raw, parse_goal_state

                parsed_goal = parse_goal_state(goal_state_raw(session.metadata))
                if parsed_goal and parsed_goal.get("active"):
                    raw_obj = parsed_goal.get("objective")
                    if isinstance(raw_obj, str) and raw_obj.strip():
                        active_goal_text = raw_obj.strip()
            if live_approval_enabled:
                run_context.request_live_approval = partial(
                    self._await_live_tool_approval,
                    run_context,
                    events,
                    runtime=runtime,
                    user_prompt=user_prompt,
                    active_goal=active_goal_text,
                )
            else:
                run_context.auto_review_approval = partial(
                    self._auto_review_tool_approval,
                    run_context,
                    runtime=runtime,
                    user_prompt=user_prompt,
                    active_goal=active_goal_text,
                )
        tool_policy: ToolPolicy = risky_policy
        if run_context.internal_tool_policy is not None:
            tool_policy = CompositeToolPolicy((run_context.internal_tool_policy, risky_policy))
        self._sync_subagent_runtime_limits()

        async def _checkpoint(payload: dict[str, Any]) -> None:
            if session is None or fresh_history or source_writer is not None:
                return
            self._set_runtime_checkpoint(session, dict(payload))

        async def _drain_pending(
            *,
            limit: int = _MAX_INJECTIONS_PER_TURN,
            first_msg: InboundMessage | None = None,
            before_first: Callable[[], Awaitable[None]] | None = None,
            for_external: bool = False,
        ) -> list[SourceInjectionBinding | dict[str, object]]:
            """Drain only messages that are already available."""
            if pending_queue is None:
                return []
            if before_first is not None and (first_msg is not None or not pending_queue.empty()):
                await before_first()

            async def _to_user_message(
                pending_msg: InboundMessage,
            ) -> SourceInjectionBinding | dict[str, object] | None:
                content = pending_msg.content
                image_paths = pending_msg.media if pending_msg.media else None
                if image_paths:
                    content, image_paths = reference_non_image_attachments(
                        content,
                        image_paths,
                    )
                    image_paths = image_paths or None
                if for_external:
                    content = external_prompt(content, pending_msg.metadata)
                if for_external and image_paths:
                    content += "\n\nAttachments:\n" + "\n".join(image_paths)
                user_content = self.context.build_user_content(
                    content,
                    image_paths=None if for_external else image_paths,
                )
                row: dict[str, Any] = {"role": "user", "content": user_content}
                runtime_history: dict[str, Any] | None = None
                metadata_value = cast(object, pending_msg.metadata)
                metadata = (
                    pending_msg.metadata
                    if isinstance(metadata_value, dict)
                    else {}
                )
                if pending_msg.is_user_input:
                    scope = self.workspace_scopes.for_turn(
                        channel=pending_msg.channel,
                        message_metadata=metadata,
                        session_metadata=session.metadata if session is not None else None,
                    )
                    pending_request = RequestContext(
                        channel=pending_msg.channel,
                        chat_id=pending_msg.chat_id,
                        message_id=metadata.get("message_id"),
                        session_key=active_session_key,
                        original_user_text=pending_msg.content,
                        runtime=runtime,
                        metadata=dict(metadata),
                        attributes=dict(request_ctx.attributes),
                        sender_id=pending_msg.sender_id,
                        turn_id=request_ctx.turn_id,
                        workspace=scope.project_path,
                        persistent_session=request_ctx.persistent_session,
                        media_root=self.media_root,
                    )
                    blocks = await self._resolve_runtime_context_for_request(
                        pending_request,
                        effective_tools,
                    )
                    if tool_surface is not None:
                        self._activate_request_tools(tool_surface, pending_request, blocks)
                    runtime_history = runtime_history_metadata(blocks)
                    row["content"], runtime_marker = append_runtime_context(
                        user_content,
                        blocks,
                    )
                    if runtime_marker is not None:
                        row["_meta"] = {
                            RUNTIME_CONTEXT_MESSAGE_META: runtime_marker,
                        }
                if (
                    pending_msg.sender_id == "subagent"
                    and metadata.get("injected_event") == "subagent_result"
                ):
                    subagent_marker: dict[str, Any] = {"kind": "subagent_result"}
                    task_id = metadata.get("subagent_task_id")
                    if isinstance(task_id, str) and task_id:
                        subagent_marker["subagent_task_id"] = task_id
                        row["subagent_task_id"] = task_id
                    row[HIDDEN_HISTORY_META] = subagent_marker
                    row["injected_event"] = "subagent_result"
                elif (
                    pending_msg.sender_id == "system:process"
                    and metadata.get("injected_event") == "process_completion"
                ):
                    process_marker: dict[str, Any] = {"kind": "process_completion"}
                    proc_id = metadata.get("process_id")
                    if isinstance(proc_id, str) and proc_id:
                        process_marker["process_id"] = proc_id
                        row["process_id"] = proc_id
                    row[HIDDEN_HISTORY_META] = process_marker
                    row["injected_event"] = "process_completion"
                followup_id = metadata.get(PENDING_FOLLOWUP_ID_KEY)
                if isinstance(followup_id, str) and followup_id:
                    row[PENDING_FOLLOWUP_ID_KEY] = followup_id
                if source_writer is not None:
                    if pending_followup_id(pending_msg) is not None:
                        child_followup = pending_child_followup(pending_msg)
                        tree = self._fork_dependencies.foreground_manager._delegation_tree
                        child_record = source_pending_followup_record(pending_msg)
                        if (
                            child_followup is not None
                            and not self._child_followup_is_current_for_consumption(
                                active_session_key or "",
                                child_record,
                            )
                        ):
                            current = tree.child(child_followup.child_id) if tree is not None else None
                            if (
                                tree is not None
                                and (
                                    tree.is_stopping(child_followup.child_id)
                                    or current is None
                                    or current.state != "active"
                                    or current.control_epoch != child_followup.child_control_epoch
                                )
                            ):
                                # The tree's durable Stop epoch fences this row
                                # after its source owner has closed as well.
                                identifier = pending_followup_id(pending_msg)
                                if identifier is not None and active_session_key is not None:
                                    self._stopped_pending_followup_ids.setdefault(
                                        active_session_key,
                                        set(),
                                    ).add(identifier)
                                return None
                            raise RuntimeError(
                                "Canonical child follow-up authority changed before source consumption"
                            )
                        if child_followup is not None:
                            run_context.child_followup_continuation = True
                        binding = source_writer.consume_pending_followup(
                            source_pending_followup_record(pending_msg), row,
                            runtime_history=runtime_history,
                        )
                        activity_admission = (
                            self._source_activity_admissions.get(active_session_key)
                            if active_session_key is not None
                            else None
                        )
                        if activity_admission is not None and binding.followup_id is not None:
                            activity_admission.mark_followup_consumed(binding.followup_id)
                        if active_session_key is not None:
                            await self._publish_stop_target_for_session(active_session_key)
                    else:
                        binding = source_writer.append_injection(
                            {"role": "user", "content": pending_msg.content,
                             **({"media": list(pending_msg.media)} if pending_msg.media else {}),
                             **({RUNTIME_CONTEXT_HISTORY_META: runtime_history}
                                if runtime_history is not None else {}),
                             **{name: row[name] for name in (
                                 HIDDEN_HISTORY_META, "injected_event", "subagent_task_id", "process_id",
                             ) if name in row}},
                            row,
                        )
                    return binding
                return row

            async def convert(
                pending_msg: InboundMessage,
            ) -> SourceInjectionBinding | dict[str, object] | None:
                active_run = (
                    self.run_control.active_run(active_session_key)
                    if active_session_key is not None else None
                )
                steering_rejection = (
                    None if active_run is not None and active_run.steer_mailbox is pending_queue
                    else self._webui_steering_rejection(pending_msg)
                )
                if steering_rejection is not None:
                    await self._reject_webui_admission(
                        pending_msg,
                        *steering_rejection,
                    )
                    return None
                try:
                    binding = await _to_user_message(pending_msg)
                except BaseException:
                    if source_writer is not None and active_session_key is not None:
                        self._retain_pending_for_republish(active_session_key, pending_msg)
                    raise
                if binding is not None and active_session_key is not None:
                    if pending_msg.sender_id == "system:process":
                        self._local_trigger_turns.complete(pending_msg)
                    else:
                        self._apply_steer_full_permission_upgrade(
                            pending_msg,
                            active_session_key=active_session_key,
                            run_context=run_context,
                        )
                        await self._publish_injection_committed(
                            pending_msg, active_session_key,
                            source=(
                                source_writer.committed_state
                                if source_writer is not None and isinstance(binding, SourceInjectionBinding)
                                else None
                            ),
                            source_event_id=binding.event_id if isinstance(binding, SourceInjectionBinding) else None,
                            delivery=delivery,
                        )
                return binding

            items: list[SourceInjectionBinding | dict[str, object]] = []
            if first_msg is not None:
                first = await convert(first_msg)
                if first is not None:
                    items.append(first)
            while len(items) < limit:
                try:
                    converted = await convert(pending_queue.get_nowait())
                except asyncio.QueueEmpty:
                    break
                if converted is not None:
                    items.append(converted)

            return items

        async def _drain_or_close_steer(
            *, limit: int = _MAX_INJECTIONS_PER_TURN,
            before_first: Callable[[], Awaitable[None]] | None = None,
            for_external: bool = False,
        ) -> list[SourceInjectionBinding | dict[str, object]]:
            handle = (
                self.run_control.active_run(active_session_key)
                if active_session_key is not None else None
            )
            if handle is None or handle.steer_mailbox is None or handle.steer_mailbox is not pending_queue:
                return await _drain_pending(limit=limit, before_first=before_first, for_external=for_external)
            async with handle.steer_admission:
                if handle.steer_mailbox.empty():
                    handle.can_steer = False
                    return []
            return await _drain_pending(limit=limit, before_first=before_first, for_external=for_external)

        def external_prompt(text: str, metadata: dict[str, Any]) -> str:
            if not metadata.get("_home_dispatch"):
                return text
            return text + (
                "\n\n[Kohaku] Use report_work_update for progress or blockers. "
                "Before your final reply, call report_work_update once with a concise finding "
                "and covers_turn=true. If the tool fails, tell the user."
            )

        async def _drain_external_steer(
            before_first: Callable[[], Awaitable[None]], terminal: bool,
        ) -> list[str]:
            drain = _drain_or_close_steer if terminal else _drain_pending
            prompts: list[str] = []
            for item in await drain(before_first=before_first, for_external=True):
                row = item.message if isinstance(item, SourceInjectionBinding) else item
                content = row.get("content")
                if isinstance(content, str) and content.strip():
                    prompts.append(content)
            return prompts

        terminal_wait_deadline: float | None = None

        async def _wait_for_pending(
            *,
            limit: int = _MAX_INJECTIONS_PER_TURN,
        ) -> list[SourceInjectionBinding | dict[str, object]]:
            """Wait for a pending result only when the runner is ready to exit."""
            nonlocal terminal_wait_deadline

            items = await _drain_pending(limit=limit)
            if items:
                return items
            if (
                pending_queue is None or session is None
                or self.subagents.get_running_count_by_session(session.key) == 0
            ):
                return await _drain_or_close_steer(limit=limit)

            now = asyncio.get_running_loop().time()
            if terminal_wait_deadline is None:
                terminal_wait_deadline = now + _SUBAGENT_TERMINAL_WAIT_SECONDS
            remaining = terminal_wait_deadline - now
            if remaining <= 0:
                return await _drain_or_close_steer(limit=limit)

            try:
                msg = await asyncio.wait_for(pending_queue.get(), timeout=remaining)
            except asyncio.TimeoutError:
                logger.warning(
                    "Timeout waiting for sub-agent completion before session {} exits",
                    session.key,
                )
                return await _drain_or_close_steer(limit=limit)

            return await _drain_pending(limit=limit, first_msg=msg)

        request_ctx = request_context or RequestContext(
            channel="cli",
            chat_id="direct",
            session_key=session.key if session is not None else None,
            runtime=runtime,
            media_root=self.media_root,
        )
        active_session_key = session.key if session else request_ctx.session_key
        request_metadata = request_ctx.metadata
        effective_scope = request_ctx.workspace_scope or self.workspace_scopes.for_turn(
            channel=request_ctx.channel,
            message_metadata=request_metadata,
            session_metadata=session.metadata if session is not None else None,
        )
        effective_tools = tools if tools is not None else self.tools
        include_memory = session.policy.persist if session is not None else True
        memory_key = run_context.session_key
        if (ephemeral and source_writer is None and memory_key is not None
                and self.sessions.has_managed_authority):
            live_session = self.sessions.get_cached(memory_key)
            mode = self.sessions.resolve_session_mode(memory_key)
            include_memory = include_memory or (
                mode.state == "active" and mode.mode == "legacy" and mode.binding is not None
                and (live_session is None or live_session.policy.persist)
                and self.context.memory.owns_dream_tools(effective_tools, effective_scope.project_path)
            )
        resource_policy = self._fork_dependencies.resource_policy
        managed_prompt = bool(
            request_ctx.channel == "websocket"
            and request_ctx.persistent_session
            and (
                resource_policy.managed_mode
                or (
                    resource_policy.folder_grants is not None
                    and (resource_policy.sandbox_default or resource_policy.managed_webui_only)
                )
            )
        )
        effective_project_root = await self._resolve_project_root(
            request_ctx, effective_scope.project_path,
        )
        if effective_project_root is not None and effective_scope.project_root != effective_project_root:
            effective_scope = replace(effective_scope, project_root=effective_project_root)
        transcript_builder = partial(
            self.context.build_transcript,
            channel=request_ctx.channel,
            workspace=self.workspace if managed_prompt else effective_scope.project_path,
            project_root=effective_project_root,
            include_memory=include_memory,
            tools=effective_tools,
            session=session,
        )
        if request_context is None:
            request_ctx = dataclasses.replace(
                request_ctx,
                workspace=effective_scope.project_path,
            )
        file_state_token = bind_file_states(self._file_state_store.for_session(active_session_key))
        request_token = bind_request_context(request_ctx)
        permission_owner = getattr(self.sessions, "desktop_permissions", None)
        workspace_token = bind_workspace_scope(
            effective_scope,
            permission_owner=permission_owner,
            task_reference=run_context.workspace_task_reference,
            full_reference=run_context.workspace_full_reference,
        )
        turn_scope_stack = ExitStack()
        # Compute lazily because create_goal may create goal metadata during this run.
        def _goal_continue() -> str | None:
            if source_writer is not None:
                metadata = source_writer.owner.read_snapshot().header["metadata"]
            else:
                metadata = session.metadata if session is not None else None
            _goal_lines = active_goal_runtime_lines(metadata)
            if not _goal_lines:
                return None
            # A plan alone never starts a continuation; it rides along with a live goal.
            _goal_lines = [*_goal_lines, *active_plan_runtime_lines(metadata)]
            return (
                "You have an active sustained goal:\n\n"
                + "\n".join(_goal_lines)
                + "\n\nPlease continue working toward the objective using your tools, "
                "or call update_goal with action='complete' if the work is truly finished."
            )

        session_metadata = {} if fresh_history else (session.metadata if session is not None else None)

        def validate_request_boundary() -> bool:
            validator = run_context.request_boundary_validator
            if validator is not None and not validator():
                return False
            if not run_context.child_followup_continuation:
                return True
            followup_validator = run_context.followup_boundary_validator
            if followup_validator is not None and not followup_validator():
                return False
            owner = run_context.execution_owner
            if owner is None:
                return False
            try:
                return not validate_execution_links(owner.read_snapshot().events)
            except Exception:
                return False

        run_context_token = set_current_turn_context(run_context)
        try:
            for scope in turn_scopes or ():
                turn_scope_stack.enter_context(scope)
            active_handle = (
                self.run_control.active_run(active_session_key)
                if active_session_key is not None
                else None
            )
            bound_origin = (
                active_handle.origin
                if (
                    active_handle is not None
                    and active_handle.run_id == run_context.run_id
                    and active_handle.origin is not None
                )
                else None
            )
            on_public_note: Callable[[str], Awaitable[None]] | None = None
            if active_session_key is not None and bound_origin is not None:
                bound_key = active_session_key

                async def _observe_public_note(note: str) -> None:
                    if self.run_control.observe_note(bound_key, bound_origin, note) is not None:
                        await self._publish_run_state_for_key(bound_key)

                on_public_note = _observe_public_note
            hook = build_agent_turn_hook(AgentTurnHookSpec(
                context_usage_hook=context_usage_hook,
                events=events,
                streaming=streaming,
                channel=request_ctx.channel,
                chat_id=request_ctx.chat_id,
                message_id=request_ctx.message_id,
                metadata=request_metadata,
                attributes=dict(request_ctx.attributes),
                session_key=active_session_key,
                workspace=effective_scope.project_path,
                tool_hint_max_length=self.tool_hint_max_length,
                registered_hook_factories=self._hook_factories,
                turn_hook_factories=list(hook_factories or []),
                registered_hooks=self._extra_hooks,
                turn_hooks=list(hooks or []),
                ephemeral=ephemeral,
                run_extra_hooks_for_ephemeral=run_extra_hooks_for_ephemeral,
                on_public_note=on_public_note,
            ))
            binding = external_binding(session.metadata) if session is not None else None
            if (child := run_context.external_child) is not None:
                if binding is None or child.external_policy is None or child.external_authority is None:
                    raise HarnessCapabilityError("The Claude Code child binding is unavailable.")
                grants = self._fork_dependencies.resource_policy.folder_grants
                approvals = NO_EVENTS
                route = child.approval_target
                if route is not None and route.channel == "websocket" and route.chat_id:
                    approvals = EventSink(partial(
                        self.bus.publish_event, channel=route.channel, chat_id=route.chat_id,
                    ))
                return await run_direct_turn(
                    self.external_harness, context=run_context, binding=binding,
                    scope=effective_scope, prompt=transcript_input.current_message or "",
                    image_paths=tuple(transcript_input.media or ()),
                    runtime=runtime, hook=hook, events=events,
                    permissions=self.sessions.desktop_permissions,
                    policy=replace(
                        child.external_policy,
                        sandbox_allow_local_binding=self.exec_config.sandbox_allow_local_binding,
                        sandbox_allowed_domains=(
                            child.external_policy.sandbox_allowed_domains
                            or tuple(self.exec_config.sandbox_allowed_domains)
                        ),
                    ),
                    usage_source=source_from_request(
                        active_session_key, channel=request_ctx.channel, metadata=request_metadata,
                    ),
                    private_roots=grants.sandbox_private_roots if grants is not None else (),
                    is_closing=self._lifecycle_is_closing,
                    workspace_is_authorized=partial(self._claude_child_workspace_is_authorized, child),
                    child=child, approval_events=approvals,
                    authorize_tool=partial(self._authorize_claude_child_tool, child, effective_scope.project_path),
                    tool_permissions=self.tools_config.permissions,
                )
            plan = resolve_turn_execution(binding, runtime)
            if plan is not None:
                eligible_source = (
                    run_context.request is not None
                    and run_context.request.source in {TurnSource.GATEWAY, TurnSource.DIRECT, TurnSource.SDK}
                )
                if binding is not None and (ephemeral or fresh_history or not eligible_source):
                    spec = get_harness_spec(binding.harness)
                    label = spec.display_name if spec is not None else "External harness"
                    raise HarnessCapabilityError(f"Send a message in the {label} chat to start a turn.")
                if (
                    not ephemeral
                    and not fresh_history
                    and source_writer is not None
                    and eligible_source
                ):
                    permissions = self.sessions.desktop_permissions
                    full = (
                        effective_scope.access_mode == "full"
                        and permissions.is_current_full_reference(run_context.workspace_full_reference)
                    )
                    policy_obj = self._fork_dependencies.resource_policy
                    grants = policy_obj.folder_grants
                    full_reference = run_context.workspace_full_reference if full else None
                    if plan.persist_session_binding:
                        workspace_path = effective_scope.project_path
                    else:
                        candidate_ws = effective_scope.project_path.resolve(strict=False)
                        if not candidate_ws.is_dir():
                            spec = get_harness_spec(plan.harness)
                            label = spec.display_name if spec is not None else "External harness"
                            error = (
                                f"{label} cannot run because the saved working folder is missing "
                                f"or unavailable: {effective_scope.project_path}. Reconnect the "
                                "folder or select another folder instead of falling back."
                            )
                            return AgentRunResult(
                                error, [], stop_reason="error", error=error,
                                failure_error_kind="harness_unavailable",
                            )
                        workspace_path = candidate_ws
                    turn_scope = (
                        effective_scope
                        if plan.persist_session_binding
                        else replace(effective_scope, project_path=workspace_path)
                    )

                    def _workspace_is_authorized() -> bool:
                        try:
                            policy_obj.validate_path(
                                workspace_path, "write", permission_owner=permissions,
                                permission_reference=full_reference,
                            )
                            policy_obj.validate_path(workspace_path, "exec")
                        except (OSError, ValueError):
                            return False
                        return True

                    writable = _workspace_is_authorized()
                    if plan.persist_session_binding and not writable:
                        spec = get_harness_spec(plan.harness)
                        label = spec.display_name if spec is not None else "External harness"
                        error = f"{label} requires write and command access to the working folder."
                        return AgentRunResult(
                            error, [], stop_reason="error", error=error,
                            failure_error_kind="harness_unavailable",
                        )
                    external_policy = (
                        ExternalToolPolicy(
                            mode="full_access" if full else "sandbox",
                            sandbox_command_dirs=(
                                policy_obj.sandbox_command_directories() if not full else ()
                            ),
                            sandbox_excluded_commands=tuple(self.exec_config.sandbox_excluded_commands),
                            sandbox_allow_local_binding=self.exec_config.sandbox_allow_local_binding,
                            sandbox_allow_unix_sockets=tuple(self.exec_config.sandbox_allow_unix_sockets),
                            sandbox_allowed_domains=tuple(self.exec_config.sandbox_allowed_domains),
                            allow_bridged_tools=True,
                        )
                        if writable
                        else ExternalToolPolicy(
                            mode="sandbox",
                            write_scope=(),
                            allow_bridged_tools=True,
                        )
                    )
                    runtime_blocks = tuple(await self._resolve_runtime_context_for_request(
                        request_ctx,
                        effective_tools,
                        include_skill_context=run_context.internal_include_skill_context,
                        include_routing_context=True,
                        include_external_parent_instructions=True,
                        resolved_project_root=effective_project_root,
                    ))
                    pre_last_event_id = _last_history_event_id(run_context.source_history)
                    resume_entry = (
                        read_external_resume(session.metadata, plan.resume_slot)
                        if session is not None
                        else None
                    )
                    current_message = transcript_input.current_message or ""
                    resolved_ws = str(workspace_path.resolve(strict=False))
                    last_slot = (
                        session.metadata.get(EXTERNAL_LAST_SLOT_KEY)
                        if session is not None
                        else None
                    )
                    resume_sid: str | None = None
                    if (
                        plan.persist_session_binding
                        and binding is not None
                        and resume_entry is None
                        and binding.external_session_id is not None
                    ):
                        # Legacy session-locked chats without a per-slot resume entry.
                        resume_sid = binding.external_session_id
                        turn_prompt = current_message
                    elif resume_entry is not None and resume_entry["workspace"] in {
                        str(workspace_path), resolved_ws,
                    }:
                        if (
                            pre_last_event_id is not None
                            and resume_entry["last_event_id"] == pre_last_event_id
                        ) or last_slot == plan.resume_slot:
                            resume_sid = resume_entry["session_id"]
                            turn_prompt = current_message
                        else:
                            delta_prompt = _build_cross_backend_delta_handoff(
                                run_context.source_history,
                                since_event_id=resume_entry["last_event_id"],
                                current_message=current_message,
                            )
                            if delta_prompt is not None:
                                resume_sid = resume_entry["session_id"]
                                turn_prompt = delta_prompt
                            else:
                                turn_prompt = _build_cross_backend_handoff(
                                    run_context.source_history, current_message,
                                )
                    else:
                        turn_prompt = _build_cross_backend_handoff(
                            run_context.source_history, current_message,
                        )
                    turn_binding = (
                        replace(binding, external_session_id=resume_sid)
                        if plan.persist_session_binding and binding is not None
                        else SessionHarnessBinding("external", plan.harness, resume_sid, None, 0)
                    )
                    observed_sid: list[str] = [resume_sid] if resume_sid is not None else []

                    def _remember_sid(sid: str) -> bool:
                        if sid:
                            observed_sid.append(sid)
                        return True

                    if active_handle is not None and active_handle.run_id == run_context.run_id:
                        active_handle.harness_kind = plan.harness
                        if (
                            active_session_key is not None
                            and not isinstance(active_handle.adapter, ExternalTaskRunControlAdapter)
                        ):
                            prior_admit_steer = getattr(active_handle.adapter, "admit_steer", None)
                            active_handle.adapter = ExternalTaskRunControlAdapter(
                                self.external_harness,
                                active_session_key,
                                admit_steer=prior_admit_steer,
                                fallback_task=active_handle.active_task,
                            )

                    if (
                        session is not None
                        and session.policy.persist
                        and active_session_key is not None
                        and not source_writer.failed
                    ):
                        source_writer.store.update_metadata(
                            active_session_key, {EXTERNAL_LAST_SLOT_KEY: plan.resume_slot},
                        )
                        session.metadata[EXTERNAL_LAST_SLOT_KEY] = plan.resume_slot

                    turn_result = await run_direct_turn(
                        self.external_harness,
                        context=run_context,
                        binding=turn_binding,
                        scope=turn_scope,
                        prompt=external_prompt(turn_prompt, request_metadata),
                        image_paths=tuple(transcript_input.media or ()),
                        runtime=runtime,
                        hook=hook,
                        events=events,
                        permissions=permissions,
                        policy=external_policy,
                        usage_source=source_from_request(
                            active_session_key, channel=request_ctx.channel, metadata=request_metadata,
                        ),
                        private_roots=grants.sandbox_private_roots if grants is not None else (),
                        is_closing=self._lifecycle_is_closing,
                        workspace_is_authorized=_workspace_is_authorized if writable else (lambda: True),
                        on_approval_state=partial(
                            self._update_run_approval_state, active_session_key, run_context.run_id,
                        ) if active_session_key is not None else None,
                        drain_steer=_drain_external_steer if pending_queue is not None else None,
                        tool_permissions=self.tools_config.permissions,
                        tools=effective_tools,
                        disabled_tools=(
                            frozenset(session.policy.disabled_tools)
                            if session is not None else frozenset()
                        ),
                        persist_session_binding=plan.persist_session_binding,
                        on_session_id=_remember_sid,
                        model_transport=plan.transport_mode,
                        runtime_context=runtime_blocks,
                        artifact_reader_factory=self._artifact_reader_factory,
                    )
                    saved_sid = observed_sid[-1] if observed_sid else (
                        turn_binding.external_session_id if plan.persist_session_binding else None
                    )
                    if (
                        saved_sid
                        and session is not None
                        and session.policy.persist
                        and active_session_key is not None
                        and not source_writer.failed
                    ):
                        post_event_id = _last_snapshot_event_id(
                            source_writer.owner.read_snapshot().events,
                        )
                        if post_event_id is not None:
                            next_resume = updated_external_resume(
                                session.metadata,
                                plan.resume_slot,
                                {
                                    "session_id": saved_sid,
                                    "last_event_id": post_event_id,
                                    "workspace": str(workspace_path),
                                },
                            )
                            source_writer.store.update_metadata(
                                active_session_key, {EXTERNAL_RESUME_KEY: next_resume},
                            )
                            session.metadata[EXTERNAL_RESUME_KEY] = next_resume
                    return turn_result
            if (
                source_writer is not None
                and session is not None
                and session.policy.persist
                and active_session_key is not None
                and not source_writer.failed
                and EXTERNAL_RESUME_KEY in session.metadata
                and session.metadata.get(EXTERNAL_LAST_SLOT_KEY) != "native"
            ):
                source_writer.store.update_metadata(
                    active_session_key, {EXTERNAL_LAST_SLOT_KEY: "native"},
                )
                session.metadata[EXTERNAL_LAST_SLOT_KEY] = "native"
            def build_source_transcript(tools: ToolRegistry) -> SourceTranscript:
                if run_context.source_history is None:
                    raise ValueError("Source run requires explicitly bound history")
                source_transcript = self.context.build_source_transcript(
                    transcript_input, history=run_context.source_history,
                    input_event_id=run_context.source_input_event_id,
                    channel=request_ctx.channel, workspace=effective_scope.project_path,
                    project_root=effective_project_root,
                    include_memory=session.policy.persist if session is not None else True,
                    tools=tools, session=session,
                    system_prompt_override=run_context.internal_system_prompt,
                    include_skill_context=run_context.internal_include_skill_context)
                instructions = run_context.internal_system_instructions
                if instructions and run_context.internal_system_prompt is None:
                    nodes = list(source_transcript.nodes)
                    system = nodes[0] if nodes else None
                    if not isinstance(system, RuntimeNode) or system.message.get("role") != "system":
                        raise RuntimeError("canonical child context is missing its governing system prompt")
                    system_message = deepcopy(system.message)
                    system_message.pop("_meta", None)
                    system_message["content"] = (
                        f"{system_message.get('content', '')}\n\n{instructions}"
                    )
                    nodes[0] = RuntimeNode(system.node_id, system_message)
                    source_transcript = SourceTranscript(tuple(nodes))
                return source_transcript

            run_context.artifact_read_allowed = (
                (
                    self._artifact_reader_factory is not None
                    or self.runner.artifact_reader_factory is not None
                )
                and session is not None and 'read_artifact' not in session.policy.disabled_tools
                and 'read_file' in effective_tools.tool_names)
            result = await self.runner.run(AgentRunSpec(
                artifact_read_allowed=run_context.artifact_read_allowed,
                canonical_child_artifact_input=run_context.canonical_child_artifact_input,
                initial_messages=None,
                source_transcript_builder=(
                    build_source_transcript if source_writer is not None else None
                ),
                source_isolated=fresh_history,
                source_initial_eligible_ids=frozenset(
                    node.event_id for node in run_context.source_history.nodes if isinstance(node, SourceNode)
                ) if run_context.source_history is not None else frozenset(),
                tools=effective_tools,
                tool_surface=tool_surface,
                tool_policy=tool_policy,
                turn_context=run_context,
                fail_on_tool_error=True,
                allow_pre_dispatch_recovery=allow_pre_dispatch_recovery,
                runtime=runtime,
                max_iterations=(run_context.internal_max_iterations or self.max_iterations),
                max_budget_continuations=run_context.internal_max_continuations,
                max_tool_result_chars=self.max_tool_result_chars,
                transcript_input=transcript_input,
                transcript_builder=transcript_builder,
                hook=hook,
                concurrent_tools=True,
                workspace=effective_scope.project_path,
                session_key=session.key if session else None,
                provider_retry_mode=self.provider_retry_mode,
                checkpoint_callback=_checkpoint,
                source_writer=source_writer,
                request_boundary_validator=(
                    validate_request_boundary
                    if run_context.request_boundary_validator is not None
                    or run_context.child_followup_continuation
                    else None
                ),
                followup_request_acknowledged=run_context.followup_request_acknowledged,
                pending_followup_acknowledgments=list(
                    run_context.pending_followup_acknowledgments,
                ),
                source_compaction_idle_timeout_seconds=(
                    getattr(self, "_source_compaction_idle_timeout_seconds", 45.0)
                ),
                source_compaction_overall_timeout_seconds=(
                    getattr(self, "_source_compaction_overall_timeout_seconds", 120.0)
                ),
                source_compaction_pressure_trigger_ratio=(
                    getattr(self, "_source_compaction_pressure_trigger_ratio", 0.80)
                ),
                source_compaction_target_ratio=(
                    getattr(self, "_source_compaction_target_ratio", 0.50)
                ),
                source_compaction_summary_generation_tokens=(
                    getattr(self, "_source_compaction_summary_generation_tokens", None)
                ),
                source_compaction_max_append_segments=(
                    getattr(self, "_source_compaction_max_append_segments", 3)
                ),
                source_compaction_runtime=(
                    self.compaction_runtime(runtime) if source_writer is not None else None
                ),
                on_source_checkpoint=(
                    lambda snapshot: self.queue_memory_rollout(
                        snapshot.to_session(), self.compaction_runtime(runtime),
                    )
                ) if not ephemeral and not fresh_history and source_writer is not None else None,
                consolidate_history=(
                    partial(
                        self.consolidator.summarize_transcript,
                        runtime=runtime,
                        session_key=session.key,
                        tools=effective_tools.get_definitions(),
                    )
                    if session is not None and not ephemeral and not fresh_history and source_writer is None
                    else None
                ),
                consolidate_provider_compaction=(
                    partial(
                        self.consolidator.summarize_provider_compaction,
                        runtime=runtime,
                        session_key=session.key,
                        tools=effective_tools.get_definitions(),
                    )
                    if session is not None and not ephemeral and not fresh_history and source_writer is None
                    else None
                ),
                injection_callback=_drain_pending,
                drain_before_first_request=(
                    active_session_key is not None
                    and (active_run := self.run_control.active_run(active_session_key)) is not None
                    and active_run.steer_mailbox is pending_queue
                    and pending_queue is not None
                ),
                terminal_injection_callback=_wait_for_pending,
                # Sustained goals may legitimately exceed KOHAKU_LLM_TIMEOUT_S; idle stall
                # is still capped by KOHAKU_STREAM_IDLE_TIMEOUT_S in streaming providers.
                llm_timeout_s=runner_wall_llm_timeout_s(
                    self.sessions,
                    session.key if session is not None else request_ctx.session_key,
                    metadata=session_metadata,
                    message_metadata=request_metadata,
                ),
                continuation_callback=None if fresh_history else _goal_continue,
                finalize_on_max_iterations=turn_continuation.should_finalize_on_max_iterations(
                    pending_queue_available=pending_queue is not None and session is not None,
                    session_metadata=session_metadata,
                    message_metadata=request_metadata,
                ),
                llm_usage_source=source_from_request(
                    active_session_key,
                    channel=request_ctx.channel,
                    metadata=request_metadata,
                ),
                events=events,
            ))
        finally:
            try:
                turn_scope_stack.close()
            finally:
                reset_current_turn_context(run_context_token)
                reset_workspace_scope(workspace_token)
                reset_request_context(request_token)
                reset_file_states(file_state_token)
        if result.stop_reason in {"max_iterations", "repeated_no_progress"}:
            if result.stop_reason == "max_iterations":
                logger.warning("Max iterations ({}) reached", self.max_iterations)
            else:
                logger.warning("Stopped: repeated tool call made no progress")
            should_stream = turn_continuation.should_stream_budget_response(
                stop_reason=result.stop_reason,
                pending_queue_available=pending_queue is not None and session is not None,
                session_metadata=session_metadata,
                message_metadata=request_metadata,
            )
            # Push final content through stream so streaming channels (e.g. Feishu)
            # update the card instead of leaving it empty.
            if events.publish is not None and streaming and should_stream:
                stream_content = (
                    result.pending_stream_content
                    if result.pending_stream_content is not None
                    else result.final_content or ""
                )
                await events.publish(StreamDeltaEvent(content=stream_content))
                await events.publish(StreamEndEvent())
        elif result.stop_reason == "error":
            session_key = run_context.session_key
            active_run = (
                self.run_control.active_run(session_key)
                if session_key is not None
                else None
            )
            if (
                active_run is not None
                and active_run.run_id == run_context.run_id
                and active_run.cancel_requested
            ):
                logger.warning(
                    "LLM returned error after explicit Stop for {}; settling as cancelled",
                    session_key,
                )
                raise asyncio.CancelledError()
            logger.error("LLM returned error: {}", (result.final_content or "")[:200])
        return result

    async def run(self) -> None:
        """Run the agent loop, dispatching messages as tasks to stay responsive to /stop."""
        if self._lifecycle_is_closing():
            return
        self._loop_task = asyncio.current_task()
        self._running = True
        await self._reconcile_background_results_once()
        try:
            logger.info("Agent loop started")

            while self._running:
                try:
                    msg = await asyncio.wait_for(self.bus.consume_inbound(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue
                except asyncio.CancelledError:
                    # Preserve real task cancellation so shutdown can complete cleanly.
                    # Only ignore non-task CancelledError signals that may leak from integrations.
                    if not self._running or task_is_cancelling():
                        raise
                    logger.warning(
                        "Ignoring leaked CancelledError while consuming inbound messages"
                    )
                    continue
                except Exception as e:
                    logger.warning("Error consuming inbound message: {}, continuing...", e)
                    continue

                # A concurrent close may have ended the run while this
                # message was waking the consumer.  Recheck the synchronous
                # fence before admitting any new turn.
                if self._lifecycle_is_closing() or not self._running:
                    break

                raw = msg.content.strip()
                effective_key = self._effective_session_key(msg)
                background_source = (
                    msg.source_state if pending_background_result(msg) is not None else None
                )
                if background_source is not None:
                    try:
                        self._read_expected_source(effective_key, background_source)
                    except SourceOriginMismatchError:
                        continue
                    except Exception:
                        logger.exception("Could not read background result source for {}", effective_key)
                        continue
                if "approval_decision" in msg.metadata and await self._dispatch_bus_approval_control(
                    msg, effective_key,
                ):
                    continue
                if (
                    msg.channel == "websocket"
                    and msg.metadata.get(WEBUI_REQUEST_INTENT_METADATA_KEY) == "steer"
                ):
                    target_turn_id = msg.metadata.get(WEBUI_TARGET_TURN_METADATA_KEY)
                    if (
                        msg.metadata.get(INBOUND_META_USER_SHELL) is not True
                        and self.commands.is_dispatchable_command(raw)
                        and self._webui_steering_rejection(msg) is None
                    ):
                        await self._dispatch_command_inline(msg, effective_key, raw, self.commands.dispatch)
                        continue
                    if not isinstance(target_turn_id, str) or not await self.run_control.enqueue_steer(
                        effective_key, msg, turn_id=target_turn_id,
                    ):
                        await self._reject_webui_admission(msg, "not_admitted", "steering_target_changed")
                    continue
                continuation = workspace_access_continuation(msg, session_key=effective_key)
                normalized_cmd = normalize_command_text(raw).lower()
                protocol_stop = (
                    msg.metadata.get(INBOUND_META_STOP_CLIENT) is True
                    and normalized_cmd == "/stop"
                )
                side_channel_model = (
                    bool(normalized_cmd)
                    and normalized_cmd.split(maxsplit=1)[0] == "/model"
                )
                if (
                    msg.is_user_input
                    and continuation is None
                    and not protocol_stop
                    and not side_channel_model
                ):
                    if msg.sender_id != "subagent":
                        try:
                            command_name = raw.lower().split(maxsplit=1)[0] if raw else ""
                            self._retire_workspace_task_before_input(
                                effective_key,
                                reason=(
                                    "task_cancelled"
                                    if command_name == "/stop"
                                    else "task_replaced"
                                ),
                                active_turn=effective_key in self._pending_queues,
                            )
                        except Exception:
                            logger.exception(
                                "Workspace task authority could not be fenced for {}",
                                effective_key,
                            )
                            await self.bus.publish_outbound(OutboundMessage(
                                channel=msg.channel,
                                chat_id=msg.chat_id,
                                content="Message could not be accepted because workspace permission state is unavailable.",
                                reply_to=msg.metadata.get("message_id"),
                                metadata=dict(msg.metadata),
                            ))
                            continue
                    immediate = (
                        effective_key not in self._pending_queues
                        or (msg.channel != "system" and self.commands.is_priority(raw))
                        or (msg.channel != "system" and self.commands.is_dispatchable_command(raw))
                    )
                    if immediate:
                        try:
                            self.sessions.invalidate_workspace_access_request(effective_key)
                        except Exception:
                            logger.exception(
                                "Workspace task supersession could not be committed for {}",
                                effective_key,
                            )
                            await self.bus.publish_outbound(OutboundMessage(
                                channel=msg.channel,
                                chat_id=msg.chat_id,
                                content="Message could not be accepted because workspace task state is unavailable.",
                                reply_to=msg.metadata.get("message_id"),
                                metadata=dict(msg.metadata),
                            ))
                            continue
                if await agent_context.handle_runtime_control(self, msg, self.tools):
                    continue
                if (
                    msg.require_existing_session
                    and continuation is None
                    and background_source is None
                    and self.sessions.get_cached(effective_key) is None
                ):
                    continue
                if msg.is_user_input:
                    await self.runtime_event_publisher.user_input_accepted(msg, effective_key)
                if msg.channel != "system" and self.commands.is_priority(raw):
                    await self._dispatch_command_inline(
                        msg, effective_key, raw,
                        self.commands.dispatch_priority,
                    )
                    continue
                if self._try_inject_busy_process_completion(msg, effective_key):
                    continue
                deferred = False
                for label, coordinator in self._automation_turn_coordinators:
                    if coordinator.defer_if_active(
                        msg,
                        session_key=effective_key,
                        active_session_keys=self._pending_queues.keys(),
                    ):
                        logger.info(
                            "Deferred {} turn for active session {}",
                            label,
                            effective_key,
                        )
                        deferred = True
                        break
                if deferred:
                    continue
                routed_msg = msg
                if effective_key != msg.session_key:
                    routed_msg = dataclasses.replace(
                        msg,
                        session_key_override=effective_key,
                    )
                    copy_pending_followup_proof(msg, routed_msg)
                    copy_workspace_access_continuation(msg, routed_msg)
                    copy_full_permission_message_reference(msg, routed_msg)
                if continuation is not None:
                    if workspace_access_continuation(
                        routed_msg, session_key=effective_key,
                    ) is None:
                        continue
                    # A continuation competes for a separate canonical owner;
                    # it is never ordinary mid-turn queue injection.
                    self._enqueue_bus_dispatch(routed_msg, effective_key)
                    continue
                # A newer WebUI message must supersede an explicit recovery
                # before it is injected into that recovery's pending queue.
                # Without this admission point, a recovered turn could finish
                # first and only then observe the user's newer request.
                if (
                    effective_key in self._pending_queues
                    and msg.channel == "websocket"
                    and self._recovery_admission is not None
                    and not await self._recovery_admission.admit(routed_msg)
                ):
                    continue
                # If this session already has an active pending queue (i.e. a task
                # is processing this session), route the message there for mid-turn
                # injection instead of creating a competing task.
                if effective_key in self._pending_queues:
                    # Non-priority commands must not be queued for injection;
                    # dispatch them directly (same pattern as priority commands).
                    if msg.channel != "system" and self.commands.is_dispatchable_command(raw):
                        await self._dispatch_command_inline(
                            msg, effective_key, raw,
                            self.commands.dispatch,
                        )
                        continue
                    pending_msg = routed_msg
                    session = self.sessions.get_or_create(effective_key)
                    canonical_followup = (
                        pending_msg.channel == "websocket" and session.policy.persist
                        and self.sessions.source_backend(effective_key) is not None
                    )
                    if canonical_followup:
                        identifier = mint_pending_followup_id(pending_msg)
                        try:
                            outcome = await self._admit_pending_activity(
                                effective_key, pending_msg, followup_id=identifier,
                            )
                        except asyncio.CancelledError:
                            raise
                        except Exception:
                            logger.exception("Source follow-up admission failed for {}", effective_key)
                            outcome = _ForegroundActivityResult()
                        if outcome.followup_pending is False:
                            continue
                        if outcome.followup_pending is not True or outcome.callback_error is not None:
                            if outcome.followup_pending is True:
                                self._retain_pending_for_republish(effective_key, pending_msg)
                            await self.bus.publish_outbound(OutboundMessage(
                                channel=msg.channel, chat_id=msg.chat_id,
                                content=("Follow-up saved for retry after this turn."
                                         if outcome.followup_pending is True else
                                         "Follow-up could not be accepted. Please resend it."),
                                metadata=dict(msg.metadata),
                            ))
                            continue
                    else:
                        followup_id = record_pending_followup(session, pending_msg)
                        if followup_id is not None:
                            original_pending = pending_msg
                            pending_msg = dataclasses.replace(
                                pending_msg,
                                metadata={**pending_msg.metadata, PENDING_FOLLOWUP_ID_KEY: followup_id},
                            )
                            copy_pending_followup_proof(original_pending, pending_msg)
                            self.sessions.save(session)
                    queue = self._pending_queues.get(effective_key)
                    if queue is None:
                        self._enqueue_bus_dispatch(pending_msg, effective_key)
                        continue
                    try:
                        queue.put_nowait(pending_msg)
                    except asyncio.QueueFull:
                        logger.warning(
                            "Pending queue full for session {}, falling back to queued task",
                            effective_key,
                        )
                        msg = pending_msg
                    else:
                        logger.info(
                            "Routed follow-up message to pending queue for session {}",
                            effective_key,
                        )
                        continue
                # Compute the effective session key before dispatching
                # This ensures /stop command can find tasks correctly when unified session is enabled
                self._enqueue_bus_dispatch(msg, effective_key)
        finally:
            if getattr(self, "_loop_task", None) is asyncio.current_task():
                self._loop_task = None
            await self.aclose()

    def preserve_inflight_turns_on_shutdown(self) -> None:
        """Keep durable checkpoints when the owning gateway exits.

        Normal cancellation intentionally materializes partial output so a
        user-stopped turn leaves a readable conversation.  Gateway lifecycle
        shutdown is different: RecoveryCoordinator needs the checkpoint intact
        to safely offer the unfinished turn for explicit continuation later.
        """
        self._preserve_inflight_turns_on_shutdown = True

    @asynccontextmanager
    async def _bus_turn_scope(
        self, original: InboundMessage, key: str,
        settlement: _CompactDispatchSettlement | None = None,
        *,
        suppress_channel_output: bool = False,
    ) -> AsyncGenerator[_AdmittedTurnIO]:
        """Own bus delivery and the injection queue inside canonical admission."""
        msg = dataclasses.replace(original, session_key_override=key, metadata=dict(original.metadata))
        copy_pending_followup_proof(original, msg)
        current = asyncio.current_task()
        root_binding = self._active_root_bindings.get(current) if current is not None else None
        delivery = self.turn_delivery_factory.unrouted(
            msg,
            key,
            suppress_channel_output=suppress_channel_output,
            admitted_source=root_binding.source_state if root_binding is not None else None,
        )
        active_run = self.run_control.active_run(key)
        run_for_task = (
            active_run
            if active_run is not None and active_run.active_task is current else None
        )
        mailbox = run_for_task.steer_mailbox if run_for_task is not None else None
        pending: asyncio.Queue[InboundMessage] = (
            mailbox if mailbox is not None else asyncio.Queue(maxsize=20)
        )
        io = _AdmittedTurnIO(pending_queue=pending, delivery=delivery)
        activity_admission = self._source_activity_admissions.get(key)
        if activity_admission is not None:
            if (
                current is None
                or root_binding is None
                or root_binding.session_key != key
                or not activity_admission.bind_root_queue(
                    pending,
                    root_task=current,
                    run_id=root_binding.run_id,
                    source_state=root_binding.source_state,
                )
            ):
                raise RuntimeError("Canonical root queue could not bind to its source owner")
        self._pending_queues[key] = pending
        if current is not None and key != original.session_key:
            self._track_active_task(key, current)
        stage_entered = False
        cancellation_cleanup_ready: bool | None = None

        def notify(error: BaseException | None = None) -> None:
            for _, coordinator in self._automation_turn_coordinators:
                try:
                    if error is not None:
                        coordinator.complete(msg, error=error)
                    else:
                        coordinator.complete(msg, response=io.result.outbound if io.result else None)
                except Exception:
                    logger.warning('Automation completion observer failed for {}', key)

        def continuing() -> bool:
            return turn_continuation.internal_continuation_pending((io.message or msg).metadata)

        async def bounded(awaitable: Awaitable[Any]) -> Any:
            operation = asyncio.ensure_future(awaitable)
            try:
                done, _ = await asyncio.wait({operation}, timeout=_BUS_CLEANUP_TIMEOUT_SECONDS)
                if done:
                    return operation.result()
                raise TimeoutError('bus cleanup deadline exceeded')
            finally:
                if not operation.done():
                    self._bus_cleanup_tasks.setdefault(key, set()).add(operation)
                    operation.cancel()
                    # Do not let cancellation-resistant collaborators hold admission.
                    # Consume eventual errors; admission waits for every late operation.
                    def finished(task: asyncio.Future[Any]) -> None:
                        if not task.cancelled():
                            task.exception()
                    operation.add_done_callback(finished)

        async def settle_cancellation_operation(
            awaitable: Awaitable[Any],
            description: str,
        ) -> bool:
            """Request cancellation by one deadline, then join under this turn owner."""
            loop = asyncio.get_running_loop()
            deadline = loop.time() + _BUS_CLEANUP_TIMEOUT_SECONDS
            operation = asyncio.ensure_future(awaitable)
            cancellation_requested = False
            while not operation.done():
                remaining = deadline - loop.time()
                if remaining <= 0 and not cancellation_requested:
                    operation.cancel()
                    cancellation_requested = True
                    continue
                try:
                    await asyncio.wait(
                        {operation},
                        timeout=None if cancellation_requested else remaining,
                    )
                except asyncio.CancelledError:
                    # Keep the admitted owner alive through repeated cancellation.
                    continue
            try:
                operation.result()
            except asyncio.CancelledError:
                logger.warning('{} was cancelled for {}', description, key)
                return False
            except Exception as exc:
                logger.warning('{} failed for {}: {}', description, key, type(exc).__name__)
                return False
            return True

        async def cleanup() -> None:
            if self._pending_queues.get(key) is pending:
                self._pending_queues.pop(key)
            items = self._pending_republish.pop(key, [])
            while not pending.empty():
                items.append(pending.get_nowait())
            turn_stopped = cancellation_cleanup_ready is not None or (
                run_for_task is not None and run_for_task.cancel_requested
            )
            for index, item in enumerate(items):
                if pending_child_followup(item) is not None or item.sender_id == ROUTED_STEER_SENDER:
                    continue
                if pending_followup_id(item) in self._stopped_pending_followup_ids.get(key, set()):
                    continue
                if item.sender_id == "system:process" and turn_stopped:
                    self._local_trigger_turns.complete(
                        item, error=ProcessContinuationCancelledError("owner_cancelled"),
                    )
                    continue
                try:
                    self.bus.publish_inbound_nowait(item)
                except Exception:
                    self._pending_republish[key] = items[index:]
                    logger.warning('Retained unpublished pending input for {}', key)
                    break
            self._stopped_pending_followup_ids.pop(key, None)
            idle_published = False
            try:
                if not continuing() and cancellation_cleanup_ready is None:
                    await bounded(delivery.idle())
                    idle_published = True
            except Exception:
                logger.warning('Bus idle publication failed for {}', key)
            try:
                if not continuing() and cancellation_cleanup_ready is not None:
                    idle_published = await settle_cancellation_operation(
                        delivery.idle(), 'Cancellation idle publication',
                    )
                if idle_published:
                    self.runtime_event_publisher.clear_turn(key)
            except Exception:
                logger.warning('Bus turn clearing failed for {}', key)
            try:
                if cancellation_cleanup_ready is not None or (
                    run_for_task is not None and run_for_task.cancel_requested
                ):
                    self._cancel_deferred_process_turns(key)
                await bounded(self._publish_next_deferred_automation_turn(key))
            except Exception:
                logger.warning('Deferred automation publication failed for {}', key)

        async def settle_cancelled_turn() -> None:
            nonlocal cancellation_cleanup_ready
            cancellation_cleanup_ready = False
            if (
                msg.sender_id == "system:process"
                and run_for_task is not None
                and run_for_task.cancel_requested
            ):
                notify(ProcessContinuationCancelledError("owner_cancelled"))
            else:
                notify(asyncio.CancelledError())
            await settle_cancellation_operation(
                delivery.abort_stream(), 'Stream abort',
            )
            if stage_entered and key not in self._discarding_sessions and not self._preserve_inflight_turns_on_shutdown:
                try:
                    session = self.sessions.get_or_create(key)
                    if restore_runtime_checkpoint(session):
                        self._clear_pending_user_turn(session)
                        self.sessions.save(session)
                except Exception:
                    logger.warning('Cancelled checkpoint restoration failed for {}', key)
            is_compact = normalize_command_text(msg.content).lower() == '/compact'
            ordinary_terminal_required = (
                stage_entered
                and io.result is None
                and key not in self._discarding_sessions
                and not continuing()
            )
            if is_compact:
                cancellation_cleanup_ready = await settle_cancellation_operation(
                    delivery.complete(None, publish_completion=True),
                    'Cancelled compact completion',
                )
            elif ordinary_terminal_required:
                cancellation_cleanup_ready = await settle_cancellation_operation(
                    delivery.publish_cancelled_terminal(),
                    'Cancelled terminal publication',
                )
            else:
                cancellation_cleanup_ready = True

        try:
            if settlement is not None:
                current = asyncio.current_task()
                if (current is None or self._compact_dispatches.get(current) is not settlement
                        or settlement.key != key):
                    raise RuntimeError("compact dispatch settlement identity mismatch")
                settlement.claimed = True
            delivery = self.turn_delivery_factory.create(
                msg,
                key,
                enable_stream=True,
                suppress_channel_output=suppress_channel_output,
                admitted_source=root_binding.source_state if root_binding is not None else None,
            )
            io.delivery = delivery
            stage_entered = True
            await self._publish_stop_target_for_key(key)
            yield io
        except asyncio.CancelledError:
            await settle_cancelled_turn()
            raise
        except Exception as exc:
            if run_for_task is not None and run_for_task.cancel_requested:
                logger.warning('Turn raised {} after explicit Stop for {}', type(exc).__name__, key)
                await settle_cancelled_turn()
                raise asyncio.CancelledError() from exc
            notify(exc)
            try:
                await bounded(delivery.fail(publish_completion=not continuing(), error=exc))
            except Exception:
                logger.warning('Bus failure publication failed for {}', key)
            raise
        else:
            assert io.result is not None
            notify()
            try:
                await delivery.complete(io.result.outbound,
                    publish_completion=not continuing())
            except asyncio.CancelledError:
                io.delivery_error = 'CancelledError'
                try:
                    await bounded(delivery.abort_stream())
                except Exception:
                    logger.warning('Stream abort after delivery cancellation failed for {}', key)
                raise
            except Exception as exc:
                io.delivery_error = type(exc).__name__
                logger.warning('Computed turn delivery failed for {}: {}', key, type(exc).__name__)
        finally:
            # Finish admitted cleanup before releasing its lock, including repeated cancellation.
            task = asyncio.create_task(cleanup())
            cancelled = False
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    cancelled = True
            task.result()
            if cancelled:
                raise asyncio.CancelledError()

    def _child_approval_control_is_current(
        self,
        msg: InboundMessage,
        key: str,
        snapshot: ApprovalSnapshot,
        expected: ChildControlState,
    ) -> bool:
        """Check exact original-chat identity without admitting parent input."""
        pending, decision = snapshot.pending, snapshot.decision
        tree = self._fork_dependencies.foreground_manager._delegation_tree
        if pending is None or decision is None or tree is None:
            return False
        child = tree.child(expected.child_id)
        if (
            child is None
            or child.root_key != key
            or child.session_key != pending.session_key
            or child.state != "waiting_approval"
            or not child.holds_capacity
            or child.pending_approval_id != pending.approval_id
            or child.blocked_run_id != pending.run_id
            or child.current_run_id != pending.run_id
            or not isinstance(pending.effect_id, str)
            or re.fullmatch(r"[0-9a-f]{64}", pending.effect_id) is None
            or child.pending_effect_id != pending.effect_id
            or pending.source_state is None
            or not expected.child_source_state.same_origin(pending.source_state)
            or expected.root_source_state is None
            or not tree._child_control_state_matches(expected)
        ):
            return False
        # Public child controls require exact owner identity. Effect and inner
        # turn echoes are optional corroboration of the canonical pending owner.
        if any(actual is None or actual != wanted for actual, wanted in (
            (decision.session_key, pending.session_key),
            (decision.session_incarnation, pending.session_incarnation),
            (decision.run_id, pending.run_id),
            (decision.generation, pending.generation),
        )):
            return False
        if any(actual is not None and actual != wanted for actual, wanted in (
            (decision.turn_id, pending.turn_id),
            (decision.effect_id, pending.effect_id),
        )):
            return False
        if msg.channel == "websocket":
            from kohaku.security.desktop_permissions import permission_source_token
            from kohaku.webui.metadata import WEBUI_SOURCE_TOKEN_METADATA_KEY

            state = expected.root_source_state
            if msg.metadata.get(WEBUI_SOURCE_TOKEN_METADATA_KEY) != permission_source_token({
                "store_identity": state.store_identity,
                "incarnation": state.incarnation,
                "generation": state.generation,
            }):
                return False
        return True

    async def _dispatch_bus_approval_control(self, msg: InboundMessage, key: str) -> bool:
        """Resolve child decisions before parent retirement, queues or lifecycle."""
        provenance = self._approval_provenance(msg)
        if not provenance.may_decide_pending:
            # Automated ingress never resolves a pending approval. Drop the
            # decision and keep the request available to the foreground.
            logger.warning(
                "Refused typed approval decision from {} ingress for {}",
                provenance.value,
                key,
            )
            return True
        try:
            decision = ApprovalDecision.from_mapping(msg.metadata["approval_decision"])
        except (TypeError, ValueError):
            await self._reject_webui_admission(msg, "not_admitted", "invalid_approval_decision")
            return True
        metadata = self.sessions.read_session_metadata(key)
        try:
            binding = external_binding(metadata.get("metadata") if metadata is not None else None)
        except ValueError:
            await self._reject_webui_admission(msg, "not_admitted", "approval_stale")
            return True
        if binding is not None or self.external_harness.approvals.owns(decision.approval_id):
            try:
                accepted = self.external_harness.approvals.resolve(decision, control_session_key=key)
            except ExternalApprovalSaveError:
                await self._reject_webui_admission(msg, "not_admitted", "approval_save_failed")
                return True
            if not accepted:
                await self._reject_webui_admission(msg, "not_admitted", "approval_stale")
            return True
        snapshot = await self.approval_admission.snapshot_decision(key, decision)
        pending = snapshot.pending
        if snapshot.action == "invalid_approval_decision":
            await self._reject_webui_admission(msg, "not_admitted", snapshot.action)
            return True
        if snapshot.action not in {"affirmative", "negative"} or pending is None:
            await self._reject_webui_admission(msg, "not_admitted", "approval_stale")
            return True
        if pending.session_key == key:
            # Root approvals retain their existing canonical admission path.
            return False
        manager = self._fork_dependencies.foreground_manager
        tree = manager._delegation_tree
        child = tree.child_for_session(pending.session_key) if tree is not None else None
        expected = (
            tree.capture_child_control_state(child.child_id)
            if tree is not None and child is not None else None
        )
        if expected is None or not self._child_approval_control_is_current(msg, key, snapshot, expected):
            await self._reject_webui_admission(msg, "not_admitted", "approval_stale")
            return True

        async def resume_child() -> None:
            try:
                current = await self.approval_admission.snapshot_decision(key, decision)
                if (
                    self._lifecycle_is_closing()
                    or current.pending is not pending
                    or current.action not in {"affirmative", "negative"}
                    or not self._child_approval_control_is_current(msg, key, current, expected)
                ):
                    await self._reject_webui_admission(msg, "not_admitted", "approval_stale")
                    return
                # Carry the original chat route into child activity publication.
                with request_context(RequestContext(
                    channel=msg.channel,
                    chat_id=msg.chat_id,
                    session_key=key,
                )):
                    result = await manager.resume_child_approval_decision(
                        child_id=expected.child_id,
                        approval_id=pending.approval_id,
                        blocked_run_id=pending.run_id or "",
                        decision=decision,
                        approval_target=DeliveryTarget(channel=msg.channel, chat_id=msg.chat_id),
                    )
                if result is None or result.stop_reason == "approval_stale":
                    await self._reject_webui_admission(msg, "not_admitted", "approval_stale")
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Child approval control could not be resumed for {}", key)
                await self._reject_webui_admission(msg, "not_admitted", "approval_stale")

        # The manager attaches the actual execution to the resolved child. This
        # waiter is shutdown-tracked, never a parent _active_tasks/root wrapper,
        # and never blocks the bus from receiving a sibling decision or Stop.
        self.schedule_background(resume_child())
        return True

    def _save_sandbox_exclusion(self, command: str) -> bool:
        from filelock import Timeout

        from kohaku.agent.tools.shell import ExecTool
        from kohaku.config.loader import save_sandbox_exclusion

        try:
            commands = save_sandbox_exclusion(command, self._config_path)
        except (OSError, ValueError, Timeout):
            logger.warning("Could not save the Sandbox exclusion")
            return False
        self.exec_config.sandbox_excluded_commands[:] = commands
        exec_tool = self.tools.get("exec")
        if type(exec_tool) is ExecTool:
            exec_tool.sandbox_excluded_commands[:] = commands
        return True

    async def _publish_injection_committed(
        self,
        msg: InboundMessage,
        session_key: str,
        *,
        source: SourceState | None = None,
        source_event_id: str | None = None,
        delivery: TurnDelivery | None = None,
    ) -> None:
        """Announce queued guidance after it is part of the running turn."""
        metadata = msg.metadata
        if msg.channel == "system":
            envelope = session_message_envelope(metadata)
            if (
                envelope is None
                or source is None
                or source_event_id is None
                or not is_webui_session_key(session_key)
            ):
                return
            display_input = CommittedUserInput.from_message(
                msg,
                source_event_id,
                created_at_ms=envelope["created_at_ms"],
            )
            committed_metadata = {**metadata, WEBUI_DISPLAY_SOURCE_KEY: source}
            if delivery is not None:
                owner = delivery.route.metadata.get(WEBSOCKET_TURN_OWNER_METADATA_KEY)
                if isinstance(owner, str):
                    committed_metadata[WEBSOCKET_TURN_OWNER_METADATA_KEY] = owner
            await self.runtime_event_publisher.injection_committed(
                msg, session_key,
                metadata=committed_metadata,
                original_input=display_input,
                publish=(delivery.publish_injection_after_stream if delivery is not None else None),
            )
            return
        if msg.channel != "websocket":
            return
        display_input = (
            CommittedUserInput.from_message(msg, source_event_id)
            if source_event_id is not None and metadata.get(WEBUI_DISPLAY_ON_COMMIT_KEY) is True
            else None
        )
        if metadata.get(WEBUI_REQUEST_INTENT_METADATA_KEY) != "steer" and display_input is None:
            return
        if source is not None:
            metadata = {**metadata, WEBUI_DISPLAY_SOURCE_KEY: source}
        if display_input is not None and delivery is not None:
            # A failed guidance write belongs to this active turn, not a new
            # lifecycle for the guidance's own request ID.
            owner = delivery.route.metadata.get(WEBSOCKET_TURN_OWNER_METADATA_KEY)
            if isinstance(owner, str):
                metadata = {**metadata, WEBSOCKET_TURN_OWNER_METADATA_KEY: owner}
        await self.runtime_event_publisher.injection_committed(
            msg, session_key,
            metadata=metadata,
            original_input=display_input,
            publish=(delivery.publish_injection_after_stream
                     if display_input is not None and delivery is not None else None),
        )

    def _apply_steer_full_permission_upgrade(
        self,
        pending_msg: InboundMessage,
        *,
        active_session_key: str,
        run_context: RunTurnContext,
    ) -> bool:
        """Promote an active restricted run to Full when steered with an authorized Full grant."""
        steer_full_ref = full_permission_from_message(pending_msg)
        if steer_full_ref is None or steer_full_ref.session_key != active_session_key:
            return False
        permission_owner = getattr(self.sessions, "desktop_permissions", None)
        if permission_owner is None or not permission_owner.is_current_full_reference(steer_full_ref):
            return False
        if (
            not permission_owner.is_temporary_full_reference(steer_full_ref)
            and run_context.execution_owner is not None
        ):
            state = run_context.execution_owner.read_snapshot().state
            current_binding: PermissionSourceBinding = {
                "store_identity": state.store_identity,
                "incarnation": state.incarnation,
                "generation": state.generation,
            }
            if steer_full_ref.source_binding != current_binding:
                return False
        focus = current_workspace_focus()
        if focus is None:
            return False
        if focus.scope.access_mode != "full":
            focus.replace(
                build_workspace_scope(
                    focus.scope.project_path,
                    "full",
                    source_channel=focus.scope.source_channel,
                    selection_source=focus.scope.selection_source,
                )
            )
        focus.full_reference = steer_full_ref
        run_context.workspace_full_reference = steer_full_ref
        run_control = getattr(self, "run_control", None)
        if run_control is not None:
            run_control.update_workspace_scope(
                active_session_key,
                run_context.run_id,
                dict[str, object](focus.scope.metadata()),
            )
        return True

    @staticmethod
    def _webui_steering_rejection(msg: InboundMessage) -> tuple[str, str] | None:
        """Reject guidance whose original turn is no longer the active target."""
        if msg.channel != "websocket":
            return None
        metadata = msg.metadata
        if metadata.get(WEBUI_REQUEST_INTENT_METADATA_KEY) != "steer":
            return None
        target_turn_id = metadata.get(WEBUI_TARGET_TURN_METADATA_KEY)
        if not isinstance(target_turn_id, str) or not target_turn_id:
            return ("not_admitted", "steering_target_changed")
        from kohaku.session.webui_turns import websocket_turn_id

        if websocket_turn_id(msg.chat_id) != target_turn_id:
            return ("not_admitted", "steering_target_changed")
        return None

    async def _reject_webui_admission(
        self,
        msg: InboundMessage,
        detail: str,
        reason: str,
    ) -> None:
        metadata = msg.metadata
        turn_id = metadata.get(WEBUI_TURN_METADATA_KEY)
        if type(metadata.get(INPUT_ATTEMPT_METADATA_KEY)) is InputAttempt:
            detail = "input_attempt_unknown"
        await self.bus.publish_outbound(OutboundMessage(
            channel=msg.channel,
            chat_id=msg.chat_id,
            content="",
            metadata=dict(metadata),
            event=WebUIAdmissionRejectedEvent(
                detail=detail,
                reason=reason,
                turn_id=turn_id if isinstance(turn_id, str) and turn_id else None,
            ),
        ))

    async def _dispatch(
        self, msg: InboundMessage, *,
        _compact_settlement: _CompactDispatchSettlement | None = None,
    ) -> None:
        """Adapt trusted bus ingress to canonical admission without another lock."""
        registration_key = self._effective_session_key(msg)
        original = msg
        attempt = msg.metadata.get(INPUT_ATTEMPT_METADATA_KEY)
        msg = dataclasses.replace(
            msg, session_key_override=registration_key,
            source_state=(attempt.source.expected_state() if type(attempt) is InputAttempt else msg.source_state),
        )
        copy_pending_followup_proof(original, msg)
        copy_workspace_access_continuation(original, msg)
        copy_full_permission_message_reference(original, msg)
        continuation = workspace_access_continuation(msg, session_key=registration_key)
        recovery = self._recovery_admission
        task = asyncio.current_task()
        registered = False
        bus_scope_created = False

        def admission_scope(key: str) -> AbstractAsyncContextManager[_AdmittedTurnIO]:
            nonlocal bus_scope_created
            bus_scope_created = True
            return self._bus_turn_scope(msg, key, settlement=_compact_settlement)

        try:
            if msg.source_state is not None:
                self._read_expected_source(registration_key, msg.source_state)
            recovery_id = msg.metadata.get(RECOVERY_INBOUND_METADATA_KEY)
            if recovery is not None and continuation is None and msg.source_state is None:
                if isinstance(recovery_id, str) and recovery_id and task is not None:
                    recovery.register_recovery_task(registration_key, task)
                    registered = True
                if not await recovery.admit(msg):
                    return
            approval_payload = msg.metadata.get("approval_decision")
            approval_decision = (
                ApprovalDecision.from_mapping(approval_payload)
                if approval_payload is not None
                else None
            )
            request = TurnRequest(content=msg.content, session_key=registration_key,
                source=self._inbound_turn_source(msg),
                route=DeliveryTarget(channel=msg.channel, chat_id=msg.chat_id,
                                     message_id=msg.metadata.get('message_id')),
                sender_id=msg.sender_id, media=tuple(msg.media),
                attachments=msg.attachments,
                approval_decision=approval_decision,
                metadata=dict(msg.metadata), expected_source_state=msg.source_state)
            bound_tools = cast(Any, getattr(self, "tools_config", None))
            bound_cidrs: list[str] = (
                list(cast(list[str], bound_tools.ssrf_whitelist))
                if bound_tools is not None else []
            )
            with bind_network_policy_for_cidrs(bound_cidrs):
                await self.execute_turn(request, _options=_TurnExecutionOptions(
                    inbound=msg,
                    admission_scope=admission_scope,
                    raise_errors=True,
                    approval_provenance=self._approval_provenance(msg),
                    workspace_access_continuation=continuation,
                    workspace_full_reference=full_permission_from_message(msg),
                ))
        except asyncio.CancelledError:
            raise
        except _SourceSessionRecoveryRequiredError:
            raw_turn_id = msg.metadata.get(WEBUI_TURN_METADATA_KEY)
            if (
                not bus_scope_created
                and msg.channel == "websocket"
                and msg.is_user_input
                and msg.metadata.get("webui") is True
                and isinstance(raw_turn_id, str)
                and raw_turn_id
            ):
                from kohaku.session.webui_turns import clear_websocket_turn_if_current

                owner = msg.metadata.get(WEBSOCKET_TURN_OWNER_METADATA_KEY)
                if isinstance(owner, str):
                    clear_websocket_turn_if_current(msg.chat_id, owner)
                await self._reject_webui_admission(msg, "not_admitted", "session_recovery_required")
                logger.warning("Session {} requires recovery before execution.", registration_key)
            else:
                logger.exception('Bus turn failed for {}', registration_key)
        except SourceOriginMismatchError as exc:
            # Only this typed rejection settles automation before the bus scope
            # exists; admitted computation and delivery keep their sole notifier.
            if not bus_scope_created:
                for _, coordinator in self._automation_turn_coordinators:
                    try:
                        coordinator.complete(msg, error=exc)
                    except Exception:
                        logger.warning('Automation completion observer failed for {}', registration_key)
            if type(msg.metadata.get(INPUT_ATTEMPT_METADATA_KEY)) is InputAttempt:
                logger.warning("Negotiated input source unavailable")
            else:
                logger.exception('Canonical source origin was rejected for {}', registration_key)
        except WorkspaceAccessContinuationRejectedError:
            if continuation is not None:
                owner = msg.metadata.get(WEBSOCKET_TURN_OWNER_METADATA_KEY)
                if isinstance(owner, str) and owner:
                    from kohaku.session.webui_turns import (
                        clear_queued_websocket_turn_continuation,
                    )

                    clear_queued_websocket_turn_continuation(
                        msg.chat_id,
                        owner,
                        continuation,
                    )
            logger.exception('Canonical workspace continuation was rejected for {}', registration_key)
        except InputAttemptConflictError:
            await self._reject_webui_admission(msg, "input_attempt_unknown", "input_attempt_conflict")
        except Exception as exc:
            if type(msg.metadata.get(INPUT_ATTEMPT_METADATA_KEY)) is InputAttempt:
                logger.exception("Negotiated input failed: {}", type(exc).__name__)
            else:
                logger.exception('Bus turn failed for {}', registration_key)
        finally:
            if not bus_scope_created and type(msg.metadata.get(INPUT_ATTEMPT_METADATA_KEY)) is InputAttempt:
                from kohaku.session.webui_turns import clear_websocket_turn_if_current
                owner = msg.metadata.get(WEBSOCKET_TURN_OWNER_METADATA_KEY)
                if isinstance(owner, str):
                    clear_websocket_turn_if_current(msg.chat_id, owner)
            if registered and recovery is not None and task is not None:
                recovery.unregister_recovery_task(registration_key, task)

    async def aclose(self) -> None:
        """Stop active work, then close resources owned by the agent loop.

        A synchronous admission fence is installed before a shared teardown
        task is created.  Waiters are shielded from that task so a cancelled
        caller cannot abandon the cooperative cleanup owned by the loop.
        """
        self._ensure_lifecycle_state()
        current = asyncio.current_task()
        close_task = getattr(self, "_close_task", None)
        if current is close_task or (
            current is not None
            and current in self._close_draining_tasks
        ):
            # The close operation may be waiting for this active/background
            # task to finish.  A reentrant close from its finally block must
            # not await the operation that is waiting on it.
            return
        self._closing = True
        self._running = False
        if close_task is None:
            self._close_initiator = current
            draining = self._close_draining_tasks
            active_groups = getattr(self, "_active_tasks", {})
            draining.update(
                task
                for tasks in active_groups.values()
                for task in tasks
                if not task.done()
            )
            draining.update(
                task
                for task in getattr(self, "_background_tasks", set[asyncio.Task[Any]]())
                if not task.done()
            )
            self._close_task = asyncio.create_task(self._aclose_operation())
            close_task = self._close_task
        task = close_task
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                # The shared task is shielded and remains owned by the loop;
                # let a bounded gateway/SDK waiter return while a later owner
                # can still join the same cleanup operation.
                raise
            except BaseException:
                # Inspect the shared task below so repeated callers do not
                # rerun the already-owned cleanup operation.
                break
        if task.cancelled():
            raise asyncio.CancelledError
        error = task.exception()
        if error is not None:
            raise error

    async def _aclose_operation(self) -> None:
        """Run the one shared cooperative teardown operation."""

        errors: list[BaseException] = []
        active_task_groups = getattr(self, "_active_tasks", {})
        compact_settlements = tuple(getattr(self, "_compact_dispatches", {}).items())
        active_tasks = tuple({task for tasks in active_task_groups.values() for task in tasks})
        active_task_groups.clear()
        current_task = asyncio.current_task()
        initiating_task = getattr(self, "_close_initiator", None)
        loop_task = getattr(self, "_loop_task", None)
        draining = getattr(self, "_close_draining_tasks", set[asyncio.Task[Any]]())
        active_tasks = tuple(
            task for task in active_tasks
            if task is not current_task
            and task is not initiating_task
            and task is not loop_task
            and not task.done()
        )
        draining.update(active_tasks)
        for task in active_tasks:
            task.cancel()
        try:
            if active_tasks:
                await asyncio.gather(*active_tasks, return_exceptions=True)
        except BaseException as exc:
            errors.append(exc)
        for task, settlement in compact_settlements:
            try:
                await self._settle_queued_compact(task, settlement)
            except BaseException as exc:
                errors.append(exc)
        try:
            background_tasks = tuple(
                task for task in getattr(self, "_background_tasks", set[asyncio.Task[Any]]())
                if task is not current_task
                and task is not initiating_task
                and not task.done()
            )
            draining.update(background_tasks)
            if background_tasks:
                for task in background_tasks:
                    task.cancel()
                await asyncio.gather(*background_tasks, return_exceptions=True)
        except BaseException as exc:
            errors.append(exc)
        finally:
            getattr(self, "_background_tasks", set[asyncio.Task[Any]]()).clear()
        getattr(self, "_pending_republish", {}).clear()

        owned_foreground = getattr(self, "_owned_foreground_manager", None)
        self._owned_foreground_manager = None
        external = getattr(self, "external_harness", None)
        cleanup_steps = (
            *((owned_foreground.close,) if owned_foreground is not None else ()),
            self.subagents.close,
            self._exec_session_manager.close_all,
            close_computer_use,
            close_browser_host,
            *((external.shutdown,) if external is not None else ()),
        )
        for cleanup in cleanup_steps:
            try:
                await cleanup()
            except BaseException as exc:
                errors.append(exc)
        self._closed = True
        unsubscribe_plan = getattr(self, "_plan_state_unsubscribe", None)
        if callable(unsubscribe_plan):
            unsubscribe_plan()
            self._plan_state_unsubscribe = None
        draining.clear()
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise BaseExceptionGroup("failed to close agent resources", errors)

    def schedule_background(self, coro: Coroutine[Any, Any, Any]) -> None:
        """Schedule a coroutine as a tracked background task (drained on shutdown)."""
        task = asyncio.create_task(coro)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    def stop(self) -> None:
        """Stop the agent loop."""
        self._running = False
        logger.info("Agent loop stopping")

    def _read_workspace_continuation_source(
        self,
        key: str,
        reference: WorkspaceAccessContinuationReference,
    ) -> tuple[JsonlSessionStore, SourceSnapshot]:
        """Require the exact canonical source identity captured by the producer."""
        from kohaku.session.manager import SessionWriteConflict

        try:
            existing = self.sessions.read_existing_canonical_source(
                key,
                expected_binding=reference.source_binding,
            )
        except SessionWriteConflict:
            raise WorkspaceAccessContinuationRejectedError() from None
        if existing is None:
            raise WorkspaceAccessContinuationRejectedError()
        return existing

    def _read_expected_source(
        self, key: str, expected: SourceState,
    ) -> tuple[JsonlSessionStore, SourceSnapshot]:
        existing = self.sessions.read_existing_canonical_source(key)
        if existing is None or not existing[1].state.same_origin(expected):
            raise SourceOriginMismatchError()
        return existing

    @asynccontextmanager
    async def _acquire_source_execution_owner(
        self,
        backend: JsonlSessionStore,
        key: str,
        *,
        run_id: str,
        workspace_access_continuation: WorkspaceAccessContinuationReference | None,
        workspace_full_reference: WorkspaceFullAccessReference | None,
        expected_source_state: SourceState | None = None,
        expected_source_token: str | None = None,
        reconcile_stale: bool = False,
        validate_extra: Callable[[SourceSnapshot], None] | None = None,
    ) -> AsyncGenerator[ExecutionOwner]:
        """Classify only a provable stale continuation binding as a rejection."""
        from kohaku.session.manager import SessionWriteConflict

        def validate_origin(snapshot: SourceSnapshot) -> None:
            state = snapshot.state
            if expected_source_state is not None and not state.same_origin(expected_source_state):
                raise SourceOriginMismatchError()
            if expected_source_token:
                from kohaku.security.desktop_permissions import permission_source_token

                if permission_source_token({
                    "store_identity": state.store_identity,
                    "incarnation": state.incarnation,
                    "generation": state.generation,
                }) != expected_source_token:
                    raise WorkspaceScopeError("source_changed", status=409)
            if validate_extra is not None:
                validate_extra(snapshot)

        owner_published = False
        try:
            async with acquire_execution(
                backend,
                key,
                run_id=run_id,
                expected_source=(
                    workspace_access_continuation.source_binding
                    if workspace_access_continuation is not None
                    else workspace_full_reference.source_binding
                    if workspace_full_reference is not None
                    else None
                ),
                validate_snapshot=validate_origin,
                reconcile_stale=reconcile_stale,
            ) as owner:
                owner_published = True
                yield owner
        except FileNotFoundError:
            if not owner_published and expected_source_state is not None:
                raise SourceOriginMismatchError() from None
            raise
        except SessionWriteConflict:
            if not owner_published and workspace_access_continuation is not None:
                self._read_workspace_continuation_source(
                    key,
                    workspace_access_continuation,
                )
            raise

    @asynccontextmanager
    async def _admit_after_bus_cleanup(
        self,
        key: str,
        *,
        require_existing_session: bool = False,
        ephemeral: bool = False,
        workspace_access_continuation: WorkspaceAccessContinuationReference | None = None,
        expected_source_state: SourceState | None = None,
    ) -> AsyncGenerator[Session | None]:
        """Wait outside admission while an earlier lifecycle operation can act.

        Keep the caller's original approval snapshot: replaying raw inbound text
        after this wait could approve a different, newer pending request.
        asyncio.wait does not cancel these owner-retained futures if the waiter
        is cancelled. Only the admitted owner clears a settled fence.
        """
        lock = self._get_session_lock(key)
        while True:
            async with lock:
                pending = {task for task in self._bus_cleanup_tasks.get(key, ())
                           if not task.done()}
                if not pending:
                    self._bus_cleanup_tasks.pop(key, None)
                    if expected_source_state is not None:
                        if ephemeral:
                            raise SourceOriginMismatchError()
                        self._read_expected_source(key, expected_source_state)
                    # Select the live policy only after lifecycle cleanup and
                    # under admission: queued temporary work cannot recreate
                    # a disposed session or acquire persistent source authority.
                    if workspace_access_continuation is not None:
                        if (
                            not require_existing_session
                            or ephemeral
                            or workspace_access_continuation.session_key != key
                        ):
                            raise RuntimeError("invalid workspace continuation admission")
                        self._read_workspace_continuation_source(
                            key,
                            workspace_access_continuation,
                        )
                        session = None
                    elif expected_source_state is not None:
                        # The origin precondition already proved an existing
                        # canonical source without creating or caching a Session.
                        session = None
                    else:
                        session = (
                            self.sessions.get_cached(key)
                            if require_existing_session or not ephemeral else None
                        )
                        if require_existing_session and session is None:
                            raise RuntimeError("required session is not active")
                    yield (
                        session if not ephemeral and session is not None
                        and not session.policy.persist else None
                    )
                    return
            await asyncio.wait(pending)

    @staticmethod
    def _request_route(request: TurnRequest) -> tuple[str, DeliveryTarget]:
        target = request.delivery_target or request.route
        channel = target.channel if target else ''
        chat_id = target.chat_id if target else ''
        key = request.session_key or (f'{channel}:{chat_id}' if channel and chat_id else 'cli:direct')
        if not channel or not chat_id:
            channel, separator, chat_id = key.partition(':')
            if not separator:
                channel, chat_id = 'cli', key
            target = DeliveryTarget(channel=channel, chat_id=chat_id,
                                    message_id=target.message_id if target else None)
        assert target is not None
        return key, target

    @asynccontextmanager
    async def _source_root_binding_scope(self, key: str) -> AsyncGenerator[None]:
        """Retain the actual root identity through source-owner settlement."""
        task = asyncio.current_task()
        try:
            yield
        finally:
            binding = self._active_root_bindings.get(task) if task is not None else None
            if binding is not None and binding.session_key == key:
                self._active_root_bindings.pop(binding.task, None)
            self.sessions.invalidate(key)
            await self._publish_stop_target_for_session(key)

    async def _settle_interrupted_canonical_if_safe(
        self,
        backend: JsonlSessionStore,
        key: str,
        *,
        expected_source_state: SourceState | None = None,
        expected_source_token: str | None = None,
        expected_source_binding: PermissionSourceBinding | None = None,
        input_attempt: InputAttempt | None = None,
        validate_extra: Callable[[SourceSnapshot], None] | None = None,
    ) -> None:
        """Settle dangling tool calls when an interactive owner explicitly continues.

        Leaves genuinely unresolvable fences (unresolved filesystem effects,
        legacy runtime checkpoints, or an actively held execution lock) intact
        so ``_acquire_source_execution_owner`` still fails closed.
        """
        from kohaku.bus.outbound_events import RecoveryStateEvent, outbound_message_for_event
        from kohaku.session.execution_owner import ExecutionBusyError
        from kohaku.session.recovery import RecoveryCoordinator, recovery_state_from_metadata
        from kohaku.session.source import SourceValidationError
        from kohaku.webui.session_identity import webui_chat_id

        try:
            snapshot = backend.source.load_source_snapshot(key)
        except Exception:
            return
        metadata = snapshot.header["metadata"]
        needs_settle = (
            metadata.get("execution_recovery_required") is True
            or bool(validate_execution_links(snapshot.events))
        )
        if not needs_settle:
            return
        if (
            expected_source_state is not None
            and not snapshot.state.same_origin(expected_source_state)
        ):
            return
        current_binding: PermissionSourceBinding = {
            "store_identity": snapshot.state.store_identity,
            "incarnation": snapshot.state.incarnation,
            "generation": snapshot.state.generation,
        }
        if expected_source_binding is not None and (
            snapshot.state.session_key != key or current_binding != expected_source_binding
        ):
            return
        if expected_source_token:
            from kohaku.security.desktop_permissions import permission_source_token

            if permission_source_token(current_binding) != expected_source_token:
                return
        if validate_extra is not None:
            try:
                validate_extra(snapshot)
            except Exception:
                return
        if input_attempt is not None:
            if input_attempt.source != InputAttemptSource.from_state(snapshot.state):
                return
            if find_input_attempt(snapshot.events, input_attempt) is not None:
                return
        prior_state = recovery_state_from_metadata(metadata)
        try:
            backend.source.acknowledge_interrupted_execution(key, expected=snapshot.state)
        except (SourceValidationError, ExecutionBusyError):
            return
        self.sessions.invalidate(key)
        RecoveryCoordinator._close_orphaned_canonical_webui_tail(key, metadata)
        chat_id = webui_chat_id(key)
        bus = cast(MessageBus | None, getattr(self, "bus", None))
        if chat_id and bus is not None and prior_state is not None:
            recovery_id = prior_state.get("recovery_id")
            if isinstance(recovery_id, str) and recovery_id:
                await bus.publish_outbound(
                    outbound_message_for_event(
                        channel="websocket",
                        chat_id=chat_id,
                        event=RecoveryStateEvent(
                            status="recovered",
                            recovery_id=recovery_id,
                            reason="superseded",
                        ),
                    )
                )

    @asynccontextmanager
    async def _source_execution(
        self,
        key: str,
        context: RunTurnContext,
        *,
        persistent: bool = True,
        admitted: Callable[[], Awaitable[None]] | None = None,
        workspace_access_continuation: WorkspaceAccessContinuationReference | None = None,
        workspace_full_reference: WorkspaceFullAccessReference | None = None,
        delegated_full_root_key: str | None = None,
        expected_source_state: SourceState | None = None,
    ) -> AsyncGenerator[InputAttemptAdmission | None]:
        if expected_source_state is not None and not persistent:
            raise SourceOriginMismatchError()
        if workspace_access_continuation is not None and (
            not persistent or workspace_access_continuation.session_key != key
        ):
            raise RuntimeError("workspace continuation requires its existing persistent source")
        temporary_full = bool(
            workspace_full_reference is not None
            and self.sessions.desktop_permissions.is_temporary_full_reference(
                workspace_full_reference
            )
        )
        from kohaku.webui.home_history import is_archived
        from kohaku.webui.sidebar_state import read_webui_sidebar_state

        if is_archived(key) or (
            key.startswith("websocket:") and context.request is not None
            and context.request.content.strip().lower() in {"/new", "/clear"}
            and read_webui_sidebar_state().get("home_session_key") == key
        ):
            raise SourceOriginMismatchError()
        expected_full_key = delegated_full_root_key or key
        if workspace_full_reference is not None and (
            (not persistent and not temporary_full)
            or workspace_full_reference.session_key != expected_full_key
            or workspace_access_continuation is not None
        ):
            raise RuntimeError("workspace Full permission requires its existing source")
        current_turn_id: str | None = None
        if workspace_full_reference is not None and context.request is not None and delegated_full_root_key is None:
            from kohaku.webui.metadata import WEBUI_TURN_METADATA_KEY

            raw_turn_id = context.request.metadata.get(WEBUI_TURN_METADATA_KEY)
            current_turn_id = raw_turn_id if isinstance(raw_turn_id, str) else None
            if (
                workspace_full_reference.request_turn_id is not None
                and workspace_full_reference.request_turn_id != current_turn_id
            ):
                raise WorkspaceScopeError("full_access_unavailable", status=409)
        if temporary_full and workspace_full_reference is not None and delegated_full_root_key is None:
            owner = self.sessions.desktop_permissions
            if not owner.authorizes_full(
                workspace_full_reference,
                session_key=key,
                source_binding=workspace_full_reference.source_binding,
                request_turn_id=current_turn_id,
            ):
                raise WorkspaceScopeError("full_access_unavailable", status=409)
            context.workspace_full_reference = workspace_full_reference
            yield None
            return
        if not persistent:
            if self.sessions.has_managed_authority:
                resolved = self.sessions.resolve_session_mode(key)
                if resolved.state == "quarantined":
                    raise RuntimeError("Session mode requires offline recovery")
                if resolved.state == "active":
                    if resolved.mode == "canonical":
                        backend = self.sessions.source_backend(key)
                        if backend is None:
                            raise RuntimeError("Canonical session source is unavailable")
                        snapshot = backend.source.load_source_snapshot(key)
                        metadata = snapshot.header["metadata"]
                        checkpoint = backend.get_runtime_checkpoint_path(key)
                        if (
                            "execution_lease" in metadata
                            or "execution_recovery_required" in metadata
                            or validate_execution_links(snapshot.events)
                            or checkpoint.exists()
                            or checkpoint.is_symlink()
                        ):
                            raise _SourceSessionRecoveryRequiredError()
                    elif self.sessions.read_session_snapshot(key) is None:
                        raise RuntimeError("Managed session source is unavailable")
            yield None
            return
        if (
            persistent
            and self.sessions.has_managed_authority
            and workspace_access_continuation is None
            and expected_source_state is None
        ):
            self.sessions.admit_persistent_write(key)
        if expected_source_state is not None:
            backend, _ = self._read_expected_source(key, expected_source_state)
        elif workspace_access_continuation is not None:
            backend, _ = self._read_workspace_continuation_source(
                key,
                workspace_access_continuation,
            )
        else:
            backend = self.sessions.source_backend(key)
        if backend is None:
            if workspace_access_continuation is not None or workspace_full_reference is not None:
                raise RuntimeError("workspace permission source is unavailable")
            if admitted is not None:
                await admitted()
            yield None
            return
        from kohaku.webui.metadata import WEBUI_SOURCE_TOKEN_METADATA_KEY

        request = context.request
        source_token = request.metadata.get(WEBUI_SOURCE_TOKEN_METADATA_KEY) if request else None
        reset = (
            request is not None
            and request.source not in (TurnSource.CRON, TurnSource.HEARTBEAT)
            and request.content.strip().lower() == "/new"
        )
        if workspace_full_reference is not None and delegated_full_root_key is not None:
            if temporary_full:
                if not self.sessions.desktop_permissions.is_current_full_reference(
                    workspace_full_reference
                ):
                    raise WorkspaceScopeError("full_access_unavailable", status=409)
            else:
                root_backend = self.sessions.source_backend(delegated_full_root_key)
                if root_backend is None:
                    raise WorkspaceScopeError("full_access_unavailable", status=409)
                root_state = root_backend.source.load_source_snapshot(
                    delegated_full_root_key
                ).state
                root_binding: PermissionSourceBinding = {
                    "store_identity": root_state.store_identity,
                    "incarnation": root_state.incarnation,
                    "generation": root_state.generation,
                }
                if not self.sessions.desktop_permissions.authorizes_full(
                    workspace_full_reference,
                    session_key=delegated_full_root_key,
                    source_binding=root_binding,
                    request_turn_id=workspace_full_reference.request_turn_id,
                ):
                    raise WorkspaceScopeError("full_access_unavailable", status=409)

        def _validate_full_access(snapshot: SourceSnapshot) -> None:
            if workspace_full_reference is None or delegated_full_root_key is not None:
                return
            state = snapshot.state
            source_binding: PermissionSourceBinding = {
                "store_identity": state.store_identity,
                "incarnation": state.incarnation,
                "generation": state.generation,
            }
            from kohaku.webui.metadata import WEBUI_INSTALLATION_METADATA_KEY

            installation_id = (
                context.request.metadata.get(WEBUI_INSTALLATION_METADATA_KEY)
                if context.request is not None
                else None
            )
            if (
                not self.sessions.desktop_permissions.authorizes_full(
                    workspace_full_reference,
                    session_key=key,
                    source_binding=source_binding,
                    request_turn_id=current_turn_id,
                )
                or (
                    isinstance(installation_id, str)
                    and installation_id
                    and not self.sessions.desktop_permissions.authorizes_remote_full(
                        installation_id=installation_id,
                        session_key=key,
                        source_binding=source_binding,
                    )
                )
            ):
                raise WorkspaceScopeError("full_access_unavailable", status=409)

        raw_attempt = request.metadata.get(INPUT_ATTEMPT_METADATA_KEY) if request else None
        input_attempt = raw_attempt if type(raw_attempt) is InputAttempt else None
        reconcile_stale = (
            request is not None
            and request.source in {TurnSource.DIRECT, TurnSource.GATEWAY, TurnSource.SDK, TurnSource.API}
            and not reset
            and workspace_access_continuation is None
        )
        can_settle_interrupted = (
            reconcile_stale
            and request is not None
            and request.approval_decision is None
            and (
                expected_source_state is None
                or (
                    input_attempt is not None
                    and expected_source_state == input_attempt.source.expected_state()
                )
            )
        )
        if can_settle_interrupted:
            await self._settle_interrupted_canonical_if_safe(
                backend,
                key,
                expected_source_state=expected_source_state,
                expected_source_token=source_token if isinstance(source_token, str) else None,
                expected_source_binding=(
                    workspace_full_reference.source_binding
                    if workspace_full_reference is not None and delegated_full_root_key is None
                    else None
                ),
                input_attempt=input_attempt,
                validate_extra=_validate_full_access if workspace_full_reference is not None else None,
            )

        async with self._source_root_binding_scope(key), self._acquire_source_execution_owner(
            backend,
            key,
            run_id=context.run_id,
            workspace_access_continuation=workspace_access_continuation,
            workspace_full_reference=(
                None if delegated_full_root_key is not None else workspace_full_reference
            ),
            expected_source_state=expected_source_state,
            expected_source_token=source_token if isinstance(source_token, str) else None,
            reconcile_stale=reconcile_stale,
            validate_extra=_validate_full_access if workspace_full_reference is not None else None,
        ) as owner:
            if is_archived(key):
                raise SourceOriginMismatchError()
            attempt = request.metadata.get(INPUT_ATTEMPT_METADATA_KEY) if request else None
            if type(attempt) is InputAttempt:
                snapshot = owner.read_snapshot()
                if attempt.source != InputAttemptSource.from_state(snapshot.state):
                    raise InputAttemptConflictError("Input attempt source changed")
                prior = find_input_attempt(snapshot.events, attempt)
                if prior is not None:
                    # Before RunStore, activity workers, lifecycle, hooks or effects.
                    yield InputAttemptAdmission("joined", prior)
                    return
            # Recovery may only enter the explicit reset route. Never consume an
            # approval or request a model while uncertain effects remain.
            if owner.recovery_required and not reset:
                raise _SourceSessionRecoveryRequiredError()
            if workspace_full_reference is not None:
                context.workspace_full_reference = workspace_full_reference
            context.execution_owner = owner
            source_writer = SourceTurnWriter(backend.source, owner, run_id=context.run_id)
            context.source_writer = source_writer
            if workspace_access_continuation is not None:
                from kohaku.session.workspace_access_recovery import (
                    admit_workspace_access_continuation,
                )

                admit_workspace_access_continuation(
                    self.sessions,
                    context,
                    self._workspace_focus_owner(),
                    workspace_access_continuation,
                )
            activity_queue: asyncio.Queue[_ActivityAdmissionRequest | None] = asyncio.Queue()

            async def admit_pending_activity() -> None:
                while True:
                    item = await activity_queue.get()
                    if item is None:
                        return
                    if item.discard_followups:
                        try:
                            discarded = backend.source.discard_pending_followups(
                                key,
                                owner,
                                expected_records=item.expected_followup_records,
                            )
                        except BaseException as exc:
                            outcome = _ForegroundActivityResult(callback_error=exc)
                        else:
                            outcome = _ForegroundActivityResult(
                                discarded_followup_ids=discarded,
                            )
                            if discarded:
                                await self._publish_stop_target_for_session(key)
                        if not item.result.done():
                            item.result.set_result(outcome)
                        continue
                    if item.message is None:
                        if not item.result.done():
                            item.result.set_result(_ForegroundActivityResult(
                                callback_error=RuntimeError("Invalid source activity request"),
                            ))
                        continue
                    followup_pending: bool | None = None
                    try:
                        if item.followup_id is not None:
                            record = source_pending_followup_record(item.message)
                            if record.identifier != item.followup_id:
                                raise RuntimeError("Source follow-up identity changed before admission")
                            admission = self._source_activity_admissions.get(key)
                            if admission is not None and admission.followup_stop_admission is not None:
                                admission.followup_status[item.followup_id] = "recorded"
                                if not item.result.done():
                                    item.result.set_result(_ForegroundActivityResult(followup_pending=False))
                                continue
                            if (
                                record.child_followup is not None
                                and not self._pending_child_followup_admission_is_current(
                                    key,
                                    record,
                                )
                            ):
                                raise RuntimeError(
                                    "Canonical child follow-up authority changed before admission"
                                )
                            if (
                                record.background_result is not None
                                and not record.background_result.targets(owner.read_snapshot().state)
                            ):
                                if not item.result.done():
                                    item.result.set_result(_ForegroundActivityResult(followup_pending=False))
                                continue
                            followup_pending = source_writer.store.admit_pending_followup(
                                key,
                                owner,
                                record,
                            )
                            if not followup_pending:
                                admission = self._source_activity_admissions.get(key)
                                if admission is not None:
                                    admission.followup_status[item.followup_id] = "recorded"
                                if not item.result.done():
                                    item.result.set_result(_ForegroundActivityResult(
                                        followup_pending=False,
                                    ))
                                continue
                    except BaseException as exc:
                        outcome = _ForegroundActivityResult(
                            callback_error=exc,
                            followup_pending=followup_pending,
                        )
                    else:
                        outcome = _ForegroundActivityResult(followup_pending=followup_pending)
                    if item.followup_id is not None:
                        admission = self._source_activity_admissions.get(key)
                        if admission is not None:
                            if outcome.followup_pending is True:
                                admission.followup_status[item.followup_id] = "queued"
                            elif outcome.followup_pending is False:
                                admission.followup_status[item.followup_id] = "recorded"
                            else:
                                admission.followup_records.pop(item.followup_id, None)
                                admission.followup_submissions.pop(item.followup_id, None)
                        await self._publish_stop_target_for_session(key)
                    if not item.result.done():
                        item.result.set_result(outcome)

            activity_task = asyncio.create_task(admit_pending_activity())
            owner.track_task(activity_task)
            root_task = asyncio.current_task()
            if root_task is None:
                activity_task.cancel()
                raise RuntimeError("Canonical root execution task is unavailable")
            activity_admission = _SourceActivityAdmission(
                activity_queue,
                activity_task,
                session_key=key,
                source_state=owner.read_snapshot().state,
                root_task=root_task,
                run_id=context.run_id,
            )
            self._source_activity_admissions[key] = activity_admission
            try:
                if admitted is not None:
                    await admitted()
                yield None
            finally:
                if self._source_activity_admissions.get(key) is activity_admission:
                    self._source_activity_admissions.pop(key, None)
                await activity_admission.close()

    async def execute_turn(self, request: TurnRequest, *, _tools: ToolRegistry | None = None,
                           one_action_model_binding: OneActionModelBinding | None = None,
                           routed_turn: bool = False,
                           routed_committed: Callable[[], None] | None = None,
                           routed_event_count: int | None = None,
                           _options: _TurnExecutionOptions | None = None) -> TurnResult:
        """Admit one serialized canonical turn into the upstream stage pipeline."""
        if not isinstance(cast(object, request), TurnRequest):
            raise TypeError('execute_turn expects a TurnRequest')
        if self._lifecycle_is_closing():
            raise RuntimeError("agent loop is closing")
        deps = self._fork_dependencies
        if cast(object, deps) is None:
            raise ValueError('canonical admission requires foreground dependencies')
        await self._reconcile_background_results_once()
        options = _options or _TurnExecutionOptions()
        if options.silent_output:
            if (
                request.source is not TurnSource.CRON or request.history_mode is not HistoryMode.FRESH
                or options.admission_scope is not None or options.inbound is not None
                or _tools is not None or request.tool_names is None or "message" in request.tool_names
                or request.approval.granted
                or (request.approval_grant and request.approval_grant.granted)
                or request.hooks or request.media
                or any(getattr(request.callbacks, name) is not None for name in (
                    "on_progress", "on_stream", "on_stream_end", "on_complete", "on_error",
                ))
            ):
                raise ValueError("silent execution requires a non-publishing fresh cron turn")
        key, target = self._request_route(request)
        with self.sessions.track_unadmitted_cancellation(
            key,
            eligible=not (options.ephemeral or (
                options.inbound is not None and options.inbound.require_existing_session
            )),
        ) as cancellation_receipt:
            snapshot = await self.approval_admission.snapshot_decision(
                key,
                request.approval_decision,
                provenance=options.approval_provenance,
            )
            if snapshot.action == "invalid_approval_decision":
                if options.inbound is not None:
                    await self._reject_webui_admission(options.inbound, "not_admitted", snapshot.action)
                return TurnResult(
                    run_id="", status=RunStatus.CANCELLED, stop_reason=snapshot.action,
                    content="This approval does not allow saving a Sandbox exclusion.",
                )
            if (
                snapshot.typed
                and snapshot.action in {"affirmative", "negative"}
                and snapshot.pending is not None
                and snapshot.decision is not None
                and options.on_approval_consumed is None
            ):
                manager = deps.foreground_manager
                tree = manager._delegation_tree
                child = (
                    tree.child_for_session(snapshot.pending.session_key)
                    if tree is not None
                    else None
                )
                if child is not None:
                    try:
                        child_result = await manager.resume_child_approval_decision(
                            child_id=child.child_id,
                            approval_id=snapshot.pending.approval_id,
                            blocked_run_id=snapshot.pending.run_id or "",
                            decision=snapshot.decision,
                            approval_target=target,
                        )
                    except Exception as exc:
                        current = tree.child(child.child_id) if tree is not None else None
                        child_result = TurnResult(
                            run_id=current.current_run_id if current else "",
                            status=RunStatus.ERROR,
                            stop_reason="approval_resume_unsettled",
                            error=str(exc),
                            policy_metadata={
                                "delegated_child": current.metadata() if current else {},
                            },
                        )
                    if child_result is None:
                        current = tree.child(child.child_id) if tree is not None else None
                        child_result = TurnResult(
                            run_id=current.current_run_id if current else "",
                            status=RunStatus.CANCELLED,
                            stop_reason="approval_stale",
                            content="That child approval is no longer current.",
                            policy_metadata={
                                "delegated_child": current.metadata() if current else {},
                            },
                        )
                    if child_result.outbound is None and target.chat_id is not None:
                        response = child_result.content
                        if not isinstance(response, str) or not response:
                            current = tree.child(child.child_id) if tree is not None else None
                            if current is not None and current.state == "waiting_approval":
                                response = (
                                    f"Child task {current.child_id} is waiting for another approval."
                                )
                            elif current is not None and current.state == "completed":
                                response = f"Child task {current.child_id} completed."
                            else:
                                response = f"Child task {child.child_id} updated."
                        child_result.outbound = OutboundMessage(
                            channel=target.channel,
                            chat_id=target.chat_id,
                            content=response,
                        )
                    return child_result
            if options.silent_output and snapshot.pending is not None:
                raise ValueError("silent cron turn cannot consume a pending approval")
            cancellation_key_unchanged = snapshot.effective_key == key
            key = snapshot.effective_key
            expected_source_state = request.expected_source_state
            input_attempt = request.metadata.get(INPUT_ATTEMPT_METADATA_KEY)
            if type(input_attempt) is InputAttempt:
                if input_attempt.source.session_key != key:
                    raise InputAttemptConflictError("Input attempt source changed")
                expected_source_state = input_attempt.source.expected_state()
            if (snapshot.typed and snapshot.action in {'affirmative', 'negative'}
                    and snapshot.pending is not None and snapshot.pending.source_state is not None):
                expected_source_state = snapshot.pending.source_state
            requested_run_id = request.run_id
            if (
                isinstance(requested_run_id, str)
                and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}', requested_run_id)
            ):
                run_id = requested_run_id
                generated_run_id = False
            else:
                run_id = uuid.uuid4().hex
                generated_run_id = True
            grant = request.approval_grant or request.approval
            context = RunTurnContext(
                request=request, run_id=run_id, session_key=key,
                delegation_budget=deps.foreground_manager.new_budget(),
                policy=RunPolicyContext(workspace=deps.resource_policy.workspace,
                    context_manager=deps.resource_policy.context_manager,
                    approval_grant=grant, approval_granted=False, source=request.source),
                delivery=DeliveryState(primary=target), lock_owner=f'main:{key}',
                metadata=dict(request.metadata),
            )

            def acknowledge_followup_request(identifiers: tuple[str, ...]) -> None:
                if self.on_followups_consumed is not None and identifiers:
                    self.on_followups_consumed(key, identifiers)
                activity_admission = self._source_activity_admissions.get(key)
                if activity_admission is not None:
                    activity_admission.acknowledge_followup_request(identifiers)
                if options.followup_request_acknowledged is not None:
                    options.followup_request_acknowledged(identifiers)

            context.internal_system_instructions = options.internal_system_instructions
            context.internal_system_prompt = options.internal_system_prompt
            context.internal_include_skill_context = options.internal_include_skill_context
            context.internal_tool_policy = options.internal_tool_policy
            context.internal_max_iterations = options.internal_max_iterations
            context.internal_max_continuations = options.internal_max_continuations
            context.external_child = options.external_child
            context.managed_webui_origin = options.managed_webui_origin
            context.persistent_root_session = options.persistent_root_session
            context.request_boundary_validator = options.request_boundary_validator
            context.followup_boundary_validator = options.followup_boundary_validator
            context.followup_request_acknowledged = acknowledge_followup_request
            if options.pending_followup_records:
                context.child_followup_continuation = True
                context.pending_followup_acknowledgments.append(
                    options.pending_followup_records[0].identifier,
                )
            context.workspace_full_reference = options.workspace_full_reference
            context.workspace_task_reference = options.workspace_task_reference
            context.canonical_child_artifact_input = options.canonical_child_artifact_input
            record = RunRecord(run_id=run_id, source=request.source,
                session_ref=SessionRunRef(session_key=key, run_id=run_id),
                visible_session_key=(request.scheduled_link.visible_session_key
                    if request.scheduled_link and request.scheduled_link.visible_session_key
                    else f'{target.channel}:{target.chat_id}'),
                resumed_run_id=grant.resumed_run_id, metadata=dict(request.metadata),
                delivery_target=target, scheduled_link=request.scheduled_link)
            record.metadata.pop("source_stream_id", None)
            run_admitted = False
            active_run_handle: ActiveRunHandle | None = None

            async def persist_admitted_run() -> None:
                nonlocal run_admitted, active_run_handle
                root_task = asyncio.current_task()
                source_writer = context.source_writer
                owner = context.execution_owner
                turn_id_value = request.metadata.get(WEBUI_TURN_METADATA_KEY)
                turn_id = turn_id_value if isinstance(turn_id_value, str) and turn_id_value else None
                command = normalize_command_text(request.content).lower()
                # The picker writes session metadata under the source owner.
                # It must not publish a run or become a Stop or Steer target.
                model_control = (
                    options.inbound is not None and options.inbound.channel == "websocket"
                    and turn_id is not None and turn_id.startswith(WEBUI_SYSTEM_COMMAND_TURN_PREFIX)
                    and command.startswith("/model ")
                )
                unique_run_id = False
                if generated_run_id and source_writer is not None and owner is not None:
                    try:
                        source_snapshot = owner.read_snapshot()
                        has_source_attribution = any(
                            event.get("_run_id") == run_id
                            for event in source_snapshot.events
                        )
                    except Exception:
                        unique_run_id = False
                    else:
                        if not has_source_attribution:
                            try:
                                self.run_store.path_for(run_id).lstat()
                            except FileNotFoundError:
                                unique_run_id = True
                            except OSError:
                                unique_run_id = False
                self.run_store.save(record)
                run_admitted = True
                if root_task is not None and source_writer is not None and owner is not None:
                    try:
                        source_state = owner.read_snapshot().state
                        self._active_root_bindings[root_task] = _ActiveRootBinding(
                            session_key=key,
                            task=root_task,
                            run_id=run_id,
                            stream_id=source_writer.stream_id,
                            source_state=source_state,
                            unique_run_id=unique_run_id,
                            model_control=model_control,
                        )
                    except Exception:
                        # Execution remains compatible; typed Stop simply cannot
                        # claim an invocation whose source binding is unavailable.
                        self._active_root_bindings.pop(root_task, None)
                source_state = (
                    owner.read_snapshot().state
                    if owner is not None
                    else None
                )
                source_incarnation = source_state.incarnation if source_state is not None else None
                if source_incarnation is None and request.source is TurnSource.GATEWAY:
                    transient_session = self.sessions.get_cached(key)
                    if transient_session is not None and not transient_session.policy.persist:
                        source_incarnation = transient_session.incarnation
                source_metadata: object = (
                    owner.read_snapshot().header["metadata"]
                    if owner is not None
                    else {}
                )
                harness = external_binding(source_metadata)
                scope_value = request.metadata.get(WORKSPACE_SCOPE_METADATA_KEY)
                if scope_value is None and routed_turn and isinstance(source_metadata, dict):
                    # A dispatched turn runs with the chat's saved folder and access.
                    # Guidance sent during it must match them, as on any other turn.
                    scope_value = cast(dict[str, object], source_metadata).get(
                        WORKSPACE_SCOPE_METADATA_KEY
                    )
                workspace_scope = (
                    deepcopy(cast(dict[str, object], scope_value))
                    if isinstance(scope_value, dict)
                    else None
                )
                observe_projects = self.projects_observation_enabled
                # With Projects observation every registered root publishes run
                # state, so the picker's model-control run stays unregistered.
                # Otherwise it registers as before: non-steerable and unpublished.
                if not (model_control and observe_projects):
                    task = cast(asyncio.Task[object] | None, root_task)
                    # Only these roots get a queue that something drains.
                    bus_queued = options.admission_scope is not None or (
                        routed_turn and target.channel == "websocket"
                    )
                    steerable = (
                        bus_queued and turn_id is not None
                        and source_incarnation is not None and not model_control
                        and command.split(maxsplit=1)[:1] != ["/compact"]
                    )
                    admit_steer = partial(self._admit_run_steer, key, run_id) if steerable else None
                    adapter = (
                        ExternalTaskRunControlAdapter(self.external_harness, key, admit_steer=admit_steer)
                        if harness is not None
                        else TaskRunControlAdapter(task, admit_steer=admit_steer)
                    ) if task is not None else None
                    origin = (
                        RunDirectionOrigin(
                            store_identity=source_state.store_identity,
                            session_key=source_state.session_key,
                            incarnation=source_state.incarnation,
                            generation=source_state.generation,
                            turn_id=turn_id,
                            run_id=run_id,
                        )
                        # The origin binds direction tracking (public notes,
                        # plan updates, snapshot direction fields) to this run.
                        if source_state is not None and observe_projects
                        else None
                    )
                    source_metadata_dict = (
                        cast(dict[str, Any], source_metadata)
                        if isinstance(source_metadata, dict)
                        else None
                    )
                    initial_plan_items = (
                        plan_state_items(source_metadata_dict)
                        if (
                            origin is not None
                            and source_metadata_dict is not None
                            and sustained_goal_active(source_metadata_dict)
                            and request.history_mode is not HistoryMode.FRESH
                        )
                        else None
                    )
                    active_run_handle = ActiveRunHandle(
                        run_id=run_id,
                        turn_id=turn_id,
                        source_incarnation=source_incarnation,
                        state="running",
                        cancel_requested=False,
                        active_task=task,
                        workspace_scope=workspace_scope,
                        started_at=time.time(),
                        harness_kind="claude_sdk" if harness is not None else "native",
                        adapter=adapter,
                        steer_mailbox=asyncio.Queue(maxsize=20) if steerable else None,
                        can_steer=steerable,
                        origin=origin,
                    )
                    mailbox = active_run_handle.steer_mailbox
                    activity = self._source_activity_admissions.get(key)
                    if mailbox is not None and activity is not None and root_task is not None and source_state is not None:
                        if not activity.bind_root_queue(
                            mailbox, root_task=root_task, run_id=run_id, source_state=source_state,
                        ):
                            raise RuntimeError("Run mailbox could not bind to its source owner")
                        self._pending_queues[key] = mailbox
                    self.run_control.register(
                        key,
                        active_run_handle,
                        initial_plan_items=initial_plan_items,
                    )
                    context.explicit_stop_requested = lambda handle=active_run_handle: handle.cancel_requested
                    await self._publish_run_state_for_key(key)

            result: TurnResult | None = None
            try:
                async with self._admit_after_bus_cleanup(
                    key,
                    require_existing_session=(
                        options.inbound is not None and options.inbound.require_existing_session
                    ),
                    ephemeral=options.ephemeral,
                    workspace_access_continuation=options.workspace_access_continuation,
                    expected_source_state=expected_source_state,
                ) as admitted_session, self._source_execution(
                    key,
                    context,
                    persistent=not (options.ephemeral or admitted_session is not None),
                    admitted=persist_admitted_run,
                    workspace_access_continuation=options.workspace_access_continuation,
                    workspace_full_reference=options.workspace_full_reference,
                    delegated_full_root_key=options.delegated_full_root_key,
                    expected_source_state=expected_source_state,
                ) as source_admission:
                    if routed_turn:
                        owner = context.execution_owner
                        if owner is None or (
                            routed_event_count is not None
                            and len(owner.read_snapshot().events) != routed_event_count
                        ):
                            raise ValueError("Routed turn lost its session position")
                    if source_admission is not None:
                        # Historical admission is not a live run or completion claim.
                        if options.inbound is not None:
                            await self.runtime_event_publisher.user_input_committed(
                                options.inbound, key, input_attempt_proof=source_admission.proof,
                                joined=True,
                            )
                        return TurnResult(run_id=source_admission.proof.run_id,
                                          status=RunStatus.COMPLETED,
                                          stop_reason="input_attempt_joined")
                    if context.source_writer is not None:
                        record.metadata["source_stream_id"] = context.source_writer.stream_id
                    raw_command = next(
                        iter(normalize_command_text(request.content or "").lower().split(maxsplit=1)),
                        "",
                    )
                    # Settled-turn summaries feed Projects observation only; without it
                    # the root owner closes exactly as before.
                    track_root_turn = self.projects_observation_enabled or routed_turn
                    is_maintenance_command = (
                        request.source not in (TurnSource.CRON, TurnSource.HEARTBEAT)
                        and not routed_turn
                        and raw_command in {"/compact", "/model", "/new"}
                    )
                    turn_id_raw = request.metadata.get(WEBUI_TURN_METADATA_KEY)
                    settled_turn_id = (
                        turn_id_raw
                        if isinstance(turn_id_raw, str) and turn_id_raw.strip()
                        else None
                    )
                    root_turn_begun = False
                    action: str | None = None
                    try:
                        try:
                            if options.admission_scope is not None:
                                scope = options.admission_scope(key)
                            elif routed_turn and target.channel == "websocket":
                                routed_msg = InboundMessage(
                                    channel=target.channel,
                                    sender_id=request.sender_id,
                                    chat_id=target.chat_id or "",
                                    content=request.content,
                                    media=list(request.media) if request.media else None,
                                    attachments=request.attachments,
                                    metadata=dict(request.metadata),
                                    session_key_override=key,
                                )
                                scope = self._bus_turn_scope(routed_msg, key)
                            else:
                                scope = nullcontext(_AdmittedTurnIO())
                            async with scope as io:
                                activity = self._source_activity_admissions.get(key)
                                if io.pending_queue is not None and activity is not None:
                                    task = asyncio.current_task()
                                    owner = context.execution_owner
                                    if (
                                        task is None or owner is None
                                        or io.pending_queue is not self._pending_queues.get(key)
                                        or not activity.bind_root_queue(
                                            io.pending_queue, root_task=task, run_id=context.run_id,
                                            source_state=owner.read_snapshot().state,
                                        )
                                    ):
                                        raise RuntimeError("Canonical admission queue binding changed")
                                if context.source_writer is not None and io.pending_queue is None:
                                    # Bus scopes publish after binding their queue;
                                    # direct SDK roots have no bus scope to do so.
                                    await self._publish_stop_target_for_session(key)
                                if options.pending_followup_records:
                                    if context.source_writer is None or io.pending_queue is None:
                                        raise RuntimeError(
                                            "Canonical child follow-up requires its source owner and queue"
                                        )
                                    if options.pending_followup_records_to_discard:
                                        discarded = await self.discard_pending_followups_for_stop(
                                            key,
                                            expected_records=(
                                                options.pending_followup_records_to_discard
                                            ),
                                        )
                                        expected_discarded = {
                                            item.identifier
                                            for item in options.pending_followup_records_to_discard
                                        }
                                        if set(discarded) != expected_discarded:
                                            raise RuntimeError(
                                                "Fenced child follow-ups could not be discarded"
                                            )
                                    for followup_record in options.pending_followup_records_to_admit:
                                        pending_message = InboundMessage(
                                            channel="system",
                                            sender_id=followup_record.sender_id,
                                            chat_id=followup_record.chat_id,
                                            content=followup_record.content,
                                            media=list(followup_record.media),
                                            metadata=dict(followup_record.metadata),
                                            session_key_override=key,
                                            input_role="user",
                                        )
                                        child_intent = followup_record.child_followup
                                        if child_intent is None:
                                            raise RuntimeError(
                                                "Canonical child follow-up record is invalid"
                                            )
                                        restore_pending_child_followup(
                                            pending_message,
                                            followup_record.identifier,
                                            child_intent,
                                        )
                                        outcome = await self._admit_pending_activity(
                                            key,
                                            pending_message,
                                            followup_id=followup_record.identifier,
                                        )
                                        if (
                                            outcome.followup_pending is not True
                                            or outcome.callback_error is not None
                                        ):
                                            raise RuntimeError(
                                                "Canonical child follow-up could not be recorded"
                                            )
                                    for followup_record in options.pending_followup_records[1:]:
                                        pending_message = InboundMessage(
                                            channel="system",
                                            sender_id=followup_record.sender_id,
                                            chat_id=followup_record.chat_id,
                                            content=followup_record.content,
                                            media=list(followup_record.media),
                                            metadata=dict(followup_record.metadata),
                                            session_key_override=key,
                                            input_role="user",
                                        )
                                        child_intent = followup_record.child_followup
                                        if child_intent is None:
                                            raise RuntimeError(
                                                "Canonical child follow-up record is invalid"
                                            )
                                        restore_pending_child_followup(
                                            pending_message,
                                            followup_record.identifier,
                                            child_intent,
                                        )
                                        io.pending_queue.put_nowait(pending_message)
                                def approval_source_is_current() -> bool:
                                    pending = snapshot.pending
                                    if pending is None:
                                        return False
                                    if (
                                        options.approval_authority_check is not None
                                        and not options.approval_authority_check(context)
                                    ):
                                        return False
                                    if pending.run_id is not None:
                                        blocked = self.run_store.load(pending.run_id)
                                        if (blocked is None or blocked.status is not RunStatus.APPROVAL_REQUIRED
                                                or blocked.session_ref is None
                                                or blocked.session_ref.session_key != key):
                                            return False
                                    if context.execution_owner is not None:
                                        state = context.execution_owner.read_snapshot().state
                                        if pending.source_state is not None:
                                            return state.same_origin(pending.source_state)
                                        incarnation, generation = state.incarnation, state.generation
                                    else:
                                        current = self.sessions.read_session_snapshot(key)
                                        if current is None:
                                            return pending.session_incarnation is None and pending.generation is None
                                        incarnation, generation = current.incarnation, current.generation
                                    return (
                                        (pending.session_incarnation is None or pending.session_incarnation == incarnation)
                                        and (pending.generation is None or pending.generation == generation)
                                    )

                                action = (
                                    await self.approval_admission.consume(
                                        snapshot, context=context, source_is_current=approval_source_is_current,
                                        save_exclusion=self._save_sandbox_exclusion,
                                    )
                                    if snapshot.typed else snapshot.action
                                )
                                if options.on_approval_consumed is not None:
                                    activated = await options.on_approval_consumed(context, action)
                                    if not activated:
                                        action = "stale"
                                if action in ('negative', 'stale', 'denied', 'approval_save_failed'):
                                    if action == 'negative':
                                        text = 'Cancelled the pending risky action.'
                                        stop_reason = 'cancelled'
                                    elif action == 'denied':
                                        text = ('That approval decision was not accepted from this source. '
                                                'Approve the pending request from the foreground chat.')
                                        stop_reason = 'approval_denied'
                                    elif action == 'approval_save_failed':
                                        text = 'Kohaku could not save the Sandbox exclusion. Try again.'
                                        stop_reason = action
                                    else:
                                        text = ('That approval request is no longer current. '
                                                'Please reply to the latest approval request.')
                                        stop_reason = 'approval_stale'
                                    result = TurnResult(run_id=run_id, status=RunStatus.CANCELLED,
                                        content=text, stop_reason=stop_reason,
                                        outbound=OutboundMessage(channel=target.channel, chat_id=target.chat_id or '', content=text))
                                else:
                                    content = request.content
                                    if action == 'affirmative' and snapshot.pending is not None:
                                        record.resumed_run_id = snapshot.pending.run_id
                                        content = ('The user approved the previously blocked risky action. '
                                            f'Resume the task that required approval: {snapshot.pending.summary}.'
                                            '\n\nApproval decision: approve.')
                                    routing_metadata = dict(request.metadata)
                                    if target.message_id is not None:
                                        routing_metadata["message_id"] = target.message_id
                                    envelope = options.inbound or InboundMessage(
                                        channel=target.channel,
                                        chat_id=target.chat_id or '',
                                        sender_id=request.sender_id,
                                        content=content,
                                        media=list(request.media) if request.media else None,
                                        attachments=request.attachments,
                                    )
                                    msg = dataclasses.replace(
                                        envelope,
                                        channel=target.channel,
                                        chat_id=target.chat_id or '',
                                        content=content,
                                        attachments=request.attachments or envelope.attachments,
                                        metadata=routing_metadata,
                                        session_key_override=key,
                                    )
                                    if hasattr(envelope, "_media_paths"):
                                        object.__setattr__(msg, "_media_paths", envelope._media_paths)
                                    copy_pending_followup_proof(envelope, msg)
                                    copy_full_permission_message_reference(envelope, msg)
                                    if options.silent_output:
                                        io.delivery = self.turn_delivery_factory.silent(msg, key)
                                    elif options.suppress_channel_output:
                                        io.delivery = self.turn_delivery_factory.create(
                                            msg,
                                            key,
                                            suppress_channel_output=True,
                                        )
                                    effective_tools = _tools if _tools is not None else (
                                        PolicyToolView(self.tools, lambda tool: tool.name in requested_tools)
                                        if (requested_tools := request.tool_names) is not None else self.tools)
                                    io.message = msg
                                    if (
                                        track_root_turn
                                        and context.source_writer is not None
                                        and not is_maintenance_command
                                    ):
                                        context.source_writer.begin_root_turn(turn_id=settled_turn_id)
                                        root_turn_begun = True
                                    stage = await self._process_turn(msg, session_key=key, run_context=context,
                                        session=admitted_session,
                                        one_action_model_binding=one_action_model_binding,
                                        routed_turn=routed_turn,
                                        routed_committed=routed_committed,
                                        delivery=io.delivery, pending_queue=io.pending_queue,
                                        tools=effective_tools, hooks=list(request.hooks),
                                        on_progress=request.callbacks.on_progress, on_stream=request.callbacks.on_stream,
                                        on_stream_end=request.callbacks.on_stream_end,
                                        live_events=options.live_events,
                                        ephemeral=options.ephemeral or admitted_session is not None,
                                        run_extra_hooks_for_ephemeral=options.run_extra_hooks_for_ephemeral,
                                        hook_factories=list(options.hook_factories), runtime=options.runtime,
                                        on_runtime_admitted=options.on_runtime_admitted, attributes=dict(options.attributes))
                                    runner = stage.run_result
                                    status = RunStatus.COMMAND if runner is None else {
                                        'completed': RunStatus.COMPLETED, 'approval_required': RunStatus.APPROVAL_REQUIRED,
                                        'folder_access_required': RunStatus.POLICY_BLOCKED,
                                        'policy_blocked': RunStatus.POLICY_BLOCKED, 'tool_error': RunStatus.TOOL_ERROR,
                                        'max_iterations': RunStatus.MAX_ITERATIONS, 'cancelled': RunStatus.CANCELLED,
                                        'repeated_no_progress': RunStatus.REPEATED_NO_PROGRESS,
                                    }.get(runner.stop_reason, RunStatus.ERROR)
                                    policy_metadata = dict(runner.policy_metadata) if runner else {}
                                    if (
                                        context.forwarded_child_approval_id is not None
                                        and context.forwarded_child_id is not None
                                    ):
                                        policy_metadata["delegated_child_approval"] = {
                                            "approval_id": context.forwarded_child_approval_id,
                                            "child_id": context.forwarded_child_id,
                                        }
                                    result = TurnResult(run_id=run_id, status=status,
                                        content=runner.final_content if runner else (stage.outbound.content if stage.outbound else None),
                                        stop_reason=runner.stop_reason if runner else 'command', outbound=stage.outbound,
                                        tools_used=list(runner.tools_used) if runner else [],
                                        policy_metadata=policy_metadata,
                                        error=runner.error if runner else None,
                                        usage={k: v for k, v in runner.usage.to_dict().items()
                                               if isinstance(v, int) and not isinstance(v, bool)} if runner and runner.usage else {},
                                        sent_messages=tuple(context.delivery.sent_messages),
                                        llm_usage=runner.usage if runner else None,
                                        artifact_handoff_receipt=(
                                            runner.artifact_handoff_receipt if runner else None
                                        ))
                                    if (
                                        status is RunStatus.APPROVAL_REQUIRED
                                        and options.persist_approval_request
                                        and context.forwarded_child_approval_id is None
                                    ):
                                        owner = context.execution_owner
                                        state = owner.read_snapshot().state if owner is not None else None
                                        pending_session = stage.session if state is None else None
                                        raw_turn_id = request.metadata.get(WEBUI_TURN_METADATA_KEY)
                                        save_exclusion_command = result.policy_metadata.get("save_exclusion_command")
                                        await self.approval_admission.store(
                                            session_key=key,
                                            channel=(options.approval_target or target).channel,
                                            chat_id=(options.approval_target or target).chat_id or '',
                                            summary=str(result.policy_metadata.get('summary') or 'risky action'),
                                            approval_id=(
                                                str(result.policy_metadata.get('approval_id'))
                                                if result.policy_metadata.get('approval_id')
                                                else None
                                            ),
                                            session_incarnation=(state.incarnation if state else
                                                pending_session.incarnation if pending_session else None),
                                            run_id=result.run_id,
                                            turn_id=(
                                                raw_turn_id
                                                if isinstance(raw_turn_id, str) and raw_turn_id
                                                else None
                                            ),
                                            effect_id=(
                                                str(result.policy_metadata.get('effect_id'))
                                                if result.policy_metadata.get('effect_id')
                                                else None
                                            ),
                                            generation=(state.generation if state else
                                                pending_session.generation if pending_session else None),
                                            source_state=state,
                                            save_exclusion_command=(
                                                save_exclusion_command
                                                if isinstance(save_exclusion_command, str) else None
                                            ),
                                        )
                                io.result = result
                            if io.delivery_error:
                                record.metadata['delivery_error_type'] = io.delivery_error
                            if (
                                root_turn_begun
                                and context.source_writer is not None
                                and context.source_writer.owner.is_active
                            ):
                                if result.status is RunStatus.COMMAND:
                                    context.source_writer.clear_root_turn()
                                elif result.status is RunStatus.COMPLETED:
                                    disposition: SettledTurnDisposition = (
                                        "interrupted"
                                        if context.source_writer.failed
                                        or context.source_writer.owner.recovery_required
                                        else "completed"
                                    )
                                    context.source_writer.settle_root_turn(
                                        disposition, turn_id=settled_turn_id,
                                    )
                                elif result.status is RunStatus.CANCELLED:
                                    if action not in ('negative', 'stale', 'denied', 'approval_save_failed'):
                                        context.source_writer.settle_root_turn(
                                            "stopped", turn_id=settled_turn_id,
                                        )
                                elif result.status is RunStatus.APPROVAL_REQUIRED:
                                    context.source_writer.settle_root_turn(
                                        "interrupted", turn_id=settled_turn_id,
                                    )
                                else:
                                    context.source_writer.settle_root_turn(
                                        "failed", turn_id=settled_turn_id,
                                    )
                        except asyncio.CancelledError:
                            if (
                                root_turn_begun
                                and context.source_writer is not None
                                and context.source_writer.owner.is_active
                            ):
                                stopped = bool(
                                    (active_run_handle is not None and active_run_handle.cancel_requested)
                                    or context.cancelled
                                )
                                with suppress(Exception):
                                    context.source_writer.settle_root_turn(
                                        "stopped" if stopped else "interrupted",
                                        turn_id=settled_turn_id,
                                    )
                            raise
                        except Exception:
                            if (
                                root_turn_begun
                                and context.source_writer is not None
                                and context.source_writer.owner.is_active
                            ):
                                stopped = bool(
                                    active_run_handle is not None and active_run_handle.cancel_requested
                                )
                                with suppress(Exception):
                                    context.source_writer.settle_root_turn(
                                        "stopped" if stopped else "failed",
                                        turn_id=settled_turn_id,
                                    )
                            raise
                    finally:
                        if options.on_admission_end is not None:
                            try:
                                await options.on_admission_end(key)
                            except Exception:
                                logger.warning('Turn admission cleanup failed for run {}', run_id)
            except asyncio.CancelledError:
                context.cancelled = True
                if not run_admitted and cancellation_key_unchanged:
                    record.status = RunStatus.CANCELLED
                    record.stop_reason = 'cancelled'
                    record.completed_at = record.updated_at = datetime.now(timezone.utc).isoformat()
                    try:
                        self.sessions.record_unadmitted_cancellation(
                            cancellation_receipt,
                            lambda: self.run_store.insert_cancelled_terminal(record),
                        )
                    except Exception as bookkeeping_error:
                        logger.warning('Unadmitted cancellation recording failed: {}',
                                       type(bookkeeping_error).__name__[:80])
                if result is None:
                    result = TurnResult(run_id=run_id, status=RunStatus.CANCELLED, stop_reason='cancelled',
                                        sent_messages=tuple(context.delivery.sent_messages))
                else:
                    record.metadata['delivery_error_type'] = 'CancelledError'
                raise
            except Exception as exc:
                if active_run_handle is not None and active_run_handle.cancel_requested:
                    logger.warning(
                        'Canonical turn raised {} after explicit Stop for {}',
                        type(exc).__name__,
                        key,
                    )
                    context.cancelled = True
                    if result is None:
                        result = TurnResult(
                            run_id=run_id,
                            status=RunStatus.CANCELLED,
                            stop_reason='cancelled',
                            sent_messages=tuple(context.delivery.sent_messages),
                        )
                    else:
                        record.metadata['delivery_error_type'] = 'CancelledError'
                    raise asyncio.CancelledError() from exc
                if not options.raise_errors:
                    logger.warning(
                        'Canonical turn failed for {} (run {}): {}: {}',
                        key,
                        run_id,
                        type(exc).__name__,
                        exc,
                    )
                result = TurnResult(run_id=run_id, status=RunStatus.ERROR, stop_reason='error',
                    error=str(exc), sent_messages=tuple(context.delivery.sent_messages))
                if options.raise_errors:
                    raise
            finally:
                self.approval_admission.retire(context)
                task_reference = context.workspace_task_reference
                preserve_task_reference = (
                    options.preserve_workspace_task_reference_on_approval
                    and result is not None
                    and result.status is RunStatus.APPROVAL_REQUIRED
                )
                if task_reference is not None and (
                    result is None or result.stop_reason != "folder_access_required"
                ) and not preserve_task_reference:
                    try:
                        self.sessions.desktop_permissions.retire_task_reference(
                            task_reference,
                            reason=(
                                "task_cancelled"
                                if context.cancelled or (
                                    result is not None and result.status is RunStatus.CANCELLED
                                )
                                else "task_ended"
                            ),
                            active_turn=False,
                        )
                    except Exception:
                        logger.exception(
                            "Workspace task authority could not be retired after run {}",
                            run_id,
                        )
                if result is not None and run_admitted:
                    if request.trace_mode is TraceMode.SANITIZED:
                        result.messages = context.sanitized_messages or []
                    record.status, record.stop_reason = result.status, result.stop_reason
                    record.tools_used = tuple(result.tools_used)
                    record.usage = dict(result.usage)
                    record.error_type = result.status.value if result.error else None
                    record.completed_at = record.updated_at = datetime.now(timezone.utc).isoformat()
                    result.record = self.run_store.save(record)
                if active_run_handle is not None:
                    mailbox = active_run_handle.steer_mailbox
                    if mailbox is not None and self._pending_queues.get(key) is mailbox:
                        self._pending_queues.pop(key, None)
                    current = self.run_control.unregister(key, active_run_handle)
                    if self.on_turn_settled is not None:
                        clean = bool(current and not active_run_handle.cancel_requested
                                     and result and result.status == RunStatus.COMPLETED)
                        try:
                            self.on_turn_settled(key, active_run_handle.turn_id, clean)
                        except Exception:
                            logger.exception("Turn settlement observer failed for {}", key)
                    # Without Projects observation only steerable roots announced
                    # themselves, so only they publish the closing idle state.
                    if mailbox is not None or self.projects_observation_enabled:
                        await self._publish_run_state_for_key(key)
            assert result is not None
            callback = (
                request.callbacks.on_error if result.error else request.callbacks.on_complete
            ) if run_admitted else None
            if callback is not None:
                try:
                    returned = callback(result)
                    if hasattr(returned, '__await__'):
                        await returned
                except Exception:
                    logger.warning('Canonical turn callback failed after run {}', run_id)
            return result

    async def execute_silent_cron_turn(self, request: TurnRequest) -> TurnResult:
        """Run a fresh scheduled turn without channel publication or implicit approval.

        This is a dormant turn primitive, not an occurrence-claim authority or
        scheduler entry point. Only a later fenced claimant may call it for a
        particular durable occurrence and settle that result.
        """
        if not isinstance(cast(object, request), TurnRequest):
            raise TypeError("silent cron execution requires a TurnRequest")
        target = request.delivery_target or request.route
        if (
            request.source is not TurnSource.CRON
            or request.history_mode is not HistoryMode.FRESH
            or not request.session_key or not request.session_key.startswith("cron:")
            or not request.run_id
            or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}', request.run_id) is None
            or not request.scheduled_link
            or not request.scheduled_link.occurrence_id
            or target is None or not target.channel or not target.chat_id
            or request.scheduled_link.job_id != request.session_key.removeprefix("cron:")
            or request.scheduled_link.instruction != request.content
            or request.scheduled_link.visible_session_key != (
                f"{target.channel}:{target.chat_id}" + (f":topic:{target.thread_id}" if target.thread_id is not None else "")
            )
        ):
            raise ValueError("silent cron execution requires fresh occurrence provenance and route")
        if request.approval.granted or (request.approval_grant and request.approval_grant.granted):
            raise ValueError("silent cron execution cannot grant risky-action approval")
        if (
            request.tool_names is not None or request.hooks or request.media
            or any(getattr(request.callbacks, name) is not None for name in (
                "on_progress", "on_stream", "on_stream_end", "on_complete", "on_error",
            ))
        ):
            raise ValueError("silent cron execution cannot accept delivery callbacks or tool overrides")
        runtime = None
        if request.cron_model_preset is not None:
            try:
                runtime = self.runtime_resolver.resolve_preset(request.cron_model_preset, exact=True)
            except KeyError:
                return TurnResult(
                    run_id=request.run_id, status=RunStatus.POLICY_BLOCKED,
                    stop_reason=CRON_MODEL_PRESET_UNAVAILABLE,
                    error=cron_model_preset_unavailable(request.cron_model_preset),
                )
        # A scheduled model can produce a text result but cannot use a direct
        # MessageTool send to bypass the durable occurrence/outbox receipts.
        safe_request = dataclasses.replace(
            request, sender_id="cron",
            tool_names=tuple(name for name in self.tools.tool_names if name != "message"),
        )

        async def clear_runtime(key: str) -> None:
            self.runtime_event_publisher.clear_turn(key)

        return await self.execute_turn(safe_request, _options=_TurnExecutionOptions(
            silent_output=True, persist_approval_request=False, runtime=runtime,
            raise_errors=True, on_admission_end=clear_runtime,
        ))

    async def _process_turn(
        self,
        msg: InboundMessage,
        session_key: str | None = None,
        on_progress: Callable[..., Awaitable[None]] | None = None,
        on_stream: Callable[[str], Awaitable[None]] | None = None,
        on_stream_end: Callable[..., Awaitable[None]] | None = None,
        pending_queue: asyncio.Queue[InboundMessage] | None = None,
        ephemeral: bool = False,
        run_extra_hooks_for_ephemeral: bool = False,
        hooks: list[AgentHook] | None = None,
        hook_factories: list[AgentTurnHookFactory] | None = None,
        tools: ToolRegistry | None = None,
        runtime: LLMRuntime | None = None,
        delivery: TurnDelivery | None = None,
        on_runtime_admitted: Callable[[LLMRuntime], Awaitable[None]] | None = None,
        attributes: Mapping[str, Any] | None = None,
        run_context: RunTurnContext | None = None,
        session: Session | None = None,
        live_events: EventSink | None = None,
        one_action_model_binding: OneActionModelBinding | None = None,
        routed_turn: bool = False,
        routed_committed: Callable[[], None] | None = None,
    ) -> TurnContext:
        """Process a single inbound message and return the response."""
        kind = TurnKind.USER if msg.is_user_input else TurnKind.SYSTEM
        if run_context is not None:
            run_context.is_user_turn = kind is TurnKind.USER
        if kind is TurnKind.SYSTEM:
            destination = (
                msg.chat_id.split(":", 1) if ":" in msg.chat_id else ("cli", msg.chat_id)
            )
            key = session_key or msg.session_key_override or f"{destination[0]}:{destination[1]}"
        else:
            key = session_key or msg.session_key
        if delivery is None:
            writer = run_context.source_writer if run_context is not None else None
            delivery = self.turn_delivery_factory.create(
                msg, key, admitted_source=writer.committed_state if writer is not None else None,
            )
        elif delivery.session_key != key:
            raise ValueError("turn delivery session does not match the processing session")
        t0 = time.time()
        ctx = TurnContext(
            msg=msg,
            run_context=run_context,
            session=session,
            session_key=key,
            turn_id=f"{key}:{time.time_ns()}",
            one_action_model_binding=one_action_model_binding,
            routed_turn=routed_turn, routed_committed=routed_committed,
            runtime=runtime,
            kind=kind,
            delivery=delivery,
            original_user_text=(
                None
                if kind is TurnKind.SYSTEM
                or turn_continuation.internal_continuation_inbound(msg.metadata)
                else msg.content
            ),
            turn_wall_started_at=t0,
            visible_run_started_at=turn_continuation.internal_continuation_run_started_at(
                msg.metadata,
            ),
            events=output_events(
                default=live_events if live_events is not None else delivery.events,
                on_progress=on_progress,
                on_stream=on_stream,
                on_stream_end=on_stream_end,
            ),
            streaming=on_stream is not None or delivery.streaming or live_events is not None,
            on_runtime_admitted=on_runtime_admitted,
            pending_queue=pending_queue,
            ephemeral=ephemeral,
            run_extra_hooks_for_ephemeral=run_extra_hooks_for_ephemeral,
            hooks=list(hooks or []),
            hook_factories=list(hook_factories or []),
            tools=tools,
            attributes=dict(attributes or {}),
        )
        # A streaming callback may be present even when the final text comes from a
        # non-streaming recovery. Only the last completed segment can suppress the
        # regular outbound message.
        if ctx.streaming:
            publish = ctx.events.publish
            segment_streamed_content = False

            async def track_output(event: AgentEvent) -> None:
                nonlocal segment_streamed_content
                if isinstance(event, StreamDeltaEvent) and event.content:
                    segment_streamed_content = True
                elif isinstance(event, StreamEndEvent):
                    ctx.streamed_content = segment_streamed_content
                    segment_streamed_content = False
                if publish is not None:
                    await publish(event)

            ctx.events = EventSink(track_output, ctx.events.accepts)

        try:
            await self._run_turn_stage(ctx, "restore", self._restore_turn)
            if await self._run_turn_stage(ctx, "command", self._dispatch_command):
                return ctx
            await self._run_turn_stage(ctx, "build", self._build_turn)
            await self._run_turn_stage(ctx, "run", self._run_turn)
            await self._run_turn_stage(ctx, "save", self._persist_turn)
            await self._run_turn_stage(ctx, "respond", self._prepare_outbound)
            return ctx
        finally:
            if run_context is not None and run_context.request is not None and run_context.request.trace_mode is TraceMode.SANITIZED:
                rows: list[object] = []
                source_writer = run_context.source_writer
                trace_rows = source_writer.committed_events if source_writer is not None else ctx.trace_detail_messages
                for row in trace_rows:
                    if row is ctx.trace_input_message or (
                        source_writer is not None
                        and run_context.source_input_event_id is not None
                        and row.get("_event_id") == run_context.source_input_event_id
                    ):
                        # Replace exactly this invocation's triggering input.
                        row = {"role": row["role"], "content": run_context.request.content}
                    rows.append(row)
                run_context.sanitized_messages = sanitize_trace(rows)

    @staticmethod
    def _capture_trace_row(
        ctx: TurnContext | None, row: dict[str, Any], *, is_input: bool = False,
    ) -> None:
        """Capture exact appended rows before a fallible save, only when requested."""
        if ctx is None or ctx.run_context is None or ctx.run_context.request is None:
            return
        if ctx.run_context.request.trace_mode is not TraceMode.SANITIZED:
            return
        ctx.trace_detail_messages.append(row)
        if is_input:
            ctx.trace_input_message = row


    async def _run_turn_stage(
        self,
        ctx: TurnContext,
        name: str,
        handler: Callable[[TurnContext], Awaitable[_T]],
    ) -> _T:
        started_at = time.perf_counter()
        try:
            result = await handler(ctx)
        except Exception:
            duration_ms = (time.perf_counter() - started_at) * 1000
            logger.debug(
                "[turn {}] Stage {} failed after {:.1f}ms",
                ctx.turn_id,
                name,
                duration_ms,
            )
            raise
        duration_ms = (time.perf_counter() - started_at) * 1000
        logger.debug(
            "[turn {}] Stage {} completed in {:.1f}ms",
            ctx.turn_id,
            name,
            duration_ms,
        )
        return result

    def _assemble_outbound(
        self,
        msg: InboundMessage,
        final_content: str,
        stop_reason: str,
        streamed_content: bool,
        *,
        log_content: bool = True,
        turn_latency_ms: int | None = None,
    ) -> OutboundMessage | None:
        """Assemble the final outbound message from turn results."""
        if log_content:
            preview = final_content[:120] + "..." if len(final_content) > 120 else final_content
            logger.info("Response to {}:{}: {}", msg.channel, msg.sender_id, preview)
        else:
            logger.info("Response to {}:{}: [content hidden]", msg.channel, msg.sender_id)

        event = None
        meta = dict(msg.metadata or {})
        if streamed_content and stop_reason not in {"error", "tool_error"}:
            event = StreamedResponseEvent()
        if turn_latency_ms is not None:
            meta["latency_ms"] = int(turn_latency_ms)

        return OutboundMessage(
            channel=msg.channel,
            chat_id=msg.chat_id,
            content=final_content,
            event=event,
            metadata=meta,
        )

    def _attachment_records_for_media(
        self,
        media: list[str],
        *,
        source: str,
    ) -> tuple[tuple[Any, ...], list[str], list[tuple[str, str]]]:
        """Adopt adapter media through the shared canonical adoption service."""
        from kohaku.attachments.adoption import adopt_media_paths

        result = adopt_media_paths(media, source=source, logger=logger)
        return result.records, list(result.paths), list(result.replacements)

    async def _restore_turn(self, ctx: TurnContext) -> None:
        """Restore checkpoint / pending user turn; reference non-image attachments."""
        msg = ctx.msg
        attachments = getattr(msg, "attachments", ()) or ()
        if ctx.kind is TurnKind.USER and msg.media and not attachments:
            attachments, canonical_paths, replacements = self._attachment_records_for_media(
                list(msg.media),
                source=msg.channel,
            )
            if attachments:
                content = msg.content
                for original, canonical in replacements:
                    content = content.replace(original, canonical)
                    # Successful channel markers are replaced by the canonical
                    # AttachmentContext projection; remove them here so channel
                    # adapters do not own prompt formatting.
                    for marker in (
                        "image", "file", "video", "animation", "voice", "audio",
                        "Attachment",
                    ):
                        content = content.replace(f"[{marker}: {canonical}]", "")
                content = "\n".join(line for line in content.splitlines() if line.strip())
                ctx.msg = dataclasses.replace(
                    msg,
                    content=content,
                    media=canonical_paths,
                    attachments=attachments,
                )
                msg = ctx.msg

        if ctx.kind is TurnKind.USER and (msg.media or attachments):
            media_paths = [] if attachments else list(msg.media)
            if attachments:
                from kohaku.attachments.context import FilesystemAttachmentResolver
                from kohaku.config.paths import get_media_dir

                attachment_root = get_media_dir()
                resolver = FilesystemAttachmentResolver(
                    media_root=attachment_root,
                    attachments_root=attachment_root / "attachments",
                )
                for record in attachments:
                    resolved = resolver.resolve(record)
                    if resolved is not None:
                        resolved_text = str(resolved)
                        if resolved_text not in media_paths:
                            media_paths.append(resolved_text)
            new_content, image_paths = reference_non_image_attachments(
                msg.content,
                media_paths,
            )
            ctx.msg = dataclasses.replace(msg, content=new_content, attachments=msg.attachments)
            object.__setattr__(ctx.msg, "_media_paths", tuple(image_paths))
            copy_pending_followup_proof(msg, ctx.msg)
            msg = ctx.msg

        writer = ctx.run_context.source_writer if ctx.run_context is not None else None
        if writer is not None:
            admitted = ctx.session or self.sessions.get_cached(ctx.session_key)
            ctx.session = writer.owner.read_snapshot().to_session()
            if admitted is not None:
                ctx.session.policy = admitted.policy
            ctx.source_metadata_base = deepcopy(ctx.session.metadata)
        if ctx.session is None:
            if ctx.ephemeral:
                ctx.session = self.sessions.get_or_create_transient(ctx.session_key)
            elif msg.require_existing_session:
                ctx.session = self.sessions.get_cached(ctx.session_key)
                if ctx.session is None:
                    raise RuntimeError("required session is not active")
            else:
                ctx.session = self.sessions.get_or_create(ctx.session_key)
        session = ctx.session
        ctx.ephemeral = ctx.ephemeral or not session.policy.persist
        from kohaku.session.legacy_h1 import require_legacy_h1_disposition

        require_legacy_h1_disposition(session.metadata)
        tools = ctx.tools if ctx.tools is not None else self.tools
        route_channel = ctx.msg.channel if ctx.kind is TurnKind.USER else ctx.delivery.route.channel
        disabled_tools = set(session.policy.disabled_tools)
        if (
            route_channel != "websocket"
            or not session.policy.persist
        ):
            disabled_tools.update({"select_workspace", "request_folder_access", "ask_user"})
        if not session.policy.persist:
            disabled_tools.update({"repository_catalog", "save_knowledge"})
        grants = self._fork_dependencies.resource_policy.folder_grants
        run_context = ctx.run_context
        local_private_workspace_authority = False
        if (
            ctx.kind is TurnKind.USER
            and ctx.msg.channel == "websocket"
            and session.policy.persist
            and not ctx.ephemeral
            and run_context is not None
            and run_context.request is not None
            and run_context.request.source is TurnSource.GATEWAY
            and run_context.request.history_mode is HistoryMode.SESSION
            and run_context.request.session_key == ctx.session_key
            and run_context.source_writer is not None
            and run_context.source_writer.owner.key == ctx.session_key
        ):
            permission_owner = self.sessions.desktop_permissions
            task_reference = run_context.workspace_task_reference
            full_reference = run_context.workspace_full_reference
            try:
                source_state = run_context.source_writer.owner.read_snapshot().state
                current_binding = {
                    "store_identity": source_state.store_identity,
                    "incarnation": source_state.incarnation,
                    "generation": source_state.generation,
                }
                task_is_current = bool(
                    task_reference is not None
                    and task_reference.session_key == ctx.session_key
                    and task_reference.source_binding == current_binding
                    and permission_owner.is_current_task_reference(task_reference)
                )
                full_is_current = bool(
                    full_reference is not None
                    and full_reference.session_key == ctx.session_key
                    and full_reference.source_binding == current_binding
                    and permission_owner.is_current_full_reference(full_reference)
                )
                local_private_workspace_authority = task_is_current or full_is_current
            except Exception:
                local_private_workspace_authority = False
        if (
            not local_private_workspace_authority
            and ctx.msg.channel == "websocket"
            and run_context is not None
            and run_context.request is not None
            and run_context.request.source is TurnSource.GATEWAY
        ):
            full_reference = run_context.workspace_full_reference
            owner = self.sessions.desktop_permissions
            local_private_workspace_authority = bool(
                owner.is_temporary_full_reference(full_reference)
                and owner.is_current_full_reference(full_reference)
            )
        resource_policy = self._fork_dependencies.resource_policy
        if (
            route_channel == "websocket"
            and grants is not None
            and (
                resource_policy.managed_mode
                or resource_policy.sandbox_default
                or resource_policy.managed_webui_only
                or local_private_workspace_authority
            )
        ):
            # Every tool stays available in a managed chat. The policy layer
            # decides per call (ask outside Sandbox, deny by explicit rule).
            # A per-turn view only keeps the WebUI-local tools below out of the
            # shared registry.
            managed_registry = PolicyToolView(tools, lambda tool: True)
            if self.tools_config.file.enable:
                from kohaku.agent.tools.workspace import RequestFolderAccessTool

                if session.policy.persist and not managed_registry.has("request_folder_access"):
                    managed_registry.register(RequestFolderAccessTool(self._workspace_focus_owner()))
            tools = managed_registry
        elif (
            self.tools_config.file.enable
            and route_channel == "websocket"
            and session.policy.persist
            and not tools.has("request_folder_access")
        ):
            # Use a per-turn registry so this local-only tool cannot remain in a
            # shared registry or leak into a later API/background turn.
            local_registry = PolicyToolView(tools, lambda tool: True)
            from kohaku.agent.tools.workspace import RequestFolderAccessTool

            local_registry.register(RequestFolderAccessTool(self._workspace_focus_owner()))
            tools = local_registry
        if disabled_tools:
            if disabled_tools.intersection(tools.tool_names) or self.tools_config.mcp_servers:
                restricted = self.context.memory.filter_dream_tools(
                    tools, frozenset(disabled_tools), self.context.memory.workspace,
                )
                if restricted is None:
                    restricted = PolicyToolView(tools, lambda tool: tool.name not in disabled_tools)
                tools = restricted
        # The root registry may be shared by concurrent turns.
        issued_dream = ctx.ephemeral and self.context.memory.owns_dream_tools(
            tools, self.context.memory.workspace,
        )
        admitted_tools = tools
        if not issued_dream:
            tools = PolicyToolView(admitted_tools, lambda tool: True)
        apply_surface = getattr(self, "_apply_tool_surface", None)
        surface = None
        if apply_surface is not None and not issued_dream:
            tools, surface = apply_surface(tools, ctx)
        ctx.tools = tools
        ctx.tool_surface = surface

        if ctx.kind is TurnKind.SYSTEM:
            logger.info("Processing system message from {}", msg.sender_id)
        elif session.policy.log_content:
            preview = msg.content[:80] + "..." if len(msg.content) > 80 else msg.content
            logger.info("Processing message from {}:{}: {}", msg.channel, msg.sender_id, preview)
        else:
            logger.info("Processing message from {}:{}: [content hidden]", msg.channel, msg.sender_id)

        self._remember_session_route(
            session,
            msg,
            delivery=ctx.delivery,
            is_user_turn=ctx.original_user_text is not None,
        )
        await ctx.delivery.started()
        if ctx.kind is TurnKind.USER:
            self.workspace_scopes.persist_message_scope(session, msg)

        if writer is not None or ctx.fresh_history:
            return
        if restore_runtime_checkpoint(session):
            self.sessions.save(session)
        if (
            RECOVERY_INBOUND_METADATA_KEY not in msg.metadata
            and restore_pending_interruption(session)
        ):
            self.sessions.save(session)

    async def _dispatch_command(self, ctx: TurnContext) -> bool:
        if ctx.routed_turn:
            return False
        request = ctx.run_context.request if ctx.run_context is not None else None
        if request is not None and request.source in (TurnSource.CRON, TurnSource.HEARTBEAT):
            return False
        if ctx.kind is TurnKind.SYSTEM or ctx.msg.channel == "system":
            return False
        if ctx.run_context is not None and ctx.run_context.source_writer is not None:
            return await self._dispatch_source_command(ctx)
        session = ctx.require_session()
        raw = ctx.msg.content.strip()
        _, automation_metadata = automation_history_overrides(ctx.msg.metadata)
        is_user_turn = (
            ctx.original_user_text is not None
            and not automation_metadata
            and ctx.msg.channel != "system"
            and ctx.msg.sender_id != "subagent"
        )
        cmd_ctx = CommandContext(
            msg=ctx.msg,
            session=session,
            key=ctx.session_key,
            raw=raw,
            loop=self,
            runtime=ctx.runtime,
            is_user_turn=is_user_turn,
            turn_scopes=ctx.turn_scopes,
        )
        result = await self.commands.dispatch(cmd_ctx)
        if cmd_ctx.raw.lower() == "/compact":
            # Compaction reports through events, not an archiveable command reply.
            return True
        if result is not None:
            ctx.outbound = result
            # Shortcut commands skip BUILD and SAVE, so we must persist the
            # turn here so WebUI history hydration after _turn_end sees the
            # message.  Mark messages with _command so get_history can filter
            # them out of LLM context.  /new is excluded because it
            # intentionally clears the session.
            if cmd_ctx.raw.lower() != "/new":
                ctx.input_persisted_early = self._persist_user_message_early(
                    ctx.msg, session, _command=True,
                    run_id=ctx.run_context.run_id if ctx.run_context else None,
                    trace_owner=ctx,
                )
                if ctx.input_persisted_early:
                    await ctx.delivery.input_committed()
                session.add_message(
                    "assistant", result.content, _command=True,
                    **({"_run_id": ctx.run_context.run_id} if ctx.run_context and ctx.run_context.run_id else {})
                )
                self._capture_trace_row(ctx, session.messages[-1])
                self._clear_pending_user_turn(session)
                self.sessions.save(session)
                if not ctx.ephemeral:
                    await self.runtime_event_publisher.session_turn_persisted(
                        ctx.msg,
                        ctx.session_key,
                        turn_id=ctx.turn_id,
                        attributes=ctx.attributes,
                    )
            return True
        return False

    async def _dispatch_source_command(self, ctx: TurnContext) -> bool:
        assert ctx.run_context is not None and ctx.run_context.source_writer is not None
        if ctx.run_context.external_child is not None:
            return False
        raw = normalize_command_text(ctx.msg.content).strip()
        if not raw.startswith('/'):
            return False
        writer = ctx.run_context.source_writer
        command = raw.split(maxsplit=1)[0].lower()
        metadata = dict(ctx.msg.metadata)
        if raw.lower() == '/new' and external_binding(ctx.require_session().metadata) is not None:
            ctx.outbound = OutboundMessage(
                channel=ctx.msg.channel, chat_id=ctx.msg.chat_id,
                content="Start a new chat to use a new Claude Code session.", metadata=metadata,
            )
            return True
        if raw.lower() == '/new':
            closed = writer.owner.read_snapshot().to_session()
            runtime = self.compaction_runtime(ctx.runtime or self.runtime_for_session(closed))
            admission = self._source_activity_admissions.get(ctx.session_key)
            if admission is not None:
                # The worker is registered with this owner. Drain it before
                # quiesce, which otherwise waits forever for its queue reader.
                await admission.close()
            await writer.owner.quiesce()
            self.sessions.reset_session(writer.owner.key, owner=writer.owner)
            self.queue_memory_rollout(closed, runtime)
            self.context.refresh_prompt_snapshot(ctx.session_key)
            await self.approval_admission.revoke(writer.owner.key)
            self.discard_session_file_state(ctx.session_key)
            self.sessions.invalidate(ctx.session_key)
            metadata.pop(WEBUI_DISPLAY_SOURCE_KEY, None)
            text = 'New session started.'
        else:
            writer.owner.validate_dispatch()
            if command == USER_SHELL_COMMAND:
                # Shell effects must not precede their durable input record.
                ctx.input_persisted_early = self._persist_user_message_early(
                    ctx.msg, ctx.require_session(), trace_owner=ctx, _command=True)
                if ctx.input_persisted_early:
                    admission = ctx.run_context.input_attempt_admission
                    await ctx.delivery.input_committed(
                        input_attempt_proof=admission.proof if admission is not None else None,
                        source_event_id=ctx.run_context.source_input_event_id,
                    )
            if command in {'/help', '/model', '/history', '/status', '/goal', '/dream', USER_SHELL_COMMAND}:
                result = await self.commands.dispatch(CommandContext(
                    msg=ctx.msg, session=ctx.session, key=ctx.session_key, raw=raw,
                    loop=self, runtime=ctx.runtime, is_user_turn=True, turn_scopes=ctx.turn_scopes))
                if command == '/goal' and result is None:
                    return False
                text = result.content if result is not None else 'Command unavailable.'
                if result is not None:
                    metadata = dict(result.metadata)
            elif command == '/compact':
                try:
                    compacted = await self.compact_owned_source(
                        writer, ctx.require_session(), tools=ctx.tools or self.tools, events=ctx.events,
                    )
                except SourceCompactionUnavailableError as exc:
                    text = exc.user_message()
                else:
                    text = "Session compacted." if compacted else "No complete history to compact."
            else:
                text = 'This command is not available for source sessions in this migration candidate yet.'
            if command != USER_SHELL_COMMAND:
                ctx.input_persisted_early = self._persist_user_message_early(
                    ctx.msg, ctx.require_session(), trace_owner=ctx, _command=True,
                )
                if ctx.input_persisted_early:
                    admission = ctx.run_context.input_attempt_admission
                    await ctx.delivery.input_committed(
                        input_attempt_proof=admission.proof if admission is not None else None,
                        source_event_id=ctx.run_context.source_input_event_id,
                    )
            if command != '/compact':
                writer.append_message({'role': 'assistant', 'content': text, '_command': True})
            if WEBUI_DISPLAY_SOURCE_KEY in ctx.delivery.route.metadata:
                metadata[WEBUI_DISPLAY_SOURCE_KEY] = (
                    ctx.delivery.route.metadata[WEBUI_DISPLAY_SOURCE_KEY]
                )
        ctx.outbound = OutboundMessage(channel=ctx.msg.channel, chat_id=ctx.msg.chat_id, content=text,
                                       metadata=metadata)
        return True

    def _legacy_reasoning_payloads(
        self, session: Session, runtime: LLMRuntime,
    ) -> dict[str, dict[str, Any]]:
        """Route-matched stored reasoning for a legacy session; empty when replay is off."""
        try:
            target = runtime.provider.reasoning_replay_target(runtime.model)
            if target is None:
                return {}
            return self.sessions.read_provider_reasoning(
                session, provider=target.provider, model=target.model,
            )
        except Exception as exc:
            logger.debug("Provider reasoning rejoin skipped: {}", type(exc).__name__)
            return {}

    @staticmethod
    def _rejoin_provider_reasoning(
        writer: SourceTurnWriter,
        snapshot: SourceSnapshot,
        runtime: LLMRuntime,
        nodes: tuple[SourceNode | RuntimeNode, ...],
    ) -> None:
        """Re-attach stored encrypted reasoning for the route this turn will use.

        Records tagged for another provider or model, covered by a checkpoint, or
        belonging to another session origin are never attached. A target of None
        (replay off, unsupported route) attaches nothing. Best effort only.
        """
        try:
            target = runtime.provider.reasoning_replay_target(runtime.model)
            if target is None:
                return
            payloads = writer.store.read_provider_reasoning(
                snapshot, provider=target.provider, model=target.model,
            )
            if payloads:
                attach_payloads([n for n in nodes if isinstance(n, SourceNode)], payloads)
        except Exception as exc:
            logger.debug("Provider reasoning rejoin skipped: {}", type(exc).__name__)

    async def _build_source_turn(self, ctx: TurnContext) -> None:
        assert ctx.run_context is not None and ctx.run_context.source_writer is not None
        writer = ctx.run_context.source_writer
        session = ctx.require_session()
        self._admit_turn_preferences(ctx)
        if ctx.runtime is None:
            if self.admit_next_turn_model(session):
                for key in (
                    SESSION_MODEL_PRESET_METADATA_KEY,
                    SESSION_REASONING_EFFORT_METADATA_KEY,
                ):
                    if key in session.metadata:
                        ctx.source_metadata_base[key] = deepcopy(session.metadata[key])
                    else:
                        ctx.source_metadata_base.pop(key, None)
        runtime = ctx.runtime or self.runtime_for_session(session)
        ctx.runtime = runtime
        handle = self.run_control.active_run(ctx.session_key)
        if handle is not None and handle.run_id == ctx.run_context.run_id:
            handle.runtime = runtime
        if ctx.on_runtime_admitted is not None:
            await ctx.on_runtime_admitted(runtime)
        ctx.pending_summary = None
        await ctx.delivery.runtime_admitted(runtime)
        ctx.request_context = self._request_context_for_turn(ctx)
        ctx.runtime_context_blocks = await self._resolve_runtime_context_for_turn(ctx)
        ctx.input_persisted_early = self._persist_user_message_early(
            ctx.msg, session, runtime_context_blocks=ctx.runtime_context_blocks,
            run_id=ctx.run_context.run_id, trace_owner=ctx)
        if ctx.kind is TurnKind.USER and ctx.input_persisted_early:
            if ctx.routed_committed:
                ctx.routed_committed()
            admission = ctx.run_context.input_attempt_admission
            await ctx.delivery.input_committed(
                input_attempt_proof=admission.proof if admission is not None else None,
                source_event_id=ctx.run_context.source_input_event_id,
            )
        if ctx.input_persisted_early:
            request_context = ctx.request_context
            assert request_context is not None
            ctx.request_context = dataclasses.replace(
                request_context,
                source_state=writer.committed_state,
            )
        if pending_followup_id(ctx.msg) is not None:
            await self._publish_stop_target_for_session(ctx.session_key)
        # Keep the full recovery history until the runner has admitted its
        # invocation-specific artifact verifier and checkpoint dependencies.
        if ctx.fresh_history:
            ctx.run_context.source_history = SourceTranscript(())
            ctx.history = []
        else:
            snapshot = writer.owner.read_snapshot()
            history_nodes = tuple(
                node for node in source_nodes(snapshot.events)
                if node.event_id != ctx.run_context.source_input_event_id
            )
            self._rejoin_provider_reasoning(writer, snapshot, runtime, history_nodes)
            ctx.run_context.source_history = SourceTranscript(history_nodes)
            ctx.history = ctx.run_context.source_history.messages()
        ctx.transcript_input = self._build_transcript_input(ctx)

    async def _build_turn(self, ctx: TurnContext) -> None:
        if ctx.run_context is not None and ctx.run_context.source_writer is not None:
            await self._build_source_turn(ctx)
            return
        session = ctx.require_session()
        self._admit_turn_preferences(ctx)
        runtime = ctx.runtime
        if runtime is None:
            self.admit_next_turn_model(session)
            runtime = self.runtime_for_session(session)
            ctx.runtime = runtime
        if ctx.session_key.startswith("dream:"):
            logger.info(
                "Dream run using model={} (preset={})",
                runtime.model,
                runtime.model_preset or "default",
            )
        if ctx.on_runtime_admitted is not None:
            await ctx.on_runtime_admitted(runtime)
        if not ctx.ephemeral and not ctx.fresh_history and not ctx.session_key.startswith("dream:"):
            ctx.pending_summary = session_summary_from_metadata(
                session.metadata, fallback_last_active=session.updated_at,
            )
        is_subagent = ctx.kind is TurnKind.SYSTEM and ctx.msg.sender_id == "subagent"

        ctx.history = [] if ctx.fresh_history else session.get_model_history(
            extend_to_user=is_subagent,
            provider_reasoning=None if ctx.ephemeral else self._legacy_reasoning_payloads(
                session, runtime,
            ),
        )
        if ctx.fresh_history:
            ctx.pending_summary = None
        if is_subagent:
            # Keep the durable internal delivery as an assistant record, but
            # present this completion to the model as fresh follow-up input.
            # Providers without assistant-prefill support drop trailing
            # assistant messages, so using the persisted record as the current
            # prompt would hide an independently dispatched subagent result.
            subagent_followup_persisted = self._persist_subagent_followup(
                session,
                ctx.msg,
                run_id=ctx.run_context.run_id if ctx.run_context else None,
                trace_owner=ctx,
            )
            if subagent_followup_persisted:
                logger.debug("Subagent result persisted for session {}", ctx.session_key)
                # Establish a durable baseline before any fallible prompt
                # assembly work.
                self.sessions.save(session)
            ctx.input_persisted_early = True
        await ctx.delivery.runtime_admitted(runtime)

        ctx.request_context = self._request_context_for_turn(ctx)
        if ctx.kind is TurnKind.USER:
            ctx.runtime_context_blocks = await self._resolve_runtime_context_for_turn(ctx)
            ctx.input_persisted_early = self._persist_user_message_early(
                ctx.msg,
                session,
                runtime_context_blocks=ctx.runtime_context_blocks,
                run_id=ctx.run_context.run_id if ctx.run_context else None,
                trace_owner=ctx,
            )
            if ctx.input_persisted_early:
                await ctx.delivery.input_committed()
        ctx.transcript_input = self._build_transcript_input(ctx)


    async def _await_live_folder_access(
        self, ctx: TurnContext, outcome: ToolOutcome,
    ) -> str:
        from kohaku.session.workspace_access_recovery import persist_folder_access_request
        from kohaku.workspace_access_recovery import parse_folder_access_need

        key = ctx.session_key
        run = self.run_control.active_run(key)
        context = ctx.run_context
        denied = json.dumps({"status": "denied", "reason": "folder_access_not_granted"})
        if run is None or context is None or context.run_id != run.run_id:
            return denied
        if key in self.sessions.live_folder_access:
            return denied
        try:
            need = parse_folder_access_need(outcome.policy_metadata.get("folder_access"))
        except (TypeError, ValueError):
            return denied
        request = persist_folder_access_request(self.sessions, ctx, live_need=need)
        if request is None:
            return denied
        decision: asyncio.Future[LiveFolderSelection | None] = (
            asyncio.get_running_loop().create_future()
        )
        waiter = LiveFolderAccess(request["access_request_id"], run.run_id, decision)
        self.sessions.live_folder_access[key] = waiter
        try:
            self.run_control.set_state(key, run.run_id, "waiting_approval")
            await self._publish_run_state_for_key(key)
            await ctx.events.emit(SessionUpdatedEvent(scope="metadata", workspace_access_request=request))
            selected = await decision
            if selected is None or run.cancel_requested:
                return denied
            focus = current_workspace_focus()
            focus_owner = self._workspace_focus_owner()
            if focus is None or focus_owner is None:
                return denied
            granted_path = selected.granted_path or selected.scope.project_path
            current_access = focus_owner.effective_access(
                granted_path, permission_reference=selected.task_reference,
            )
            if not current_access["read"]:
                return denied
            focus.replace(selected.scope)
            focus.task_reference = selected.task_reference
            context.workspace_task_reference = selected.task_reference
            scope_meta = selected.scope.metadata()
            run.workspace_scope = dict[str, object](scope_meta)
            chat_id = webui_chat_id(key)
            if chat_id is not None:
                from kohaku.session.webui_turns import update_websocket_turn_scope

                raw_owner: object = (
                    context.request.metadata.get(WEBSOCKET_TURN_OWNER_METADATA_KEY)
                    if context.request is not None
                    else None
                )
                update_websocket_turn_scope(
                    chat_id,
                    scope_meta,
                    owner=raw_owner if isinstance(raw_owner, str) and raw_owner else None,
                    turn_id=run.turn_id,
                )
            # Ask what the file tools will ask, now that the selected folder applies.
            try:
                focus_owner.policy.validate_path(granted_path, "write")
                can_write = True
            except PermissionError:
                can_write = False
            answer = {
                "status": "allowed",
                "project_path": str(granted_path),
                "access": "read_write" if can_write else "read_only",
            }
            if need["operation"] == "write" and not can_write:
                answer.update(status="denied", reason="write_not_granted")
            elif need["reason"] != "folder_selection_required":
                answer["next_step"] = "The blocked call did not run. Retry it."
            return json.dumps(answer)
        finally:
            if self.sessions.live_folder_access.get(key) is waiter:
                self.sessions.live_folder_access.pop(key)
            if (
                not self.external_harness.approvals.pending_tool_calls(run.run_id)
                and self.run_control.set_state(key, run.run_id, "running") is not None
            ):
                await self._publish_run_state_for_key(key)

    async def _run_turn(self, ctx: TurnContext) -> None:
        runtime = ctx.require_runtime()
        if ctx.visible_run_started_at is None:
            ctx.visible_run_started_at = time.time()
        await ctx.delivery.running(started_at=ctx.visible_run_started_at)
        await self._publish_stop_target_for_key(ctx.session_key)
        assert ctx.transcript_input is not None
        if ctx.run_context is not None:
            ctx.sent_messages = ctx.run_context.delivery.sent_messages
            request = ctx.run_context.request
            if request is not None and request.metadata.get("live_turn_controls") is True:
                ctx.run_context.request_live_folder_access = partial(self._await_live_folder_access, ctx)
        with capture_message_deliveries(ctx.sent_messages) as message_sends:
            result = await self._run_agent_loop(
                ctx.transcript_input,
                runtime=runtime,
                streaming=ctx.streaming,
                session=ctx.session,
                pending_queue=None if ctx.fresh_history else ctx.pending_queue,
                ephemeral=ctx.ephemeral,
                run_extra_hooks_for_ephemeral=ctx.run_extra_hooks_for_ephemeral,
                tool_surface=ctx.tool_surface,
                hooks=ctx.hooks,
                hook_factories=ctx.hook_factories,
                turn_scopes=ctx.turn_scopes,
                tools=ctx.tools,
                request_context=ctx.request_context,
                run_context=ctx.run_context,
                events=ctx.events,
                context_usage_hook=ctx.delivery.context_usage_hook(),
                delivery=ctx.delivery,
                allow_pre_dispatch_recovery=bool(
                    self._trusted_foreground_inbound(ctx.msg)
                    and ctx.run_context is not None
                    and ctx.run_context.request is not None
                    and ctx.run_context.request.source in {
                        TurnSource.DIRECT,
                        TurnSource.GATEWAY,
                    }
                ),
            )
        ctx.run_result = result
        ctx.final_content = result.final_content
        ctx.all_messages = result.messages
        ctx.summary_checkpoint = None if ctx.fresh_history else result.summary_checkpoint
        ctx.stop_reason = result.stop_reason
        ctx.failure_error_kind = result.failure_error_kind
        sent_to_primary = (ctx.kind is TurnKind.USER and
                           (ctx.delivery.route.channel, ctx.delivery.route.chat_id) in message_sends)
        if ctx.kind is TurnKind.USER and ctx.run_context is not None:
            final_text = (result.final_content or "").strip()
            sent_to_primary = any(
                (message.channel, message.chat_id) == (ctx.delivery.route.channel, ctx.delivery.route.chat_id)
                and isinstance(cast(object, message.content), str) and message.content.strip() == final_text
                and (bool(final_text) or (bool(message.media) and result.stop_reason == "completed"))
                for message in ctx.sent_messages
            )
        if (
            ctx.kind is TurnKind.USER and sent_to_primary
            and (not result.had_injections or result.stop_reason == "empty_final_response")
        ):
            ctx.suppress_response = True
        ctx.usage = result.usage
        ctx.delivery.record_usage(result.round_usages)
        if (ctx.kind is TurnKind.USER and not ctx.fresh_history
                and (ctx.run_context is None or ctx.run_context.source_writer is None)):
            await turn_continuation.maybe_continue_turn(ctx)

    async def _persist_turn(self, ctx: TurnContext) -> None:
        if ctx.tool_surface is not None and not ctx.fresh_history:
            activated = ctx.tool_surface.state.activated
            if activated:
                ctx.require_session().metadata[ACTIVATED_TOOLS_METADATA] = list(activated)
        if ctx.run_context is not None and ctx.run_context.source_writer is not None:
            writer = ctx.run_context.source_writer
            updates = {key: value for key, value in ctx.require_session().metadata.items()
                       if key not in ctx.source_metadata_base or value != ctx.source_metadata_base[key]}
            guarded_keys = (
                WORKSPACE_SCOPE_METADATA_KEY,
                SESSION_PERMISSION_MODE_METADATA_KEY,
                SESSION_MODEL_PRESET_METADATA_KEY,
                SESSION_REASONING_EFFORT_METADATA_KEY,
            )
            if any(k in updates for k in guarded_keys):
                try:
                    header_state = writer.store.read_source_header_state(writer.owner.key)
                    if header_state is not None:
                        current_meta = header_state[1]["metadata"]
                        for k in guarded_keys:
                            if k in updates and current_meta.get(k) != ctx.source_metadata_base.get(k):
                                updates.pop(k, None)
                except Exception:
                    pass
            if ctx.usage is not None:
                updates['_last_usage'] = ctx.usage.to_dict()
            writer.store.update_metadata(writer.owner.key, updates)
            if not ctx.ephemeral:
                from kohaku.session.workspace_access_recovery import (
                    persist_folder_access_request,
                )

                access_request = persist_folder_access_request(self.sessions, ctx)
                if access_request is not None:
                    try:
                        await self.bus.publish_event(
                            SessionUpdatedEvent(
                                scope="metadata",
                                workspace_access_request=access_request,
                            ),
                            channel="websocket",
                            chat_id=access_request["chat_id"],
                        )
                    except Exception:
                        logger.warning(
                            "folder access request committed but its update event could not be published",
                        )
            ctx.turn_latency_ms = max(0, int((time.time() - ctx.turn_wall_started_at) * 1000))
            ctx.delivery.record_latency(ctx.turn_latency_ms)
            if not ctx.ephemeral:
                await self.runtime_event_publisher.session_turn_persisted(
                    ctx.msg, ctx.session_key, turn_id=ctx.turn_id, attributes=ctx.attributes)
            return
        session = ctx.require_session()
        turn_continuation.prepare_save_boundary(ctx)

        if (
            ctx.kind is TurnKind.USER
            and (ctx.final_content is None or not ctx.final_content.strip())
            and not ctx.suppress_response
        ):
            ctx.final_content = EMPTY_FINAL_RESPONSE_MESSAGE

        latency_started_at = (
            ctx.visible_run_started_at
            if (
                ctx.kind is TurnKind.SYSTEM
                or turn_continuation.internal_continuation_inbound(ctx.msg.metadata)
            )
            and ctx.visible_run_started_at is not None
            else ctx.turn_wall_started_at
        )
        ctx.turn_latency_ms = max(0, int((time.time() - latency_started_at) * 1000))
        if ctx.usage is not None and not ctx.ephemeral:
            session.metadata["_last_usage"] = ctx.usage.to_dict()
        try:
            self._save_turn(
                session, ctx.all_messages, ctx.save_skip,
                turn_latency_ms=ctx.turn_latency_ms,
                summary_checkpoint=ctx.summary_checkpoint,
                input_persisted_early=ctx.input_persisted_early,
                run_id=ctx.run_context.run_id if ctx.run_context else None,
                trace_owner=ctx,
            )
        except BaseException:
            self.sessions.invalidate(session.key)
            raise
        ctx.delivery.record_latency(ctx.turn_latency_ms)
        self._clear_pending_user_turn(session)
        self._clear_runtime_checkpoint(session)
        try:
            self.sessions.save(session)
        except BaseException:
            self.sessions.invalidate(session.key)
            raise
        if not ctx.ephemeral:
            await self.runtime_event_publisher.session_turn_persisted(
                ctx.msg,
                ctx.session_key,
                turn_id=ctx.turn_id,
                attributes=ctx.attributes,
            )

    async def _prepare_outbound(self, ctx: TurnContext) -> None:
        ctx.delivery.record_stop_reason(
            ctx.stop_reason,
            failure_error_kind=ctx.failure_error_kind,
            failure_message=(
                ctx.final_content if ctx.failure_error_kind == "harness_unavailable" else None
            ),
        )
        if ctx.suppress_response:
            ctx.outbound = None
            return
        final_content = ctx.final_content if ctx.final_content is not None else ""
        if ctx.kind is TurnKind.USER and not final_content.strip():
            final_content = EMPTY_FINAL_RESPONSE_MESSAGE
            ctx.final_content = final_content
        if ctx.kind is TurnKind.SYSTEM:
            ctx.outbound = ctx.delivery.background_response(
                ctx.final_content,
                stop_reason=ctx.stop_reason,
                streamed=ctx.streamed_content,
                latency_ms=ctx.turn_latency_ms,
            )
            return
        ctx.outbound = self._assemble_outbound(
            ctx.delivery.delivery_message,
            final_content,
            ctx.stop_reason,
            ctx.streamed_content,
            log_content=ctx.require_session().policy.log_content,
            turn_latency_ms=ctx.turn_latency_ms,
        )
        if ctx.ephemeral and ctx.outbound is not None:
            ctx.outbound.metadata["_stop_reason"] = ctx.stop_reason

    def _sanitize_persisted_blocks(
        self,
        content: list[object],
    ) -> list[object]:
        """Strip volatile multimodal payloads before writing session history."""
        text_blocks = (
            cast(dict[object, object], block)
            for block in content
            if isinstance(block, dict)
        )
        text_blobs = "\n".join(
            cast(str, block.get("text", ""))
            for block in text_blocks
            if block.get("type") in ("text", "input_text", "output_text")
            and isinstance(block.get("text"), str)
        )
        filtered: list[object] = []
        for block in content:
            if not isinstance(block, dict):
                filtered.append(block)
                continue

            block_data = cast(dict[str, Any], block)
            image_url = cast(dict[str, Any], block_data.get("image_url", {}))
            if block_data.get("type") == "image_url" and str(
                image_url.get("url", "")
            ).startswith("data:image/"):
                internal_meta = cast(dict[str, Any], block_data.get("_meta") or {})
                path = cast(str, internal_meta.get("path", ""))
                if path and f"[image: {path}]" in text_blobs:
                    # The model-visible text already carries the reference;
                    # keep it instead of adding a duplicate placeholder.
                    continue
                filtered.append(
                    {"type": "text", "text": image_placeholder_text(path)}
                )
                continue

            filtered.append(block_data)

        return filtered

    @staticmethod
    def _validated_checkpoint_boundary(
        checkpoint: SessionSummaryCheckpoint | None,
        *,
        skip: int,
        message_count: int,
        session_key: str,
    ) -> int | None:
        """Return a checkpoint boundary only when it belongs to this turn."""
        if checkpoint is None:
            return None
        boundary = checkpoint.transcript_boundary
        if skip - 1 <= boundary <= message_count:
            return boundary
        logger.warning(
            "Ignoring invalid summary boundary {} outside [{}, {}] for {}",
            boundary,
            skip - 1,
            message_count,
            session_key,
        )
        return None

    def _save_turn(
        self,
        session: Session,
        messages: list[dict[str, Any]],
        skip: int,
        *,
        turn_latency_ms: int | None = None,
        summary_checkpoint: SessionSummaryCheckpoint | None = None,
        input_persisted_early: bool = False,
        run_id: str | None = None,
        trace_owner: TurnContext | None = None,
    ) -> bool:
        """Commit new-turn messages and report whether model-visible replay changed."""
        transcript_rewritten = summary_checkpoint is not None
        declared_tool_call_ids = {
            str(tc["id"])
            for m in session.messages
            if m.get("role") == "assistant"
            for tc_value in cast(Iterable[object], m.get("tool_calls") or [])
            if isinstance(tc_value, dict)
            for tc in (cast(dict[str, Any], tc_value),)
            if tc.get("id")
        }
        fulfilled_tool_call_ids = {
            str(m["tool_call_id"])
            for m in session.messages
            if m.get("role") == "tool" and m.get("tool_call_id")
        }
        last_assistant_idx: int | None = None
        saved_followup_ids: set[str] = set()
        checkpoint_boundary = self._validated_checkpoint_boundary(
            summary_checkpoint,
            skip=skip,
            message_count=len(messages),
            session_key=session.key,
        )

        # The trigger input may already be the session tail while still being
        # the first message after the replacement checkpoint.
        if summary_checkpoint is not None and checkpoint_boundary == skip - 1:
            insert_at = len(session.messages) - (1 if input_persisted_early else 0)
            session.commit_summary_checkpoint(
                summary_checkpoint.summary,
                insert_at=insert_at,
            )

        for message_index, message in enumerate(messages[skip:], start=skip):
            # Insert against the raw transcript index before filtering the
            # message so persistence cleanup cannot shift the H/Δ boundary.
            if summary_checkpoint is not None and checkpoint_boundary == message_index:
                session.commit_summary_checkpoint(summary_checkpoint.summary)

            entry = dict(message)
            # Provider reasoning never persists in the session file; it is handed to
            # the provider-record sidecar once the row has its committed event id.
            reasoning_payload = entry.pop(REASONING_REPLAY_KEY, None)
            followup_id_value = cast(object, entry.pop(PENDING_FOLLOWUP_ID_KEY, None))
            followup_ids = (
                [followup_id_value]
                if isinstance(followup_id_value, str)
                else [
                    followup_id
                    for followup_id in cast(list[object], followup_id_value)
                    if isinstance(followup_id, str)
                ]
                if isinstance(followup_id_value, list)
                else []
            )
            internal_meta = cast(object, entry.pop("_meta", None))
            runtime_context_meta = (
                cast(dict[str, Any], internal_meta).get(
                    RUNTIME_CONTEXT_MESSAGE_META
                )
                if isinstance(internal_meta, dict)
                else None
            )
            role, content = entry.get("role"), entry.get("content")
            if role == "assistant" and not content and not entry.get("tool_calls"):
                transcript_rewritten = True
                continue  # skip empty assistant messages — they poison session context
            if role == "tool":
                tool_call_id = entry.get("tool_call_id")
                tool_call_id_str = str(tool_call_id) if tool_call_id else ""
                if (
                    not tool_call_id_str
                    or tool_call_id_str not in declared_tool_call_ids
                    or tool_call_id_str in fulfilled_tool_call_ids
                ):
                    # Undeclared tool results corrupt future provider requests.
                    logger.warning(
                        "Dropping invalid tool result {} from session {} during persistence",
                        tool_call_id_str or "(missing id)",
                        session.key,
                    )
                    transcript_rewritten = True
                    continue
                fulfilled_tool_call_ids.add(tool_call_id_str)
                # Preserve model-visible text for replay; redact only inline images.
                if isinstance(content, list):
                    filtered = self._sanitize_persisted_blocks(
                        cast(list[object], content),
                    )
                    if not filtered:
                        # Preserve the tool_call/result pair after block filtering.
                        filtered = [
                            {"type": "text", "text": "[tool result omitted during persistence]"}
                        ]
                    entry["content"] = filtered
                    transcript_rewritten |= filtered != content
            elif role == "user":
                if isinstance(runtime_context_meta, dict):
                    marker = cast(dict[str, Any], runtime_context_meta)
                    detached = detach_runtime_context(content, marker)
                    if detached is not None:
                        content = detached[0]
                        entry["content"] = content
                        transcript_rewritten = True
                        if retained := merge_runtime_history_markers(marker):
                            entry[RUNTIME_CONTEXT_HISTORY_META] = retained
                if isinstance(content, list):
                    filtered = self._sanitize_persisted_blocks(
                        cast(list[object], content),
                    )
                    if not filtered and RUNTIME_CONTEXT_HISTORY_META not in entry:
                        transcript_rewritten = True
                        continue
                    entry["content"] = filtered
                    transcript_rewritten |= filtered != content
            entry.setdefault("timestamp", datetime.now().isoformat())
            # Attribution comes only from canonical admission, never provider fields.
            entry.pop("_run_id", None)
            if run_id:
                entry["_run_id"] = run_id
            session.messages.append(entry)
            self._capture_trace_row(trace_owner, entry)
            if role == "user":
                saved_followup_ids.update(followup_id for followup_id in followup_ids if followup_id)
            if role == "assistant":
                if isinstance(reasoning_payload, dict):
                    session.stash_provider_reasoning(
                        entry, cast(dict[str, Any], reasoning_payload),
                    )
                last_assistant_idx = len(session.messages) - 1
                declared_tool_call_ids.update(
                    str(tc["id"])
                    for tc_value in cast(
                        Iterable[object],
                        entry.get("tool_calls") or [],
                    )
                    if isinstance(tc_value, dict)
                    for tc in (cast(dict[str, Any], tc_value),)
                    if tc.get("id")
                )
        if summary_checkpoint is not None and checkpoint_boundary == len(messages):
            session.commit_summary_checkpoint(summary_checkpoint.summary)
        if turn_latency_ms is not None and last_assistant_idx is not None:
            session.messages[last_assistant_idx]["latency_ms"] = int(turn_latency_ms)
        if saved_followup_ids:
            acknowledge_pending_followups(session, saved_followup_ids)
        session.updated_at = datetime.now()
        return transcript_rewritten

    def _persist_subagent_followup(
        self, session: Session, msg: InboundMessage, *, run_id: str | None = None,
        trace_owner: TurnContext | None = None,
    ) -> bool:
        """Persist subagent follow-ups before prompt assembly so history stays durable.

        Returns True if a new entry was appended; False if the follow-up was
        deduped (same ``subagent_task_id`` already in session) or carries no
        content worth persisting.
        """
        if not msg.content:
            return False
        metadata_value = cast(object, msg.metadata)
        task_id = (
            msg.metadata.get("subagent_task_id")
            if isinstance(metadata_value, dict)
            else None
        )
        if task_id and any(
            m.get("injected_event") == "subagent_result" and m.get("subagent_task_id") == task_id
            for m in session.messages
        ):
            return False
        session.add_message(
            "assistant",
            msg.content,
            sender_id=msg.sender_id,
            injected_event="subagent_result",
            subagent_task_id=task_id,
            **({"_run_id": run_id} if run_id else {}),
        )
        self._capture_trace_row(trace_owner, session.messages[-1], is_input=True)
        return True

    def _set_runtime_checkpoint(self, session: Session, payload: dict[str, Any]) -> None:
        """Persist the latest in-flight turn state into session metadata."""
        session.metadata[self._RUNTIME_CHECKPOINT_KEY] = strip_checkpoint_reasoning_replay(payload)
        self.sessions.save_runtime_checkpoint(session)

    def _mark_pending_user_turn(self, session: Session) -> None:
        session.metadata[self._PENDING_USER_TURN_KEY] = True

    def _clear_pending_user_turn(self, session: Session) -> None:
        session.metadata.pop(self._PENDING_USER_TURN_KEY, None)

    def _clear_runtime_checkpoint(self, session: Session) -> None:
        if self._RUNTIME_CHECKPOINT_KEY in session.metadata:
            session.metadata.pop(self._RUNTIME_CHECKPOINT_KEY, None)

    async def process_direct(
        self,
        content: str,
        session_key: str = "cli:direct",
        channel: str = "cli",
        chat_id: str = "direct",
        sender_id: str = "user",
        media: list[str] | None = None,
        on_progress: Callable[..., Awaitable[None]] | None = None,
        on_stream: Callable[[str], Awaitable[None]] | None = None,
        on_stream_end: Callable[..., Awaitable[None]] | None = None,
        ephemeral: bool = False,
        _run_extra_hooks_for_ephemeral: bool = False,
        hooks: list[AgentHook] | None = None,
        hook_factories: list[AgentTurnHookFactory] | None = None,
        tools: ToolRegistry | None = None,
        persist_user_message: bool = True,
        runtime: LLMRuntime | None = None,
        on_runtime_admitted: Callable[[LLMRuntime], Awaitable[None]] | None = None,
        attributes: Mapping[str, Any] | None = None,
        *,
        source: TurnSource = TurnSource.DIRECT,
    ) -> OutboundMessage | None:
        """Process an external message directly and return the outbound payload."""
        result = await self._execute_direct(
            content, session_key=session_key, channel=channel, chat_id=chat_id,
            sender_id=sender_id, media=media, on_progress=on_progress,
            on_stream=on_stream, on_stream_end=on_stream_end, ephemeral=ephemeral,
            _run_extra_hooks_for_ephemeral=_run_extra_hooks_for_ephemeral,
            hooks=hooks, hook_factories=hook_factories, tools=tools,
            persist_user_message=persist_user_message, runtime=runtime,
            on_runtime_admitted=on_runtime_admitted, attributes=attributes,
            source=source,
        )
        return result.outbound

    async def process_direct_result(
        self, content: str, **kwargs: Unpack[DirectExecutionOptions],
    ) -> TurnResult:
        """Return canonical direct results without materializing omitted options."""
        return await self._execute_direct(content, **kwargs)

    async def _execute_direct(
        self,
        content: str,
        session_key: str = "cli:direct",
        channel: str = "cli",
        chat_id: str = "direct",
        sender_id: str = "user",
        media: list[str] | None = None,
        on_progress: Callable[..., Awaitable[None]] | None = None,
        on_stream: Callable[[str], Awaitable[None]] | None = None,
        on_stream_end: Callable[..., Awaitable[None]] | None = None,
        ephemeral: bool = False,
        _run_extra_hooks_for_ephemeral: bool = False,
        hooks: list[AgentHook] | None = None,
        hook_factories: list[AgentTurnHookFactory] | None = None,
        tools: ToolRegistry | None = None,
        persist_user_message: bool = True,
        runtime: LLMRuntime | None = None,
        on_runtime_admitted: Callable[[LLMRuntime], Awaitable[None]] | None = None,
        attributes: Mapping[str, Any] | None = None,
        *,
        source: TurnSource = TurnSource.DIRECT,
        trace_mode: TraceMode = TraceMode.NONE,
    ) -> TurnResult:
        """Execute a direct adapter request while preserving canonical results."""
        if channel == "system":
            raise ValueError("channel 'system' is reserved for internal messages")
        metadata: dict[str, Any] = {}
        if not persist_user_message:
            metadata[turn_continuation.SKIP_USER_PERSIST_META] = True
        msg = InboundMessage(
            channel=channel, sender_id=sender_id, chat_id=chat_id,
            content=content, media=media or [], metadata=metadata,
        )
        request = TurnRequest(content=content, session_key=session_key, source=source, trace_mode=trace_mode,
            route=DeliveryTarget(channel=channel, chat_id=chat_id), sender_id=sender_id,
            media=tuple(media or ()), metadata=metadata, hooks=tuple(hooks or ()),
            callbacks=TurnCallbacks(on_progress=on_progress, on_stream=on_stream, on_stream_end=on_stream_end))
        io = _AdmittedTurnIO()

        @asynccontextmanager
        async def admission_scope(_effective_key: str) -> AsyncGenerator[_AdmittedTurnIO, None]:
            yield io

        async def admission_ended(effective_key: str) -> None:
            try:
                # Delivery policies attach turn-local metadata to the admitted envelope.
                await self.runtime_event_publisher.run_status_changed(io.message or msg, effective_key, "idle")
            finally:
                self.runtime_event_publisher.clear_turn(effective_key)

        options = _TurnExecutionOptions(ephemeral=ephemeral, admission_scope=admission_scope,
            run_extra_hooks_for_ephemeral=_run_extra_hooks_for_ephemeral,
            hook_factories=tuple(hook_factories or ()), runtime=runtime,
            on_runtime_admitted=on_runtime_admitted, attributes=dict(attributes or {}),
            raise_errors=True, on_admission_end=admission_ended)
        result = await self.execute_turn(request, _tools=tools, _options=options)
        return result

    def _get_session_lock(self, session_key: str) -> asyncio.Lock:
        """Return the shared lock while allowing idle session entries to expire."""
        lock = self._session_locks.get(session_key)
        if lock is None:
            lock = asyncio.Lock()
            self._session_locks[session_key] = lock
        return lock
