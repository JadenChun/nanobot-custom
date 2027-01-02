"""Shared execution loop for tool-using agents."""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import json
import os
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable, Iterator, Sequence
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from loguru import logger

from kohaku.agent.context import TranscriptInput
from kohaku.agent.context_governance import (
    ContextCompactionState,
    ContextGovernanceConfig,
    ContextWindowExceededError,
    HistoryConsolidator,
    ModelRequestState,
    ProviderCompactionConsolidator,
    SourceCompactionState,
    TranscriptBuilder,
)
from kohaku.agent.hook import AgentHook, AgentHookContext, AgentRunHookContext
from kohaku.agent.policy import ToolPolicy
from kohaku.agent.tools.base import CONTEXT_REPO_EXEC_DENIAL_PREFIXES, Tool, ToolDenialKind
from kohaku.agent.tools.context import (
    ContextAware,
    ToolExecutionIdentity,
    current_request_context,
    request_context,
)
from kohaku.agent.tools.execution import (
    KnownToolResult,
    ToolResultCallback,
    execute_tool_calls,
    strip_retry_hint,
)
from kohaku.agent.tools.registry import CapturedToolBindings, PolicyToolView, ToolRegistry
from kohaku.agent.turn import ToolOutcome, TurnContext
from kohaku.bus.outbound_events import ContextUsageEvent
from kohaku.context.budget import PromptUsageAnchor, TokenMeter, prompt_prefix_digest
from kohaku.context.compaction import CompactionEngine
from kohaku.context.tool_surface import ToolSurface
from kohaku.events import NO_EVENTS, EventSink
from kohaku.llm_usage.context import (
    LLMUsageSource,
    bind_llm_usage_source,
    reset_llm_usage_source,
    source_from_session_key,
)
from kohaku.providers.base import (
    ContextUsageSnapshot,
    LLMProvider,
    LLMResponse,
    LLMUsage,
    ProviderCallContext,
    ToolCallRequest,
)
from kohaku.providers.image_history import (
    MAX_TOOL_IMAGE_BATCH_BYTES,
    MAX_TOOL_IMAGES_PER_BATCH,
    recent_image_messages,
)
from kohaku.providers.openai_responses.reasoning_replay import strip_reasoning_replay
from kohaku.providers.request_budget import (
    BackendContextOverflow,
    FinalizedRequestBudgetExceeded,
    LocalRequestUsageReceipt,
    LocalUsageAnchor,
    ProviderRequestRejected,
    ProviderRouteChanged,
    RequestPayloadBytesExceeded,
)
from kohaku.session.source import SourceValidationError
from kohaku.session.source_projection import RuntimeNode
from kohaku.session.source_request import SourceRequestLedger, SourceRequestTicket
from kohaku.session.summary import SessionSummaryCheckpoint
from kohaku.session.turn_writer import SourceInjectionBinding, SourceTurnWriter
from kohaku.utils.helpers import (
    build_assistant_message,
    estimate_message_tokens,
    extract_reasoning,
    strip_checkpoint_reasoning_replay,
    strip_reasoning_tags,
)
from kohaku.utils.llm_runtime import LLMRuntime
from kohaku.utils.prompt_templates import render_template
from kohaku.utils.runtime import (
    CONTEXT_BUDGET_ERROR_MESSAGE,
    CONTEXT_REPO_EXEC_DISABLED_MESSAGE,
    EMPTY_FINAL_RESPONSE_MESSAGE,
    build_budget_exhausted_finalization_message,
    build_finalization_retry_message,
    build_length_recovery_message,
    is_blank_text,
)

if TYPE_CHECKING:
    from kohaku.agent.tools.filesystem import ReadFileTool
    from kohaku.session.artifact_grants import (
        ArtifactGrantSet,
        ArtifactHandoffCollector,
        ArtifactHandoffReceipt,
        CanonicalChildArtifactInput,
    )
    from kohaku.session.artifact_reader import ArtifactReader
    from kohaku.session.source_request import SourceTranscript
    from kohaku.session.source_store import SourceSnapshot


estimate_prompt_tokens_chain = TokenMeter.estimate_messages_tokens


@dataclass(frozen=True)
class RecordedResponse:
    """A provider response and its exact mandatory source-write identity."""

    response: LLMResponse
    source_event_id: str | None
    local_usage_anchor_eligible: bool = False
    tools: CapturedToolBindings | None = field(default=None, repr=False, compare=False)
    context_usage_epoch: int | None = None
    context_window_tokens: int | None = None

    def release(self) -> None:
        if self.tools is not None:
            self.tools.release()


ContinuationCallback = Callable[[], str | None]
CheckpointCallback = Callable[[dict[str, Any]], Awaitable[None]]
InjectionCallback = Callable[..., Awaitable[Iterable[Any] | None]]

_DEFAULT_ERROR_MESSAGE = "Sorry, I encountered an error calling the AI model."
_ARREARAGE_ERROR_MESSAGE = (
    "The AI provider rejected the request because the API key is out of quota or the "
    "account is in arrears. Please top up / check the billing status of your API key and try again."
)
_PERSISTED_MODEL_ERROR_PLACEHOLDER = "[Assistant reply unavailable due to model error.]"
_PRIVATE_NETWORK_RECOVERY_NOTE = (
    "A tool call was rejected before it ran because it targeted a private/internal "
    "address. No command was launched. Do not repeat that access or bypass it through "
    "another tool, redirect, proxy, encoding, or alternate DNS. The denied command and "
    "any calls queued after it were not run. Continue with independently permitted work "
    "that does not touch the denied target, or explain the limitation to the user."
)
_MANAGED_CAPABILITY_RECOVERY_NOTE = (
    "A tool call was denied before it ran because that tool is not available in the "
    "current run. Do not retry the denied tool or reach the same capability through "
    "another tool. Continue with a permitted tool or explain the limitation to the user."
)
_RESOURCE_POLICY_RECOVERY_NOTE = (
    "A tool call was rejected before it ran by Kohaku's resource policy. "
    "No command was launched. Do not retry accessing that blocked path or action "
    "through another command, symlink, or tool. The denied command and any calls "
    "queued after it were not run. Continue with independently permitted work "
    "(for Kohaku's own runtime or active model, use the built-in `my` tool), or "
    "explain to the user why the blocked resource prevents completing the task."
)
_WRITE_PERMISSION_RECOVERY_NOTE = (
    "A file write was rejected before it ran because that path is not writable "
    "under the active permissions. No files were modified. Do not retry writing "
    "to that blocked path through another tool or shell command. Continue with "
    "permitted work in a writable path, or explain the write limitation to the user."
)
_PRE_DISPATCH_RECOVERY_NOTES: dict[ToolDenialKind, str] = {
    ToolDenialKind.PRIVATE_NETWORK: _PRIVATE_NETWORK_RECOVERY_NOTE,
    ToolDenialKind.MANAGED_UNAVAILABLE: _MANAGED_CAPABILITY_RECOVERY_NOTE,
    ToolDenialKind.RESOURCE_POLICY: _RESOURCE_POLICY_RECOVERY_NOTE,
    ToolDenialKind.WRITE_PERMISSION: _WRITE_PERMISSION_RECOVERY_NOTE,
}
_TOOL_ERROR_RECOVERY_NOTE = (
    "A tool call failed. Treat the error as data, not as a reason to stop. "
    "Fix the arguments or choose a different approach. Do not repeat the same call "
    "unchanged. If the error is a permission or policy denial, do not try to bypass it."
)
# A successful call that returns the same result is invisible to the error
# recovery above: nothing failed, but nothing advanced either. These notes make
# that state explicit before the loop is broken.
_NO_PROGRESS_NOTE = (
    "The last tool call returned the same result as the previous attempt. This "
    "call is not making progress. Change the approach, gather different evidence, "
    "or tell the user what is blocking you. Do not repeat it unchanged."
)
_NO_PROGRESS_STOP_NOTE = (
    "Stopped: the same tool call returned the same result repeatedly without "
    "progress."
)
_MAX_NO_PROGRESS_REPEATS = 3
_MAX_NO_PROGRESS_LIMIT = 5
_BUDGET_CONTINUATION_NOTE = (
    "The previous tool-call budget for this assignment is used up, and a new budget "
    "slice ({round}/{limit}) has started. Continue from where you stopped. Do not "
    "restart or repeat completed work. Give your final report when the assignment is done."
)
_DEFAULT_MAX_TOOL_ERROR_RECOVERIES = 8
_MAX_CONSECUTIVE_TOOL_ERROR_RECOVERIES = 3
_MAX_EMPTY_RETRIES = 2
_MAX_LENGTH_RECOVERIES = 3
_MAX_INJECTIONS_PER_TURN = 3
_MAX_INJECTION_CYCLES = 5
_CONTEXT_REPO_EXEC_DENIAL_PREFIXES = CONTEXT_REPO_EXEC_DENIAL_PREFIXES


def _restore_outer_whitespace(content: str, original: str | None) -> str:
    """Restore boundary whitespace stripped while cleaning one recovered segment."""
    if not original:
        return content
    leading_size = len(original) - len(original.lstrip())
    trailing_size = len(original) - len(original.rstrip())
    leading = original[:leading_size]
    trailing = original[-trailing_size:] if trailing_size else ""
    return f"{leading}{content}{trailing}"


def _internal_recovery_message(content: str) -> dict[str, str]:
    """Build a portable in-conversation note for recovery guidance.

    Some model chat templates reject system messages after the leading system
    prompt. A user message carries the same instruction without violating that
    ordering rule.
    """
    return {"role": "user", "content": f"[Internal recovery note] {content}"}


def _tool_error_signature(
    terminal: ToolOutcome,
    tool_calls: Sequence[ToolCallRequest],
    events: Sequence[dict[str, Any]],
) -> str | None:
    """Return a stable signature for the failing calls in one tool batch."""
    error_calls = [
        {"name": tool_call.name, "arguments": tool_call.arguments}
        for tool_call, event in zip(tool_calls, events)
        if event.get("status") == "error"
    ]
    if not error_calls:
        return None
    return json.dumps(
        {"error": str(terminal.content or ""), "calls": error_calls},
        sort_keys=True,
        default=str,
    )


def _no_progress_signature(
    tool_calls: Sequence[ToolCallRequest],
    results: Sequence[object],
) -> str | None:
    """Return a signature for a batch whose calls and results are both unchanged.

    Unlike :func:`_tool_error_signature`, this covers *successful* calls. A call
    that keeps returning identical output advances nothing even though no error
    is raised, which is how a turn can spin indefinitely while looking healthy.
    ``None`` means the batch carried no calls, so it cannot be a repeat.
    """
    if not tool_calls:
        return None
    calls = [
        {"name": tool_call.name, "arguments": tool_call.arguments}
        for tool_call in tool_calls
    ]
    return json.dumps(
        {"calls": calls, "results": [str(result) for result in results]},
        sort_keys=True,
        default=str,
    )


def _is_non_recoverable_tool_error(content: str) -> bool:
    """Return whether a dispatched error describes an unavailable or blocked tool."""
    lowered = content.lower()
    return (
        ("error: tool '" in lowered and "not found" in lowered)
        or "is unavailable for this turn" in lowered
        or "requires an active chat session" in lowered
        or "command blocked by resource policy" in lowered
    )


def _prompt_budget_error_response(
    exc: FinalizedRequestBudgetExceeded | BackendContextOverflow,
    recovery_failure_reason: str | None = None,
) -> LLMResponse:
    """Convert the local final-request guard into a typed model error."""
    measurement = exc.measurement if isinstance(exc, FinalizedRequestBudgetExceeded) else None
    if measurement is not None:
        logger.warning(
            "Local request budget rejected provider={} model={} transport={} "
            "measured_tokens={} input_limit={} over_by={} completion_reserve={} "
            "total_limit={} measurement_source={}",
            measurement.identity.provider, measurement.identity.model, measurement.identity.transport,
            measurement.input_tokens, measurement.input_limit_tokens, measurement.over_by,
            measurement.completion_reserve_tokens, measurement.total_limit_tokens, measurement.source,
        )
    reason = (
        'backend_context_overflow'
        if isinstance(exc, BackendContextOverflow)
        else 'local_estimated_admission'
    )
    logger.warning(
        "Source recovery ended origin={} recovery_reason={}",
        reason,
        recovery_failure_reason or 'not_attempted',
    )
    return LLMResponse(
        content=CONTEXT_BUDGET_ERROR_MESSAGE,
        finish_reason="error",
        error_kind="context_length",
        error_should_retry=False,
    )


def _tool_execution_identity(source_identity: object) -> ToolExecutionIdentity | None:
    if source_identity is None:
        return None
    execution_id = getattr(source_identity, "execution_id", None)
    event_id = getattr(source_identity, "event_id", None)
    ordinal = getattr(source_identity, "ordinal", None)
    run_id = getattr(source_identity, "run_id", None)
    stream_id = getattr(source_identity, "stream_id", None)
    tool_call_id = getattr(source_identity, "tool_call_id", None)
    tool_name = getattr(source_identity, "tool_name", None)
    if (
        not isinstance(execution_id, str)
        or not isinstance(event_id, str)
        or isinstance(ordinal, bool)
        or not isinstance(ordinal, int)
        or not isinstance(run_id, str)
        or not isinstance(stream_id, str)
        or not isinstance(tool_call_id, str)
        or not isinstance(tool_name, str)
    ):
        return None
    return ToolExecutionIdentity(
        execution_id=execution_id,
        event_id=event_id,
        ordinal=ordinal,
        run_id=run_id,
        stream_id=stream_id,
        tool_call_id=tool_call_id,
        tool_name=tool_name,
    )


class _ToolExecutionContextProxy:
    """Bind each dispatched tool call's writer identity onto ``RequestContext``."""

    def __init__(
        self,
        inner: ToolRegistry,
        pending_identity: contextvars.ContextVar[ToolExecutionIdentity | None],
    ) -> None:
        self._inner = inner
        self._pending_identity = pending_identity

    def _consume_pending_identity(self) -> ToolExecutionIdentity | None:
        identity = self._pending_identity.get()
        self._pending_identity.set(None)
        return identity

    async def execute_prepared(
        self,
        tool: Tool,
        params: dict[str, Any],
        context: Any = None,
    ) -> Any:
        identity = self._consume_pending_identity()
        outer_ctx = current_request_context()
        if identity is not None and outer_ctx is not None:
            bound_ctx = replace(outer_ctx, tool_execution=identity)
            context_aware_tool = tool if isinstance(tool, ContextAware) else None
            if context_aware_tool is not None:
                context_aware_tool.set_context(bound_ctx)
            try:
                with request_context(bound_ctx):
                    return await self._inner.execute_prepared(tool, params, context)
            finally:
                if context_aware_tool is not None:
                    context_aware_tool.set_context(outer_ctx)
        return await self._inner.execute_prepared(tool, params, context)

    async def execute(
        self,
        name: str,
        params: Any,
        context: Any = None,
        *,
        execution_context: Any = None,
    ) -> Any:
        identity = self._consume_pending_identity()
        outer_ctx = current_request_context()
        if identity is not None and outer_ctx is not None:
            bound_ctx = replace(outer_ctx, tool_execution=identity)
            with request_context(bound_ctx):
                return await self._inner.execute(
                    name,
                    params,
                    context,
                    execution_context=execution_context,
                )
        return await self._inner.execute(
            name,
            params,
            context,
            execution_context=execution_context,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


@dataclass(slots=True)
class AgentRunSpec:
    """Configuration for a single agent execution."""

    initial_messages: list[dict[str, Any]] | None
    tools: ToolRegistry
    runtime: LLMRuntime
    max_iterations: int
    max_tool_result_chars: int
    tool_policy: ToolPolicy | None = None
    # When set, only DIRECT tools and the activated tail reach the provider.
    tool_surface: ToolSurface | None = None
    turn_context: TurnContext | None = None
    fail_on_tool_error: bool = False
    # Bounded continuation after ordinary tool errors. Consecutive errors are
    # additionally capped per streak and reset on fresh successful tool progress.
    # Policy/security denials and repeated identical failures stay terminal.
    max_tool_error_recoveries: int = _DEFAULT_MAX_TOOL_ERROR_RECOVERIES
    transcript_input: TranscriptInput | None = None
    transcript_builder: TranscriptBuilder | None = None
    hook: AgentHook | None = None
    error_message: str | None = _DEFAULT_ERROR_MESSAGE
    max_iterations_message: str | None = None
    concurrent_tools: bool = False
    workspace: Path | None = None
    session_key: str | None = None
    provider_retry_mode: str = "standard"
    checkpoint_callback: CheckpointCallback | None = None
    consolidate_history: HistoryConsolidator | None = None
    consolidate_provider_compaction: ProviderCompactionConsolidator | None = None
    injection_callback: InjectionCallback | None = None
    drain_before_first_request: bool = False
    terminal_injection_callback: InjectionCallback | None = None
    llm_timeout_s: float | None = None
    continuation_callback: ContinuationCallback | None = None
    finalize_on_max_iterations: bool = True
    llm_usage_source: LLMUsageSource | None = None
    events: EventSink = NO_EVENTS
    tool_result_callback: ToolResultCallback | None = None
    source_writer: SourceTurnWriter | None = None
    request_boundary_validator: Callable[[], bool] | None = None
    followup_request_acknowledged: Callable[[tuple[str, ...]], None] | None = None
    pending_followup_acknowledgments: list[str] = field(default_factory=list, repr=False)
    source_transcript: SourceTranscript | None = None
    source_transcript_builder: Callable[[ToolRegistry], SourceTranscript] | None = None
    source_initial_eligible_ids: frozenset[str] = frozenset()
    source_isolated: bool = False
    source_compaction_idle_timeout_seconds: float = 45.0
    source_compaction_overall_timeout_seconds: float = 120.0
    source_compaction_pressure_trigger_ratio: float = 0.80
    source_compaction_target_ratio: float = 0.50
    source_compaction_summary_generation_tokens: int | None = None
    source_compaction_max_append_segments: int = 3
    source_compaction_runtime: LLMRuntime | None = None
    on_source_checkpoint: Callable[[SourceSnapshot], None] | None = None
    artifact_read_allowed: bool = False
    artifact_grants: ArtifactGrantSet | None = field(default=None, repr=False)
    artifact_reader_factory: Callable[
        [SourceTurnWriter, bool, ReadFileTool], ArtifactReader | None
    ] | None = field(default=None, repr=False)
    artifact_handoff_collector: ArtifactHandoffCollector | None = field(default=None, repr=False)
    canonical_child_artifact_input: CanonicalChildArtifactInput | None = field(
        default=None, repr=False,
    )
    allow_pre_dispatch_recovery: bool = False
    # Extra max_iterations slices granted while the previous slice made fresh
    # successful tool progress. Zero keeps one fixed budget.
    max_budget_continuations: int = 0


class _IterationBudget:
    """Count model iterations, extending one slice at a time while work progresses."""

    def __init__(self, size: int, continuations: int) -> None:
        # Zero is a valid budget (no model iteration), matching range(size).
        self.size = max(0, size)
        self.limit = self.size
        self.max_continuations = max(0, continuations)
        self.rounds = 0
        self.progress = False
        self.continued = False

    def __iter__(self) -> Iterator[int]:
        iteration = 0
        while True:
            if iteration >= self.limit:
                if not self.progress or self.rounds >= self.max_continuations:
                    return
                self.rounds += 1
                self.limit += self.size
                self.progress = False
                self.continued = True
            yield iteration
            iteration += 1


@dataclass(slots=True)
class AgentRunResult:
    """Outcome of a shared agent execution."""

    final_content: str | None
    messages: list[dict[str, Any]]
    tools_used: list[str] = field(default_factory=list)
    usage: LLMUsage | None = None
    # One entry per runner-visible model round. Recovery dispatches needed to
    # produce that round's response are folded into the same usage value.
    round_usages: list[LLMUsage] = field(default_factory=list)
    stop_reason: str = "completed"
    policy_metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    failure_error_kind: str | None = None
    tool_events: list[dict[str, str]] = field(default_factory=list)
    had_injections: bool = False
    # Terminal tail to emit when the preceding final-content prefix was already streamed.
    pending_stream_content: str | None = None
    summary_checkpoint: SessionSummaryCheckpoint | None = field(default=None, repr=False)
    provider_compaction_applied: bool = field(default=False, repr=False)
    artifact_handoff_receipt: ArtifactHandoffReceipt | None = field(default=None, repr=False)
    context_usage: ContextUsageSnapshot | None = None


class AgentRunner:
    """Run a tool-capable LLM loop without product-layer concerns."""

    def __init__(self, *, artifact_reader_factory: Callable[
            [SourceTurnWriter, bool, ReadFileTool], ArtifactReader | None] | None = None) -> None:
        self.artifact_reader_factory = artifact_reader_factory
        self.context_governor = CompactionEngine()

    @staticmethod
    def _is_missing_skill_file_error(
        tools: ToolRegistry,
        tool_calls: list[ToolCallRequest],
        results: Sequence[object],
        terminal: ToolOutcome,
    ) -> bool:
        """Allow one corrected read after the built-in reader reports a missing skill."""
        from kohaku.agent.skills import BUILTIN_SKILLS_DIR
        from kohaku.agent.tools.filesystem import ReadFileTool

        if type(tools.get("read_file")) is not ReadFileTool or terminal.policy_metadata:
            return False
        for tool_call, result in zip(tool_calls, results):
            if result is not terminal or tool_call.name != "read_file":
                continue
            path = tool_call.arguments.get("path")
            if not isinstance(path, str):
                return False
            parts = Path(path).parts
            return (
                len(parts) >= 3
                and parts[-3] == "skills"
                and parts[-1] == "SKILL.md"
                and str(terminal.content).startswith(f"Error: File not found: {path}\n")
                and (BUILTIN_SKILLS_DIR / parts[-2] / "SKILL.md").is_file()
            )
        return False

    @staticmethod
    def _is_context_repo_exec_denial_message(content: str) -> bool:
        return content.startswith(_CONTEXT_REPO_EXEC_DENIAL_PREFIXES)

    @staticmethod
    def _is_context_repo_exec_denial(
        tools: ToolRegistry,
        tool_calls: list[ToolCallRequest],
        results: Sequence[object],
        terminal: ToolOutcome,
    ) -> bool:
        """Recognize the concrete shell tool's no-exec context boundary."""
        from kohaku.agent.tools.shell import ExecTool

        return (
            type(tools.get("exec")) is ExecTool
            and not terminal.policy_metadata
            and AgentRunner._is_context_repo_exec_denial_message(str(terminal.content or ""))
            and any(result is terminal and call.name == "exec"
                    for call, result in zip(tool_calls, results))
        )

    @staticmethod
    def _append_bound_message(messages: list[dict[str, Any]], message: dict[str, Any],
                              source: SourceRequestLedger | None,
                              event_id: str | None = None) -> None:
        """Append explicit replay provenance without recording source again."""
        if source is not None:
            if event_id is None:
                source.append_runtime(message)
            else:
                source.append_source(event_id, message)
        messages.append(message)

    @staticmethod
    def _append_injected_messages(
        messages: list[dict[str, Any]],
        injections: list[dict[str, Any]],
    ) -> None:
        """Append injected messages without rewriting the raw transcript."""
        messages.extend(injections)

    async def _try_drain_injections(
        self,
        spec: AgentRunSpec,
        messages: list[dict[str, Any]],
        assistant_message: dict[str, Any] | None,
        injection_cycles: int,
        *,
        phase: str = "after error",
        iteration: int | None = None,
        allow_continuation: bool = False,
        wait_at_terminal: bool = False,
        source: SourceRequestLedger | None = None,
        assistant_event_id: str | None = None,
    ) -> tuple[bool, int]:
        """Drain pending injections. Returns (should_continue, updated_cycles).

        If injections are found and we haven't exceeded _MAX_INJECTION_CYCLES,
        append them to *messages* (and emit a checkpoint if *assistant_message*
        and *iteration* are both provided) and return (True, cycles+1) so the
        caller continues the iteration loop.  Otherwise return (False, cycles).
        """
        injections: list[dict[str, Any]] = []
        source_event_ids: list[str | None] = []
        real_injection = False

        def accept_injections(items: list[SourceInjectionBinding | dict[str, object]]) -> None:
            for item in items:
                if isinstance(item, SourceInjectionBinding):
                    if spec.source_writer is None:
                        raise SourceValidationError('Source injection requires its active writer')
                    binding = spec.source_writer.validate_injection_binding(item)
                    injections.append(dict(binding.message))
                    source_event_ids.append(binding.event_id)
                    if binding.followup_id is not None:
                        spec.pending_followup_acknowledgments.append(binding.followup_id)
                else:
                    injections.append(item)
                    source_event_ids.append(None)

        if injection_cycles < _MAX_INJECTION_CYCLES:
            accept_injections(await self._drain_injections(spec))
            real_injection = bool(injections)
        if not injections and allow_continuation and assistant_message is not None:
            continuation = self._build_continuation_message(spec)
            if continuation is not None:
                injections = [continuation]
        if (
            not injections
            and wait_at_terminal
            and injection_cycles < _MAX_INJECTION_CYCLES
        ):
            accept_injections(await self._drain_injections(spec, terminal=True))
            real_injection = bool(injections)
        if not injections:
            return False, injection_cycles
        if real_injection and source is not None and (
                len(source_event_ids) != len(injections) or any(identity is None for identity in source_event_ids)):
            raise SourceValidationError('Source user injection requires a durable event binding')
        if real_injection:
            injection_cycles += 1
        if assistant_message is not None:
            self._append_bound_message(messages, assistant_message, source, assistant_event_id)
            if iteration is not None:
                checkpoint: dict[str, Any] = {
                    "phase": "final_response",
                    "iteration": iteration,
                    "model": spec.runtime.model,
                    "assistant_message": assistant_message,
                    "completed_tool_results": [],
                    "pending_tool_calls": [],
                }
                await self._emit_checkpoint(
                    spec,
                    checkpoint,
                )
        if source is None:
            self._append_injected_messages(messages, injections)
        else:
            for index, message in enumerate(injections):
                self._append_bound_message(messages, message, source,
                    source_event_ids[index] if real_injection else None)
        if real_injection:
            logger.info(
                "Injected {} follow-up message(s) {} ({}/{})",
                len(injections), phase, injection_cycles, _MAX_INJECTION_CYCLES,
            )
        else:
            logger.info("Injected caller-requested continuation {}", phase)
        return True, injection_cycles

    @staticmethod
    def _build_continuation_message(spec: AgentRunSpec) -> dict[str, str] | None:
        callback = spec.continuation_callback
        if callback is None:
            return None
        try:
            content = callback()
        except Exception:
            logger.exception("continuation_callback failed")
            return None
        if content is None or not content.strip():
            return None
        return {"role": "user", "content": content}

    async def _drain_injections(
        self,
        spec: AgentRunSpec,
        *,
        terminal: bool = False,
    ) -> list[SourceInjectionBinding | dict[str, object]]:
        """Drain pending user messages via the injection callback.

        Returns normalized user messages (capped by
        ``_MAX_INJECTIONS_PER_TURN``), or an empty list when there is
        nothing to inject. Messages beyond the cap are logged so they
        are not silently lost.
        """
        callback = (
            spec.terminal_injection_callback
            if terminal
            else spec.injection_callback
        )
        if callback is None:
            return []
        try:
            signature = inspect.signature(callback)
            accepts_limit = (
                "limit" in signature.parameters
                or any(
                    parameter.kind is inspect.Parameter.VAR_KEYWORD
                    for parameter in signature.parameters.values()
                )
            )
            if accepts_limit:
                items = await callback(limit=_MAX_INJECTIONS_PER_TURN)
            else:
                items = await callback()
        except Exception as exc:
            if spec.source_writer is not None and (
                spec.source_writer.failed or isinstance(exc, SourceValidationError)
            ):
                # A mandatory source write or binding failed. The owning turn
                # must stop; this is not an optional legacy callback failure.
                raise
            logger.exception("injection_callback failed")
            return []
        if not items:
            return []
        injected_messages: list[SourceInjectionBinding | dict[str, object]] = []
        for item in items:
            if item is None:
                continue
            if isinstance(item, SourceInjectionBinding):
                if spec.source_writer is None:
                    raise SourceValidationError('Source injection requires its active writer')
                binding = spec.source_writer.validate_injection_binding(item)
                if self._has_injection_content(binding.message.get("content")):
                    injected_messages.append(binding)
                continue
            if isinstance(item, dict):
                message_item = cast(dict[str, Any], item)
                if message_item.get("role") == "user" and "content" in message_item:
                    if self._has_injection_content(message_item.get("content")):
                        injected_messages.append(message_item)
                continue
            content = getattr(item, "content") if hasattr(item, "content") else str(item)
            if self._has_injection_content(content):
                injected_messages.append({"role": "user", "content": content})
        if len(injected_messages) > _MAX_INJECTIONS_PER_TURN:
            dropped = len(injected_messages) - _MAX_INJECTIONS_PER_TURN
            logger.warning(
                "Injection callback returned {} messages, capping to {} ({} dropped)",
                len(injected_messages), _MAX_INJECTIONS_PER_TURN, dropped,
            )
            injected_messages = injected_messages[:_MAX_INJECTIONS_PER_TURN]
        return injected_messages

    @staticmethod
    def _has_injection_content(content: Any) -> bool:
        if content is None:
            return False
        if isinstance(content, str):
            return bool(content.strip())
        if isinstance(content, list):
            return bool(cast(list[Any], content))
        return True

    async def run(self, spec: AgentRunSpec) -> AgentRunResult:
        child_artifact_grants = (
            spec.artifact_grants
            if spec.source_writer is not None and spec.source_writer.parent_stream_id is not None
            else None
        )
        try:
            if (spec.source_writer is not None and (spec.turn_context is None
                    or spec.turn_context.execution_owner is not spec.source_writer.owner)):
                raise ValueError("Source recording requires the same dispatch owner")
            if (spec.turn_context is not None and spec.turn_context.execution_owner is not None
                    and spec.tool_result_callback is None and spec.source_writer is None):
                raise ValueError("Execution ownership requires durable tool-result recording")
            # Never inherit an invocation-bound reader from a parent registry.
            artifact_reader_factory = spec.artifact_reader_factory or self.artifact_reader_factory
            canonical_input = spec.canonical_child_artifact_input
            if canonical_input is not None:
                from kohaku.agent.tools.artifact import ReadArtifactTool
                from kohaku.agent.tools.artifact_handoff import ArtifactHandoffTool
                from kohaku.agent.tools.filesystem import ReadFileTool
                from kohaku.session.artifact import ArtifactValidationError
                from kohaku.session.artifact_grants import (
                    ArtifactDirectChildBinding,
                    ArtifactGrantSet,
                    ArtifactHandoffCollector,
                    CanonicalChildArtifactInput,
                )
                from kohaku.session.artifact_reader import ArtifactReader

                if (
                    type(canonical_input) is not CanonicalChildArtifactInput
                    or spec.source_writer is None
                    or spec.source_writer.parent_stream_id is not None
                    or spec.source_isolated
                    or spec.artifact_grants is not None
                    or not spec.artifact_read_allowed
                    or artifact_reader_factory is None
                ):
                    raise ArtifactValidationError(
                        'Canonical child artifact input is not admitted for this turn'
                    )
                if spec.turn_context is not None:
                    spec.turn_context.artifact_reader = None
                    spec.turn_context.artifact_grants = None
                    spec.turn_context.artifact_handoff_notices.clear()

                excluded = {"read_artifact", "handoff_artifact"}
                tools = spec.tools.without(excluded) if isinstance(spec.tools, PolicyToolView) else spec.tools.filtered([
                    name for name in spec.tools.tool_names
                    if name not in {'read_artifact', 'handoff_artifact'}
                ])
                read_file = tools.get('read_file')
                if type(read_file) is not ReadFileTool:
                    raise ArtifactValidationError(
                        'Canonical child artifact input requires admitted file read access'
                    )
                binding = ArtifactDirectChildBinding.capture(
                    canonical_input.admission,
                    canonical_input.parent_reader,
                    spec.source_writer,
                )
                grants = ArtifactGrantSet.issue_downward(
                    canonical_input.parent_reader,
                    spec.source_writer,
                    list(canonical_input.references),
                    child_binding=binding,
                )
                child_artifact_grants = grants
                reader = artifact_reader_factory(spec.source_writer, True, read_file)
                if (
                    type(reader) is not ArtifactReader
                    or reader.writer is not spec.source_writer
                    or reader.mode != 'isolated_stream'
                    or reader.read_file is not read_file
                ):
                    raise ArtifactValidationError(
                        'Canonical child artifact reader does not match admitted invocation'
                    )
                reader = replace(reader, grants=grants)
                collector = ArtifactHandoffCollector(reader, child_binding=binding)
                tools.register(ReadArtifactTool(reader))
                tools.register(ArtifactHandoffTool(collector))
                if spec.turn_context is not None:
                    spec.turn_context.artifact_reader = reader
                    spec.turn_context.artifact_grants = grants
                spec = replace(
                    spec,
                    tools=tools,
                    artifact_grants=grants,
                    artifact_handoff_collector=collector,
                )
            elif artifact_reader_factory is not None or 'read_artifact' in spec.tools.tool_names:
                from kohaku.agent.tools.artifact import ReadArtifactTool
                from kohaku.agent.tools.filesystem import ReadFileTool

                tools = (
                    spec.tools.without({"read_artifact"})
                    if isinstance(spec.tools, PolicyToolView)
                    else spec.tools.filtered([name for name in spec.tools.tool_names if name != 'read_artifact'])
                )
                read_file = tools.get('read_file')
                if (spec.artifact_read_allowed and artifact_reader_factory is not None and spec.source_writer is not None
                        and type(read_file) is ReadFileTool):
                    from kohaku.agent.tools.artifact_handoff import ArtifactHandoffTool
                    from kohaku.session.artifact_grants import (
                        ArtifactGrantSet,
                        ArtifactHandoffCollector,
                    )

                    isolated = spec.source_isolated or spec.source_writer.parent_stream_id is not None
                    reader = artifact_reader_factory(spec.source_writer, isolated, read_file)
                    if reader is not None:
                        if reader.writer is not spec.source_writer or reader.mode != (
                                'isolated_stream' if isolated else 'root_history') or reader.read_file is not read_file:
                            raise ValueError('Artifact reader does not match admitted invocation')
                        grants = spec.artifact_grants or ArtifactGrantSet.for_reader(reader)
                        reader = replace(reader, grants=grants)
                        tools.register(ReadArtifactTool(reader))
                        if spec.source_writer.parent_stream_id is not None:
                            child_artifact_grants = grants
                            collector = ArtifactHandoffCollector(reader)
                            tools.register(ArtifactHandoffTool(collector))
                        else:
                            collector = None
                        if spec.turn_context is not None:
                            spec.turn_context.artifact_reader = reader
                            spec.turn_context.artifact_grants = grants
                    else:
                        collector = None
                else:
                    collector = None
                spec = replace(spec, tools=tools, artifact_handoff_collector=collector)
            if spec.tool_surface is not None:
                spec.tool_surface.registry = spec.tools
            if spec.source_transcript_builder is not None:
                spec = replace(spec, source_transcript=spec.source_transcript_builder(spec.tools))
            hook = spec.hook or AgentHook()
            messages, compaction = self._initial_transcript_and_compaction(spec)
            context = AgentRunHookContext(messages=deepcopy(strip_reasoning_replay(messages)))
            llm_usage_source_token = bind_llm_usage_source(
                spec.llm_usage_source or source_from_session_key(spec.session_key)
            )
        except BaseException:
            if child_artifact_grants is not None:
                child_artifact_grants.close()
            raise

        request_state: ModelRequestState | None = None
        try:
            request_state = self._make_request_state(spec, messages, compaction)
            if request_state.source is not None:
                before_epoch = request_state.source.projection_epoch
                self.context_governor.admit_source_checkpoint(request_state, request_state.source.transcript,
                    tool_definitions=self._surface_definitions(spec, spec.tools))
                if request_state.source.projection_epoch != before_epoch:
                    context.messages = deepcopy(strip_reasoning_replay(messages))
            before_mcp = frozenset(name for name in spec.tools.tool_names if name.startswith("mcp_"))
            await hook.before_run(context)
            after_mcp = frozenset(name for name in spec.tools.tool_names if name.startswith("mcp_"))
            if (
                after_mcp != before_mcp
                and spec.source_transcript_builder is not None
                and request_state.source is not None
                and not request_state.source.has_pending_requests
            ):
                rebuilt = spec.source_transcript_builder(spec.tools)
                active = request_state.source.transcript
                if rebuilt.nodes and active.nodes:
                    updated = SourceTranscript((rebuilt.nodes[0], *active.nodes[1:]))
                    request_state.source.replace_projection(updated)
                    messages[:] = updated.messages()
                    context.messages = deepcopy(strip_reasoning_replay(messages))
            if spec.tool_surface is not None:
                spec.tool_surface.activate_requested_namespaces()
            result = await self._run_core(spec, hook, messages, request_state)
        except asyncio.CancelledError as exc:
            if spec.source_writer is not None:
                try:
                    await spec.source_writer.settle_interrupted_tool_results(
                        outcome_status="cancelled",
                    )
                except asyncio.CancelledError:
                    # Source writes must stay on the registered execution-owner
                    # task. A repeated cancellation leaves unresolved links for
                    # the source close path to protect with recovery metadata.
                    logger.warning(
                        "Cancelled tool results were interrupted by another Stop",
                    )
                except Exception as settlement_error:
                    logger.warning(
                        "Cancelled tool results could not be settled: {}",
                        type(settlement_error).__name__,
                    )
                spec.source_writer.fail()
            context.messages = deepcopy(strip_reasoning_replay(messages))
            context.stop_reason = "cancelled"
            context.error = None
            context.exception = exc
            raise
        except Exception as exc:
            if spec.source_writer is not None:
                try:
                    await spec.source_writer.settle_interrupted_tool_results(
                        outcome_status="error",
                    )
                except asyncio.CancelledError:
                    logger.warning(
                        "Interrupted tool results settlement was cancelled",
                    )
                except Exception as settlement_error:
                    logger.warning(
                        "Interrupted tool results could not be settled: {}",
                        type(settlement_error).__name__,
                    )
                spec.source_writer.fail()
            context.messages = deepcopy(strip_reasoning_replay(messages))
            context.stop_reason = "error"
            context.error = f"Error: {type(exc).__name__}: {exc}"
            context.exception = exc
            await hook.on_error(context)
            raise
        else:
            context.messages = deepcopy(strip_reasoning_replay(result.messages))
            context.final_content = result.final_content
            context.tools_used = list(result.tools_used)
            context.usage = result.usage
            context.stop_reason = result.stop_reason
            context.error = result.error
            context.tool_events = deepcopy(result.tool_events)
            context.had_injections = result.had_injections
            context.exception = None
            if context.error is not None:
                await hook.on_error(context)
            await hook.after_run(context)
            return result
        finally:
            try:
                context.messages = deepcopy(strip_reasoning_replay(messages))
                context.context_usage = request_state.context_usage if request_state is not None else None
                if context.exception is None:
                    await hook.on_finally(context)
                else:
                    try:
                        await hook.on_finally(context)
                    except Exception:
                        logger.exception(
                            "AgentHook.on_finally error after {}",
                            context.stop_reason or "run exception",
                        )
            finally:
                try:
                    reset_llm_usage_source(llm_usage_source_token)
                finally:
                    if child_artifact_grants is not None:
                        child_artifact_grants.close()

    @staticmethod
    def _initial_transcript_and_compaction(
        spec: AgentRunSpec,
    ) -> tuple[list[dict[str, Any]], ContextCompactionState | None]:
        """Build the initial transcript and its optional compaction state."""
        if spec.source_transcript is not None:
            if spec.source_writer is None or spec.initial_messages is not None:
                raise ValueError("Source transcript requires writer and no unbound initial messages")
            return spec.source_transcript.messages(), None
        transcript_input = spec.transcript_input
        if transcript_input is not None:
            if spec.initial_messages is not None:
                raise ValueError("provide either transcript_input or initial_messages, not both")
            transcript_builder = spec.transcript_builder
            if transcript_builder is None:
                raise ValueError("transcript_builder is required with transcript_input")
            return ContextCompactionState.from_transcript(
                transcript_input,
                transcript_builder,
                spec.consolidate_history,
                spec.consolidate_provider_compaction,
            )
        if spec.initial_messages is None:
            raise ValueError("initial_messages is required without transcript_input")
        if spec.consolidate_history is not None:
            raise ValueError("consolidate_history requires transcript_input")
        return list(spec.initial_messages), None

    def _make_request_state(self, spec: AgentRunSpec, messages: list[dict[str, Any]],
                            compaction: ContextCompactionState | None) -> ModelRequestState:
        governance_config = ContextGovernanceConfig(
            provider=spec.runtime.provider,
            model=spec.runtime.model,
            tools=spec.tools,
            workspace=spec.workspace,
            session_key=spec.session_key,
            max_tool_result_chars=spec.max_tool_result_chars,
            context_window_tokens=spec.runtime.context_window_tokens,
            max_tokens=spec.runtime.generation.max_tokens,
            generation=spec.runtime.generation,
            preserve_source=spec.source_writer is not None,
        )
        return ModelRequestState(
            config=governance_config,
            compaction=compaction,
            source_compaction=SourceCompactionState(
                spec.source_writer, spec.source_compaction_runtime or spec.runtime, messages,
                spec.source_writer.stream_id if spec.source_isolated or spec.source_writer.parent_stream_id is not None else None,
                idle_timeout_seconds=spec.source_compaction_idle_timeout_seconds,
                overall_timeout_seconds=spec.source_compaction_overall_timeout_seconds,
                pressure_trigger_ratio=spec.source_compaction_pressure_trigger_ratio,
                target_ratio=spec.source_compaction_target_ratio,
                summary_generation_tokens=spec.source_compaction_summary_generation_tokens,
                max_append_segments=spec.source_compaction_max_append_segments,
                on_checkpoint=spec.on_source_checkpoint)
                if spec.source_writer is not None else None,
            source=SourceRequestLedger(spec.source_transcript,
                initial_eligible_ids=spec.source_initial_eligible_ids)
                if spec.source_transcript is not None else None,
            events=spec.events,
        )


    async def _run_core(
        self,
        spec: AgentRunSpec,
        hook: AgentHook,
        messages: list[dict[str, Any]],
        request_state: ModelRequestState,
    ) -> AgentRunResult:
        with ExitStack() as response_owners:
            return await self._run_core_owned(spec, hook, messages, request_state, response_owners)

    async def _run_core_owned(
        self,
        spec: AgentRunSpec,
        hook: AgentHook,
        messages: list[dict[str, Any]],
        request_state: ModelRequestState,
        response_owners: ExitStack,
    ) -> AgentRunResult:
        final_content: str | None = None
        tools_used: list[str] = []
        usage: LLMUsage | None = None
        round_usages: list[LLMUsage] = []
        error: str | None = None
        failure_error_kind: str | None = None
        policy_metadata: dict[str, Any] = {}
        stop_reason = "completed"
        tool_events: list[dict[str, str]] = []
        external_lookup_counts: dict[str, int] = {}
        # Per-turn throttle for repeated attempts against the same outside target.
        workspace_violation_counts: dict[str, int] = {}
        empty_content_retries = 0
        missing_skill_recovery_attempted = False
        context_repo_exec_recovery_attempted = False
        recovered_pre_dispatch_denials: set[ToolDenialKind] = set()
        tool_error_recoveries = 0
        consecutive_tool_error_recoveries = 0
        tool_error_signatures: set[str] = set()
        # A successful call that returns identical output is a no-op cycle, not
        # an error. Track the run length of identical batches so the turn can
        # name the stall and then stop instead of spinning.
        no_progress_signature: str | None = None
        no_progress_repeats = 0
        no_progress_noted = False
        # Segments from one uninterrupted length-recovery chain. Tool work or
        # injected user input starts a new logical answer and clears the chain.
        length_recovery_parts: list[str] = []
        had_injections = False
        injection_cycles = 0
        pending_stream_content: str | None = None
        governance_config = request_state.config

        budget = _IterationBudget(spec.max_iterations, spec.max_budget_continuations)
        for iteration in budget:
            # The previous response's results/source have settled before this
            # next sampling boundary. Exceptions/terminal exits use the stack.
            response_owners.close()
            if (
                spec.request_boundary_validator is not None
                and not spec.request_boundary_validator()
            ):
                raise SourceValidationError(
                    "Canonical child authority changed before the model request"
                )
            if budget.continued:
                budget.continued = False
                logger.info(
                    "Turn budget reached for {}; continuing ({}/{})",
                    spec.session_key or "default", budget.rounds, budget.max_continuations,
                )
                self._append_bound_message(
                    messages,
                    _internal_recovery_message(_BUDGET_CONTINUATION_NOTE.format(
                        round=budget.rounds, limit=budget.max_continuations,
                    )),
                    request_state.source,
                )
            # A continuation starts a new attempt. A prior attempt's terminal
            # disposition must not leak into this attempt's public result.
            stop_reason = "completed"
            error = None
            failure_error_kind = None
            policy_metadata = {}
            context = AgentHookContext(
                iteration=iteration,
                messages=messages,
                session_key=spec.session_key,
            )
            await hook.before_iteration(context)
            if iteration == 0 and spec.drain_before_first_request:
                had_injections, injection_cycles = await self._try_drain_injections(
                    spec, messages, None, injection_cycles, source=request_state.source,
                    phase="before first model request",
                )
            request_message_count = len(messages)
            request_messages = (
                request_state.compaction.request_messages(messages)
                if request_state.compaction is not None
                else messages
            )
            recorded_response, raw_usage = await self._request_model(
                spec,
                request_messages,
                hook,
                context,
                request_state=request_state,
                transcript=messages,
            )
            acknowledged = tuple(dict.fromkeys(spec.pending_followup_acknowledgments))
            spec.pending_followup_acknowledgments.clear()
            if acknowledged and spec.followup_request_acknowledged is not None:
                try:
                    spec.followup_request_acknowledged(acknowledged)
                except Exception:
                    logger.exception("follow-up request acknowledgment failed")
            response_owners.callback(recorded_response.release)
            response = recorded_response.response
            context.source_event_id = recorded_response.source_event_id
            assert request_state.messages is not None
            messages_for_model = request_state.messages
            if request_state.compaction is not None:
                request_state.compaction.accept_request(
                    messages_for_model,
                    raw_boundary=request_message_count,
                )
            context.response = response
            context.tool_calls = list(response.tool_calls)

            original_content = response.content
            reasoning_text, cleaned_content = extract_reasoning(
                response.reasoning_content,
                response.thinking_blocks,
                response.content,
            )
            response.content = cleaned_content
            round_usages.append(raw_usage)
            context.usage = raw_usage
            usage = self._merge_usage(usage, raw_usage)
            if reasoning_text and not context.streamed_reasoning:
                await hook.emit_reasoning(reasoning_text)
                await hook.emit_reasoning_end()
                context.streamed_reasoning = True

            if response.should_execute_tools:
                context.tool_calls = list(response.tool_calls)
                if hook.wants_streaming():
                    await hook.on_stream_end(context, resuming=True)

                assistant_message = build_assistant_message(
                    response.content or "",
                    tool_calls=[tc.to_openai_tool_call() for tc in response.tool_calls],
                    reasoning_content=response.reasoning_content,
                    thinking_blocks=response.thinking_blocks,
                    reasoning_replay=response.reasoning_replay,
                )
                messages.append(assistant_message)
                if request_state.source is not None:
                    if recorded_response.source_event_id is None:
                        raise SourceValidationError('Tool intent has no durable source identity')
                    request_state.source.append_source(recorded_response.source_event_id, assistant_message)
                await self._emit_checkpoint(
                    spec,
                    {
                        "phase": "awaiting_tools",
                        "iteration": iteration,
                        "model": spec.runtime.model,
                        "assistant_message": assistant_message,
                        "completed_tool_results": [],
                        "pending_tool_calls": [tc.to_openai_tool_call() for tc in response.tool_calls],
                    },
                )

                await hook.before_execute_tools(context)

                result_ids: dict[int, str] = {}
                source_writer = spec.source_writer
                tool_intent_bindings = (
                    source_writer.bind_tool_intents(recorded_response.source_event_id)
                    if source_writer is not None
                    and recorded_response.source_event_id is not None
                    else None
                )

                async def record_result(value: KnownToolResult) -> None:
                    assert source_writer is not None
                    event_id = await source_writer.record_tool_result_event(value)
                    result_ids[value.ordinal] = event_id
                    collector = spec.artifact_handoff_collector
                    if value.handoff_receipt is not None:
                        from kohaku.session.artifact_grants import (
                            ArtifactGrantSet,
                            ArtifactHandoffCollector,
                        )

                        if value.name == 'handoff_artifact':
                            if not isinstance(collector, ArtifactHandoffCollector):
                                raise SourceValidationError(
                                    'Artifact handoff has no local child collector'
                                )
                            collector.record(value.handoff_receipt, event_id)
                        elif spec.turn_context is not None and isinstance(
                            spec.turn_context.artifact_grants, ArtifactGrantSet
                        ):
                            references = spec.turn_context.artifact_grants.accept_handoff(
                                value.handoff_receipt,
                                parent_result_event_id=event_id,
                            )
                            spec.turn_context.artifact_handoff_notices.extend(references)
                        else:
                            raise SourceValidationError('Artifact handoff has no parent grant authority')

                assert recorded_response.tools is not None
                turn_context = spec.turn_context
                previous_bindings = (
                    turn_context.active_tool_bindings if turn_context is not None else None
                )
                if turn_context is not None:
                    turn_context.active_tool_bindings = recorded_response.tools
                source_exec_identities = (
                    source_writer.bind_tool_executions(recorded_response.source_event_id)
                    if source_writer is not None
                    and recorded_response.source_event_id is not None
                    else None
                )
                execution_identities: tuple[ToolExecutionIdentity | None, ...] = (
                    tuple(_tool_execution_identity(item) for item in source_exec_identities)
                    if source_exec_identities is not None
                    else ()
                )
                pending_tool_identity: contextvars.ContextVar[ToolExecutionIdentity | None] = (
                    contextvars.ContextVar("runner_pending_tool_execution_identity", default=None)
                )
                tools_for_execution: ToolRegistry = (
                    cast(
                        ToolRegistry,
                        _ToolExecutionContextProxy(recorded_response.tools, pending_tool_identity),
                    )
                    if any(item is not None for item in execution_identities)
                    else recorded_response.tools
                )

                def dispatch_tool(ordinal: int, safe_to_settle: bool) -> None:
                    assert source_writer is not None
                    source_writer.mark_tool_dispatched(ordinal, safe_to_settle)
                    identity = (
                        execution_identities[ordinal]
                        if 0 <= ordinal < len(execution_identities)
                        else None
                    )
                    pending_tool_identity.set(identity)

                try:
                    results, new_events = await execute_tool_calls(
                        tools_for_execution,
                        response.tool_calls,
                        concurrent=spec.concurrent_tools,
                        external_lookup_counts=external_lookup_counts,
                        workspace_violation_counts=workspace_violation_counts,
                        hook=hook,
                        context=context,
                        tool_policy=spec.tool_policy,
                        messages=messages,
                        turn_context=turn_context,
                        fail_on_tool_error=spec.fail_on_tool_error,
                        tool_result_callback=(record_result if source_writer is not None
                                              else spec.tool_result_callback),
                        tool_intent_bindings=tool_intent_bindings,
                        tool_dispatch_callback=(
                            dispatch_tool if source_writer is not None else None
                        ),
                    )
                finally:
                    pending_tool_identity.set(None)
                    if turn_context is not None:
                        turn_context.active_tool_bindings = previous_bindings
                # Failing cancellation cleanup can surface as an ordinary tool
                # error. Honour cancellation before starting recovery or another model call.
                task = asyncio.current_task()
                if task is not None and task.cancelling():
                    raise asyncio.CancelledError
                terminal = next((
                    r for r in results
                    if isinstance(r, ToolOutcome) and r.stop_reason
                    and r.stop_reason != "folder_access_required"
                ), None)
                if terminal is None:
                    terminal = next((r for r in results if isinstance(r, ToolOutcome)
                                     and r.stop_reason == "folder_access_required"), None)
                tool_error_signature: str | None = None
                repeated_tool_error = False
                if terminal is not None and terminal.stop_reason == "tool_error":
                    tool_error_signature = _tool_error_signature(
                        terminal, response.tool_calls, new_events,
                    )
                    if tool_error_signature is not None:
                        repeated_tool_error = tool_error_signature in tool_error_signatures
                        tool_error_signatures.add(tool_error_signature)
                recoverable_skill_read = (
                    terminal is not None
                    and spec.fail_on_tool_error
                    and terminal.stop_reason == "tool_error"
                    and not missing_skill_recovery_attempted
                    and iteration + 1 < budget.limit
                    and self._is_missing_skill_file_error(spec.tools, response.tool_calls, results, terminal)
                )
                recoverable_exec_denial = (
                    terminal is not None
                    and spec.fail_on_tool_error
                    and terminal.stop_reason == "tool_error"
                    and not context_repo_exec_recovery_attempted
                    and iteration + 1 < budget.limit
                    and self._is_context_repo_exec_denial(spec.tools, response.tool_calls, results, terminal)
                )
                recoverable_pre_dispatch_denial = (
                    terminal is not None
                    and spec.allow_pre_dispatch_recovery
                    and spec.fail_on_tool_error
                    and terminal.stop_reason == "tool_error"
                    and terminal.recovery_kind in _PRE_DISPATCH_RECOVERY_NOTES
                    and terminal.recovery_kind not in recovered_pre_dispatch_denials
                    and iteration + 1 < budget.limit
                )
                max_total_recoveries = max(0, spec.max_tool_error_recoveries)
                max_streak_recoveries = min(
                    _MAX_CONSECUTIVE_TOOL_ERROR_RECOVERIES,
                    max_total_recoveries,
                )
                recoverable_tool_error = (
                    terminal is not None
                    and spec.fail_on_tool_error
                    and terminal.stop_reason == "tool_error"
                    and terminal.recovery_kind is None
                    and not repeated_tool_error
                    and tool_error_signature is not None
                    and tool_error_recoveries < max_total_recoveries
                    and consecutive_tool_error_recoveries < max_streak_recoveries
                    and iteration + 1 < budget.limit
                    and not any(
                        event.get("_prepare_error_kind") is not None
                        for event in new_events
                    )
                    and not any(
                        str(event.get("detail", "")).startswith((
                            "ssrf_violation: ",
                            "workspace_violation_escalated: ",
                        ))
                        for event in new_events
                    )
                    and not _is_non_recoverable_tool_error(str(terminal.content or ""))
                    and not terminal.policy_metadata
                    # Dream advances its cursor only on a completed response; a
                    # failed consolidation edit must remain terminal so the
                    # batch is retried rather than silently skipped.
                    and not (spec.session_key or "").startswith("dream:")
                )
                results = [r.content if isinstance(r, ToolOutcome) else r for r in results]
                # Detect a successful batch that changed nothing. This runs on
                # every batch, not only on failures, because a no-op cycle
                # raises no error while still making no progress.
                batch_signature = _no_progress_signature(response.tool_calls, results)
                if batch_signature is not None and batch_signature == no_progress_signature:
                    no_progress_repeats += 1
                else:
                    no_progress_signature = batch_signature
                    no_progress_repeats = 0
                    no_progress_noted = False
                public_events = [
                    {key: value for key, value in event.items() if not key.startswith("_")}
                    for event in new_events
                ]
                tool_events.extend(public_events)
                tools_used.extend(
                    tool_call.name
                    for tool_call, event in zip(response.tool_calls, new_events)
                    if event.get("status") == "ok"
                )
                context.tool_results = list(results)
                context.tool_events = list(public_events)
                completed_tool_results: list[dict[str, Any]] = []
                for tool_call, result in zip(response.tool_calls, results):
                    if spec.tool_surface is not None:
                        result_text = result if isinstance(result, str) else ""
                        if tool_call.name == "exec" and "Process running. session_id:" in result_text:
                            spec.tool_surface.activate(["exec_session", "list_exec_sessions"])
                        elif tool_call.name == "generate_image":
                            spec.tool_surface.activate(["message"])
                    tool_message = {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_call.name,
                        "content": self.context_governor.normalize_tool_result(
                            governance_config,
                            tool_call.id,
                            tool_call.name,
                            result,
                        ),
                    }
                    completed_tool_results.append(tool_message)
                if request_state.source is not None:
                    completed_tool_results = recent_image_messages(
                        completed_tool_results,
                        max_tool_images=MAX_TOOL_IMAGES_PER_BATCH,
                        max_tool_image_bytes=MAX_TOOL_IMAGE_BATCH_BYTES,
                        max_tool_image_tokens=None,
                        preserve_prior_batches=True,
                    )
                for ordinal, tool_message in enumerate(completed_tool_results):
                    messages.append(tool_message)
                    if request_state.source is not None:
                        identity = result_ids.get(ordinal)
                        if identity is None:
                            raise SourceValidationError('Tool result has no durable source identity')
                        request_state.source.append_source(identity, tool_message)
                if spec.turn_context is not None and spec.turn_context.artifact_handoff_notices:
                    references = tuple(spec.turn_context.artifact_handoff_notices)
                    spec.turn_context.artifact_handoff_notices.clear()
                    notice = _internal_recovery_message(
                        "Verified child artifact handoff is available for this invocation only:\n"
                        + "\n".join(references)
                    )
                    self._append_bound_message(messages, notice, request_state.source, None)
                await self._emit_checkpoint(
                    spec,
                    {
                        "phase": "tools_completed",
                        "iteration": iteration,
                        "model": spec.runtime.model,
                        "assistant_message": assistant_message,
                        "completed_tool_results": completed_tool_results,
                        "pending_tool_calls": [],
                    },
                )
                if (
                    terminal is None
                    and no_progress_repeats == 0
                    and any(event.get("status") == "ok" for event in new_events)
                ):
                    consecutive_tool_error_recoveries = 0
                    budget.progress = True
                if recoverable_skill_read:
                    missing_skill_recovery_attempted = True
                    terminal = None
                if recoverable_exec_denial:
                    context_repo_exec_recovery_attempted = True
                    terminal = None
                    self._append_bound_message(
                        messages,
                        _internal_recovery_message(
                            "Command execution is disabled for that context repository. "
                            "Do not retry through exec, another shell, or an interpreter, "
                            "and do not change its permissions. Use read_file or list_dir "
                            "for permitted file inspection. If no permitted tool can "
                            "complete the task, explain the limitation to the user."
                        ),
                        request_state.source,
                    )
                if recoverable_pre_dispatch_denial:
                    assert terminal is not None
                    recovery_kind = terminal.recovery_kind
                    assert recovery_kind is not None
                    recovered_pre_dispatch_denials.add(recovery_kind)
                    terminal = None
                    self._append_bound_message(
                        messages,
                        _internal_recovery_message(
                            _PRE_DISPATCH_RECOVERY_NOTES[recovery_kind]
                        ),
                        request_state.source,
                    )
                if recoverable_tool_error and terminal is not None:
                    tool_error_recoveries += 1
                    consecutive_tool_error_recoveries += 1
                    detail = " ".join(str(terminal.content or "").split())[:160]
                    logger.info(
                        "Recovering from tool error (total {}/{}, streak {}/{}): {}",
                        tool_error_recoveries,
                        max_total_recoveries,
                        consecutive_tool_error_recoveries,
                        max_streak_recoveries,
                        detail,
                    )
                    terminal = None
                    self._append_bound_message(
                        messages,
                        _internal_recovery_message(_TOOL_ERROR_RECOVERY_NOTE),
                        request_state.source,
                    )
                if terminal is None and no_progress_repeats >= _MAX_NO_PROGRESS_REPEATS:
                    if no_progress_repeats >= _MAX_NO_PROGRESS_LIMIT:
                        # Name the stall as its own outcome instead of letting
                        # the turn spin to max_iterations.
                        stop_reason = "repeated_no_progress"
                        final_content = _NO_PROGRESS_STOP_NOTE
                        logger.warning(
                            "Stopping turn: identical tool result repeated {} times",
                            no_progress_repeats,
                        )
                        context.stop_reason = stop_reason
                        context.final_content = final_content
                        placeholder = build_assistant_message(final_content)
                        entry = (
                            spec.source_writer.append_message(placeholder)
                            if spec.source_writer is not None else None
                        )
                        if request_state.source is None:
                            self._append_final_message(messages, final_content)
                        else:
                            self._append_bound_message(
                                messages, placeholder, request_state.source,
                                entry['_event_id'] if entry is not None else None,
                            )
                        await hook.after_iteration(context)
                        break
                    if not no_progress_noted:
                        no_progress_noted = True
                        logger.info(
                            "Tool batch repeated without progress ({}x)",
                            no_progress_repeats,
                        )
                        self._append_bound_message(
                            messages,
                            _internal_recovery_message(_NO_PROGRESS_NOTE),
                            request_state.source,
                        )
                if terminal is not None:
                    unknown_rejection = (
                        spec.fail_on_tool_error
                        and terminal.stop_reason == "tool_error"
                        and any(
                            event.get("_prepare_error_kind") == "unknown_tool"
                            for event in new_events
                        )
                    )
                    if not unknown_rejection:
                        stop_reason = terminal.stop_reason or "policy_blocked"
                        policy_metadata = dict(terminal.policy_metadata)
                        final_content = strip_retry_hint(str(terminal.content or ""))
                        if stop_reason == "tool_error" and self._is_context_repo_exec_denial_message(
                            final_content
                        ):
                            final_content = CONTEXT_REPO_EXEC_DISABLED_MESSAGE
                        context.stop_reason = stop_reason
                        context.final_content = final_content
                        if spec.source_writer is not None:
                            spec.source_writer.append_message(build_assistant_message(final_content))
                        break

                    streaming = hook.wants_streaming()
                    stream_end_task: asyncio.Task[None] | None = None

                    async def close_stream_end() -> None:
                        nonlocal stream_end_task
                        if not streaming:
                            return
                        if stream_end_task is None:
                            stream_end_task = asyncio.create_task(
                                hook.on_stream_end(context, resuming=False)
                            )
                        close_task = stream_end_task
                        cancellation: asyncio.CancelledError | None = None
                        while not close_task.done():
                            try:
                                await asyncio.shield(close_task)
                            except asyncio.CancelledError as exc:
                                cancellation = cancellation or exc
                        try:
                            close_task.result()
                        except BaseException:
                            if cancellation is None:
                                raise
                        if cancellation is not None:
                            raise cancellation

                    finalized_content: str | None = None
                    finalized_response: LLMResponse | None = None
                    try:
                        recorded_final, finalized_content, usage = (
                            await self._request_unknown_tool_finalization(
                                spec,
                                hook,
                                context,
                                messages,
                                usage,
                                request_state=request_state,
                                round_usages=round_usages,
                            )
                        )
                        if recorded_final is not None and finalized_content is not None:
                            finalized_response = recorded_final.response
                        if finalized_content is not None and finalized_response is not None:
                            assistant_message = build_assistant_message(
                                finalized_content,
                                reasoning_content=finalized_response.reasoning_content,
                                thinking_blocks=finalized_response.thinking_blocks,
                                reasoning_replay=finalized_response.reasoning_replay,
                            )
                            final_content = finalized_content
                            stop_reason = "completed"
                        else:
                            stop_reason = terminal.stop_reason or "policy_blocked"
                            policy_metadata = dict(terminal.policy_metadata)
                            final_content = strip_retry_hint(str(terminal.content or ""))
                            assistant_message = build_assistant_message(final_content)

                        if streaming:
                            if finalized_content is not None:
                                await hook.on_stream(context, finalized_content)
                                context.streamed_content = True
                            await close_stream_end()
                    except asyncio.CancelledError as cancellation:
                        try:
                            await close_stream_end()
                        except asyncio.CancelledError:
                            pass
                        except Exception:
                            logger.exception("Failed to close stream after unknown-tool finalization cancellation")
                        raise cancellation

                    source_event_id = None
                    context.stop_reason = stop_reason
                    context.final_content = final_content
                    if spec.source_writer is not None:
                        source_event_id = spec.source_writer.append_message(assistant_message)["_event_id"]
                    if request_state.source is None:
                        messages.append(assistant_message)
                    else:
                        self._append_bound_message(
                            messages,
                            assistant_message,
                            request_state.source,
                            source_event_id,
                        )
                    await hook.after_iteration(context)
                    break
                empty_content_retries = 0
                length_recovery_parts.clear()
                # Checkpoint 1: drain injections after tools, before next LLM call
                _drained, injection_cycles = await self._try_drain_injections(
                    spec, messages, None, injection_cycles, source=request_state.source,
                    phase="after tool execution",
                )
                if _drained:
                    had_injections = True
                await hook.after_iteration(context)
                continue

            if response.has_tool_calls:
                logger.warning(
                    "Ignoring tool calls under finish_reason='{}' for {}",
                    response.finish_reason,
                    spec.session_key or "default",
                )

            clean = hook.finalize_content(context, response.content)
            delivered_reply = None
            if (
                response.finish_reason
                not in {"error", "length", "refusal", "content_filter"}
                and is_blank_text(clean)
            ):
                if spec.turn_context is not None and not had_injections:
                    delivery = spec.turn_context.delivery
                    target = delivery.primary or delivery.target
                    if target is not None:
                        delivered_reply = next((
                            message for message in reversed(delivery.sent_messages)
                            if message.media and (message.channel, message.chat_id)
                            == (target.channel, target.chat_id)
                        ), None)
                empty_content_retries += 1
                if delivered_reply is None and empty_content_retries < _MAX_EMPTY_RETRIES:
                    logger.warning(
                        "Empty response on turn {} for {} ({}/{}); retrying",
                        iteration,
                        spec.session_key or "default",
                        empty_content_retries,
                        _MAX_EMPTY_RETRIES,
                    )
                    if hook.wants_streaming():
                        await hook.on_stream_end(context, resuming=False)
                    await hook.after_iteration(context)
                    continue
                logger.warning(
                    "Empty response on turn {} for {}. Requesting final text without tools.",
                    iteration,
                    spec.session_key or "default",
                )
                if hook.wants_streaming():
                    await hook.on_stream_end(context, resuming=False)
                recorded_response = await self._request_finalization_retry(
                    spec,
                    messages_for_model,
                    request_state=request_state,
                    transcript=messages,
                )
                response = recorded_response.response
                retry_usage = self._record_request_usage(
                    spec,
                    request_state,
                    response,
                    recorded_response=recorded_response,
                )
                round_usages.append(retry_usage)
                usage = self._merge_usage(usage, retry_usage)
                raw_usage = self._merge_usage(raw_usage, retry_usage)
                context.response = response
                context.usage = raw_usage
                context.tool_calls = list(response.tool_calls)
                original_content = response.content
                clean = hook.finalize_content(context, response.content)

            if response.finish_reason == "length" and delivered_reply is None:
                if len(length_recovery_parts) < _MAX_LENGTH_RECOVERIES:
                    length_recovery_parts.append(
                        _restore_outer_whitespace(clean or "", original_content)
                    )
                    logger.info(
                        "Output truncated on turn {} for {} ({}/{}); continuing",
                        iteration,
                        spec.session_key or "default",
                        len(length_recovery_parts),
                        _MAX_LENGTH_RECOVERIES,
                    )
                    if hook.wants_streaming():
                        context.stream_continues_current_message = True
                        await hook.on_stream_end(context, resuming=True)
                    self._append_bound_message(messages, build_assistant_message(
                        clean,
                        reasoning_content=response.reasoning_content,
                        thinking_blocks=response.thinking_blocks,
                        reasoning_replay=response.reasoning_replay,
                    ), request_state.source, recorded_response.source_event_id)
                    self._append_bound_message(messages, build_length_recovery_message(clean or ""), request_state.source)
                    await hook.after_iteration(context)
                    continue

            # Some streaming providers recover with a complete response but no
            # content deltas. When an earlier length segment is already visible,
            # emit this terminal segment into the same stream; otherwise the
            # regular full response would duplicate the visible prefix.
            if (
                length_recovery_parts
                and hook.wants_streaming()
                and not context.streamed_content
                and response.finish_reason != "error"
                and not is_blank_text(clean)
            ):
                await hook.on_stream(
                    context,
                    _restore_outer_whitespace(clean or "", original_content),
                )
                context.streamed_content = True

            assistant_message: dict[str, Any] | None = None
            if response.finish_reason != "error" and not is_blank_text(clean):
                assistant_message = build_assistant_message(
                    clean,
                    reasoning_content=response.reasoning_content,
                    thinking_blocks=response.thinking_blocks,
                    reasoning_replay=response.reasoning_replay,
                )

            # Check for mid-turn injections BEFORE signaling stream end.
            # If injections are found we keep the stream alive (resuming=True)
            # so streaming channels don't prematurely finalize the card.
            should_continue, injection_cycles = await self._try_drain_injections(
                spec, messages, assistant_message, injection_cycles,
                source=request_state.source, assistant_event_id=recorded_response.source_event_id,
                phase="after final response",
                iteration=iteration,
                allow_continuation=(
                    response.finish_reason not in {"refusal", "content_filter"}
                ),
                wait_at_terminal=(
                    assistant_message is not None
                    and response.finish_reason
                    not in {"error", "length", "refusal", "content_filter"}
                ),
            )
            if should_continue:
                had_injections = True

            if hook.wants_streaming():
                await hook.on_stream_end(context, resuming=should_continue)

            if should_continue:
                length_recovery_parts.clear()
                await hook.after_iteration(context)
                continue

            if response.finish_reason == "error":
                if LLMProvider.is_arrearage_response(response):
                    final_content = _ARREARAGE_ERROR_MESSAGE
                else:
                    final_content = clean or spec.error_message or _DEFAULT_ERROR_MESSAGE
                stop_reason = "error"
                error = final_content
                placeholder = build_assistant_message(_PERSISTED_MODEL_ERROR_PLACEHOLDER)
                entry = spec.source_writer.append_message(placeholder) if spec.source_writer is not None else None
                if request_state.source is None:
                    self._append_model_error_placeholder(messages)
                else:
                    self._append_bound_message(messages, placeholder, request_state.source,
                        entry['_event_id'] if entry is not None else None)
                context.final_content = final_content
                context.error = error
                context.stop_reason = stop_reason
                await hook.after_iteration(context)
                should_continue, injection_cycles = await self._try_drain_injections(
                    spec, messages, None, injection_cycles, source=request_state.source,
                    phase="after LLM error",
                )
                if should_continue:
                    had_injections = True
                    length_recovery_parts.clear()
                    continue
                failure_error_kind = LLMProvider.public_error_kind(response)
                break
            if is_blank_text(clean):
                if delivered_reply is not None and response.finish_reason not in {
                    "refusal", "content_filter",
                }:
                    final_content = delivered_reply.content
                    context.final_content = final_content
                    context.stop_reason = stop_reason = "completed"
                    await hook.after_iteration(context)
                    break
                final_content = EMPTY_FINAL_RESPONSE_MESSAGE
                stop_reason = "empty_final_response"
                error = final_content
                placeholder = build_assistant_message(final_content)
                entry = spec.source_writer.append_message(placeholder) if spec.source_writer is not None else None
                if request_state.source is None:
                    self._append_final_message(messages, final_content)
                else:
                    self._append_bound_message(messages, placeholder, request_state.source,
                        entry['_event_id'] if entry is not None else None)
                context.final_content = final_content
                context.error = error
                context.stop_reason = stop_reason
                await hook.after_iteration(context)
                should_continue, injection_cycles = await self._try_drain_injections(
                    spec, messages, None, injection_cycles, source=request_state.source,
                    phase="after empty response",
                )
                if should_continue:
                    had_injections = True
                    length_recovery_parts.clear()
                    continue
                break

            self._append_bound_message(messages,
                assistant_message
                or build_assistant_message(
                    clean,
                    reasoning_content=response.reasoning_content,
                    thinking_blocks=response.thinking_blocks,
                    reasoning_replay=response.reasoning_replay,
                ), request_state.source, recorded_response.source_event_id,
            )
            await self._emit_checkpoint(
                spec,
                {
                    "phase": "final_response",
                    "iteration": iteration,
                    "model": spec.runtime.model,
                    "assistant_message": messages[-1],
                    "completed_tool_results": [],
                    "pending_tool_calls": [],
                },
            )
            if length_recovery_parts:
                final_content = (
                    "".join(length_recovery_parts)
                    + _restore_outer_whitespace(clean or "", original_content)
                ).strip()
            else:
                final_content = clean
            if response.finish_reason != "stop":
                stop_reason = response.finish_reason or "error"
            context.final_content = final_content
            context.stop_reason = stop_reason
            await hook.after_iteration(context)
            break
        else:
            stop_reason = "max_iterations"
            # Drain any remaining injections so they are appended to the
            # conversation history instead of being re-published as
            # independent inbound messages by _dispatch's finally block.
            # We include them before the no-tools finalization pass so the
            # final response can account for every known follow-up.
            drained_after_max_iterations, injection_cycles = await self._try_drain_injections(
                spec, messages, None, injection_cycles, source=request_state.source,
                phase="after max_iterations",
            )
            if drained_after_max_iterations:
                had_injections = True
            terminal_content = None
            terminal_event_id = None
            if spec.finalize_on_max_iterations:
                terminal_content, usage, terminal_event_id = await self._try_finalize_after_max_iterations(
                    spec,
                    hook,
                    messages,
                    usage,
                    request_state=request_state,
                    round_usages=round_usages,
                )
            synthetic_terminal = terminal_content is None
            if terminal_content is None:
                terminal_content = self._max_iterations_fallback(spec)
            if length_recovery_parts:
                terminal_tail = f"\n\n{terminal_content.lstrip()}"
                final_content = (
                    "".join(length_recovery_parts).rstrip() + terminal_tail
                ).strip()
                pending_stream_content = terminal_tail
            else:
                final_content = terminal_content
            terminal_message = build_assistant_message(terminal_content)
            if spec.source_writer is not None and synthetic_terminal:
                terminal_event_id = spec.source_writer.append_message(terminal_message)['_event_id']
            if request_state.source is None:
                self._append_final_message(messages, terminal_content)
            else:
                self._append_bound_message(messages, terminal_message, request_state.source, terminal_event_id)

        artifact_handoff_receipt = None
        if spec.artifact_handoff_collector is not None:
            from kohaku.session.artifact_grants import ArtifactHandoffCollector

            collector = spec.artifact_handoff_collector
            if not isinstance(cast(object, collector), ArtifactHandoffCollector):
                raise SourceValidationError('Invalid artifact handoff collector')
            if spec.canonical_child_artifact_input is not None:
                artifact_handoff_receipt = collector.prepare_after_completion(
                    stop_reason=stop_reason
                )
            else:
                artifact_handoff_receipt = collector.finalize(stop_reason=stop_reason)

        if budget.rounds and stop_reason in {"completed", "max_iterations"}:
            policy_metadata = {**policy_metadata, "budget_continuations": budget.rounds}
        return AgentRunResult(
            final_content=final_content,
            # Reasoning replay is request-only provider state; the result is the
            # persistence/exposure boundary for everything downstream of the run.
            messages=strip_reasoning_replay(messages),
            tools_used=tools_used,
            usage=usage,
            round_usages=round_usages,
            stop_reason=stop_reason,
            policy_metadata=policy_metadata,
            error=error,
            failure_error_kind=failure_error_kind,
            tool_events=tool_events,
            had_injections=had_injections,
            pending_stream_content=pending_stream_content,
            artifact_handoff_receipt=artifact_handoff_receipt,
            summary_checkpoint=(
                request_state.compaction.summary_checkpoint
                if request_state.compaction is not None
                else None
            ),
            provider_compaction_applied=request_state.provider_compaction_applied,
            context_usage=request_state.context_usage,
        )

    @staticmethod
    def _record_source_response(spec: AgentRunSpec, response: LLMResponse) -> str | None:
        writer = spec.source_writer
        if writer is None or response.finish_reason == "error":
            return
        _, content = extract_reasoning(response.reasoning_content, response.thinking_blocks, response.content)
        # Reasoning that no output or tool call followed creates no event, so it is
        # never stored: a dangling reasoning item cannot be replayed on its own.
        if response.should_execute_tools:
            event = writer.begin_tool_batch(build_assistant_message(content or "",
                tool_calls=[call.to_openai_tool_call() for call in response.tool_calls]))
        elif not is_blank_text(content):
            event = writer.append_message(build_assistant_message(content))
        else:
            return None
        if response.reasoning_replay:
            writer.record_provider_reasoning(event["_event_id"], response.reasoning_replay)
        return event["_event_id"]

    def _build_request_kwargs(
        self,
        spec: AgentRunSpec,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "messages": messages,
            "tools": tools,
            "model": spec.runtime.model,
            "retry_mode": spec.provider_retry_mode,
        }
        generation = spec.runtime.generation
        kwargs["temperature"] = generation.temperature
        kwargs["max_tokens"] = generation.max_tokens
        kwargs["reasoning_effort"] = generation.reasoning_effort
        return kwargs

    @staticmethod
    def _source_view(state: ModelRequestState, messages: list[dict[str, Any]],
                     view: SourceTranscript | None) -> SourceTranscript | None:
        if state.source is None:
            return None
        view = view or state.source.transcript
        if view.messages() != messages:
            raise SourceValidationError('Model request differs from bound source projection')
        return view

    @staticmethod
    def _settle_source_ticket(state: ModelRequestState, ticket: SourceRequestTicket | None,
                              response: LLMResponse, *, malformed: bool = False,
                              no_tools: bool = False) -> bool:
        if ticket is None:
            return True
        if state.source is None:
            return False
        valid = response.finish_reason in {'stop', 'length', 'tool_calls', 'function_call'}
        if malformed or (no_tools and response.has_tool_calls):
            valid = False
        if valid:
            state.source.acknowledge(ticket)
        else:
            state.source.discard(ticket)
        return valid

    def _record_and_settle(self, spec: AgentRunSpec, state: ModelRequestState,
                           ticket: SourceRequestTicket | None, response: LLMResponse,
                           *, malformed: bool = False, no_tools: bool = False,
                           record_source_response: bool = True,
                           context_usage_receipt: tuple[int | None, int | None] | None = None,
                           ) -> RecordedResponse:
        try:
            source_event_id = (
                self._record_source_response(spec, response)
                if record_source_response
                else None
            )
        except BaseException:
            state.local_usage_anchor = None
            if ticket is not None and state.source is not None:
                state.source.discard(ticket)
            raise
        ticket_accepted = self._settle_source_ticket(
            state,
            ticket,
            response,
            malformed=malformed,
            no_tools=no_tools,
        )
        finish_is_usable = response.finish_reason in {
            'stop', 'length', 'tool_calls', 'function_call',
        }
        response_has_usable_output = (
            (not is_blank_text(response.content))
            or (
                response.has_tool_calls
                and response.finish_reason in {'tool_calls', 'function_call'}
            )
        )
        anchor_eligible = (
            ticket_accepted
            and record_source_response
            and not malformed
            and not (no_tools and response.has_tool_calls)
            and finish_is_usable
            and response.error_kind is None
            and response_has_usable_output
        )
        epoch, window = context_usage_receipt if context_usage_receipt is not None else (
            state.prepared_context_usage_epoch, state.prepared_context_window_tokens,
        )
        return RecordedResponse(
            response, source_event_id, anchor_eligible,
            context_usage_epoch=epoch,
            context_window_tokens=window,
        )

    @staticmethod
    def _recovery_provider_context(
        provider_context: ProviderCallContext | None,
        exc: FinalizedRequestBudgetExceeded | BackendContextOverflow,
    ) -> ProviderCallContext | None:
        """Bind budget recovery to the fallback leaf that rejected the request."""
        if exc.fallback_index is None:
            return provider_context
        base = provider_context or ProviderCallContext()
        return replace(
            base,
            selected_route=None,
            route_candidate_index=max(base.route_candidate_index, exc.fallback_index),
            route_consumed_through=max(base.route_consumed_through, exc.consumed_through),
        )

    async def _reprepare_route_after_change(
        self,
        request_state: ModelRequestState,
        messages: list[dict[str, Any]],
        provider_context: ProviderCallContext,
        exc: ProviderRouteChanged,
        *,
        transcript: list[dict[str, Any]] | None = None,
        source_view: SourceTranscript | None = None,
    ) -> tuple[list[dict[str, Any]], ProviderCallContext, LLMResponse | None]:
        """Reprepare one logical request for the route dispatch selected."""
        actual_index = (
            exc.actual_fallback_index
            if isinstance(exc.actual_fallback_index, int)
            else 0
        )
        selected = provider_context.selected_route
        if selected is None or (selected.provider, selected.model) != (
            exc.actual_provider, exc.actual_model,
        ):
            request_state.local_usage_anchor = None
            request_state.prompt_usage_anchor = None
        next_context = replace(
            provider_context,
            selected_route=None,
            local_usage_anchor=request_state.local_usage_anchor,
            prompt_usage_anchor=request_state.prompt_usage_anchor,
            route_candidate_index=max(
                provider_context.route_candidate_index,
                actual_index,
            ),
            route_consumed_through=max(
                provider_context.route_consumed_through,
                exc.consumed_through,
            ),
        )
        try:
            prepared, next_context = self.context_governor.reprepare_route(
                request_state,
                messages,
                tool_definitions=request_state.tool_definitions,
                stream=request_state.prepared_stream,
                tool_choice=request_state.prepared_tool_choice,
                provider_context=next_context,
            )
        except ContextWindowExceededError:
            if request_state.config.preserve_source and request_state.source_compaction is not None:
                try:
                    prepared, compacted_context = await self.context_governor.prepare_request(
                        request_state,
                        messages,
                        tool_definitions=request_state.tool_definitions,
                        transcript=transcript,
                        source_view=source_view,
                        force_source_compaction=True,
                        stream=request_state.prepared_stream,
                        tool_choice=request_state.prepared_tool_choice,
                        recovery_root_reason="local_estimated_admission",
                        provider_context=next_context,
                    )
                    return prepared, compacted_context or next_context, None
                except Exception as compact_error:
                    return messages, next_context, LLMResponse(
                        content=(
                            "Error: provider request could not be prepared for the "
                            f"fallback route: {compact_error}"
                        ),
                        finish_reason="error",
                        error_kind="context_length",
                        error_should_retry=False,
                    )
            return messages, next_context, LLMResponse(
                content=CONTEXT_BUDGET_ERROR_MESSAGE,
                finish_reason="error",
                error_kind="context_length",
                error_should_retry=False,
            )
        except Exception as reprepare_error:
            return messages, next_context, LLMResponse(
                content=(
                    "Error: provider request could not be prepared for the "
                    f"fallback route: {reprepare_error}"
                ),
                finish_reason="error",
                error_kind="invalid_request",
                error_should_retry=False,
            )
        return prepared, next_context, None

    async def _request_model(
        self,
        spec: AgentRunSpec,
        messages: list[dict[str, Any]],
        hook: AgentHook,
        context: AgentHookContext,
        *,
        request_state: ModelRequestState,
        malformed_retry: bool = False,
        source_view: SourceTranscript | None = None,
        transcript: list[dict[str, Any]] | None,
        _captured_tools: CapturedToolBindings | None = None,
    ) -> tuple[RecordedResponse, LLMUsage]:
        # This synchronous capture precedes context preparation and every
        # provider await. Transfer only after mandatory source settlement.
        bindings = (spec.tools.capture_request_tools()
                    if _captured_tools is None else _captured_tools)
        try:
            recorded, usage = await self._request_model_owned(
                spec, messages, hook, context, request_state=request_state,
                malformed_retry=malformed_retry, source_view=source_view,
                transcript=transcript, bindings=bindings,
            )
            if isinstance(spec.tools, PolicyToolView):
                bindings.refresh_reconnected_tools()
            return replace(recorded, tools=bindings), usage
        except BaseException:
            bindings.release()
            raise

    async def _request_model_owned(
        self,
        spec: AgentRunSpec,
        messages: list[dict[str, Any]],
        hook: AgentHook,
        context: AgentHookContext,
        *,
        request_state: ModelRequestState,
        malformed_retry: bool = False,
        source_view: SourceTranscript | None = None,
        transcript: list[dict[str, Any]] | None,
        bindings: CapturedToolBindings,
    ) -> tuple[RecordedResponse, LLMUsage]:
        source_view = self._source_view(request_state, messages, source_view)
        timeout_s = self._resolve_llm_timeout_s(spec)
        tool_definitions = self._surface_definitions(spec, bindings)
        direct_tool_count = None if spec.tool_surface is None else next(
            (index for index, schema in enumerate(tool_definitions)
             if (tool := bindings.get(ToolRegistry.schema_name(schema))) is not None
             and tool.exposure != "direct"),
            len(tool_definitions),
        )
        wants_streaming = hook.wants_streaming()
        messages, provider_context = await self.context_governor.prepare_request(
            request_state,
            messages,
            tool_definitions=deepcopy(tool_definitions),
            transcript=transcript,
            source_view=source_view,
            stream=wants_streaming,
        )
        source_view = self._source_view(request_state, messages, request_state.source_view)

        active_hosted_tools: dict[str, dict[str, Any]] = {}
        native_reasoning_open = False
        native_reasoning_close_task: asyncio.Task[None] | None = None
        attempt_emitted_content = False
        attempt_emitted_reasoning = False
        request_started_at = 0.0
        first_output_at: float | None = None
        generation_started_at: float | None = None
        generation_elapsed_s = 0.0

        def _generation_delta(delta: str) -> None:
            nonlocal first_output_at, generation_started_at
            if not delta:
                return
            now = time.perf_counter()
            if first_output_at is None:
                first_output_at = now
            if generation_started_at is None:
                generation_started_at = now

        def _pause_generation() -> None:
            nonlocal generation_elapsed_s, generation_started_at
            if generation_started_at is None:
                return
            generation_elapsed_s += max(0.0, time.perf_counter() - generation_started_at)
            generation_started_at = None

        thinking_buf = ""

        async def _stream(delta: str) -> None:
            nonlocal attempt_emitted_content
            _generation_delta(delta)
            if delta:
                attempt_emitted_content = True
                context.streamed_content = True
                await _close_native_reasoning()
            await hook.on_stream(context, delta)

        async def _thinking(delta: str) -> None:
            nonlocal attempt_emitted_reasoning, native_reasoning_open, thinking_buf
            if not delta:
                return
            _generation_delta(delta)
            prev_clean = strip_reasoning_tags(thinking_buf)
            thinking_buf += delta
            new_clean = strip_reasoning_tags(thinking_buf)
            incremental = new_clean[len(prev_clean):]
            if incremental:
                attempt_emitted_reasoning = True
                context.streamed_reasoning = True
                native_reasoning_open = True
                await hook.emit_reasoning(incremental)

        async def _stream_recover() -> None:
            _pause_generation()
            await _close_native_reasoning()
            await hook.on_stream_end(context, resuming=True)

        async def _close_native_reasoning() -> None:
            nonlocal native_reasoning_open, native_reasoning_close_task
            if native_reasoning_close_task is None:
                if not native_reasoning_open:
                    return
                native_reasoning_open = False
                native_reasoning_close_task = asyncio.create_task(
                    hook.emit_reasoning_end()
                )

            close_task = native_reasoning_close_task
            cancellation: asyncio.CancelledError | None = None
            while not close_task.done():
                try:
                    await asyncio.shield(close_task)
                except asyncio.CancelledError as exc:
                    cancellation = cancellation or exc
            try:
                close_task.result()
            finally:
                if native_reasoning_close_task is close_task:
                    native_reasoning_close_task = None
            if cancellation is not None:
                raise cancellation

        async def _provider_tool_event(event: dict[str, Any]) -> None:
            if event.get("kind") != "hosted_tool":
                return
            await _close_native_reasoning()
            await hook.on_provider_tool_event(context, event)
            call_id = event.get("call_id")
            if not call_id:
                return
            call_id = str(call_id)
            if event.get("phase") == "start":
                active_hosted_tools[call_id] = dict(event)
            elif event.get("phase") in {"end", "error"}:
                active_hosted_tools.pop(call_id, None)

        # Streaming requests also have provider-level idle timeouts
        # (KOHAKU_STREAM_IDLE_TIMEOUT_S), but a stream that keeps producing
        # very slow deltas can still run forever. Use a more generous wall-clock
        # timeout for streaming while preserving KOHAKU_LLM_TIMEOUT_S=0 as an
        # opt-out for all LLM wall-clock timeouts.
        outer_timeout_s = (
            max(300.0, timeout_s * 2)
            if wants_streaming and timeout_s is not None
            else timeout_s
        )
        recovery_used = False
        route_reprepared = False
        original_budget_error: FinalizedRequestBudgetExceeded | BackendContextOverflow | None = None
        recovery_failure_reason: str | None = None
        ticket: SourceRequestTicket | None = None
        while True:
            attempt_emitted_content = False
            attempt_emitted_reasoning = False
            context_usage_receipt = (
                request_state.prepared_context_usage_epoch, request_state.prepared_context_window_tokens,
            )
            ticket = request_state.source.issue(source_view) if request_state.source is not None and source_view is not None else None
            kwargs = self._build_request_kwargs(spec, messages, tools=deepcopy(tool_definitions))
            if provider_context is not None and direct_tool_count is not None:
                provider_context = replace(provider_context, direct_tool_count=direct_tool_count)
            if wants_streaming:
                coro = spec.runtime.provider.chat_stream_with_retry(
                    **kwargs,
                    provider_context=provider_context,
                    on_content_delta=_stream,
                    on_thinking_delta=_thinking,
                    on_tool_call_delta=_provider_tool_event,
                    on_stream_recover=_stream_recover,
                )
            else:
                coro = spec.runtime.provider.chat_with_retry(
                    **kwargs,
                    provider_context=provider_context,
                )
            request_started_at = time.perf_counter()
            try:
                response = (
                    await coro if outer_timeout_s is None
                    else await asyncio.wait_for(coro, timeout=outer_timeout_s)
                )
                if response.finish_reason == "error":
                    overflow = BackendContextOverflow.from_report(
                        response.error_status_code, response.error_code,
                        response.error_type, response.content,
                    )
                    if overflow is not None:
                        raise overflow
            except asyncio.CancelledError:
                if ticket is not None and request_state.source is not None:
                    request_state.source.discard(ticket)
                    ticket = None
                _pause_generation()
                await _close_native_reasoning()
                raise
            except asyncio.TimeoutError:
                if outer_timeout_s is None:
                    response = LLMResponse(
                        content="Error calling LLM: stream stalled",
                        finish_reason="error",
                        error_kind="timeout",
                    )
                else:
                    response = LLMResponse(
                        content=f"Error calling LLM: timed out after {outer_timeout_s:g}s",
                        finish_reason="error",
                        error_kind="timeout",
                    )
                break
            except (FinalizedRequestBudgetExceeded, BackendContextOverflow) as exc:
                if ticket is not None and request_state.source is not None:
                    request_state.source.discard(ticket)
                    ticket = None
                if original_budget_error is None:
                    original_budget_error = exc
                elif recovery_used:
                    recovery_failure_reason = (
                        'backend_context_overflow'
                        if isinstance(exc, BackendContextOverflow)
                        else 'local_estimated_admission'
                    )
                if (
                    not recovery_used
                    and not attempt_emitted_content
                    and not attempt_emitted_reasoning
                    and not active_hosted_tools
                ):
                    recovered = await self.context_governor.recover_finalized_request(
                        request_state,
                        measurement=(
                            exc.measurement
                            if isinstance(exc, FinalizedRequestBudgetExceeded)
                            else None
                        ),
                        backend_overflow=(
                            exc if isinstance(exc, BackendContextOverflow) else None
                        ),
                        tool_definitions=tool_definitions,
                        transcript=transcript,
                        source_view=source_view,
                        stream=wants_streaming,
                        provider_context=self._recovery_provider_context(provider_context, exc),
                        rejected_input_tokens=(
                            exc.measurement.input_tokens
                            if isinstance(exc, FinalizedRequestBudgetExceeded)
                            and exc.measurement is not None
                            else (
                                exc.n_prompt_tokens
                                if isinstance(exc, BackendContextOverflow)
                                and type(exc.n_prompt_tokens) is int
                                and exc.n_prompt_tokens > 0
                                else None
                            )
                        ),
                    )
                    recovery_failure_reason = recovered.unavailable_reason
                    if recovered.recovered:
                        assert recovered.prepared_messages is not None
                        messages, provider_context = (
                            recovered.prepared_messages,
                            recovered.provider_context,
                        )
                        source_view = self._source_view(
                            request_state, messages, request_state.source_view,
                        )
                        recovery_used = True
                        first_output_at = None
                        generation_started_at = None
                        generation_elapsed_s = 0.0
                        continue
                response = _prompt_budget_error_response(
                    original_budget_error,
                    recovery_failure_reason,
                )
                break
            except ProviderRouteChanged as exc:
                if ticket is not None and request_state.source is not None:
                    request_state.source.discard(ticket)
                    ticket = None
                if route_reprepared:
                    response = LLMResponse(
                        content="Error: provider route changed during dispatch.",
                        finish_reason="error",
                        error_kind="invalid_request",
                        error_should_retry=False,
                    )
                    break
                if not isinstance(provider_context, ProviderCallContext):
                    response = LLMResponse(
                        content="Error: provider route changed during dispatch.",
                        finish_reason="error",
                        error_kind="invalid_request",
                        error_should_retry=False,
                    )
                    break
                route_reprepared = True
                messages, provider_context, route_error = await self._reprepare_route_after_change(
                    request_state,
                    messages,
                    provider_context,
                    exc,
                    transcript=transcript,
                    source_view=source_view,
                )
                if route_error is not None:
                    response = route_error
                    break
                source_view = self._source_view(
                    request_state, messages, request_state.source_view,
                )
                continue
            except ProviderRequestRejected as exc:
                if ticket is not None and request_state.source is not None:
                    request_state.source.discard(ticket)
                    ticket = None
                reason = exc.reason
                logger.warning("Provider request rejected before completion reason={}", reason)
                response = LLMResponse(
                    content="Error: provider request could not be prepared.",
                    finish_reason="error",
                    error_kind=(
                        "payload_too_large"
                        if isinstance(exc, RequestPayloadBytesExceeded)
                        else "invalid_request"
                    ),
                    error_should_retry=False,
                )
                break
            except Exception:
                if ticket is not None and request_state.source is not None:
                    request_state.source.discard(ticket)
                    ticket = None
                raise
            break
        dropped, all_dropped, original_finish_reason = self._drop_malformed_tool_calls(response)
        recorded = self._record_and_settle(
            spec, request_state, ticket, response, malformed=dropped > 0,
            context_usage_receipt=context_usage_receipt,
        )
        _pause_generation()
        await _close_native_reasoning()
        if first_output_at is not None:
            response.ttft_ms = max(0, round((first_output_at - request_started_at) * 1000))
        if generation_elapsed_s > 0:
            response.generation_ms = max(1, round(generation_elapsed_s * 1000))
        await self.context_governor.summarize_provider_compaction(
            request_state,
            response,
            current_request_boundary=(len(transcript) if transcript is not None else None),
        )
        request_state.provider_compaction_applied |= response.provider_compaction_applied
        previous_context_usage = request_state.context_usage
        round_usage = self._record_request_usage(
            spec,
            request_state,
            response,
            recorded_response=recorded,
        )
        snapshot = request_state.context_usage
        if (
            snapshot is not None
            and snapshot is not previous_context_usage
            and spec.events.accepts(ContextUsageEvent)
        ):
            await spec.events.emit(ContextUsageEvent(context_usage=snapshot))
        # chat_stream_with_retry may recover internally, so only fail unfinished
        # hosted calls after the provider returns its final error response.
        if response.finish_reason == "error":
            for event in list(active_hosted_tools.values()):
                await _provider_tool_event({
                    **event,
                    "phase": "error",
                    "result": None,
                    "error": response.content
                    or "Model request failed before the provider-hosted tool completed.",
                })
        text_tool_error = (
            response.finish_reason == "error" and response.error_kind == "malformed_tool_output"
        )
        if not malformed_retry and (
            text_tool_error
            or (all_dropped and original_finish_reason in ("tool_calls", "function_call"))
        ):
            logger.warning(
                "Retrying malformed tool output ({} structured call(s) dropped)",
                dropped,
            )
            if text_tool_error:
                # Keep raw protocol text out of replayed history. The provided
                # tool schemas remain the authority for available capabilities.
                note = {"role": "user", "content": (
                    "Your previous response printed an invalid tool request as text. "
                    "Use only the provided tools through structured tool calls with JSON object "
                    "arguments. Do not invent tools or print tool protocol markup. "
                    "If the conversation already contains the information needed, answer directly."
                )}
            else:
                note = self._malformed_tool_call_retry_note(response.content)
            retry_messages = [*messages, note]
            retry_view = source_view.with_runtime(RuntimeNode(uuid.uuid4().hex, note)) if source_view is not None else None
            retry_response, retry_usage = await self._request_model(
                spec, retry_messages, hook, context,
                request_state=request_state,
                malformed_retry=True,
                source_view=retry_view,
                transcript=None,
                _captured_tools=bindings,
            )
            return retry_response, round_usage + retry_usage
        if (
            all_dropped
            and original_finish_reason in ("tool_calls", "function_call")
            and malformed_retry
        ):
            logger.warning(
                "Malformed tool calls persisted after retry; falling back to no-tools request",
            )
            note = self._malformed_tool_call_retry_note(response.content)
            fallback_messages = [*messages, note]
            fallback_view = source_view.with_runtime(RuntimeNode(uuid.uuid4().hex, note)) if source_view is not None else None
            fallback_response = await self._request_no_tools(
                spec,
                fallback_messages,
                request_state=request_state, source_view=fallback_view,
            )
            fallback_usage = self._record_request_usage(
                spec,
                request_state,
                fallback_response.response,
                recorded_response=fallback_response,
            )
            return fallback_response, round_usage + fallback_usage
        return recorded, round_usage

    @staticmethod
    def _drop_malformed_tool_calls(
        response: LLMResponse,
    ) -> tuple[int, bool, str | None]:
        """Strip tool calls whose name is missing/non-string from the response.

        Returns (dropped_count, all_dropped, original_finish_reason).

        A degenerate call (name=None or "") cannot be executed, and if it were
        persisted into the assistant message it would be replayed on every
        subsequent turn, causing upstream validation errors
        (``tool_use.name: Input should be a valid string``) that permanently
        wedge the session. Dropping it here keeps it out of execution, the
        assistant message, and the saved history in one place.
        """
        calls = getattr(response, "tool_calls", None)
        if not calls:
            return (0, False, getattr(response, "finish_reason", None))
        valid = [tc for tc in calls if tc.has_valid_name()]
        if len(valid) == len(calls):
            return (0, False, getattr(response, "finish_reason", None))
        dropped = len(calls) - len(valid)
        original_finish_reason = getattr(response, "finish_reason", None)
        logger.warning(
            "Dropped {} malformed tool call(s) with missing/non-string name "
            "from LLM response (finish_reason={!r})",
            dropped,
            original_finish_reason,
        )
        response.tool_calls = valid
        if not valid:
            response.finish_reason = "stop"
        return (dropped, not valid, original_finish_reason)

    @staticmethod
    def _malformed_tool_call_retry_note(assistant_text: str | None) -> dict[str, Any]:
        note = (
            "The previous model response attempted to call tools, but every tool call "
            "was malformed: the tool_use blocks had missing or non-string tool names. "
            "Do not answer with a promise to use tools. Either call the required tools again "
            "using valid tool names from the provided tool list and JSON object inputs, or give "
            "a final answer only if no tool is required."
        )
        if assistant_text:
            note += (
                f"\n\nPrevious assistant text before the malformed calls:\n"
                f"{assistant_text}"
            )
        return {"role": "user", "content": note}

    @staticmethod
    def _malformed_tool_call_retry_messages(messages: list[dict[str, Any]],
                                            assistant_text: str | None) -> list[dict[str, Any]]:
        return [*messages, AgentRunner._malformed_tool_call_retry_note(assistant_text)]

    async def _request_finalization_retry(
        self,
        spec: AgentRunSpec,
        messages: list[dict[str, Any]],
        *,
        request_state: ModelRequestState,
        transcript: list[dict[str, Any]],
    ) -> RecordedResponse:
        note = build_finalization_retry_message()
        retry_messages = [*messages, note]
        base_view = request_state.source_view
        view = base_view.with_runtime(RuntimeNode(uuid.uuid4().hex, note)) if base_view is not None else None
        response = await self._request_no_tools(
            spec,
            retry_messages,
            request_state=request_state, source_view=view,
            transcript=transcript,
        )
        return response

    @staticmethod
    def _finalization_retry_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        retry_messages = list(messages)
        retry_messages.append(build_finalization_retry_message())
        return retry_messages

    async def _request_unknown_tool_finalization(
        self,
        spec: AgentRunSpec,
        hook: AgentHook,
        context: AgentHookContext,
        messages: list[dict[str, Any]],
        usage: LLMUsage | None,
        *,
        request_state: ModelRequestState,
        round_usages: list[LLMUsage],
    ) -> tuple[RecordedResponse | None, str | None, LLMUsage | None]:
        """Make one no-tools final-text request after a typed unknown-name rejection."""
        note = {
            "role": "user",
            "content": (
                "Tool execution has ended for this turn; no more tools can be run. Use only the "
                "observed tool results already in the conversation. The rejected tool call and "
                "its arguments are not evidence of completed work and must not be copied as the "
                "answer. Follow the user's requested response format exactly. If work remains "
                "incomplete, say so plainly and do not claim any unperformed action. Reply with "
                "final assistant text only."
            ),
        }
        if request_state.source is not None:
            base_view = request_state.source.transcript
            finalization_messages = base_view.messages()
        else:
            base_view = request_state.source_view
            finalization_messages = messages
        retry_messages = [*finalization_messages, note]
        view = base_view.with_runtime(RuntimeNode(uuid.uuid4().hex, note)) if base_view is not None else None
        recorded = await self._request_no_tools(
            spec,
            retry_messages,
            request_state=request_state,
            source_view=view,
            transcript=finalization_messages,
            tool_choice_none=True,
            record_source_response=False,
            normalize_provider_errors=True,
        )

        response = recorded.response
        raw_usage = self._record_request_usage(
            spec,
            request_state,
            response,
            recorded_response=recorded,
        )
        round_usages.append(raw_usage)
        usage = self._merge_usage(usage, raw_usage)
        context.response = response
        context.usage = raw_usage
        context.tool_calls = []
        reasoning_text, response.content = extract_reasoning(
            response.reasoning_content,
            response.thinking_blocks,
            response.content,
        )
        if reasoning_text and not context.streamed_reasoning:
            await hook.emit_reasoning(reasoning_text)
            await hook.emit_reasoning_end()
            context.streamed_reasoning = True
        clean = hook.finalize_content(context, response.content)
        if response.finish_reason != "stop" or response.has_tool_calls or is_blank_text(clean):
            logger.warning(
                "Unknown-tool finalization returned finish_reason='{}' with {} tool call(s); "
                "retaining tool error",
                response.finish_reason,
                len(response.tool_calls),
            )
            return recorded, None, usage
        return recorded, clean, usage

    async def _try_finalize_after_max_iterations(
        self,
        spec: AgentRunSpec,
        hook: AgentHook,
        messages: list[dict[str, Any]],
        usage: LLMUsage | None,
        *,
        request_state: ModelRequestState,
        round_usages: list[LLMUsage],
    ) -> tuple[str | None, LLMUsage | None, str | None]:
        compaction = request_state.compaction
        request_messages = (
            compaction.request_messages(messages)
            if compaction is not None
            else messages
        )
        note = build_budget_exhausted_finalization_message()
        retry_messages = [*request_messages, note]
        base_view = request_state.source.transcript if request_state.source is not None else None
        view = base_view.with_runtime(RuntimeNode(uuid.uuid4().hex, note)) if base_view is not None else None
        try:
            recorded = await self._request_no_tools(
                spec,
                retry_messages,
                request_state=request_state, source_view=view,
                transcript=messages if compaction is not None else None,
            )
        except Exception:
            if spec.source_writer is not None:
                raise
            logger.exception(
                "Budget-exhausted finalization failed for {}; using fallback",
                spec.session_key or "default",
            )
            return None, usage, None

        response = recorded.response
        raw_usage = self._record_request_usage(
            spec,
            request_state,
            response,
            recorded_response=recorded,
        )
        round_usages.append(raw_usage)
        usage = self._merge_usage(usage, raw_usage)
        if response.finish_reason == "error" or response.has_tool_calls:
            logger.warning(
                "Budget-exhausted finalization returned finish_reason='{}' "
                "with {} tool call(s) for {}; using fallback",
                response.finish_reason,
                len(response.tool_calls),
                spec.session_key or "default",
            )
            return None, usage, None

        context = AgentHookContext(
            iteration=spec.max_iterations,
            messages=messages,
            response=response,
            usage=raw_usage,
            session_key=spec.session_key,
        )
        clean = hook.finalize_content(context, response.content)
        if is_blank_text(clean):
            return None, usage, None
        return clean, usage, recorded.source_event_id

    async def _request_no_tools(
        self,
        spec: AgentRunSpec,
        messages: list[dict[str, Any]],
        *,
        request_state: ModelRequestState,
        transcript: list[dict[str, Any]] | None = None,
        source_view: SourceTranscript | None = None,
        tool_choice_none: bool = False,
        record_source_response: bool = True,
        normalize_provider_errors: bool = False,
    ) -> RecordedResponse:
        source_view = self._source_view(request_state, messages, source_view)
        messages, provider_context = await self.context_governor.prepare_request(
            request_state,
            messages,
            tool_definitions=None,
            transcript=transcript,
            source_view=source_view,
            stream=False,
            tool_choice='none' if tool_choice_none else None,
        )
        source_view = self._source_view(request_state, messages, request_state.source_view)
        timeout_s = self._resolve_llm_timeout_s(spec)
        recovery_used = False
        route_reprepared = False
        original_budget_error: FinalizedRequestBudgetExceeded | BackendContextOverflow | None = None
        recovery_failure_reason: str | None = None
        ticket: SourceRequestTicket | None = None
        while True:
            context_usage_receipt = (
                request_state.prepared_context_usage_epoch, request_state.prepared_context_window_tokens,
            )
            ticket = request_state.source.issue(source_view) if request_state.source is not None and source_view is not None else None
            kwargs = self._build_request_kwargs(spec, messages, tools=None)
            if tool_choice_none:
                kwargs["tool_choice"] = "none"
            coro = spec.runtime.provider.chat_with_retry(
                **kwargs,
                provider_context=provider_context,
            )
            try:
                response = (
                    await coro
                    if timeout_s is None
                    else await asyncio.wait_for(coro, timeout=timeout_s)
                )
                if response.finish_reason == "error":
                    overflow = BackendContextOverflow.from_report(
                        response.error_status_code, response.error_code,
                        response.error_type, response.content,
                    )
                    if overflow is not None:
                        raise overflow
            except asyncio.TimeoutError:
                response = LLMResponse(
                    content=f"Error calling LLM: timed out after {timeout_s:g}s",
                    finish_reason="error",
                    error_kind="timeout",
                )
                break
            except (FinalizedRequestBudgetExceeded, BackendContextOverflow) as exc:
                if ticket is not None and request_state.source is not None:
                    request_state.source.discard(ticket)
                    ticket = None
                if original_budget_error is None:
                    original_budget_error = exc
                elif recovery_used:
                    recovery_failure_reason = (
                        'backend_context_overflow'
                        if isinstance(exc, BackendContextOverflow)
                        else 'local_estimated_admission'
                    )
                if not recovery_used:
                    recovered = await self.context_governor.recover_finalized_request(
                        request_state,
                        measurement=(
                            exc.measurement
                            if isinstance(exc, FinalizedRequestBudgetExceeded)
                            else None
                        ),
                        backend_overflow=(
                            exc if isinstance(exc, BackendContextOverflow) else None
                        ),
                        tool_definitions=None,
                        transcript=transcript,
                        source_view=source_view,
                        stream=False,
                        tool_choice='none' if tool_choice_none else None,
                        provider_context=self._recovery_provider_context(provider_context, exc),
                        rejected_input_tokens=(
                            exc.measurement.input_tokens
                            if isinstance(exc, FinalizedRequestBudgetExceeded)
                            and exc.measurement is not None
                            else (
                                exc.n_prompt_tokens
                                if isinstance(exc, BackendContextOverflow)
                                and type(exc.n_prompt_tokens) is int
                                and exc.n_prompt_tokens > 0
                                else None
                            )
                        ),
                    )
                    recovery_failure_reason = recovered.unavailable_reason
                    if recovered.recovered:
                        assert recovered.prepared_messages is not None
                        messages, provider_context = (
                            recovered.prepared_messages,
                            recovered.provider_context,
                        )
                        source_view = self._source_view(
                            request_state, messages, request_state.source_view,
                        )
                        recovery_used = True
                        continue
                response = _prompt_budget_error_response(
                    original_budget_error,
                    recovery_failure_reason,
                )
                break
            except ProviderRouteChanged as exc:
                if ticket is not None and request_state.source is not None:
                    request_state.source.discard(ticket)
                    ticket = None
                if route_reprepared:
                    response = LLMResponse(
                        content="Error: provider route changed during dispatch.",
                        finish_reason="error",
                        error_kind="invalid_request",
                        error_should_retry=False,
                    )
                    break
                if not isinstance(provider_context, ProviderCallContext):
                    response = LLMResponse(
                        content="Error: provider route changed during dispatch.",
                        finish_reason="error",
                        error_kind="invalid_request",
                        error_should_retry=False,
                    )
                    break
                route_reprepared = True
                messages, provider_context, route_error = await self._reprepare_route_after_change(
                    request_state,
                    messages,
                    provider_context,
                    exc,
                    transcript=transcript,
                    source_view=source_view,
                )
                if route_error is not None:
                    response = route_error
                    break
                source_view = self._source_view(
                    request_state, messages, request_state.source_view,
                )
                continue
            except ProviderRequestRejected as exc:
                if ticket is not None and request_state.source is not None:
                    request_state.source.discard(ticket)
                    ticket = None
                logger.warning("Provider request rejected before completion reason={}", exc.reason)
                response = LLMResponse(
                    content="Error: provider request could not be prepared.",
                    finish_reason="error",
                    error_kind=(
                        "payload_too_large"
                        if isinstance(exc, RequestPayloadBytesExceeded)
                        else "invalid_request"
                    ),
                    error_should_retry=False,
                )
                break
            except Exception as exc:
                if not normalize_provider_errors:
                    if ticket is not None and request_state.source is not None:
                        request_state.source.discard(ticket)
                        ticket = None
                    raise
                response = LLMResponse(
                    content=f"Error calling LLM: {type(exc).__name__}: {exc}",
                    finish_reason="error",
                    error_kind="provider",
                )
                break
            except BaseException:
                if ticket is not None and request_state.source is not None:
                    request_state.source.discard(ticket)
                    ticket = None
                raise
            break
        recorded = self._record_and_settle(
            spec,
            request_state,
            ticket,
            response,
            no_tools=True,
            record_source_response=record_source_response,
            context_usage_receipt=context_usage_receipt,
        )
        await self.context_governor.summarize_provider_compaction(
            request_state,
            response,
            current_request_boundary=(len(transcript) if transcript is not None else None),
        )
        request_state.provider_compaction_applied |= response.provider_compaction_applied
        return recorded

    @staticmethod
    def _surface_definitions(
        spec: AgentRunSpec, bindings: ToolRegistry,
    ) -> list[dict[str, Any]]:
        """Prepare the captured schemas for the current provider."""
        surface = spec.tool_surface
        if surface is None:
            return bindings.get_definitions()
        return surface.definitions_for_provider(
            spec.runtime.provider, spec.runtime.model, registry=bindings,
        )

    @staticmethod
    def _resolve_llm_timeout_s(spec: AgentRunSpec) -> float | None:
        """Resolve the wall-clock limit shared by every model request path."""
        timeout_s = spec.llm_timeout_s
        if timeout_s is None:
            # Default to a finite timeout to avoid per-session lock starvation when an LLM
            # request hangs indefinitely (e.g. gateway/network stall).
            # Set KOHAKU_LLM_TIMEOUT_S=0 to disable.
            raw = os.environ.get("KOHAKU_LLM_TIMEOUT_S", "300").strip()
            try:
                timeout_s = float(raw)
            except (TypeError, ValueError):
                timeout_s = 300.0
        return timeout_s if timeout_s > 0 else None

    @staticmethod
    def _budget_exhausted_finalization_messages(
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        retry_messages = list(messages)
        retry_messages.append(build_budget_exhausted_finalization_message())
        return retry_messages

    @staticmethod
    def _max_iterations_fallback(spec: AgentRunSpec) -> str:
        if spec.max_iterations_message:
            return spec.max_iterations_message.format(
                max_iterations=spec.max_iterations,
            )
        return render_template(
            "agent/max_iterations_message.md",
            strip=True,
            max_iterations=spec.max_iterations,
        )

    def _usage_or_estimate(
        self,
        spec: AgentRunSpec,
        messages: list[dict[str, Any]],
        response: LLMResponse,
        *,
        tool_definitions: list[dict[str, Any]] | None,
    ) -> LLMUsage:
        usage = response.usage
        if response.finish_reason == "error":
            if usage is None or usage.total_tokens == 0:
                usage = LLMUsage.empty_request()
        elif usage is None or usage.total_tokens == 0:
            usage = self._estimate_response_usage(
                spec,
                messages,
                response,
                tool_definitions=tool_definitions,
            )
        return usage.with_timing(
            generation_ms=response.generation_ms,
            ttft_ms=response.ttft_ms,
        )

    def _record_request_usage(
        self,
        spec: AgentRunSpec,
        state: ModelRequestState,
        response: LLMResponse,
        *,
        recorded_response: RecordedResponse | None = None,
    ) -> LLMUsage:
        assert state.messages is not None
        state.local_usage_anchor = None
        state.prompt_usage_anchor = None
        state.usage = self._usage_or_estimate(
            spec,
            state.messages,
            response,
            tool_definitions=state.tool_definitions,
        )
        if (
            recorded_response is not None
            and recorded_response.response is response
            and recorded_response.context_usage_epoch == state.context_usage_epoch
            and state.usage.context_tokens is not None
        ):
            window_tokens = (
                recorded_response.context_window_tokens
                if recorded_response.context_window_tokens is not None
                else (
                    response.context_window_tokens
                    if type(response.context_window_tokens) is int
                    and response.context_window_tokens > 0
                    else None
                )
            )
            state.context_usage = ContextUsageSnapshot(
                state.usage.context_tokens, window_tokens,
            )
        leaf = TokenMeter.unwrap_anchor_provider(spec.runtime.provider)
        reported = response.usage
        receipt = response.local_usage_receipt
        anchor_common_ok = (
            recorded_response is not None
            and recorded_response.response is response
            and recorded_response.local_usage_anchor_eligible
            and response.finish_reason in {"stop", "tool_calls", "function_call"}
            and response.error_kind is None
            and reported is not None
            and reported.source == "reported"
            and reported.request_count == 1
            and reported.input_tokens > 0
            and reported.reported_tokens > 0
            and reported.estimated_tokens == 0
        )
        if anchor_common_ok and reported is not None:
            actual_provider = response.response_provider or getattr(leaf, "provider_name", None)
            actual_model = response.response_model or getattr(spec.runtime, "model", None)
            if (
                isinstance(actual_provider, str)
                and actual_provider
                and isinstance(actual_model, str)
                and actual_model
            ):
                state.prompt_usage_anchor = PromptUsageAnchor(
                    provider_name=actual_provider,
                    model=actual_model,
                    projection_epoch=(
                        state.source.projection_epoch if state.source is not None else None
                    ),
                    anchored_message_count=len(state.messages),
                    anchored_prefix_digest=prompt_prefix_digest(
                        state.messages,
                        state.tool_definitions,
                    ),
                    prompt_tokens=reported.input_tokens,
                    output_tokens=reported.output_tokens,
                    reasoning_tokens=reported.reasoning_tokens,
                )
        if (
            anchor_common_ok
            and getattr(leaf, "supports_usage_anchor", False) is True
            and type(receipt) is LocalRequestUsageReceipt
            and reported is not None
        ):
            state.local_usage_anchor = LocalUsageAnchor(
                receipt=receipt,
                prompt_tokens=reported.input_tokens,
                projection_epoch=(
                    state.source.projection_epoch if state.source is not None else None
                ),
                output_tokens=reported.output_tokens,
                reasoning_tokens=reported.reasoning_tokens,
            )
        return state.usage

    def _estimate_response_usage(
        self,
        spec: AgentRunSpec,
        messages: list[dict[str, Any]],
        response: LLMResponse,
        *,
        tool_definitions: list[dict[str, Any]] | None,
    ) -> LLMUsage:
        prompt_tokens, _ = estimate_prompt_tokens_chain(
            spec.runtime.provider,
            spec.runtime.model,
            messages,
            tool_definitions,
        )
        assistant_message = build_assistant_message(
            response.content or "",
            tool_calls=[tc.to_openai_tool_call() for tc in response.tool_calls],
            reasoning_content=response.reasoning_content,
            thinking_blocks=response.thinking_blocks,
            reasoning_replay=response.reasoning_replay,
        )
        completion_tokens = estimate_message_tokens(assistant_message)
        return LLMUsage.estimated(
            input_tokens=max(0, prompt_tokens),
            output_tokens=max(0, completion_tokens),
        )

    @staticmethod
    def _merge_usage(
        left: LLMUsage | None,
        right: LLMUsage | None,
    ) -> LLMUsage | None:
        if left is None:
            return right
        if right is None:
            return left
        return left + right

    async def _emit_checkpoint(
        self,
        spec: AgentRunSpec,
        payload: dict[str, Any],
    ) -> None:
        callback = spec.checkpoint_callback
        if callback is not None:
            await callback(strip_checkpoint_reasoning_replay(payload))

    @staticmethod
    def _append_final_message(messages: list[dict[str, Any]], content: str | None) -> None:
        if not content:
            return
        if (
            messages
            and messages[-1].get("role") == "assistant"
            and not messages[-1].get("tool_calls")
        ):
            if messages[-1].get("content") == content:
                return
            messages[-1] = build_assistant_message(content)
            return
        messages.append(build_assistant_message(content))

    @staticmethod
    def _append_model_error_placeholder(messages: list[dict[str, Any]]) -> None:
        if messages and messages[-1].get("role") == "assistant" and not messages[-1].get("tool_calls"):
            return
        messages.append(build_assistant_message(_PERSISTED_MODEL_ERROR_PLACEHOLDER))
