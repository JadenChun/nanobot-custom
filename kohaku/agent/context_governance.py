"""Model-message governance and compaction for agent runner requests.

This module owns model-facing message shaping, request pressure, H/delta
compaction state, and tool-result content normalization. It may return copied
messages or persisted-result placeholders, but it must not mutate an existing
session history list in place.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import uuid4

from loguru import logger

from kohaku.agent.context import TranscriptInput
from kohaku.agent.message_content import normalize_tool_result_content
from kohaku.context.budget import PromptUsageAnchor, TokenMeter
from kohaku.context.tool_result_gate import ToolResultGate
from kohaku.events import NO_EVENTS, ContextCompactionEvent, EventSink
from kohaku.providers.base import (
    ContextUsageSnapshot,
    GenerationSettings,
    LLMResponse,
    LLMUsage,
    ProviderCallContext,
)
from kohaku.providers.image_history import recent_image_messages
from kohaku.providers.native_compaction import NativeCompaction
from kohaku.providers.provider_policy import RequestAccountingPolicy
from kohaku.providers.request_budget import (
    DEFAULT_FINALIZED_REQUEST_SAFETY_BUFFER,
    BackendContextOverflow,
    LocalUsageAnchor,
    PreparedRequestBudgetPreview,
    PreparedRequestRoute,
    TransportIdentity,
    TransportMeasurement,
    derive_provider_request_limits,
)
from kohaku.runtime_context import (
    RUNTIME_CONTEXT_MESSAGE_META,
    detach_runtime_context,
    merge_runtime_history_markers,
    reattach_runtime_context,
)
from kohaku.session.artifact_projection import ArtifactProjector
from kohaku.session.checkpoint_admission import CheckpointAdmission
from kohaku.session.history_visibility import is_hidden_history_message
from kohaku.session.source import SourceValidationError, prefix_digest
from kohaku.session.source_compaction import SourceCompactionCandidate
from kohaku.session.source_projection import CheckpointNode, RuntimeNode, SourceNode
from kohaku.session.source_request import RequestNode, SourceTranscript
from kohaku.session.summary import (
    SUMMARY_CONTINUATION_TEXT,
    SessionSummaryCheckpoint,
)
from kohaku.utils.helpers import estimate_message_tokens as estimate_message_tokens
from kohaku.utils.helpers import find_legal_message_start
from kohaku.utils.runtime import ensure_nonempty_tool_result

if TYPE_CHECKING:
    from kohaku.agent.tools.registry import ToolRegistry
    from kohaku.providers.base import LLMProvider
    from kohaku.session.checkpoint_dependencies import SummaryDependencyProof
    from kohaku.session.source_request import SourceRequestLedger
    from kohaku.session.source_store import SourceSnapshot
    from kohaku.session.turn_writer import SourceTurnWriter
    from kohaku.utils.llm_runtime import LLMRuntime

TranscriptBuilder = Callable[[TranscriptInput], list[dict[str, Any]]]
HistoryConsolidator = Callable[
    [list[dict[str, Any]], str | None],
    Awaitable[str | None],
]
ProviderCompactionConsolidator = Callable[
    [NativeCompaction, list[dict[str, Any]], str | None],
    Awaitable[str | None],
]

estimate_prompt_tokens_chain = TokenMeter.estimate_messages_tokens


SNIP_SAFETY_BUFFER = DEFAULT_FINALIZED_REQUEST_SAFETY_BUFFER
# read_file has its own bound; exempt it to avoid persist->read->persist loops.
BACKFILL_CONTENT = "[Tool result unavailable — call was interrupted or lost]"
PLACEHOLDER_TEXTS = frozenset({
    "[Previous assistant message omitted.]",
})


class ContextWindowExceededError(RuntimeError):
    """Raised before a locally fitted request that still exceeds its budget."""

    def __init__(
        self,
        *,
        session_key: str | None,
        estimated_tokens: int,
        input_budget: int,
        source: str,
    ) -> None:
        self.session_key = session_key
        self.estimated_tokens = estimated_tokens
        self.input_budget = input_budget
        self.source = source
        super().__init__(
            "Model input still exceeds the local context budget after request fitting "
            f"for {session_key or 'default'}: {estimated_tokens}/{input_budget} via {source}"
        )


class SourceCompactionUnavailableError(RuntimeError):
    """A bounded summary cannot be prepared or completed for this request."""

    def __init__(
        self,
        message: str,
        *,
        reason: str = 'no_progress',
        error_status_code: int | None = None,
        error_category: str | None = None,
    ) -> None:
        self.reason = reason
        self.error_status_code = error_status_code
        self.error_category = error_category
        super().__init__(message)

    @property
    def is_provider_failure(self) -> bool:
        return self.reason in {
            'summary_provider_error',
            'summary_idle_timeout',
            'summary_overall_timeout',
        }

    def public_error_kind(self) -> str:
        if (
            self.reason in {'summary_idle_timeout', 'summary_overall_timeout'}
            or self.error_category == 'timeout'
        ):
            return 'timeout'
        if self.error_category == 'quota_billing':
            return 'billing'
        if self.error_category == 'connection':
            return 'connection'
        if self.error_category == 'rate_limit' or self.error_status_code == 429:
            return 'rate_limit'
        if (
            self.error_category in {'server_error', 'overloaded'}
            or (self.error_status_code is not None and self.error_status_code >= 500)
        ):
            return 'server'
        return 'unknown'

    def user_message(self) -> str:
        if self.reason in {'summary_idle_timeout', 'summary_overall_timeout'}:
            return (
                'Context compaction timed out while waiting for the model provider. '
                'Try again or switch to a faster model.'
            )
        if self.reason == 'summary_provider_error':
            if self.error_status_code == 404:
                return (
                    'Context compaction failed because the model provider returned HTTP 404 '
                    '(model or endpoint not found). Check the configured model name and provider '
                    'status, then try again.'
                )
            if self.error_status_code in {401, 403} or self.error_category == 'auth':
                status_detail = (
                    f' (HTTP {self.error_status_code})'
                    if self.error_status_code is not None
                    else ''
                )
                return (
                    f'Context compaction failed due to an authentication error{status_detail}. '
                    'Check the provider credentials, then try again.'
                )
            if self.error_status_code is not None:
                return (
                    f'Context compaction failed because the model provider returned HTTP '
                    f'{self.error_status_code}. Check the provider configuration or service '
                    'status, then try again.'
                )
            return (
                'Context compaction failed because the model provider returned an error. '
                'Check the provider configuration or service status, then try again.'
            )
        return 'Compaction could not fit the session history.'


def _tool_call_name_is_valid(tool_call: Any) -> bool:
    """Whether a persisted OpenAI-style tool_call carries a usable name.

    Mirrors ``ToolCallRequest.has_valid_name`` for the dict shape stored in
    message history: a degenerate call with ``name=None`` / ``""`` cannot be
    executed and is rejected by upstream APIs if replayed.
    """
    if not isinstance(tool_call, dict):
        return False
    tool_call_data = cast(dict[str, Any], tool_call)
    fn = tool_call_data.get("function")
    name = cast(dict[str, Any], fn).get("name") if isinstance(fn, dict) else tool_call_data.get("name")
    return isinstance(name, str) and bool(name)


@dataclass(slots=True)
class ContextGovernanceConfig:
    provider: LLMProvider
    model: str
    tools: ToolRegistry
    workspace: Path | None
    session_key: str | None
    max_tool_result_chars: int
    context_window_tokens: int | None = None
    max_tokens: int | None = None
    generation: GenerationSettings | None = None
    preserve_source: bool = False


@dataclass(slots=True)
class ContextCompactionState:
    """Track accepted provider input H separately from the unsent delta."""

    raw_messages: list[dict[str, Any]]
    accepted_messages: list[dict[str, Any]]
    raw_accepted_boundary: int
    active_summary: str | None
    transcript_input: TranscriptInput
    transcript_builder: TranscriptBuilder
    consolidate_history: HistoryConsolidator
    consolidate_provider_compaction: ProviderCompactionConsolidator | None
    summary_checkpoint: SessionSummaryCheckpoint | None = None

    @classmethod
    def from_transcript(
        cls,
        transcript_input: TranscriptInput,
        transcript_builder: TranscriptBuilder,
        consolidate_history: HistoryConsolidator | None,
        consolidate_provider_compaction: ProviderCompactionConsolidator | None,
    ) -> tuple[list[dict[str, Any]], ContextCompactionState | None]:
        """Build the raw transcript and its initial H/delta boundary."""
        messages = list(transcript_builder(transcript_input))
        if consolidate_history is None:
            return messages, None
        accepted_history_boundary = len(messages) - (
            1 if transcript_input.current_message is not None else 0
        )
        return messages, cls(
            raw_messages=messages,
            accepted_messages=deepcopy(messages[:accepted_history_boundary]),
            raw_accepted_boundary=accepted_history_boundary,
            active_summary=(
                transcript_input.session_summary["text"]
                if transcript_input.session_summary is not None
                else None
            ),
            transcript_input=transcript_input,
            transcript_builder=transcript_builder,
            consolidate_history=consolidate_history,
            consolidate_provider_compaction=consolidate_provider_compaction,
        )

    def request_messages(
        self,
        raw_messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        return [
            *deepcopy(self.accepted_messages),
            *deepcopy(raw_messages[self.raw_accepted_boundary:]),
        ]

    def delta_after_accepted(
        self,
        request_messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        return deepcopy(request_messages[len(self.accepted_messages):])

    def accept_request(
        self,
        model_messages: list[dict[str, Any]],
        *,
        raw_boundary: int,
    ) -> None:
        """Advance H after the provider has received one request."""
        self.accepted_messages = deepcopy(model_messages)
        self.raw_accepted_boundary = raw_boundary


@dataclass(slots=True)
class SourceCompactionMetrics:
    scope: str
    before_tokens: int
    boundary: int = 0
    after_tokens: int | None = None
    calls: int = 0
    usage: LLMUsage | None = None
    usage_unknown: bool = False
    status: str = 'started'
    latency_ms: int = 0
    failure_reason: str | None = None
    root_reason: str | None = None
    prefix_mode: str | None = None
    prefix_fallback_reason: str | None = None
    prefix_source_nodes: int = 0
    prefix_estimated_tokens: int | None = None
    converted_prefix_match: bool | None = None
    payload_bytes: int | None = None
    selected_capacity: int | None = None
    completion_reserve: int | None = None
    safety_buffer: int | None = None
    measurement_source: str | None = None
    summary_generation_allowance: int | None = None
    summary_retained_tokens: int | None = None
    summary_reserve_tokens: int | None = None
    flatten_level: int | None = None
    nudge_used: bool = False
    failure_status_code: int | None = None
    failure_error_category: str | None = None


@dataclass(frozen=True, slots=True)
class SourceRecoveryOutcome:
    """One bounded recovery result or a content-free reason it was unavailable."""

    prepared_messages: list[dict[str, Any]] | None
    provider_context: ProviderCallContext | None
    root_reason: Literal['local_estimated_admission', 'backend_context_overflow']
    unavailable_reason: str | None = None

    @property
    def recovered(self) -> bool:
        return self.prepared_messages is not None and self.unavailable_reason is None


@dataclass(slots=True)
class SourceCompactionState:
    """Invocation-owned publication state; local scopes never write root metadata."""

    writer: SourceTurnWriter
    runtime: LLMRuntime
    raw_messages: list[dict[str, Any]]
    stream_id: str | None
    admission: CheckpointAdmission = field(default_factory=CheckpointAdmission)
    local_boundary: int = 0
    local_checkpoint: CheckpointNode | None = None
    artifact_projection_unavailable: bool = False
    attempts: list[SourceCompactionMetrics] = field(default_factory=list)
    idle_timeout_seconds: float = 45.0
    overall_timeout_seconds: float = 120.0
    pressure_trigger_ratio: float = 0.80
    target_ratio: float = 0.50
    summary_generation_tokens: int | None = None
    max_append_segments: int = 3
    summary_retained_tokens: int | None = None
    on_checkpoint: Callable[[SourceSnapshot], None] | None = None


@dataclass(frozen=True)
class SourceCompactionAttempt:
    candidate: SourceCompactionCandidate
    projection_epoch: int
    request_notes: tuple[RuntimeNode, ...]
    tool_definitions: list[dict[str, Any]] | None


@dataclass(slots=True)
class ModelRequestState:
    """Context state shared by every provider request in one runner turn."""

    config: ContextGovernanceConfig
    usage: LLMUsage | None = None
    local_usage_anchor: LocalUsageAnchor | None = field(default=None, repr=False)
    prompt_usage_anchor: PromptUsageAnchor | None = field(default=None, repr=False)
    messages: list[dict[str, Any]] | None = None
    tool_definitions: list[dict[str, Any]] | None = None
    compaction: ContextCompactionState | None = None
    source: SourceRequestLedger | None = None
    source_view: SourceTranscript | None = None
    source_compaction: SourceCompactionState | None = None
    artifact_projector: ArtifactProjector | None = None
    provider_compaction_applied: bool = False
    events: EventSink = NO_EVENTS
    prepared_stream: bool = False
    prepared_tool_choice: str | dict[str, Any] | None = None
    context_usage_epoch: int = 0
    context_usage: ContextUsageSnapshot | None = None
    prepared_context_usage_epoch: int | None = None
    prepared_context_window_tokens: int | None = None

    def invalidate_context_usage(self) -> None:
        """A committed replacement invalidates observations, not spending history."""
        self.context_usage_epoch += 1
        self.context_usage = ContextUsageSnapshot(None, None)

    def capture_prepared_context_usage(self, context: ProviderCallContext) -> None:
        """Keep one receipt, only after the final payload/route has been prepared."""
        from kohaku.providers.fallback_provider import FallbackProvider

        route = context.selected_route
        provider = self.config.provider
        if isinstance(provider, FallbackProvider):
            window = provider.context_usage_window_for_route(route)
        else:
            window = (route.context_window_tokens if route is not None and route.purpose == "main"
                      else self.config.context_window_tokens)
        self.prepared_context_usage_epoch = self.context_usage_epoch
        self.prepared_context_window_tokens = window if type(window) is int and window > 0 else None


class ContextGovernor:
    """Own model-request context while preserving persisted history."""

    @staticmethod
    def admit_source_checkpoint(state: ModelRequestState, view: SourceTranscript, *,
                                tool_definitions: list[dict[str, Any]] | None) -> SourceTranscript:
        from kohaku.agent.tools.artifact import ReadArtifactTool

        source, compaction = state.source, state.source_compaction
        if source is None or compaction is None:
            return view
        if source.has_pending_requests:
            raise SourceValidationError('Cannot admit checkpoint with pending requests')
        notes = source.validate_view(view)
        active, epoch = source.transcript, source.projection_epoch
        if compaction.raw_messages != active.messages():
            raise SourceValidationError('Checkpoint admission differs from runner transcript')
        admission = compaction.admission
        tool = state.config.tools.get('read_artifact')
        if type(tool) is ReadArtifactTool:
            if tool.reader.writer is not compaction.writer:
                raise SourceValidationError('Checkpoint verifier differs from source invocation')
            if admission.reader is None:
                admission.reader = tool.reader
        enabled = (type(tool) is ReadArtifactTool and tool.reader is admission.reader and any(
            definition.get('type') == 'function'
            and definition.get('function', {}).get('name') == 'read_artifact'
            for definition in tool_definitions or []))
        snapshot = compaction.writer.owner.read_snapshot()
        updated = active
        if not admission.initialized:
            if compaction.stream_id is None:
                updated = admission.select(snapshot, active)
            else:
                admission.initialized = True
        checkpoint = admission.checkpoint if compaction.stream_id is None else compaction.local_checkpoint
        if checkpoint is not None and checkpoint.artifact_references:
            if not admission.validate_dependencies(snapshot, updated, enabled=enabled, checkpoint=checkpoint):
                updated = source.recovery_transcript
                admission.reject()
                compaction.local_boundary, compaction.local_checkpoint = 0, None
        source.validate_transcript(updated)
        if (source.has_pending_requests or source.projection_epoch != epoch or source.transcript != active
                or compaction.raw_messages != active.messages()):
            raise SourceValidationError('Source projection changed during checkpoint admission')
        if updated != active:
            source.replace_projection(updated)
            compaction.raw_messages[:] = updated.messages()
            state.usage = None
            state.invalidate_context_usage()
            state.local_usage_anchor = None
            state.prompt_usage_anchor = None
            state.messages = None
            state.source_view = None
            state.tool_definitions = None
        return updated.with_runtime(*notes)

    @staticmethod
    def project_source_artifacts(state: ModelRequestState, view: SourceTranscript, *,
                                 tool_definitions: list[dict[str, Any]] | None) -> SourceTranscript:
        from kohaku.agent.tools.artifact import ReadArtifactTool

        source, compaction = state.source, state.source_compaction
        if source is None or compaction is None:
            return view
        tool = state.config.tools.get('read_artifact')
        if state.artifact_projector is None and type(tool) is ReadArtifactTool:
            if tool.reader.writer is not compaction.writer:
                raise SourceValidationError('Artifact projector does not match source invocation')
            state.artifact_projector = ArtifactProjector(
                tool.reader, max_chars=state.config.max_tool_result_chars,
            )
        projector = state.artifact_projector
        if source.has_pending_requests:
            raise SourceValidationError('Cannot offload with an outstanding request ticket')
        notes = source.validate_view(view)
        active, epoch = source.transcript, source.projection_epoch
        if compaction.raw_messages != active.messages():
            raise SourceValidationError('Artifact projection differs from runner transcript')
        had_projected = any(
            isinstance(node, SourceNode) and node.artifact_bindings for node in active.nodes
        )
        if had_projected and projector is None:
            raise SourceValidationError('Artifact projection lacks admitted verifier')
        enabled = (
            projector is not None and type(tool) is ReadArtifactTool and tool.reader is projector.reader
            and any(
                definition.get('type') == 'function'
                and definition.get('function', {}).get('name') == 'read_artifact'
                for definition in tool_definitions or []
            )
        )
        projected = (
            projector.prepare(active, enabled=enabled)
            if projector is not None and (enabled or had_projected) else active
        )
        compaction.artifact_projection_unavailable = had_projected and not any(
            isinstance(node, SourceNode) and node.artifact_bindings for node in projected.nodes
        )
        gate = ToolResultGate(
            state.config.workspace, state.config.session_key, state.config.max_tool_result_chars,
        )
        updated_nodes: list[RequestNode] = []
        for node in projected.nodes:
            if (isinstance(node, SourceNode) and node.message.get('role') == 'tool'
                    and not node.artifact_bindings):
                message = node.message
                content = gate.normalize(
                    node.event_id, str(message.get('name') or ''), message.get('content'),
                )
                if content != message.get('content'):
                    node = replace(node, message={**message, 'content': content})
            updated_nodes.append(node)
        updated = SourceTranscript(tuple(updated_nodes))
        source.validate_transcript(updated)
        if (source.has_pending_requests or source.projection_epoch != epoch or source.transcript != active
                or compaction.raw_messages != active.messages()):
            raise SourceValidationError('Source projection changed during artifact publication')
        if updated != active:
            source.replace_projection(updated)
            compaction.raw_messages[:] = updated.messages()
            state.usage = None
            state.invalidate_context_usage()
            state.local_usage_anchor = None
            state.prompt_usage_anchor = None
        return updated.with_runtime(*notes)

    @staticmethod
    def capture_source_compaction(state: ModelRequestState, view: SourceTranscript, *,
                                  tool_definitions: list[dict[str, Any]] | None) -> SourceCompactionAttempt:
        source, compaction = state.source, state.source_compaction
        if source is None or compaction is None or source.has_pending_requests:
            raise SourceValidationError('Source compaction requires a quiescent request ledger')
        notes = source.validate_view(view)
        active = source.transcript
        if compaction.raw_messages != active.messages():
            raise SourceValidationError('Runner transcript differs from active source projection')
        candidate = SourceCompactionCandidate.capture(compaction.writer.owner.read_snapshot(), active,
            eligible_ids=source.eligible_ids, stream_id=compaction.stream_id,
            local_boundary=compaction.local_boundary, local_checkpoint=compaction.local_checkpoint,
            accepted_boundary=compaction.admission.boundary, accepted_checkpoint=compaction.admission.checkpoint)
        return SourceCompactionAttempt(candidate, source.projection_epoch, notes, deepcopy(tool_definitions))

    @staticmethod
    def _dependency_reader(state: ModelRequestState, attempt: SourceCompactionAttempt):
        """Return the exact reader and retrieval schema carried by the main request."""
        from kohaku.agent.tools.artifact import ReadArtifactTool

        compaction = state.source_compaction
        if compaction is None:
            raise SourceValidationError('Source compaction state is unavailable')
        tool = state.config.tools.get('read_artifact')
        if type(tool) is not ReadArtifactTool or tool.reader.writer is not compaction.writer:
            raise SourceValidationError('Dependent source compaction requires an admitted artifact reader')
        if not ContextGovernor._has_active_retrieval_schema(state, attempt):
            raise SourceValidationError('Dependent source compaction requires the active retrieval schema')
        candidate = attempt.candidate
        if candidate.stream_id is None:
            if tool.reader.mode != 'root_history' or compaction.writer.parent_stream_id is not None:
                raise SourceValidationError('Dependent root compaction requires root reader admission')
        elif tool.reader.mode != 'isolated_stream' or compaction.writer.stream_id != candidate.stream_id:
            raise SourceValidationError('Dependent local compaction requires isolated reader admission')
        return tool.reader

    @staticmethod
    def _has_active_retrieval_schema(state: ModelRequestState,
                                     attempt: SourceCompactionAttempt) -> bool:
        from kohaku.agent.tools.artifact import ReadArtifactTool

        tool = state.config.tools.get('read_artifact')
        return (type(tool) is ReadArtifactTool and attempt.tool_definitions is not None
                and any(definition == tool.to_schema() for definition in attempt.tool_definitions))

    @staticmethod
    def _preflight_summary_dependencies(state: ModelRequestState, attempt: SourceCompactionAttempt,
                                        proof: SummaryDependencyProof) -> None:
        """Validate dependencies under the blob lock immediately before transport."""
        from kohaku.session.checkpoint_dependencies import (
            derive_summary_references,
            validate_summary_dependencies,
        )

        source, compaction = state.source, state.source_compaction
        if source is None or compaction is None or source.has_pending_requests:
            raise SourceValidationError('Source projection changed during compaction')
        if (source.projection_epoch != attempt.projection_epoch
                or source.transcript != attempt.candidate.transcript
                or compaction.raw_messages != attempt.candidate.transcript.messages()
                or compaction.stream_id != attempt.candidate.stream_id):
            raise SourceValidationError('Source projection changed during compaction')
        compaction.writer.owner.validate_dispatch()
        references = derive_summary_references(proof, attempt.candidate.snapshot)
        if not references:
            return
        reader = ContextGovernor._dependency_reader(state, attempt)

        with reader.store.transaction() as blobs:
            with reader.writer.store.execution_transaction(reader.writer.owner.key,
                                       reader.writer.owner):
                current = reader.writer.owner.read_snapshot()
                validate_summary_dependencies(proof, current, reader, blobs)

    def publish_source_compaction(self, state: ModelRequestState, attempt: SourceCompactionAttempt, *,
                                  boundary: int, summary: str,
                                  auxiliary_usage: dict[str, int] | None,
                                  retained_text_tokens: int | None = None,
                                  proof: SummaryDependencyProof | None = None,
                                  stream: bool = False,
                                  tool_choice: str | dict[str, Any] | None = None,
                                  provider_context: ProviderCallContext | None = None,
                                  deadline_monotonic: float | None = None,
                                  producing_runtime: LLMRuntime | None = None) -> SourceTranscript:
        """Validate the complete payload, commit under captured CAS, then publish.

        There is no await between durable publication and replacing the ledger/raw
        list. A failure never retries generation, refreshes CAS, or edits source.
        """
        source, compaction = state.source, state.source_compaction
        if source is None or compaction is None:
            raise SourceValidationError('Source compaction state is unavailable')
        candidate = attempt.candidate
        if (source.has_pending_requests or source.projection_epoch != attempt.projection_epoch
                or source.transcript != candidate.transcript
                or compaction.raw_messages != candidate.transcript.messages()
                or compaction.stream_id != candidate.stream_id):
            raise SourceValidationError('Source projection changed during compaction')
        retained = 2048 if retained_text_tokens is None else retained_text_tokens
        if (type(retained) is not int or retained <= 0
                or not isinstance(cast(object, summary), str) or not summary.strip()
                or len(summary) > 64_000
                or TokenMeter.count_text(summary) > retained + max(1, retained // 10)):
            raise SourceValidationError('Invalid bounded source summary')
        if auxiliary_usage is not None and (not auxiliary_usage or any(
                type(value) is not int or value < 0 for value in auxiliary_usage.values())):
            raise SourceValidationError('Invalid source auxiliary usage')
        # Only the validated non-None proof branch can produce references, so
        # both later reference-bearing paths retain that same concrete proof.
        references: tuple[str, ...] = ()
        if proof is not None:
            from kohaku.session.checkpoint_dependencies import (
                SummaryDependencyProof,
                derive_summary_references,
            )

            if (type(proof) is not SummaryDependencyProof or proof.candidate != candidate
                    or not proof.chunks or proof.chunks[-1].evidence.boundary != boundary
                    or proof.chunks[-1].summary != summary):
                raise SourceValidationError('Source compaction proof does not match the final fold')
            references = derive_summary_references(proof, candidate.snapshot)
        elif ((candidate.previous_checkpoint is not None
               and candidate.previous_checkpoint.artifact_references)
              or candidate.summary_evidence(boundary).retrievals
              or candidate.summary_evidence(boundary).projections):
            raise SourceValidationError('Dependent source compaction requires a complete proof')
        checkpoint = CheckpointNode(uuid4().hex, summary, references)
        active = candidate.rebuild(boundary, checkpoint)
        # Validate local publication before any durable mutation.
        source.validate_transcript(active)
        view = active.with_runtime(*attempt.request_notes)
        source.validate_transcript(view)
        if deadline_monotonic is not None and asyncio.get_running_loop().time() >= deadline_monotonic:
            raise SourceCompactionUnavailableError(
                'Source compaction operation deadline expired before publication',
                reason='summary_overall_timeout',
            )
        prepared = self.ensure_request_fits(
            state.config,
            view.messages(),
            tool_definitions=attempt.tool_definitions,
            stream=stream,
            tool_choice=tool_choice,
            provider_context=provider_context,
        )
        writer = compaction.writer
        writer.owner.validate_dispatch()
        if deadline_monotonic is not None and asyncio.get_running_loop().time() >= deadline_monotonic:
            raise SourceCompactionUnavailableError(
                'Source compaction operation deadline expired before publication',
                reason='summary_overall_timeout',
            )
        captured = candidate.snapshot
        committed = None
        if candidate.stream_id is None:
            summary_runtime = producing_runtime or compaction.runtime
            proposal = {
                'schema_version': 2 if references else 1, 'digest_version': 1, 'summary_format_version': 1,
                'session_generation': captured.state.generation,
                'source_revision': captured.state.revision,
                'checkpoint_id': checkpoint.checkpoint_id,
                'parent_checkpoint_id': captured.state.checkpoint_id,
                'producing_model': summary_runtime.model,
                'producing_provider': summary_runtime.provider.provider_name,
                'digest_algorithm': 'sha256', 'created_at': datetime.now(timezone.utc).isoformat(),
                'summary': summary, 'artifact_references': list(references), 'boundary': boundary,
                'boundary_event_id': captured.events[boundary - 1]['_event_id'],
                'prefix_digest': prefix_digest(captured.events, boundary),
                'auxiliary_usage': auxiliary_usage,
                'projection_scope': 'root', 'projection_version': 1,
            }
            if references:
                reader = self._dependency_reader(state, attempt)
                configured = writer.store.with_artifact_store(reader.store)
                with reader.store.transaction() as blobs:
                    committed = configured.commit_dependent_context_checkpoint(
                        writer.owner.key, captured.state, proposal, cast(SummaryDependencyProof, proof),
                        owner=writer.owner, reader=reader, blobs=blobs,
                    )
            else:
                committed = writer.store.commit_context_checkpoint(
                    writer.owner.key, captured.state, proposal, owner=writer.owner,
                )
        elif references:
            from kohaku.session.checkpoint_dependencies import validate_summary_dependencies

            reader = self._dependency_reader(state, attempt)
            with reader.store.transaction() as blobs:
                with reader.writer.store.execution_transaction(reader.writer.owner.key,
                                           reader.writer.owner):
                    current = writer.owner.read_snapshot()
                    before, after = captured.state, current.state
                    if ((before.store_identity, before.session_key, before.incarnation, before.generation)
                            != (after.store_identity, after.session_key, after.incarnation, after.generation)
                            or [event for event in captured.events
                                if event.get('_stream_id') == candidate.stream_id]
                            != [event for event in current.events
                                if event.get('_stream_id') == candidate.stream_id]):
                        raise SourceValidationError('Local source changed during compaction')
                    validate_summary_dependencies(cast(SummaryDependencyProof, proof), current, reader, blobs)
        else:
            current = writer.owner.read_snapshot()
            before, after = captured.state, current.state
            if ((before.store_identity, before.session_key, before.incarnation, before.generation)
                    != (after.store_identity, after.session_key, after.incarnation, after.generation)
                    or [event for event in captured.events if event.get('_stream_id') == candidate.stream_id]
                    != [event for event in current.events if event.get('_stream_id') == candidate.stream_id]):
                raise SourceValidationError('Local source changed during compaction')
        source.replace_projection(active)
        compaction.raw_messages[:] = active.messages()
        compaction.admission.initialized = True
        if candidate.stream_id is None:
            compaction.admission.boundary, compaction.admission.checkpoint = boundary, checkpoint
            if committed is None:
                raise SourceValidationError('Source checkpoint commit did not return a snapshot')
            compaction.admission.fingerprint = committed.state.checkpoint_fingerprint
        if candidate.stream_id is not None:
            compaction.local_boundary, compaction.local_checkpoint = boundary, checkpoint
        state.source_view = view
        state.messages = deepcopy(prepared)
        state.tool_definitions = deepcopy(attempt.tool_definitions)
        state.usage = None
        state.invalidate_context_usage()
        state.local_usage_anchor = None
        state.prompt_usage_anchor = None
        if committed is not None and compaction.on_checkpoint is not None:
            try:
                compaction.on_checkpoint(committed)
            except Exception:
                logger.exception("Could not queue memory extraction after compaction.")
        return view

    @staticmethod
    def _safe_historical_prefix_envelope(body: dict[str, object]) -> bool:
        """Allow prefix reuse only for the fully converted function-tool surface."""
        if "functions" in body or "function_call" in body:
            return False
        raw_tools = body.get("tools")
        if raw_tools is None:
            tools: list[object] = []
        elif isinstance(raw_tools, list):
            tools = cast(list[object], raw_tools)
        else:
            return False
        for raw_tool in tools:
            if not isinstance(raw_tool, dict):
                return False
            tool = cast(dict[str, object], raw_tool)
            if set(tool) - {"type", "function"} or tool.get("type") != "function":
                return False
            raw_function = tool.get("function")
            if not isinstance(raw_function, dict):
                return False
            function = cast(dict[str, object], raw_function)
            if (
                set(function) - {"name", "description", "parameters", "strict"}
                or not isinstance(function.get("name"), str)
                or ("description" in function and not isinstance(function["description"], str))
                or ("parameters" in function and not isinstance(function["parameters"], dict))
                or ("strict" in function and type(function["strict"]) is not bool)
            ):
                return False
        choice = body.get("tool_choice")
        if choice is not None:
            if isinstance(choice, str):
                if choice not in {"auto", "none", "required"}:
                    return False
            elif isinstance(choice, dict):
                choice_mapping = cast(dict[str, object], choice)
                function_choice = choice_mapping.get("function")
                if (
                    set(choice_mapping) != {"type", "function"}
                    or choice_mapping.get("type") != "function"
                    or not isinstance(function_choice, dict)
                    or set(cast(dict[str, object], function_choice)) != {"name"}
                    or not isinstance(cast(dict[str, object], function_choice).get("name"), str)
                ):
                    return False
            else:
                return False
        if "parallel_tool_calls" in body and type(body["parallel_tool_calls"]) is not bool:
            return False
        return True

    @staticmethod
    def _summary_generation_allowance(
        compaction: SourceCompactionState,
        budget: int,
    ) -> int:
        """Resolve a summary-route generation budget from declared capability."""
        runtime = compaction.runtime
        requested = compaction.summary_generation_tokens
        if requested is None:
            requested = runtime.generation.max_tokens
        if type(requested) is not int or requested <= 0:
            requested = GenerationSettings().max_tokens
        declared = runtime.resolved_capabilities.max_output_tokens
        if type(declared) is int and declared > 0:
            requested = min(requested, declared)
        ceiling = runtime.context_window_tokens
        if type(ceiling) is not int or ceiling <= 0:
            return max(1, requested)
        if budget > 0:
            ceiling = min(ceiling, budget)
        return max(1, min(requested, max(1, ceiling - SNIP_SAFETY_BUFFER)))

    @staticmethod
    def _summary_envelope_tokens(compaction: SourceCompactionState) -> int:
        """Measure the fixed summary instruction and JSON envelope conservatively."""
        from kohaku.agent.memory import Consolidator

        payload = Consolidator.source_summary_messages(
            [{'role': 'user', 'content': ''}],
            None,
        )
        estimate, _ = estimate_prompt_tokens_chain(
            compaction.runtime.provider,
            compaction.runtime.model,
            payload,
            None,
        )
        return max(1, estimate)

    @classmethod
    def _summary_reserve(
        cls,
        config: ContextGovernanceConfig,
        compaction: SourceCompactionState,
        budget: int,
    ) -> int:
        """Reserve room for a complete summary plus likely next-step growth."""
        if budget <= 0:
            return 0
        allowance = cls._summary_generation_allowance(compaction, budget)
        envelope = cls._summary_envelope_tokens(compaction)
        return TokenMeter.compute_summary_reserve(
            budget, config.max_tool_result_chars, allowance, envelope,
        )

    async def compact_source_request(self, state: ModelRequestState, view: SourceTranscript, *,
                                     tool_definitions: list[dict[str, Any]] | None,
                                     force: bool = False,
                                     stream: bool = False,
                                     tool_choice: str | dict[str, Any] | None = None,
                                     provider_context: ProviderCallContext | None = None,
                                     recovery_root_reason: str | None = None,
                                     rejected_input_tokens: int | None = None) -> SourceTranscript:
        from kohaku.context.compaction import CompactionEngine

        return await CompactionEngine.compact_source_request(
            self, state, view, tool_definitions=tool_definitions, force=force, stream=stream,
            tool_choice=tool_choice, provider_context=provider_context,
            recovery_root_reason=recovery_root_reason,
            rejected_input_tokens=rejected_input_tokens,
        )

    @staticmethod
    def _is_finalized_overflow(measurement: TransportMeasurement | None) -> bool:
        """Accept only a coherent measured body rejected above its input limit."""
        if type(measurement) is not TransportMeasurement:
            return False
        identity = measurement.identity
        if type(identity) is not TransportIdentity or any(
            type(value) is not str or not value.strip()
            for value in (identity.provider, identity.transport, identity.model)
        ):
            return False
        input_tokens = measurement.input_tokens
        reserve = measurement.completion_reserve_tokens
        buffer = measurement.safety_buffer_tokens
        total = measurement.total_limit_tokens
        input_limit = measurement.input_limit_tokens
        if (
            type(input_tokens) is not int
            or type(reserve) is not int
            or type(buffer) is not int
            or type(total) is not int
            or type(input_limit) is not int
        ):
            return False
        return (
            measurement.policy in {
                RequestAccountingPolicy.STRICT.value,
                RequestAccountingPolicy.ESTIMATED_COMPAT.value,
            }
            and input_tokens >= 0
            and reserve >= 0
            and buffer >= 0
            and total > 0
            and input_limit > 0
            and input_limit == total - reserve - buffer
            and input_tokens > input_limit
            and type(measurement.source) is str
            and bool(measurement.source.strip())
        )

    async def recover_finalized_request(
        self,
        state: ModelRequestState,
        *,
        measurement: TransportMeasurement | None,
        backend_overflow: BackendContextOverflow | None = None,
        tool_definitions: list[dict[str, Any]] | None,
        transcript: list[dict[str, Any]] | None,
        source_view: SourceTranscript | None,
        stream: bool = False,
        tool_choice: str | dict[str, Any] | None = None,
        provider_context: ProviderCallContext | None = None,
        rejected_input_tokens: int | None = None,
    ) -> SourceRecoveryOutcome:
        """Spend one forced source-compaction pass for one attributed rejection."""
        source, compaction = state.source, state.source_compaction
        root_reason: Literal['local_estimated_admission', 'backend_context_overflow'] = (
            'backend_context_overflow' if backend_overflow is not None
            else 'local_estimated_admission'
        )

        def unavailable(reason: Literal['no_eligible_evidence', 'no_progress']) -> SourceRecoveryOutcome:
            return SourceRecoveryOutcome(None, None, root_reason, reason)

        backend_valid = type(backend_overflow) is BackendContextOverflow and backend_overflow.verified
        if (
            not state.config.preserve_source
            or source is None
            or compaction is None
            or not (
                backend_valid
                or backend_overflow is None and self._is_finalized_overflow(measurement)
            )
            or self.input_budget(state.config) <= 0
        ):
            return unavailable('no_eligible_evidence')
        if not source.eligible_ids:
            return unavailable('no_eligible_evidence')
        if source.has_pending_requests:
            raise SourceValidationError('Finalized budget recovery requires a quiescent request ledger')
        view = source_view
        if view is None or state.source_view != view or state.messages is None:
            raise SourceValidationError('Finalized budget recovery requires the rejected source request view')
        source.validate_view(view)
        rejected_messages = deepcopy(state.messages)
        if view.messages() != rejected_messages:
            raise SourceValidationError('Rejected source view differs from prepared request messages')
        if compaction.raw_messages != source.transcript.messages():
            raise SourceValidationError('Runner transcript differs from active source projection')
        compaction.writer.owner.validate_dispatch()

        stream_id = compaction.stream_id
        previous_boundary = (
            compaction.admission.boundary if stream_id is None else compaction.local_boundary
        )
        previous_epoch = source.projection_epoch
        try:
            effective_rejected = rejected_input_tokens
            if (
                effective_rejected is None
                and backend_overflow is not None
                and type(backend_overflow.n_prompt_tokens) is int
                and backend_overflow.n_prompt_tokens > 0
            ):
                effective_rejected = backend_overflow.n_prompt_tokens
            prepared, provider_context = await self.prepare_request(
                state,
                rejected_messages,
                tool_definitions=tool_definitions,
                transcript=transcript,
                source_view=view,
                force_source_compaction=True,
                stream=stream,
                tool_choice=tool_choice,
                recovery_root_reason=root_reason,
                provider_context=provider_context,
                rejected_input_tokens=effective_rejected,
            )
        except SourceCompactionUnavailableError as exc:
            return SourceRecoveryOutcome(None, None, root_reason, exc.reason)
        except ContextWindowExceededError:
            return unavailable('no_progress')

        current_view = state.source_view
        if current_view is None:
            raise SourceValidationError('Source recovery preparation lost its source view')
        source.validate_view(current_view)
        if compaction.stream_id != stream_id:
            raise SourceValidationError('Finalized budget recovery changed source scope')
        current_boundary = (
            compaction.admission.boundary if stream_id is None else compaction.local_boundary
        )
        if (
            current_boundary <= previous_boundary
            or source.projection_epoch <= previous_epoch
            or prepared == rejected_messages
            or state.messages != prepared
            or current_view.messages() != prepared
        ):
            return unavailable('no_progress')
        return SourceRecoveryOutcome(prepared, provider_context, root_reason)

    @staticmethod
    def _merge_message_content(left: Any, right: Any) -> str | list[dict[str, Any]]:
        if isinstance(left, str) and isinstance(right, str):
            return f"{left}\n\n{right}" if left else right

        def _to_blocks(value: Any) -> list[dict[str, Any]]:
            if isinstance(value, list):
                return [
                    cast(dict[str, Any], item)
                    if isinstance(item, dict)
                    else {"type": "text", "text": str(item)}
                    for item in cast(list[Any], value)
                ]
            if value is None:
                return []
            return [{"type": "text", "text": str(value)}]

        return _to_blocks(left) + _to_blocks(right)

    @classmethod
    def _merge_adjacent_user_messages_for_model(
        cls,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Merge adjacent visible user messages only in the model-facing copy."""
        prepared: list[dict[str, Any]] = []
        for source in messages:
            injection = deepcopy(source)
            if (
                prepared
                and injection.get("role") == "user"
                and prepared[-1].get("role") == "user"
                and injection.get("content") != SUMMARY_CONTINUATION_TEXT
                and prepared[-1].get("content") != SUMMARY_CONTINUATION_TEXT
                and not is_hidden_history_message(injection)
                and not is_hidden_history_message(prepared[-1])
            ):
                merged = dict(prepared[-1])
                left_meta = merged.get("_meta")
                right_meta = injection.get("_meta")
                left_meta_dict = (
                    cast(dict[str, Any], left_meta) if isinstance(left_meta, dict) else None
                )
                right_meta_dict = (
                    cast(dict[str, Any], right_meta) if isinstance(right_meta, dict) else None
                )
                left_marker = (
                    left_meta_dict.get(RUNTIME_CONTEXT_MESSAGE_META)
                    if left_meta_dict is not None
                    else None
                )
                right_marker = (
                    right_meta_dict.get(RUNTIME_CONTEXT_MESSAGE_META)
                    if right_meta_dict is not None
                    else None
                )
                left_marker_dict = (
                    cast(dict[str, Any], left_marker) if isinstance(left_marker, dict) else None
                )
                right_marker_dict = (
                    cast(dict[str, Any], right_marker) if isinstance(right_marker, dict) else None
                )
                empty_sources: list[str] = []
                empty_blocks: list[dict[str, Any]] = []
                detached_left = (
                    detach_runtime_context(merged.get("content"), left_marker_dict)
                    if left_marker_dict is not None
                    else (merged.get("content"), empty_sources, empty_blocks)
                )
                detached_right = (
                    detach_runtime_context(injection.get("content"), right_marker_dict)
                    if right_marker_dict is not None
                    else (injection.get("content"), empty_sources, empty_blocks)
                )
                if detached_left is not None and detached_right is not None:
                    left_content, left_sources, left_blocks = detached_left
                    right_content, right_sources, right_blocks = detached_right
                    merged_content = cls._merge_message_content(left_content, right_content)
                    context_blocks = [*left_blocks, *right_blocks]
                    if context_blocks:
                        merged_content, marker = reattach_runtime_context(
                            merged_content,
                            [*left_sources, *right_sources],
                            context_blocks,
                        )
                        if history := merge_runtime_history_markers(
                            left_marker_dict, right_marker_dict,
                        ):
                            marker["history"] = history
                        internal_meta = (
                            dict(left_meta_dict) if left_meta_dict is not None else {}
                        )
                        if right_meta_dict is not None:
                            for key, value in right_meta_dict.items():
                                internal_meta.setdefault(key, value)
                        internal_meta[RUNTIME_CONTEXT_MESSAGE_META] = marker
                        merged["_meta"] = internal_meta
                    merged["content"] = merged_content
                else:
                    merged["content"] = cls._merge_message_content(
                        merged.get("content"),
                        injection.get("content"),
                    )
                prepared[-1] = merged
                continue
            prepared.append(injection)
        return prepared

    def prepare_messages_for_model(
        self,
        config: ContextGovernanceConfig,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Build the normalized model-facing copy of a raw transcript."""
        if config.preserve_source:
            return deepcopy(messages)
        # Select the image-bearing message before adjacent users are merged.
        governed = self.prepare_for_model(config, recent_image_messages(messages))
        return self._merge_adjacent_user_messages_for_model(governed)

    def prepare_for_model(
        self,
        config: ContextGovernanceConfig,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        updated = self.strip_placeholder_assistant_messages(messages)
        updated = self.strip_malformed_tool_calls(updated)
        updated = self.drop_orphan_tool_results(updated)
        updated = self.backfill_missing_tool_results(updated)
        return self.apply_tool_result_budget(config, updated)

    def fit_to_budget(
        self,
        config: ContextGovernanceConfig,
        messages: list[dict[str, Any]],
        *,
        tool_definitions: list[dict[str, Any]] | None,
        stream: bool = False,
        tool_choice: str | dict[str, Any] | None = None,
        provider_context: ProviderCallContext | None = None,
    ) -> list[dict[str, Any]]:
        """Fit a model-facing copy while keeping the source transcript intact."""
        updated = self.snip_history(
            config,
            messages,
            tool_definitions=tool_definitions,
            force=True,
        )
        updated = self.drop_orphan_tool_results(updated)
        updated = self.backfill_missing_tool_results(updated)
        return self.ensure_request_fits(
            config,
            updated,
            tool_definitions=tool_definitions,
            stream=stream,
            tool_choice=tool_choice,
            provider_context=provider_context,
        )

    @staticmethod
    def _captured_generation(config: ContextGovernanceConfig) -> GenerationSettings:
        for candidate in (config.generation, getattr(config.provider, 'generation', None)):
            if type(candidate) is not GenerationSettings:
                continue
            temperature = candidate.temperature
            if (
                type(temperature) not in (int, float)
                or not math.isfinite(temperature)
                or type(candidate.max_tokens) is not int
                or candidate.max_tokens < 0
                or (
                    candidate.reasoning_effort is not None
                    and type(candidate.reasoning_effort) is not str
                )
            ):
                continue
            return candidate
        return GenerationSettings()

    @staticmethod
    def _concrete_budget_preview(
        candidate: object,
    ) -> PreparedRequestBudgetPreview | None:
        """Accept only a fully shaped provider-owned request preview."""
        if type(candidate) is not PreparedRequestBudgetPreview:
            return None
        preview = candidate
        if type(preview.measurement) is not TransportMeasurement:
            return None
        measurement = preview.measurement
        identity = measurement.identity
        if type(identity) is not TransportIdentity or any(
            type(value) is not str or not value.strip()
            for value in (identity.provider, identity.transport, identity.model)
        ):
            return None
        for value in (
            measurement.input_tokens,
            measurement.completion_reserve_tokens,
            measurement.safety_buffer_tokens,
        ):
            if type(value) is not int or value < 0:
                return None
        for value in (
            measurement.total_limit_tokens,
            measurement.input_limit_tokens,
            measurement.measured_bytes,
            measurement.limit_bytes,
        ):
            if value is not None and (type(value) is not int or value < 0):
                return None
        if (
            measurement.input_limit_tokens is not None
            and measurement.total_limit_tokens is not None
            and measurement.input_limit_tokens > measurement.total_limit_tokens
        ):
            return None
        if (
            (measurement.measured_bytes is None) != (measurement.limit_bytes is None)
            or type(measurement.source) is not str
            or not measurement.source
            or type(measurement.policy) is not str
            or measurement.policy
            not in {
                RequestAccountingPolicy.STRICT.value,
                RequestAccountingPolicy.ESTIMATED_COMPAT.value,
            }
            or type(preview.envelope_binding) is not str
            or not preview.envelope_binding
        ):
            return None

        def string_keyed_dict(value: object) -> bool:
            return type(value) is dict and all(
                type(key) is str for key in cast(dict[object, object], value)
            )

        def converted_rows(value: object) -> bool:
            return type(value) is tuple and all(
                string_keyed_dict(row) for row in cast(tuple[object, ...], value)
            )

        if (
            not string_keyed_dict(preview.effective_body)
            or not string_keyed_dict(preview.sdk_kwargs)
            or not converted_rows(preview.converted_messages)
            or (
                preview.converted_tools is not None
                and not converted_rows(preview.converted_tools)
            )
        ):
            return None
        route = preview.route
        if route is not None:
            if type(route) is not PreparedRequestRoute:
                return None
            if (
                route.provider != identity.provider
                or route.model != identity.model
                or route.transport != identity.transport
                or route.accounting_policy != measurement.policy
                or route.context_window_tokens != measurement.total_limit_tokens
                or route.completion_reserve_tokens != measurement.completion_reserve_tokens
                or route.envelope_binding != preview.envelope_binding
            ):
                return None
        return preview

    def _attach_route_selection(
        self,
        config: ContextGovernanceConfig,
        messages: list[dict[str, Any]],
        *,
        tool_definitions: list[dict[str, Any]] | None,
        stream: bool,
        tool_choice: str | dict[str, Any] | None,
        provider_context: ProviderCallContext,
    ) -> ProviderCallContext:
        """Bind the exact prepared request to the leaf dispatch will use."""
        preview = self._prepared_budget_preview(
            config,
            messages,
            tool_definitions=tool_definitions,
            stream=stream,
            tool_choice=tool_choice,
            provider_context=provider_context,
        )
        if preview is None or preview.route is None:
            return provider_context
        return replace(provider_context, selected_route=preview.route)

    @classmethod
    def _prepared_budget_preview(
        cls,
        config: ContextGovernanceConfig,
        messages: list[dict[str, Any]],
        *,
        tool_definitions: list[dict[str, Any]] | None,
        stream: bool,
        tool_choice: str | dict[str, Any] | None,
        provider_context: ProviderCallContext | None = None,
        generation: GenerationSettings | None = None,
    ) -> PreparedRequestBudgetPreview | None:
        captured_generation = generation or cls._captured_generation(config)
        context = provider_context or ProviderCallContext(
            request_limits=derive_provider_request_limits(
                config.context_window_tokens,
                captured_generation.max_tokens,
            ),
            context_window_tokens=config.context_window_tokens,
        )
        preview_budget = getattr(config.provider, "preview_request_budget", None)
        if not callable(preview_budget):
            return None
        candidate = preview_budget(
            messages=messages,
            tools=tool_definitions,
            model=config.model,
            generation=captured_generation,
            provider_context=context,
            stream=stream,
            tool_choice=tool_choice,
        )
        return cls._concrete_budget_preview(candidate)

    @staticmethod
    def _compatibility_auxiliary_preview(
        runtime: LLMRuntime,
        messages: list[dict[str, Any]],
        *,
        max_output_tokens: int,
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
        mode: Literal['prefix', 'canonical'],
        idle_timeout_seconds: float,
        deadline_monotonic: float,
    ) -> PreparedRequestBudgetPreview | None:
        provider = runtime.provider
        if getattr(provider, 'supports_source_summary', False) is not True:
            return None
        context = ProviderCallContext(
            request_limits=derive_provider_request_limits(
                runtime.context_window_tokens,
                max_output_tokens,
            ),
            context_window_tokens=runtime.context_window_tokens,
            stream_idle_timeout_seconds=idle_timeout_seconds,
            request_deadline_monotonic=deadline_monotonic,
            single_attempt=True,
            source_summary_mode=mode,
        )
        generation = GenerationSettings(
            temperature=runtime.generation.temperature,
            max_tokens=max_output_tokens,
            reasoning_effort=(
                'none'
            ),
        )
        return provider.preview_request_budget(
            messages=messages,
            tools=tools,
            model=runtime.model,
            generation=generation,
            provider_context=context,
            stream=True,
            tool_choice=tool_choice,
        )

    @staticmethod
    def _is_soft_admissible_estimate(
        config: ContextGovernanceConfig,
        estimated: int,
        budget: int,
        source: str,
        *,
        window: int | None = None,
    ) -> bool:
        effective_window = window if window is not None else config.context_window_tokens
        if budget <= 0 or estimated <= budget or not effective_window:
            return False
        uncertain_prefixes = (
            "tiktoken_compatibility",
            "heuristic",
            "strict_cl100k_calibrated",
            "canonical_json_utf8_bytes",
            "estimated_compat",
            "tiktoken",
        )
        if not source.startswith(uncertain_prefixes):
            return False
        return estimated <= int(effective_window * 1.15)

    def ensure_request_fits(
        self,
        config: ContextGovernanceConfig,
        messages: list[dict[str, Any]],
        *,
        tool_definitions: list[dict[str, Any]] | None,
        stream: bool = False,
        tool_choice: str | dict[str, Any] | None = None,
        provider_context: ProviderCallContext | None = None,
        projection_epoch: int | None = None,
        allow_soft_admission: bool = False,
    ) -> list[dict[str, Any]]:
        """Validate an exact model request without dropping any messages."""
        fitted, _ = self._check_request_fits(
            config,
            messages,
            tool_definitions=tool_definitions,
            stream=stream,
            tool_choice=tool_choice,
            provider_context=provider_context,
            projection_epoch=projection_epoch,
            allow_soft_admission=allow_soft_admission,
        )
        return fitted

    def _check_request_fits(
        self,
        config: ContextGovernanceConfig,
        messages: list[dict[str, Any]],
        *,
        tool_definitions: list[dict[str, Any]] | None,
        stream: bool = False,
        tool_choice: str | dict[str, Any] | None = None,
        provider_context: ProviderCallContext | None = None,
        projection_epoch: int | None = None,
        allow_soft_admission: bool = False,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Validate request fit and report whether borderline soft admission was used."""
        preview = self._prepared_budget_preview(
            config,
            messages,
            tool_definitions=tool_definitions,
            stream=stream,
            tool_choice=tool_choice,
            provider_context=provider_context,
        )
        effective_window: int | None = config.context_window_tokens
        if preview is not None:
            measured = preview.measurement
            budget = measured.input_limit_tokens or 0
            estimated, source = measured.input_tokens, measured.source
            if measured.total_limit_tokens:
                effective_window = (
                    min(effective_window, measured.total_limit_tokens)
                    if effective_window
                    else measured.total_limit_tokens
                )
            if measured.fits:
                return messages, False
        else:
            if not config.context_window_tokens:
                return messages, False
            budget = self.input_budget(config)
            anchor = provider_context.prompt_usage_anchor if provider_context is not None else None
            estimated, source = TokenMeter.estimate_anchored_tokens(
                config.provider,
                config.model,
                messages,
                tool_definitions,
                anchor=anchor,
                projection_epoch=projection_epoch,
                fallback=estimate_prompt_tokens_chain,
            )
        if budget > 0 and estimated <= budget:
            return messages, False
        if allow_soft_admission and self._is_soft_admissible_estimate(
            config, estimated, budget, source, window=effective_window,
        ):
            logger.warning(
                "Allowing borderline estimated request through soft admission "
                "(estimated={} budget={} source={})",
                estimated,
                budget,
                source,
            )
            return messages, True
        raise ContextWindowExceededError(
            session_key=config.session_key,
            estimated_tokens=estimated,
            input_budget=budget,
            source=source,
        )

    def request_pressure(
        self,
        config: ContextGovernanceConfig,
        messages: list[dict[str, Any]],
        usage: LLMUsage | None,
        *,
        usage_matches_messages: bool,
        tool_definitions: list[dict[str, Any]] | None,
        stream: bool = False,
        tool_choice: str | dict[str, Any] | None = None,
        provider_context: ProviderCallContext | None = None,
        projection_epoch: int | None = None,
    ) -> tuple[int, str] | None:
        """Return the authoritative measurement when a request is pressured."""
        if not config.context_window_tokens:
            return None
        preview = self._prepared_budget_preview(
            config,
            messages,
            tool_definitions=tool_definitions,
            stream=stream,
            tool_choice=tool_choice,
            provider_context=provider_context,
        )
        if preview is not None:
            measured = preview.measurement.input_tokens
            source = preview.measurement.source
            budget = preview.measurement.input_limit_tokens or 0
        else:
            budget = self.input_budget(config)
            anchor = provider_context.prompt_usage_anchor if provider_context is not None else None
            if (
                usage_matches_messages
                and usage is not None
                and usage.context_tokens is not None
            ):
                measured = usage.context_tokens
                source = "matching provider usage"
            else:
                measured, source = TokenMeter.estimate_anchored_tokens(
                    config.provider,
                    config.model,
                    messages,
                    tool_definitions,
                    anchor=anchor,
                    projection_epoch=projection_epoch,
                    fallback=estimate_prompt_tokens_chain,
                )
        if budget > 0 and measured < budget:
            return None
        return measured, source

    @staticmethod
    def _summary_transcript(
        compaction: ContextCompactionState,
        summary: str,
    ) -> list[dict[str, Any]]:
        """Rebuild only the stable system prefix around a replacement summary."""
        return compaction.transcript_builder(
            replace(
                compaction.transcript_input,
                history=[],
                current_message=None,
                media=None,
                session_summary={
                    "text": summary,
                    "last_active": datetime.now().astimezone().isoformat(),
                },
                runtime_context_blocks=None,
            )
        )

    async def summarize_provider_compaction(
        self,
        state: ModelRequestState,
        response: LLMResponse,
        *,
        current_request_boundary: int | None,
    ) -> None:
        """Materialize the exact input replaced by provider-native compaction."""
        compaction = state.compaction
        native_compaction = response.native_compaction
        if (
            native_compaction is None
            or compaction is None
            or compaction.consolidate_provider_compaction is None
        ):
            return

        if native_compaction.scope == "prior_context":
            accepted_messages = compaction.accepted_messages
            transcript_boundary = compaction.raw_accepted_boundary
        elif (
            native_compaction.scope == "current_request"
            and state.messages is not None
            and current_request_boundary is not None
        ):
            accepted_messages = state.messages
            transcript_boundary = current_request_boundary
        else:
            logger.warning(
                "Ignoring provider compaction with missing request-boundary scope for {}",
                state.config.session_key or "default",
            )
            return

        compaction_id = uuid4().hex
        await state.events.emit(
            ContextCompactionEvent(compaction_id=compaction_id, phase="started"),
        )
        try:
            summary = await compaction.consolidate_provider_compaction(
                native_compaction,
                deepcopy(accepted_messages),
                compaction.active_summary,
            )
        except (Exception, asyncio.CancelledError) as exc:
            await state.events.emit(
                ContextCompactionEvent(
                    compaction_id=compaction_id,
                    phase="cancelled" if isinstance(exc, asyncio.CancelledError) else "failed",
                ),
            )
            raise
        if not summary:
            await state.events.emit(
                ContextCompactionEvent(compaction_id=compaction_id, phase="failed"),
            )
            return
        compaction.active_summary = summary
        compaction.summary_checkpoint = SessionSummaryCheckpoint(
            summary=summary,
            transcript_boundary=transcript_boundary,
        )
        state.local_usage_anchor = None
        state.prompt_usage_anchor = None
        state.invalidate_context_usage()
        await state.events.emit(
            ContextCompactionEvent(
                compaction_id=compaction_id,
                phase="succeeded",
            ),
        )

    async def _compact_request_history(
        self,
        state: ModelRequestState,
        compaction: ContextCompactionState,
        messages: list[dict[str, Any]],
        pressure: tuple[int, str],
        *,
        tool_definitions: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        from kohaku.context.compaction import CompactionEngine

        return await CompactionEngine.compact_legacy_history(
            self, state, compaction, messages, pressure, tool_definitions=tool_definitions,
        )

    @staticmethod
    def project_source_images(
        state: ModelRequestState, view: SourceTranscript,
        transcript: list[dict[str, object]] | None,
        tool_definitions: list[dict[str, Any]] | None = None,
    ) -> SourceTranscript:
        """Project older images only when the source request is under pressure."""
        source = state.source
        if source is None:
            raise SourceValidationError('Image projection requires an active source ledger')
        notes = source.validate_view(view)
        if source.has_pending_requests:
            raise SourceValidationError('Cannot project images with an outstanding request ticket')
        active = source.transcript
        raw = state.source_compaction.raw_messages if state.source_compaction else transcript
        if raw is not None and raw != active.messages():
            raise SourceValidationError('Image projection differs from runner transcript')
        messages = view.messages()
        prepared = recent_image_messages(messages)
        if prepared == messages:
            return view
        budget = ContextGovernor.input_budget(state.config)
        if budget <= 0:
            return view
        estimated, _ = estimate_prompt_tokens_chain(
            state.config.provider, state.config.model, messages, tool_definitions,
        )
        if estimated * 4 < budget * 3:
            return view
        nodes: list[RequestNode] = [
            node if isinstance(node, CheckpointNode) else replace(node, message=message)
            for node, message in zip(view.nodes, prepared, strict=True)
        ]
        updated = SourceTranscript(tuple(nodes[:len(active.nodes)]))
        extensions = tuple(
            replace(node, message=message)
            for node, message in zip(notes, prepared[len(active.nodes):], strict=True)
        )
        if updated != active:
            source.replace_projection(updated)
            if raw is not None:
                raw[:] = updated.messages()
            state.usage = None
            state.invalidate_context_usage()
            state.local_usage_anchor = None
            state.prompt_usage_anchor = None
        return updated.with_runtime(*extensions)

    async def prepare_request(
        self,
        state: ModelRequestState,
        messages: list[dict[str, Any]],
        *,
        tool_definitions: list[dict[str, Any]] | None,
        transcript: list[dict[str, Any]] | None = None,
        source_view: SourceTranscript | None = None,
        force_source_compaction: bool = False,
        stream: bool = False,
        tool_choice: str | dict[str, Any] | None = None,
        recovery_root_reason: str | None = None,
        provider_context: ProviderCallContext | None = None,
        rejected_input_tokens: int | None = None,
    ) -> tuple[list[dict[str, Any]], ProviderCallContext | None]:
        """Prepare, compact or fit, and record the exact provider payload."""
        generation = self._captured_generation(state.config)
        current_epoch = state.source.projection_epoch if state.source is not None else None
        if (
            state.local_usage_anchor is not None
            and state.source is not None
            and state.local_usage_anchor.projection_epoch != state.source.projection_epoch
        ):
            state.local_usage_anchor = None
        if (
            state.prompt_usage_anchor is not None
            and state.prompt_usage_anchor.projection_epoch != current_epoch
        ):
            state.prompt_usage_anchor = None
        incoming_route_index = (
            provider_context.route_candidate_index
            if provider_context is not None and provider_context.route_candidate_index > 0
            else 0
        )
        incoming_consumed_through = (
            provider_context.route_consumed_through
            if provider_context is not None and provider_context.route_consumed_through >= 0
            else -1
        )
        request_context = ProviderCallContext(
            request_limits=derive_provider_request_limits(
                state.config.context_window_tokens,
                generation.max_tokens,
            ),
            context_window_tokens=state.config.context_window_tokens,
            local_usage_anchor=state.local_usage_anchor,
            prompt_usage_anchor=state.prompt_usage_anchor,
            preserve_image_history=state.config.preserve_source,
            route_candidate_index=incoming_route_index,
            route_consumed_through=incoming_consumed_through,
        )
        if state.config.preserve_source:
            if state.source is not None:
                source_view = source_view or state.source.transcript
                state.source.validate_view(source_view)
                if source_view.messages() != messages:
                    raise SourceValidationError('Model request differs from bound source projection')
            elif source_view is not None:
                raise SourceValidationError('Source view requires an active source ledger')
            if source_view is not None:
                source_view = self.admit_source_checkpoint(state, source_view, tool_definitions=tool_definitions)
                source_view = self.project_source_artifacts(state, source_view, tool_definitions=tool_definitions)
                source_view = self.project_source_images(
                    state, source_view, transcript, tool_definitions,
                )
                current_epoch = state.source.projection_epoch if state.source is not None else None
                if (
                    state.prompt_usage_anchor is not None
                    and state.prompt_usage_anchor.projection_epoch != current_epoch
                ):
                    state.prompt_usage_anchor = None
                request_context = replace(
                    request_context,
                    local_usage_anchor=state.local_usage_anchor,
                    prompt_usage_anchor=state.prompt_usage_anchor,
                )
                proactive_compaction_error: SourceCompactionUnavailableError | None = None
                try:
                    source_view = await self.compact_source_request(
                        state,
                        source_view,
                        tool_definitions=tool_definitions,
                        force=force_source_compaction,
                        stream=stream,
                        tool_choice=tool_choice,
                        provider_context=request_context,
                        recovery_root_reason=recovery_root_reason,
                        rejected_input_tokens=rejected_input_tokens,
                    )
                except SourceCompactionUnavailableError as exc:
                    if force_source_compaction:
                        raise
                    proactive_compaction_error = exc
                    logger.warning(
                        'Proactive source compaction skipped after error '
                        '(reason={} status_code={} category={}); '
                        'continuing with uncompacted request',
                        exc.reason,
                        exc.error_status_code,
                        exc.error_category,
                    )
                request_context = replace(
                    request_context,
                    local_usage_anchor=state.local_usage_anchor,
                    prompt_usage_anchor=state.prompt_usage_anchor,
                )
                messages = source_view.messages()
            else:
                proactive_compaction_error = None
                messages = recent_image_messages(messages)
            allow_soft = (
                state.source_compaction is not None
                and not force_source_compaction
            )
            try:
                prepared, used_soft_admission = self._check_request_fits(
                    state.config,
                    deepcopy(messages),
                    tool_definitions=tool_definitions,
                    stream=stream,
                    tool_choice=tool_choice,
                    provider_context=request_context,
                    projection_epoch=(
                        state.source.projection_epoch if state.source is not None else None
                    ),
                    allow_soft_admission=allow_soft,
                )
            except ContextWindowExceededError:
                if (
                    proactive_compaction_error is not None
                    and proactive_compaction_error.is_provider_failure
                ):
                    raise proactive_compaction_error from None
                raise
            if state.source_compaction is not None:
                state.source_compaction.writer.owner.validate_dispatch()
            state.source_view = deepcopy(source_view)
            state.messages = deepcopy(prepared)
            state.tool_definitions = deepcopy(tool_definitions)
            state.prepared_stream = stream
            state.prepared_tool_choice = tool_choice
            # Preserve the same hard final-transport limits as a normal
            # runtime request.
            provider_context = self.independent_request_context(state.config)
            final_context = replace(
                provider_context or ProviderCallContext(),
                events=state.events,
                local_usage_anchor=state.local_usage_anchor,
                prompt_usage_anchor=state.prompt_usage_anchor,
                preserve_image_history=True,
                route_candidate_index=incoming_route_index,
                route_consumed_through=incoming_consumed_through,
            )
            final_context = self._attach_route_selection(
                state.config,
                prepared,
                tool_definitions=tool_definitions,
                stream=stream,
                tool_choice=tool_choice,
                provider_context=final_context,
            )
            if (
                used_soft_admission
                and final_context.request_limits is not None
            ):
                final_context = replace(
                    final_context,
                    request_limits=replace(
                        final_context.request_limits,
                        soft_token_admission=True,
                    ),
                )
            state.capture_prepared_context_usage(final_context)
            return prepared, final_context
        prepared = self.prepare_messages_for_model(state.config, messages)
        image_view_changed = recent_image_messages(messages) != messages
        if image_view_changed:
            state.local_usage_anchor = None
            state.prompt_usage_anchor = None
            request_context = replace(
                request_context,
                local_usage_anchor=None,
                prompt_usage_anchor=None,
            )
        usage_matches_messages = (
            state.messages is not None
            and prepared == state.messages
            and tool_definitions == state.tool_definitions
        )
        compaction = state.compaction
        if compaction is None:
            pressure = self.request_pressure(
                state.config,
                prepared,
                state.usage,
                usage_matches_messages=usage_matches_messages,
                tool_definitions=tool_definitions,
                stream=stream,
                tool_choice=tool_choice,
                provider_context=request_context,
            )
            if pressure is not None:
                compaction_id = uuid4().hex
                await state.events.emit(
                    ContextCompactionEvent(compaction_id=compaction_id, phase="started"),
                )
                try:
                    prepared = self.fit_to_budget(
                        state.config,
                        prepared,
                        tool_definitions=tool_definitions,
                        stream=stream,
                        tool_choice=tool_choice,
                        provider_context=request_context,
                    )
                except Exception:
                    await state.events.emit(
                        ContextCompactionEvent(compaction_id=compaction_id, phase="failed"),
                    )
                    raise
                state.invalidate_context_usage()
                await state.events.emit(
                    ContextCompactionEvent(compaction_id=compaction_id, phase="succeeded"),
                )
        else:
            pressure = self.request_pressure(
                state.config,
                prepared,
                state.usage,
                usage_matches_messages=usage_matches_messages,
                tool_definitions=tool_definitions,
                stream=stream,
                tool_choice=tool_choice,
                provider_context=request_context,
            )
            if pressure is not None:
                prepared = await self._compact_request_history(
                    state,
                    compaction,
                    messages,
                    pressure,
                    tool_definitions=tool_definitions,
                )
        provider_context = self.independent_request_context(state.config)
        provider_context = replace(
            provider_context or ProviderCallContext(),
            events=state.events,
            local_usage_anchor=state.local_usage_anchor,
            prompt_usage_anchor=state.prompt_usage_anchor,
        )
        provider_context = self._attach_route_selection(
            state.config,
            prepared,
            tool_definitions=tool_definitions,
            stream=stream,
            tool_choice=tool_choice,
            provider_context=provider_context,
        )
        state.messages = deepcopy(prepared)
        state.tool_definitions = deepcopy(tool_definitions)
        state.prepared_stream = stream
        state.prepared_tool_choice = tool_choice
        state.capture_prepared_context_usage(provider_context)
        return prepared, provider_context

    def reprepare_route(
        self,
        state: ModelRequestState,
        messages: list[dict[str, Any]],
        *,
        tool_definitions: list[dict[str, Any]] | None,
        stream: bool,
        tool_choice: str | dict[str, Any] | None,
        provider_context: ProviderCallContext,
    ) -> tuple[list[dict[str, Any]], ProviderCallContext]:
        """Reprepare one logical request for the next unconsumed route leaf."""
        prepared = self.ensure_request_fits(
            state.config,
            deepcopy(messages),
            tool_definitions=tool_definitions,
            stream=stream,
            tool_choice=tool_choice,
            provider_context=provider_context,
            projection_epoch=(
                state.source.projection_epoch if state.source is not None else None
            ),
        )
        next_context = self._attach_route_selection(
            state.config,
            prepared,
            tool_definitions=tool_definitions,
            stream=stream,
            tool_choice=tool_choice,
            provider_context=replace(provider_context, selected_route=None),
        )
        if (
            next_context.selected_route is not None
            and next_context.request_limits is not None
            and next_context.request_limits.soft_token_admission
        ):
            next_context = replace(
                next_context,
                request_limits=replace(
                    next_context.request_limits,
                    soft_token_admission=False,
                ),
            )
        state.messages = deepcopy(prepared)
        state.tool_definitions = deepcopy(tool_definitions)
        state.capture_prepared_context_usage(next_context)
        return prepared, next_context

    @staticmethod
    def independent_request_context(
        config: ContextGovernanceConfig,
    ) -> ProviderCallContext | None:
        """Return the typed provider context every transcript-built request carries."""
        request_limits = derive_provider_request_limits(
            config.context_window_tokens,
            config.max_tokens,
        )
        if (
            config.context_window_tokens is None
            and config.session_key is None
            and request_limits is None
        ):
            return None
        return ProviderCallContext(
            request_limits=request_limits,
            context_window_tokens=config.context_window_tokens,
            session_id=config.session_key,
        )

    @staticmethod
    def input_budget(config: ContextGovernanceConfig) -> int:
        context_window_tokens = config.context_window_tokens
        if type(context_window_tokens) is not int or context_window_tokens <= 0:
            return 0

        provider_max_tokens = ContextGovernor._captured_generation(config).max_tokens
        configured_max_tokens = config.max_tokens
        max_output = (
            configured_max_tokens
            if type(configured_max_tokens) is int and configured_max_tokens >= 0
            else provider_max_tokens
        )
        budget = context_window_tokens - max_output - SNIP_SAFETY_BUFFER
        return budget if budget > 0 else 0

    @staticmethod
    def normalize_tool_result(
        config: ContextGovernanceConfig,
        tool_call_id: str,
        tool_name: str,
        result: Any,
    ) -> Any:
        if config.preserve_source:
            # The canonical writer retains the exact output. The projection
            # binds its preview to the committed source event before dispatch.
            return ensure_nonempty_tool_result(
                tool_name, normalize_tool_result_content(result),
            )
        return ToolResultGate(
            config.workspace, config.session_key, config.max_tool_result_chars,
        ).normalize(tool_call_id, tool_name, result)

    @staticmethod
    def strip_placeholder_assistant_messages(
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Remove assistant messages that are compaction placeholders.

        Messages like ``[Previous assistant message omitted.]`` carry no useful
        context for the model and can cause it to repeatedly attempt tool calls
        that previously failed, producing malformed responses in a loop.
        Consecutive same-role messages that result from removal are handled
        downstream by the provider's merge-consecutive logic. Only the
        model-facing copy is repaired; the persisted transcript is untouched
        (a copy is returned, or the same list object when nothing changes).
        """
        updated: list[dict[str, Any]] | None = None
        for idx, msg in enumerate(messages):
            if msg.get("role") != "assistant":
                if updated is not None:
                    updated.append(msg)
                continue
            content = msg.get("content", "")
            text = content if isinstance(content, str) else ""
            is_placeholder = text.strip() in PLACEHOLDER_TEXTS
            has_tool_calls = bool(msg.get("tool_calls"))
            if is_placeholder and not has_tool_calls:
                if updated is None:
                    updated = list(messages[:idx])
                logger.debug(
                    "Stripping placeholder assistant message from history: {!r}",
                    text[:60],
                )
                continue
            if updated is not None:
                updated.append(msg)
        if updated is None:
            return messages
        return updated

    @staticmethod
    def strip_malformed_tool_calls(
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Drop persisted assistant tool_calls whose name is missing/non-string.

        A degenerate tool call (``name=None`` or ``""``) that slipped into the
        saved history before this guard existed gets replayed on every turn and
        makes upstream APIs reject the whole request
        (``messages.content.N.tool_use.name: Input should be a valid string``),
        permanently wedging the session. Removing the bad call here lets the
        existing orphan-result cleanup drop its now-dangling tool result, so a
        polluted session self-heals on its next turn. The persisted transcript
        is left untouched; only the model-facing copy is repaired (a copy is
        returned, or the same list object when nothing changes).
        """
        updated: list[dict[str, Any]] | None = None
        for idx, msg in enumerate(messages):
            if msg.get("role") != "assistant":
                if updated is not None:
                    updated.append(msg)
                continue
            calls = msg.get("tool_calls")
            if not calls:
                if updated is not None:
                    updated.append(msg)
                continue
            kept = [tc for tc in cast(list[Any], calls) if _tool_call_name_is_valid(tc)]
            if len(kept) == len(calls):
                if updated is not None:
                    updated.append(msg)
                continue
            if updated is None:
                updated = [dict(m) for m in messages[:idx]]
            logger.warning(
                "Stripping {} malformed tool_call(s) with missing/non-string "
                "name from assistant history before request",
                len(calls) - len(kept),
            )
            repaired = dict(msg)
            if kept:
                repaired["tool_calls"] = kept
            else:
                repaired.pop("tool_calls", None)
            # An assistant turn with neither content nor any valid tool call is
            # itself invalid upstream; drop it entirely in that case.
            has_content = bool(repaired.get("content"))
            if not kept and not has_content:
                continue
            updated.append(repaired)

        if updated is None:
            return messages
        return updated

    @staticmethod
    def drop_orphan_tool_results(
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Drop invalid tool results before history is sent back to providers."""
        declared: set[str] = set()
        fulfilled: set[str] = set()
        updated: list[dict[str, Any]] | None = None
        for idx, msg in enumerate(messages):
            role = msg.get("role")
            if role == "assistant":
                for tc in cast(list[Any], msg.get("tool_calls") or []):
                    if isinstance(tc, dict):
                        tool_call = cast(dict[str, Any], tc)
                        if tool_call.get("id"):
                            declared.add(str(tool_call["id"]))
            if role == "tool":
                tid = msg.get("tool_call_id")
                tid_str = str(tid) if tid else ""
                if not tid_str or tid_str not in declared or tid_str in fulfilled:
                    if updated is None:
                        updated = [dict(m) for m in messages[:idx]]
                    continue
                fulfilled.add(tid_str)
            if updated is not None:
                updated.append(dict(msg))

        if updated is None:
            return messages
        return updated

    @staticmethod
    def backfill_missing_tool_results(
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Insert synthetic error results for assistant tool_calls with missing tool outputs."""
        declared: list[tuple[int, str, str]] = []
        fulfilled: set[str] = set()
        for idx, msg in enumerate(messages):
            role = msg.get("role")
            if role == "assistant":
                for tc in cast(list[Any], msg.get("tool_calls") or []):
                    if isinstance(tc, dict):
                        name = ""
                        tool_call = cast(dict[str, Any], tc)
                        if tool_call.get("id"):
                            func = tool_call.get("function")
                            if isinstance(func, dict):
                                func_data = cast(dict[str, Any], func)
                                raw_name = func_data.get("name", "")
                                name = raw_name if isinstance(raw_name, str) else str(raw_name)
                            declared.append((idx, str(tool_call["id"]), name))
            elif role == "tool":
                tid = msg.get("tool_call_id")
                if tid:
                    fulfilled.add(str(tid))

        missing = [(ai, cid, name) for ai, cid, name in declared if cid not in fulfilled]
        if not missing:
            return messages

        updated = list(messages)
        offset = 0
        for assistant_idx, call_id, name in missing:
            insert_at = assistant_idx + 1 + offset
            while insert_at < len(updated) and updated[insert_at].get("role") == "tool":
                insert_at += 1
            updated.insert(insert_at, {
                "role": "tool",
                "tool_call_id": call_id,
                "name": name,
                "content": BACKFILL_CONTENT,
            })
            offset += 1
        return updated

    def apply_tool_result_budget(
        self,
        config: ContextGovernanceConfig,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        updated = messages
        for idx, message in enumerate(messages):
            if message.get("role") != "tool":
                continue
            normalized = self.normalize_tool_result(
                config,
                str(message.get("tool_call_id") or f"tool_{idx}"),
                str(message.get("name") or "tool"),
                message.get("content"),
            )
            if normalized != message.get("content"):
                if updated is messages:
                    updated = [dict(m) for m in messages]
                updated[idx]["content"] = normalized
        return updated

    def snip_history(
        self,
        config: ContextGovernanceConfig,
        messages: list[dict[str, Any]],
        *,
        tool_definitions: list[dict[str, Any]] | None,
        force: bool = False,
    ) -> list[dict[str, Any]]:
        from kohaku.context.compaction import CompactionEngine

        return CompactionEngine.snip_history(
            self, config, messages, tool_definitions=tool_definitions, force=force,
        )

    def _legal_history_tail(
        self,
        kept: list[dict[str, Any]],
        non_system: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        fallback = kept if kept else (non_system[-1:] if non_system else [])
        kept = self._user_tail(kept) or self._user_tail(non_system, last=True) or fallback

        start = find_legal_message_start(kept)
        return kept[start:] if start else kept

    @staticmethod
    def _user_tail(messages: list[dict[str, Any]], *, last: bool = False) -> list[dict[str, Any]]:
        indexes = range(len(messages) - 1, -1, -1) if last else range(len(messages))
        for idx in indexes:
            if messages[idx].get("role") == "user":
                return messages[idx:]
        return []
