"""Compaction for canonical source, legacy replay, and idle sessions."""

from __future__ import annotations

import asyncio
from bisect import bisect_right
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from loguru import logger

from kohaku.agent import context_governance as governance
from kohaku.agent.context_governance import (
    SNIP_SAFETY_BUFFER,
    ContextCompactionState,
    ContextGovernanceConfig,
    ContextGovernor,
    ContextWindowExceededError,
    ModelRequestState,
    SourceCompactionMetrics,
    SourceCompactionState,
    SourceCompactionUnavailableError,
)
from kohaku.context.budget import PromptUsageAnchor, TokenMeter
from kohaku.context.compaction_flatten import SHRINK_STEPS, FlattenLevel
from kohaku.events import NO_EVENTS, ContextCompactionEvent, EventSink
from kohaku.providers.base import ProviderCallContext
from kohaku.providers.request_budget import (
    FinalizedRequestBudgetExceeded,
    PreparedRequestBudgetPreview,
    ProviderRequestRejected,
    RequestPayloadBytesExceeded,
)
from kohaku.session.source import SourceValidationError
from kohaku.session.source_compaction import SourceCompactionCandidate, SourceSummaryPrefixSelection
from kohaku.session.source_projection import CheckpointNode, RuntimeNode, source_nodes
from kohaku.session.source_request import SourceRequestLedger, SourceTranscript
from kohaku.session.summary import (
    SUMMARY_CONTINUATION_TEXT,
    SessionSummaryCheckpoint,
    append_summary_segment,
    can_append_summary_segment,
)
from kohaku.utils.llm_runtime import LLMRuntime

if TYPE_CHECKING:
    from kohaku.agent.memory import SourceSummaryResult
    from kohaku.agent.tools.registry import ToolRegistry
    from kohaku.config.schema import IdleCompactionConfig, SourceCompactionConfig
    from kohaku.session.checkpoint_dependencies import SummaryEvidence
    from kohaku.session.manager import SessionManager
    from kohaku.session.turn_writer import SourceTurnWriter
    from kohaku.utils.llm_runtime import LLMRuntime


@dataclass(slots=True)
class _PrefixPlan:
    mode: str = 'canonical'
    fallback_reason: str | None = None
    source_nodes: int = 0
    estimated_tokens: int | None = None
    converted_match: bool | None = None
    selection: SourceSummaryPrefixSelection | None = None
    payload: list[dict[str, Any]] | None = None
    append_delta: bool = False


@dataclass(slots=True)
class _FoldLoopState:
    cursor: int
    summary: str | None
    use_flattened_mode: bool = False
    preflight_rejection: str | None = None
    truncated_boundaries: set[int] = field(default_factory=set)
    truncated_failure: str | None = None
    overflow_upper: int | None = None
    overflow_shrinks: int = 0
    max_overflow_shrinks: int = 12
    prefix_exhausted: bool = False
    nudge_pending: bool = False
    flattened_shrink_step: int = 0
    flattened_char_cap: int | None = None
    fold_index: int = 0


@dataclass(slots=True)
class _SelectedFoldChunk:
    chosen: int
    evidence: SummaryEvidence
    prepared: list[dict[str, Any]]
    call_mode: Literal['prefix', 'canonical']
    call_tools: list[dict[str, Any]] | None
    call_tool_choice: str | dict[str, Any] | None
    append_delta: bool = False


class CompactionEngine(ContextGovernor):
    """Compact model history through the owning source or legacy session."""

    @staticmethod
    def _plan_prefix_summary(
        state: ModelRequestState,
        view: SourceTranscript,
        candidate: SourceCompactionCandidate,
        *,
        final_boundary: int,
        summary_runtime: LLMRuntime,
        compaction: SourceCompactionState,
        active_fallback_index: int,
        main_preview: PreparedRequestBudgetPreview | None,
        tool_definitions: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
        allowance: int,
        anchor_for_estimate: PromptUsageAnchor | None,
        current_epoch: int | None,
        deadline: float,
    ) -> _PrefixPlan:
        """Evaluate Mode 1 historical-prefix eligibility across all providers."""
        from kohaku.agent.memory import Consolidator
        from kohaku.providers.openai_compat_provider import OpenAICompatProvider

        plan = _PrefixPlan()
        prefix_provider = summary_runtime.provider
        active_model = (
            main_preview.route.model
            if main_preview is not None and main_preview.route is not None
            else (
                summary_runtime.model
                if active_fallback_index > 0 and compaction.runtime.model == state.config.model
                else state.config.model
            )
        )
        same_model = summary_runtime.model == active_model
        has_leading_system = bool(
            view.nodes
            and isinstance(view.nodes[0], RuntimeNode)
            and view.nodes[0].message.get('role') == 'system'
        )
        supports_prefix_summary = (
            (prefix_provider is state.config.provider or active_fallback_index > 0)
            and same_model
            and has_leading_system
            and getattr(prefix_provider, 'supports_prefix_summary', False) is True
        )
        if not supports_prefix_summary:
            if not same_model:
                plan.fallback_reason = 'summary_model_mismatch'
            elif not has_leading_system:
                plan.fallback_reason = 'no_leading_system_node'
            else:
                plan.fallback_reason = 'summary_provider_missing_capability'
            return plan
        if any(
            tool.get('type') != 'function' or not isinstance(tool.get('function'), dict)
            for tool in tool_definitions or []
        ):
            plan.fallback_reason = 'unsupported_tool_envelope'
            return plan

        prefix_selection = candidate.select_historical_prefix(final_boundary)
        plan.fallback_reason = prefix_selection.fallback_reason
        if (
            main_preview is None
            and prefix_selection.transcript is not None
            and prefix_selection.boundary is not None
        ):
            trimmed = prefix_selection
            while (
                trimmed.transcript is not None
                and trimmed.boundary is not None
                and trimmed.transcript.messages()
                and trimmed.transcript.messages()[-1].get('role') == 'user'
            ):
                trimmed = candidate.select_historical_prefix(trimmed.boundary - 1)
            prefix_selection = trimmed
            if prefix_selection.transcript is None and plan.fallback_reason is None:
                plan.fallback_reason = 'consecutive_user_turn_avoided'
        plan.selection = prefix_selection
        if prefix_selection.transcript is None:
            return plan
        if prefix_selection.boundary is None:
            raise SourceValidationError('Historical prefix selection has no boundary')
        prior_summary = (
            candidate.previous_checkpoint.summary
            if candidate.previous_checkpoint is not None
            else None
        )
        prefix_append_delta = can_append_summary_segment(
            prior_summary,
            max_segments=compaction.max_append_segments,
        )
        prefix_payload = Consolidator.source_prefix_summary_messages(
            prefix_selection.transcript.messages(),
            append_delta=prefix_append_delta,
        )
        plan.payload = prefix_payload
        plan.append_delta = prefix_append_delta
        supports_compat_preview = (
            main_preview is not None
            and getattr(prefix_provider, 'supports_source_summary', False) is True
        )
        if supports_compat_preview:
            assert main_preview is not None
            prefix_preview: PreparedRequestBudgetPreview | None = None
            try:
                prefix_preview = CompactionEngine._compatibility_auxiliary_preview(
                    summary_runtime,
                    prefix_payload,
                    max_output_tokens=allowance,
                    tools=tool_definitions,
                    tool_choice=tool_choice,
                    mode='prefix',
                    idle_timeout_seconds=compaction.idle_timeout_seconds,
                    deadline_monotonic=deadline,
                )
            except RequestPayloadBytesExceeded:
                plan.fallback_reason = 'prefix_payload_bytes'
            except FinalizedRequestBudgetExceeded:
                plan.fallback_reason = 'prefix_exceeds_auxiliary_budget'
            except ProviderRequestRejected as exc:
                if exc.reason != 'unsupported_auxiliary_envelope':
                    raise
                plan.fallback_reason = exc.reason
            if prefix_preview is None and plan.fallback_reason is None:
                plan.fallback_reason = 'provider_preview_unavailable'
            elif prefix_preview is not None and not all(
                CompactionEngine._safe_historical_prefix_envelope(preview.effective_body)
                for preview in (main_preview, prefix_preview)
            ):
                plan.fallback_reason = 'unsupported_tool_envelope'
            elif prefix_preview is not None and not prefix_preview.measurement.fits:
                plan.fallback_reason = 'prefix_exceeds_auxiliary_budget'
            elif prefix_preview is not None:
                instruction = prefix_payload[-1]
                converted = prefix_preview.converted_messages
                has_separate_instruction = bool(
                    len(converted) > 0
                    and OpenAICompatProvider.json_values_equal(converted[-1], instruction)
                )
                prefix_rows = converted[:-1] if has_separate_instruction else ()
                aligned_body_fields = {
                    'messages', 'stream', 'stream_options', 'max_tokens',
                    'max_completion_tokens', 'max_output_tokens',
                }
                main_envelope = {
                    key: value for key, value in main_preview.effective_body.items()
                    if key not in aligned_body_fields
                }
                prefix_envelope = {
                    key: value for key, value in prefix_preview.effective_body.items()
                    if key not in aligned_body_fields
                }
                converted_match = bool(
                    has_separate_instruction
                    and len(main_preview.converted_messages) >= len(prefix_rows)
                    and main_preview.converted_messages[:len(prefix_rows)] == prefix_rows
                    and main_preview.converted_tools == prefix_preview.converted_tools
                    and main_envelope == prefix_envelope
                )
                plan.converted_match = converted_match
                if converted_match:
                    plan.mode = 'historical_prefix'
                    plan.fallback_reason = None
                    plan.source_nodes = prefix_selection.source_node_count
                    plan.estimated_tokens = prefix_preview.measurement.input_tokens
                else:
                    plan.fallback_reason = 'converted_prefix_mismatch'
            return plan

        prefix_estimated, _ = TokenMeter.estimate_anchored_tokens(
            summary_runtime.provider,
            summary_runtime.model,
            prefix_payload,
            tool_definitions,
            anchor=anchor_for_estimate,
            projection_epoch=current_epoch,
            fallback=governance.estimate_prompt_tokens_chain,
        )
        prefix_window = summary_runtime.context_window_tokens or state.config.context_window_tokens or 0
        if prefix_estimated + allowance + SNIP_SAFETY_BUFFER <= prefix_window:
            plan.mode = 'historical_prefix'
            plan.fallback_reason = None
            plan.source_nodes = prefix_selection.source_node_count
            plan.estimated_tokens = prefix_estimated
        else:
            plan.fallback_reason = 'prefix_exceeds_auxiliary_budget'
        return plan

    @staticmethod
    def _measure_auxiliary_fit(
        state: ModelRequestState,
        summary_runtime: LLMRuntime,
        compaction: SourceCompactionState,
        payload: list[dict[str, Any]],
        *,
        allowance: int,
        deadline: float,
    ) -> tuple[bool, str | None]:
        """Check whether a canonical or flattened auxiliary payload fits the active budget."""
        try:
            measurement = CompactionEngine._compatibility_auxiliary_preview(
                summary_runtime, payload, max_output_tokens=allowance,
                tools=None, tool_choice=None, mode='canonical',
                idle_timeout_seconds=compaction.idle_timeout_seconds,
                deadline_monotonic=deadline,
            )
        except (RequestPayloadBytesExceeded, FinalizedRequestBudgetExceeded) as exc:
            return False, exc.reason
        except ProviderRequestRejected as exc:
            raise SourceCompactionUnavailableError(
                'Auxiliary request envelope was rejected', reason=exc.reason,
            ) from None
        if measurement is None:
            tokens, _ = governance.estimate_prompt_tokens_chain(
                summary_runtime.provider, summary_runtime.model, payload, None,
            )
            window = summary_runtime.context_window_tokens or state.config.context_window_tokens or 0
            return (tokens + allowance + SNIP_SAFETY_BUFFER <= window), None
        return measurement.measurement.fits, None

    @staticmethod
    def _prepare_flattened_payload(
        state: ModelRequestState,
        summary_runtime: LLMRuntime,
        compaction: SourceCompactionState,
        selected: SummaryEvidence,
        previous: str | None,
        *,
        allowance: int,
        aux_input_capacity: int,
        deadline: float,
        check_deadline: Callable[[], None],
        shrink_factor: float = 1.0,
        char_cap: int | None = None,
        append_delta: bool = False,
    ) -> tuple[list[dict[str, Any]] | None, int | None, str | None]:
        """Render and fit one Mode 2 flattened auxiliary payload over a closed chunk."""
        from kohaku.agent.memory import Consolidator

        # Mode 2 has no KV-cache prefix to preserve, so clip verbose tool
        # outputs immediately (Level 1) and target a compact share of the
        # auxiliary window so smaller/local models don't stall on massive cold prefills.
        target_tokens = min(
            aux_input_capacity,
            max(24_000, int(aux_input_capacity * compaction.target_ratio)),
        )
        base_chars = max(256, int(target_tokens * 3.5 * shrink_factor))
        if char_cap is not None:
            base_chars = max(256, min(base_chars, char_cap))
        last_rejection: str | None = None
        char_budget = base_chars
        nodes_msgs = [node.message for node in selected.nodes]
        for _ in range(5):
            check_deadline()
            payload, used_level = Consolidator.flattened_source_summary_messages(
                nodes_msgs,
                previous,
                min_level=int(FlattenLevel.OUTPUTS_CLIPPED),
                max_chars_budget=char_budget,
                append_delta=append_delta,
            )
            fits, rejection = CompactionEngine._measure_auxiliary_fit(
                state, summary_runtime, compaction, payload,
                allowance=allowance, deadline=deadline,
            )
            if fits:
                return payload, used_level, None
            last_rejection = rejection
            next_chars = max(256, char_budget // 2)
            if next_chars == char_budget:
                break
            char_budget = next_chars
        if char_cap is None:
            for lvl in range(int(FlattenLevel.OUTPUTS_CLIPPED), int(FlattenLevel.OMITTED) + 1):
                check_deadline()
                payload, used_level = Consolidator.flattened_source_summary_messages(
                    nodes_msgs, previous, level=lvl, append_delta=append_delta,
                )
                fits, rejection = CompactionEngine._measure_auxiliary_fit(
                    state, summary_runtime, compaction, payload,
                    allowance=allowance, deadline=deadline,
                )
                if fits:
                    return payload, used_level, None
                last_rejection = rejection
        if char_budget > 256:
            payload, used_level = Consolidator.flattened_source_summary_messages(
                nodes_msgs, previous, max_chars_budget=256, append_delta=append_delta,
            )
            fits, rejection = CompactionEngine._measure_auxiliary_fit(
                state, summary_runtime, compaction, payload,
                allowance=allowance, deadline=deadline,
            )
            if fits:
                return payload, used_level, None
            last_rejection = rejection
        return None, None, last_rejection

    @staticmethod
    def _fitting_canonical_chunk(
        state: ModelRequestState,
        summary_runtime: LLMRuntime,
        compaction: SourceCompactionState,
        candidate: SourceCompactionCandidate,
        after: int,
        previous: str | None,
        upper: int,
        *,
        allowance: int,
        deadline: float,
        check_deadline: Callable[[], None],
        append_delta: bool = False,
    ) -> tuple[int, SummaryEvidence | None, list[dict[str, Any]] | None, str | None]:
        """Binary-search the largest canonical JSON chunk fitting the auxiliary budget."""
        from kohaku.agent.memory import Consolidator

        low = bisect_right(candidate.boundaries, after)
        high = upper
        best: tuple[int, SummaryEvidence | None, list[dict[str, Any]] | None] = (after, None, None)
        rejection: str | None = None
        while low < high:
            check_deadline()
            index = (low + high) // 2
            boundary = candidate.boundaries[index]
            selected = candidate.summary_evidence(boundary, after=after)
            if not selected.nodes:
                low = index + 1
                continue
            payload = Consolidator.source_summary_messages(
                [node.message for node in selected.nodes],
                previous,
                append_delta=append_delta,
            )
            fits, chunk_reject = CompactionEngine._measure_auxiliary_fit(
                state, summary_runtime, compaction, payload,
                allowance=allowance, deadline=deadline,
            )
            if chunk_reject is not None:
                rejection = chunk_reject
            if fits:
                best = boundary, selected, payload
                low = index + 1
            else:
                high = index
        return best[0], best[1], best[2], rejection

    @staticmethod
    def _fitting_flattened_chunk(
        state: ModelRequestState,
        summary_runtime: LLMRuntime,
        compaction: SourceCompactionState,
        candidate: SourceCompactionCandidate,
        after: int,
        previous: str | None,
        upper: int,
        *,
        allowance: int,
        aux_input_capacity: int,
        deadline: float,
        check_deadline: Callable[[], None],
        shrink_factor: float = 1.0,
        char_cap: int | None = None,
        append_delta: bool = False,
    ) -> tuple[int, SummaryEvidence | None, list[dict[str, Any]] | None, int | None, str | None]:
        """Binary-search the largest Mode 2 flattened chunk fitting the auxiliary budget."""
        low = bisect_right(candidate.boundaries, after)
        high = upper
        best: tuple[int, SummaryEvidence | None, list[dict[str, Any]] | None, int | None] = (
            after, None, None, None,
        )
        rejection: str | None = None
        # Fast path: Mode 2 normally fits the entire remaining range in one call.
        if low < high:
            check_deadline()
            full_boundary = candidate.boundaries[high - 1]
            full_selected = candidate.summary_evidence(full_boundary, after=after)
            if full_selected.nodes:
                full_payload, full_level, full_reject = CompactionEngine._prepare_flattened_payload(
                    state, summary_runtime, compaction, full_selected, previous,
                    allowance=allowance, aux_input_capacity=aux_input_capacity,
                    deadline=deadline, check_deadline=check_deadline,
                    shrink_factor=shrink_factor, char_cap=char_cap,
                    append_delta=append_delta,
                )
                if full_payload is not None:
                    return full_boundary, full_selected, full_payload, full_level, None
                rejection = full_reject or rejection
                high -= 1
        while low < high:
            check_deadline()
            index = (low + high) // 2
            boundary = candidate.boundaries[index]
            selected = candidate.summary_evidence(boundary, after=after)
            if not selected.nodes:
                low = index + 1
                continue
            payload, used_level, reject_reason = CompactionEngine._prepare_flattened_payload(
                state, summary_runtime, compaction, selected, previous,
                allowance=allowance, aux_input_capacity=aux_input_capacity,
                deadline=deadline, check_deadline=check_deadline,
                shrink_factor=shrink_factor, char_cap=char_cap,
                append_delta=append_delta,
            )
            if payload is not None:
                best = boundary, selected, payload, used_level
                low = index + 1
            else:
                rejection = reject_reason or rejection
                high = index
        return best[0], best[1], best[2], best[3], rejection

    @staticmethod
    def _select_fold_chunk(
        state: ModelRequestState,
        summary_runtime: LLMRuntime,
        compaction: SourceCompactionState,
        candidate: SourceCompactionCandidate,
        metrics: SourceCompactionMetrics,
        prefix_plan: _PrefixPlan,
        loop_state: _FoldLoopState,
        *,
        tool_definitions: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
        allowance: int,
        aux_input_capacity: int,
        deadline: float,
        check_deadline: Callable[[], None],
    ) -> _SelectedFoldChunk:
        """Select Mode 1 prefix, Mode 0 canonical, or Mode 2 flattened chunk for this fold."""
        if (
            not loop_state.prefix_exhausted
            and (loop_state.fold_index == 0 or loop_state.nudge_pending)
            and loop_state.overflow_upper is None
            and prefix_plan.mode == 'historical_prefix'
            and prefix_plan.selection is not None
            and prefix_plan.payload is not None
        ):
            prefix_boundary = prefix_plan.selection.boundary
            if prefix_boundary is None:
                raise SourceValidationError('Verified historical prefix selection lost its boundary')
            evidence = candidate.summary_evidence(prefix_boundary, after=loop_state.cursor)
            if loop_state.nudge_pending:
                loop_state.nudge_pending = False
                prepared = [
                    *prefix_plan.payload[:-1],
                    {
                        'role': 'user',
                        'content': (
                            f"{prefix_plan.payload[-1]['content']}\n\n"
                            'Do not call tools or continue the task. Return only the '
                            'structured summary using the required headings.'
                        ),
                    },
                ]
                call_tool_choice = 'none' if tool_definitions else None
            else:
                prepared = prefix_plan.payload
                call_tool_choice = tool_choice
            return _SelectedFoldChunk(
                chosen=prefix_boundary,
                evidence=evidence,
                prepared=prepared,
                call_mode='prefix',
                call_tools=tool_definitions,
                call_tool_choice=call_tool_choice,
                append_delta=prefix_plan.append_delta,
            )

        upper = len(candidate.boundaries)
        if loop_state.truncated_boundaries:
            upper = min(upper, bisect_right(candidate.boundaries, min(loop_state.truncated_boundaries) - 1))
        if loop_state.overflow_upper is not None:
            upper = min(upper, loop_state.overflow_upper)

        append_delta = can_append_summary_segment(
            loop_state.summary,
            max_segments=compaction.max_append_segments,
        )
        chosen: int | None = None
        evidence: SummaryEvidence | None = None
        prepared: list[dict[str, Any]] | None = None
        chunk_rejection_reason: str | None = None
        if not loop_state.use_flattened_mode:
            chosen, evidence, prepared, chunk_rejection_reason = CompactionEngine._fitting_canonical_chunk(
                state, summary_runtime, compaction, candidate,
                loop_state.cursor, loop_state.summary, upper,
                allowance=allowance, deadline=deadline, check_deadline=check_deadline,
                append_delta=append_delta,
            )
            if (
                (evidence is None or prepared is None)
                and loop_state.truncated_failure is None
            ):
                loop_state.use_flattened_mode = True
                metrics.prefix_mode = 'flattened'
                metrics.prefix_fallback_reason = (
                    metrics.prefix_fallback_reason
                    or chunk_rejection_reason
                    or 'eligible_source_chunk_exceeds_auxiliary_budget'
                )

        if prepared is None and loop_state.use_flattened_mode:
            shrink_factor = (
                SHRINK_STEPS[min(loop_state.flattened_shrink_step - 1, len(SHRINK_STEPS) - 1)]
                if loop_state.flattened_shrink_step > 0
                else 1.0
            )
            (
                chosen,
                evidence,
                prepared,
                used_flatten_level,
                chunk_rejection_reason,
            ) = CompactionEngine._fitting_flattened_chunk(
                state, summary_runtime, compaction, candidate,
                loop_state.cursor, loop_state.summary, upper,
                allowance=allowance, aux_input_capacity=aux_input_capacity,
                deadline=deadline, check_deadline=check_deadline,
                shrink_factor=shrink_factor, char_cap=loop_state.flattened_char_cap,
                append_delta=append_delta,
            )
            if used_flatten_level is not None:
                metrics.flatten_level = (
                    used_flatten_level
                    if metrics.flatten_level is None
                    else max(metrics.flatten_level, used_flatten_level)
                )

        if chosen is None or evidence is None or prepared is None:
            if loop_state.truncated_failure is not None:
                raise SourceCompactionUnavailableError(
                    'Bounded source summary failed: invalid_response',
                    reason=loop_state.truncated_failure,
                )
            raise SourceCompactionUnavailableError(
                'Indivisible source group exceeds the auxiliary budget'
                if loop_state.preflight_rejection is not None
                else 'Eligible source chunk exceeds auxiliary budget',
                reason=(
                    chunk_rejection_reason
                    or loop_state.preflight_rejection
                    or 'eligible_source_chunk_exceeds_auxiliary_budget'
                ),
            )
        return _SelectedFoldChunk(
            chosen=chosen,
            evidence=evidence,
            prepared=prepared,
            call_mode='canonical',
            call_tools=None,
            call_tool_choice=None,
            append_delta=append_delta,
        )

    @staticmethod
    def _handle_fold_failure(
        candidate: SourceCompactionCandidate,
        metrics: SourceCompactionMetrics,
        loop_state: _FoldLoopState,
        selection: _SelectedFoldChunk,
        result: SourceSummaryResult,
        *,
        fold_limit: int,
        observed_calls: int,
        tool_definitions: list[dict[str, Any]] | None,
        has_main_preview: bool,
        check_deadline: Callable[[], None],
    ) -> None:
        """Apply 1-nudge / Mode 2 escalation / shrink recovery, or raise terminal failure."""
        failure_reason = result.failure_reason or 'summary_provider_error'
        if selection.call_mode == 'prefix':
            allow_empty = bool(tool_definitions) or not has_main_preview
            if (
                not metrics.nudge_used
                and failure_reason in {'summary_tool_calls', 'summary_empty'}
                and (failure_reason == 'summary_tool_calls' or allow_empty)
                and loop_state.fold_index < fold_limit - 1
            ):
                metrics.nudge_used = True
                loop_state.nudge_pending = True
                if observed_calls > 0:
                    loop_state.fold_index += 1
                check_deadline()
                return
            if (
                failure_reason in {
                    'local_estimated_admission',
                    'payload_bytes',
                    'backend_context_overflow',
                    'summary_truncated',
                    'unsupported_auxiliary_envelope',
                    'invalid_request_envelope',
                }
                or (
                    metrics.nudge_used
                    and failure_reason in {'summary_tool_calls', 'summary_empty', 'summary_provider_error'}
                )
                or (
                    failure_reason == 'summary_provider_error'
                    and result.error_status_code in {400, 422}
                )
                or (
                    failure_reason in {'summary_tool_calls', 'summary_empty'}
                    and allow_empty
                )
            ) and loop_state.fold_index < fold_limit - 1:
                loop_state.prefix_exhausted = True
                loop_state.use_flattened_mode = True
                metrics.prefix_mode = 'flattened'
                metrics.prefix_fallback_reason = failure_reason
                if observed_calls > 0:
                    loop_state.fold_index += 1
                check_deadline()
                return

        if (
            result.status == 'input_overflow'
            and failure_reason in {
                'local_estimated_admission',
                'payload_bytes',
                'backend_context_overflow',
            }
        ):
            if not loop_state.use_flattened_mode:
                cursor_low = bisect_right(candidate.boundaries, loop_state.cursor)
                chosen_index = bisect_right(candidate.boundaries, selection.chosen) - 1
                if (
                    chosen_index > cursor_low
                    and loop_state.overflow_shrinks < loop_state.max_overflow_shrinks
                    and (observed_calls == 0 or loop_state.fold_index < fold_limit - 1)
                ):
                    loop_state.overflow_upper = max(
                        cursor_low + 1,
                        cursor_low + (chosen_index - cursor_low) // 2,
                    )
                    loop_state.overflow_shrinks += 1
                    if observed_calls > 0:
                        loop_state.fold_index += 1
                    check_deadline()
                    return
                if observed_calls == 0 or loop_state.fold_index < fold_limit - 1:
                    loop_state.use_flattened_mode = True
                    metrics.prefix_mode = 'flattened'
                    metrics.prefix_fallback_reason = failure_reason
                    loop_state.overflow_upper = None
                    if observed_calls > 0:
                        loop_state.fold_index += 1
                    check_deadline()
                    return
            elif loop_state.flattened_shrink_step < len(SHRINK_STEPS) and (
                observed_calls == 0 or loop_state.fold_index < fold_limit - 1
            ):
                factor = SHRINK_STEPS[loop_state.flattened_shrink_step]
                loop_state.flattened_shrink_step += 1
                prev_content = str(selection.prepared[-1].get('content') or '')
                if prev_content:
                    loop_state.flattened_char_cap = max(256, int(len(prev_content) * factor))
                if observed_calls > 0:
                    loop_state.fold_index += 1
                check_deadline()
                return

        if failure_reason == 'summary_truncated' and loop_state.fold_index < fold_limit - 1:
            if not loop_state.use_flattened_mode:
                cursor_low = bisect_right(candidate.boundaries, loop_state.cursor)
                chosen_index = bisect_right(candidate.boundaries, selection.chosen) - 1
                if chosen_index > cursor_low:
                    loop_state.truncated_boundaries.add(selection.chosen)
                    loop_state.truncated_failure = failure_reason
                    loop_state.fold_index += 1
                    check_deadline()
                    return
                loop_state.use_flattened_mode = True
                metrics.prefix_mode = 'flattened'
                metrics.prefix_fallback_reason = failure_reason
                loop_state.truncated_boundaries.clear()
                loop_state.fold_index += 1
                check_deadline()
                return
            if loop_state.flattened_shrink_step < len(SHRINK_STEPS):
                factor = SHRINK_STEPS[loop_state.flattened_shrink_step]
                loop_state.flattened_shrink_step += 1
                prev_content = str(selection.prepared[-1].get('content') or '')
                if prev_content:
                    loop_state.flattened_char_cap = max(256, int(len(prev_content) * factor))
                loop_state.fold_index += 1
                check_deadline()
                return

        if failure_reason == 'summary_idle_timeout' and loop_state.fold_index < fold_limit - 1:
            # A slow/smaller model stalled prefilling a large compaction prompt:
            # escalate into Mode 2 or halve the flattened transcript size before retrying.
            if not loop_state.use_flattened_mode:
                loop_state.prefix_exhausted = True
                loop_state.use_flattened_mode = True
                metrics.prefix_mode = 'flattened'
                metrics.prefix_fallback_reason = failure_reason
                prev_chars = sum(len(str(msg.get('content') or '')) for msg in selection.prepared)
                if prev_chars > 0:
                    loop_state.flattened_char_cap = max(2048, int(prev_chars * 0.5))
                if observed_calls > 0:
                    loop_state.fold_index += 1
                check_deadline()
                return
            if loop_state.flattened_shrink_step < len(SHRINK_STEPS):
                loop_state.flattened_shrink_step += 1
                prev_content = str(selection.prepared[-1].get('content') or '')
                if prev_content:
                    loop_state.flattened_char_cap = max(2048, int(len(prev_content) * 0.5))
                if observed_calls > 0:
                    loop_state.fold_index += 1
                check_deadline()
                return

        raise SourceCompactionUnavailableError(
            'Bounded source summary failed: ' + result.status,
            reason=failure_reason,
            error_status_code=result.error_status_code,
            error_category=result.error_category,
        )

    async def compact_now(
        self,
        session_key: str,
        *,
        writer: SourceTurnWriter,
        runtime: LLMRuntime,
        tools: ToolRegistry,
        settings: SourceCompactionConfig,
        max_tool_result_chars: int,
        force: bool = True,
        events: EventSink = NO_EVENTS,
    ) -> bool:
        """Compact a persisted session under the caller's existing execution owner."""
        if writer.owner.key != session_key:
            raise ValueError("Compaction requires the current session owner.")
        snapshot = writer.owner.read_snapshot()
        nodes = source_nodes(snapshot.events)
        if not nodes:
            return False
        view = SourceTranscript(nodes)
        rows = view.messages()
        last_user_index = next(
            (idx for idx in range(len(nodes) - 1, -1, -1) if nodes[idx].message.get("role") == "user"),
            None,
        )
        checkpoint_boundary = (
            int(snapshot.checkpoint["boundary"])
            if snapshot.checkpoint is not None and isinstance(snapshot.checkpoint.get("boundary"), int)
            else 0
        )
        covered_ids = {event["_event_id"] for event in snapshot.events[:checkpoint_boundary]}
        prefix_nodes = (
            nodes[:last_user_index]
            if last_user_index is not None and last_user_index > 0
            else ()
        )
        # Keep the newest user turn uncompacted when earlier uncompacted history
        # exists; if all earlier turns are already covered by a checkpoint, allow
        # compacting the remaining completed turn.
        has_uncovered_prefix = any(node.event_id not in covered_ids for node in prefix_nodes)
        eligible_nodes = prefix_nodes if has_uncovered_prefix else nodes
        state = ModelRequestState(
            config=ContextGovernanceConfig(
                runtime.provider, runtime.model, tools, None, session_key, max_tool_result_chars,
                context_window_tokens=runtime.context_window_tokens,
                max_tokens=runtime.generation.max_tokens, generation=runtime.generation,
                preserve_source=True,
            ),
            source=SourceRequestLedger(
                view, initial_eligible_ids=frozenset(n.event_id for n in eligible_nodes),
            ),
            source_compaction=SourceCompactionState(
                writer, runtime, rows, None,
                idle_timeout_seconds=settings.idle_timeout_seconds,
                overall_timeout_seconds=settings.overall_timeout_seconds,
                pressure_trigger_ratio=settings.pressure_trigger_ratio,
                target_ratio=settings.target_ratio,
                summary_generation_tokens=settings.summary_generation_tokens,
                max_append_segments=settings.max_append_segments,
            ),
            events=events,
        )
        definitions = tools.get_definitions()
        view = self.admit_source_checkpoint(state, view, tool_definitions=definitions)
        await self.compact_source_request(
            state, view, tool_definitions=definitions, force=force,
        )
        return writer.owner.read_snapshot().state.checkpoint_id != snapshot.state.checkpoint_id

    async def compact_source_request(self: ContextGovernor, state: ModelRequestState, view: SourceTranscript, *,
                                     tool_definitions: list[dict[str, Any]] | None,
                                     force: bool = False,
                                     stream: bool = False,
                                     tool_choice: str | dict[str, Any] | None = None,
                                     provider_context: ProviderCallContext | None = None,
                                     recovery_root_reason: str | None = None,
                                     rejected_input_tokens: int | None = None) -> SourceTranscript:
        """Summarize eligible closed source chunks at the configured pressure."""
        from kohaku.agent.memory import Consolidator
        from kohaku.session.checkpoint_dependencies import (
            ConsumedSummaryChunk,
            SummaryDependencyProof,
        )

        compaction = state.source_compaction
        budget = self.input_budget(state.config)
        if compaction is None or not state.config.context_window_tokens or budget <= 0:
            return view
        deadline = asyncio.get_running_loop().time() + compaction.overall_timeout_seconds

        def check_deadline() -> None:
            if asyncio.get_running_loop().time() >= deadline:
                raise SourceCompactionUnavailableError(
                    'Source compaction operation deadline expired',
                    reason='summary_overall_timeout',
                )

        check_deadline()
        if compaction.artifact_projection_unavailable:
            return view
        main_preview = self._prepared_budget_preview(
            state.config,
            view.messages(),
            tool_definitions=tool_definitions,
            stream=stream,
            tool_choice=tool_choice,
            provider_context=provider_context,
        )
        active_fallback_index = (
            main_preview.route.fallback_index
            if main_preview is not None and main_preview.route is not None
            else (
                provider_context.route_candidate_index
                if provider_context is not None and provider_context.route_candidate_index > 0
                else 0
            )
        )
        summary_runtime = compaction.runtime
        if active_fallback_index > 0:
            resolve_leaf = getattr(compaction.runtime.provider, 'resolve_leaf_runtime', None)
            if callable(resolve_leaf):
                resolved_leaf = resolve_leaf(
                    compaction.runtime,
                    fallback_index=active_fallback_index,
                )
                if isinstance(resolved_leaf, LLMRuntime):
                    summary_runtime = resolved_leaf
        anchor_for_estimate = (
            provider_context.prompt_usage_anchor
            if provider_context is not None
            else state.prompt_usage_anchor
        )
        current_epoch = state.source.projection_epoch if state.source is not None else None
        if main_preview is not None:
            estimated = main_preview.measurement.input_tokens
            measurement_source = main_preview.measurement.source
            budget = main_preview.measurement.input_limit_tokens or 0
        else:
            estimated, measurement_source = TokenMeter.estimate_anchored_tokens(
                summary_runtime.provider,
                summary_runtime.model,
                view.messages(),
                tool_definitions,
                anchor=anchor_for_estimate,
                projection_epoch=current_epoch,
                fallback=governance.estimate_prompt_tokens_chain,
            )
            if summary_runtime is not compaction.runtime and summary_runtime.context_window_tokens:
                budget = max(
                    0,
                    summary_runtime.context_window_tokens
                    - summary_runtime.generation.max_tokens
                    - SNIP_SAFETY_BUFFER,
                )
            else:
                budget = self.input_budget(state.config)
        if main_preview is None and not budget:
            budget = self.input_budget(state.config)
        if (
            type(rejected_input_tokens) is int
            and rejected_input_tokens > 0
            and rejected_input_tokens > estimated
        ):
            estimated = rejected_input_tokens
        check_deadline()
        generation_allowance = self._summary_generation_allowance(compaction, budget)
        summary_reserve = self._summary_reserve(state.config, compaction, budget)
        if (
            not force
            and estimated < budget * compaction.pressure_trigger_ratio
            and estimated + summary_reserve < budget
        ):
            return view
        attempt = self.capture_source_compaction(state, view, tool_definitions=tool_definitions)
        check_deadline()
        candidate = attempt.candidate
        if not candidate.boundaries:
            return view  # The caller still enforces the hard limit before transport.
        final_boundary = candidate.boundaries[-1]
        final_evidence = candidate.summary_evidence(final_boundary)
        if not final_evidence.nodes:
            return view
        dependencies_present = bool(
            final_evidence.retrievals
            or final_evidence.projections
            or candidate.previous_checkpoint is not None and candidate.previous_checkpoint.artifact_references
        )
        if dependencies_present and not self._has_active_retrieval_schema(state, attempt):
            # The active main request cannot resolve a dependency-bearing
            # checkpoint. Keep canonical source and let the final main budget
            # guard decide whether the request can proceed.
            return view
        target = int(budget * compaction.target_ratio)
        preview = candidate.rebuild(final_boundary, CheckpointNode('preview', 'x')).with_runtime(*attempt.request_notes)
        fixed_preview = self._prepared_budget_preview(
            state.config,
            preview.messages(),
            tool_definitions=tool_definitions,
            stream=stream,
            tool_choice=tool_choice,
            provider_context=provider_context,
        )
        if fixed_preview is not None:
            fixed_tokens = fixed_preview.measurement.input_tokens
            budget = fixed_preview.measurement.input_limit_tokens or 0
        else:
            fixed_tokens, _ = governance.estimate_prompt_tokens_chain(
                state.config.provider,
                state.config.model,
                preview.messages(),
                tool_definitions,
            )
        check_deadline()
        if fixed_tokens >= budget:
            self.ensure_request_fits(
                state.config,
                preview.messages(),
                tool_definitions=tool_definitions,
                stream=stream,
                tool_choice=tool_choice,
                provider_context=provider_context,
            )
            raise SourceCompactionUnavailableError(
                'No room for a bounded source summary',
                reason='fixed_prefix_exceeds_auxiliary_budget',
            )
        headroom = max(1, (target if fixed_tokens < target else budget) - fixed_tokens)
        retained_tokens = max(
            1,
            min(generation_allowance, headroom),
        )
        allowance = retained_tokens
        prefix_plan = CompactionEngine._plan_prefix_summary(
            state,
            view,
            candidate,
            final_boundary=final_boundary,
            summary_runtime=summary_runtime,
            compaction=compaction,
            active_fallback_index=active_fallback_index,
            main_preview=main_preview,
            tool_definitions=tool_definitions,
            tool_choice=tool_choice,
            allowance=allowance,
            anchor_for_estimate=anchor_for_estimate,
            current_epoch=current_epoch,
            deadline=deadline,
        )
        prefix_mode = prefix_plan.mode
        prefix_selection = prefix_plan.selection

        metrics = SourceCompactionMetrics(
            'root' if candidate.stream_id is None else 'local',
            estimated,
            root_reason=recovery_root_reason,
            prefix_mode=prefix_plan.mode,
            prefix_fallback_reason=prefix_plan.fallback_reason,
            prefix_source_nodes=prefix_plan.source_nodes,
            prefix_estimated_tokens=prefix_plan.estimated_tokens,
            converted_prefix_match=prefix_plan.converted_match,
            measurement_source=measurement_source,
            selected_capacity=(
                main_preview.measurement.total_limit_tokens
                if main_preview is not None
                else summary_runtime.context_window_tokens or state.config.context_window_tokens
            ),
            completion_reserve=(
                main_preview.measurement.completion_reserve_tokens
                if main_preview is not None
                else summary_runtime.generation.max_tokens
            ),
            safety_buffer=(
                main_preview.measurement.safety_buffer_tokens
                if main_preview is not None
                else SNIP_SAFETY_BUFFER
            ),
            payload_bytes=(
                main_preview.measurement.measured_bytes if main_preview is not None else None
            ),
            summary_generation_allowance=generation_allowance,
            summary_retained_tokens=retained_tokens,
            summary_reserve_tokens=summary_reserve,
        )
        compaction.attempts.append(metrics)
        started = monotonic()
        compaction_id = uuid4().hex
        loop_state = _FoldLoopState(
            cursor=candidate.previous_boundary,
            summary=candidate.previous_checkpoint.summary if candidate.previous_checkpoint is not None else None,
        )
        consumed: list[ConsumedSummaryChunk] = []

        started_emitted = False

        async def emit_started() -> None:
            nonlocal started_emitted
            check_deadline()
            started_emitted = True
            async with asyncio.timeout_at(deadline):
                await state.events.emit(
                    ContextCompactionEvent(compaction_id=compaction_id, phase='started'),
                )
            check_deadline()

        async def emit_terminal(
            phase: Literal['succeeded', 'failed', 'cancelled'],
        ) -> None:
            try:
                async with asyncio.timeout(2.0):
                    await state.events.emit(
                        ContextCompactionEvent(compaction_id=compaction_id, phase=phase),
                    )
            except TimeoutError:
                pass
            except asyncio.CancelledError:
                if phase != 'cancelled':
                    raise
            except Exception:
                if phase != 'succeeded':
                    pass

        try:
            aux_window = (
                summary_runtime.context_window_tokens
                or state.config.context_window_tokens
                or 0
            )
            aux_input_capacity = max(1, aux_window - allowance - SNIP_SAFETY_BUFFER)

            # Preflight the partitions that can be reached within the fold limit.
            # When canonical JSON exceeds the auxiliary budget on an indivisible
            # group (or requires more than fold_limit folds), escalate into Mode 2
            # progressive flattened-text rendering and preflight that as well so
            # truly irreducible groups fail cleanly with zero transport calls.
            fold_limit = 4
            partition = loop_state.cursor
            preflight_folds = fold_limit
            if prefix_mode == 'historical_prefix' and prefix_selection is not None:
                if prefix_selection.boundary is None:
                    raise SourceValidationError('Verified historical prefix selection lost its boundary')
                partition = prefix_selection.boundary
                preflight_folds -= 1
            canonical_escalate = False
            remaining_preflight_folds = preflight_folds
            # OpenCode-aligned cross-window rule: when prefix reuse does not apply
            # on a model switch (no KV-cache hit to preserve) or tool-heavy history
            # on a real transport, test whether the entire eligible range fits in one
            # canonical call; if not, escalate immediately to Mode 2 progressive
            # flattening instead of sending multiple huge uncached canonical JSON folds.
            full_evidence_for_preflight = (
                candidate.summary_evidence(final_boundary, after=partition)
                if prefix_mode != 'historical_prefix' and partition < final_boundary
                else None
            )
            has_tool_outputs = (
                any(node.message.get('role') == 'tool' for node in full_evidence_for_preflight.nodes)
                if full_evidence_for_preflight is not None
                else False
            )
            prefer_single_pass_flattened = (
                full_evidence_for_preflight is not None
                and (
                    prefix_plan.fallback_reason in {
                        'converted_prefix_mismatch',
                        'heterogeneous_summary_runtime',
                    }
                    or (
                        has_tool_outputs
                        and (
                            main_preview is not None
                            or prefix_plan.fallback_reason == 'prefix_exceeds_auxiliary_budget'
                        )
                    )
                )
            )
            if prefer_single_pass_flattened and full_evidence_for_preflight is not None:
                from kohaku.agent.memory import Consolidator

                full_canonical = Consolidator.source_summary_messages(
                    [node.message for node in full_evidence_for_preflight.nodes], None,
                )
                full_fits, full_reject = CompactionEngine._measure_auxiliary_fit(
                    state, summary_runtime, compaction, full_canonical,
                    allowance=allowance, deadline=deadline,
                )
                if full_fits:
                    partition = final_boundary
                    remaining_preflight_folds -= 1
                else:
                    canonical_escalate = True
                    loop_state.preflight_rejection = (
                        full_reject or 'cross_window_history_exceeds_auxiliary_budget'
                    )
            else:
                for _ in range(preflight_folds):
                    if partition == final_boundary:
                        break
                    boundary, _, _, rejection = CompactionEngine._fitting_canonical_chunk(
                        state, summary_runtime, compaction, candidate,
                        partition, None, len(candidate.boundaries),
                        allowance=allowance, deadline=deadline, check_deadline=check_deadline,
                    )
                    if boundary == partition:
                        canonical_escalate = True
                        loop_state.preflight_rejection = (
                            rejection or 'indivisible_source_group_exceeds_auxiliary_budget'
                        )
                        break
                    partition = boundary
                    remaining_preflight_folds -= 1
            if canonical_escalate:
                loop_state.use_flattened_mode = True
                if metrics.prefix_mode != 'historical_prefix':
                    metrics.prefix_mode = 'flattened'
                    metrics.prefix_fallback_reason = (
                        metrics.prefix_fallback_reason
                        or loop_state.preflight_rejection
                        or 'indivisible_source_group_exceeds_auxiliary_budget'
                    )
                flat_partition = partition
                flat_folds = max(1, remaining_preflight_folds)
                for _ in range(flat_folds):
                    if flat_partition == final_boundary:
                        break
                    flat_boundary, _, _, _, flat_rejection = CompactionEngine._fitting_flattened_chunk(
                        state, summary_runtime, compaction, candidate,
                        flat_partition, None, len(candidate.boundaries),
                        allowance=allowance, aux_input_capacity=aux_input_capacity,
                        deadline=deadline, check_deadline=check_deadline,
                    )
                    if flat_boundary == flat_partition:
                        raise SourceCompactionUnavailableError(
                            'Indivisible source group exceeds the auxiliary budget',
                            reason=(
                                flat_rejection
                                or loop_state.preflight_rejection
                                or 'indivisible_source_group_exceeds_auxiliary_budget'
                            ),
                        )
                    flat_partition = flat_boundary

            while loop_state.fold_index < fold_limit:
                selection = CompactionEngine._select_fold_chunk(
                    state, summary_runtime, compaction, candidate,
                    metrics, prefix_plan, loop_state,
                    tool_definitions=tool_definitions, tool_choice=tool_choice,
                    allowance=allowance, aux_input_capacity=aux_input_capacity,
                    deadline=deadline, check_deadline=check_deadline,
                )
                preflight = SummaryDependencyProof(candidate, tuple([
                    *consumed,
                    ConsumedSummaryChunk(
                        selection.evidence, loop_state.summary, 'Preflight dependency validation.',
                    ),
                ]))
                self._preflight_summary_dependencies(state, attempt, preflight)
                check_deadline()
                if not started_emitted:
                    await emit_started()
                calls_before = metrics.calls

                def record_auxiliary_attempt(_kind: str) -> None:
                    metrics.calls += 1

                try:
                    async with asyncio.timeout_at(deadline):
                        result = await Consolidator.summarize_prepared_source_chunk(
                            selection.prepared,
                            runtime=summary_runtime,
                            max_output_tokens=allowance,
                            retained_text_tokens=retained_tokens,
                            request_deadline_monotonic=deadline,
                            stream_idle_timeout_seconds=compaction.idle_timeout_seconds,
                            source_summary_mode=selection.call_mode,
                            tools=selection.call_tools,
                            tool_choice=selection.call_tool_choice,
                            on_transport_attempt=record_auxiliary_attempt,
                            max_transient_retries=3,
                        )
                except BaseException:
                    if metrics.calls > calls_before:
                        metrics.usage_unknown = True
                    raise
                observed_calls = metrics.calls - calls_before
                if result.calls > observed_calls:
                    metrics.calls += result.calls - observed_calls
                call_cost = max(observed_calls, result.calls)
                if call_cost and result.usage is None:
                    metrics.usage_unknown = True
                if result.usage is not None:
                    metrics.usage = result.usage if metrics.usage is None else metrics.usage + result.usage
                if result.summary is None or result.status != 'complete':
                    CompactionEngine._handle_fold_failure(
                        candidate, metrics, loop_state, selection, result,
                        fold_limit=fold_limit, observed_calls=call_cost,
                        tool_definitions=tool_definitions,
                        has_main_preview=(main_preview is not None),
                        check_deadline=check_deadline,
                    )
                    continue
                next_summary = result.summary
                appended_candidate = (
                    append_summary_segment(loop_state.summary, result.summary)
                    if selection.append_delta and loop_state.summary is not None
                    else None
                )
                if appended_candidate is not None:
                    next_summary = appended_candidate

                def _measure_rebuilt(summary_text: str) -> int:
                    rebuilt_transcript = candidate.rebuild(
                        selection.chosen, CheckpointNode('preview', summary_text),
                    ).with_runtime(*attempt.request_notes)
                    preview_result = self._prepared_budget_preview(
                        state.config,
                        rebuilt_transcript.messages(),
                        tool_definitions=tool_definitions,
                        stream=stream,
                        tool_choice=tool_choice,
                        provider_context=provider_context,
                    )
                    if preview_result is not None:
                        return preview_result.measurement.input_tokens
                    estimated_after, _ = governance.estimate_prompt_tokens_chain(
                        state.config.provider,
                        state.config.model,
                        rebuilt_transcript.messages(),
                        tool_definitions,
                    )
                    return estimated_after

                after_tokens = _measure_rebuilt(next_summary)
                if appended_candidate is not None and after_tokens >= budget:
                    next_summary = result.summary
                    after_tokens = _measure_rebuilt(next_summary)
                consumed.append(
                    ConsumedSummaryChunk(selection.evidence, loop_state.summary, next_summary),
                )
                loop_state.summary = next_summary
                loop_state.cursor = selection.chosen
                loop_state.truncated_boundaries.clear()
                loop_state.overflow_upper = None
                loop_state.overflow_shrinks = 0
                loop_state.prefix_exhausted = True
                loop_state.nudge_pending = False
                loop_state.flattened_shrink_step = 0
                loop_state.flattened_char_cap = None
                loop_state.fold_index += 1
                metrics.boundary = loop_state.cursor
                metrics.after_tokens = after_tokens
                if (not force and after_tokens <= target) or loop_state.cursor == final_boundary:
                    break
            if loop_state.summary is None or loop_state.cursor == candidate.previous_boundary:
                raise SourceCompactionUnavailableError(
                    'No source compaction progress',
                    reason='no_progress',
                )
            usage = None if metrics.usage_unknown or metrics.usage is None else {
                key: value for key, value in metrics.usage.to_dict().items() if type(value) is int
            }
            check_deadline()
            published = self.publish_source_compaction(state, attempt, boundary=loop_state.cursor,
                                                      summary=loop_state.summary, auxiliary_usage=usage,
                                                      retained_text_tokens=retained_tokens,
                                                      proof=SummaryDependencyProof(candidate, tuple(consumed)),
                                                      stream=stream,
                                                      tool_choice=tool_choice,
                                                      provider_context=provider_context,
                                                      deadline_monotonic=deadline,
                                                      producing_runtime=summary_runtime)
            metrics.status = 'succeeded'
        except TimeoutError as exc:
            metrics.status = 'failed'
            metrics.failure_reason = 'summary_overall_timeout'
            if started_emitted:
                await emit_terminal('failed')
            raise SourceCompactionUnavailableError(
                'Source compaction operation deadline expired',
                reason='summary_overall_timeout',
            ) from exc
        except BaseException as exc:
            metrics.status = 'cancelled' if isinstance(exc, asyncio.CancelledError) else 'failed'
            if isinstance(exc, SourceCompactionUnavailableError):
                metrics.failure_reason = exc.reason
                metrics.failure_status_code = exc.error_status_code
                metrics.failure_error_category = exc.error_category
            elif isinstance(exc, ProviderRequestRejected):
                metrics.failure_reason = exc.reason
            elif isinstance(exc, SourceValidationError):
                metrics.failure_reason = 'source_validation'
            else:
                metrics.failure_reason = (
                    'cancelled' if isinstance(exc, asyncio.CancelledError)
                    else 'summary_provider_error'
                )
            if started_emitted:
                await emit_terminal(
                    'cancelled' if isinstance(exc, asyncio.CancelledError) else 'failed',
                )
            raise
        finally:
            metrics.latency_ms = max(0, int((monotonic() - started) * 1000))
            usage = metrics.usage
            logger.debug(
                'Source compaction provider={} model={} scope={} status={} boundary={} '
                'before_tokens={} after_tokens={} calls={} known_tokens={} usage_input_tokens={} '
                'usage_output_tokens={} cache_read_tokens={} cache_write_tokens={} usage_unknown={} '
                'measurement_source={} selected_capacity={} completion_reserve={} safety_buffer={} '
                'payload_bytes={} latency_ms={} root_reason={} failure_reason={} prefix_mode={} '
                'prefix_fallback_reason={} prefix_source_nodes={} prefix_estimated_tokens={} '
                'converted_prefix_match={} summary_generation_allowance={} '
                'summary_retained_tokens={} summary_reserve_tokens={} '
                'flatten_level={} nudge_used={} '
                'failure_status_code={} failure_error_category={}',
                summary_runtime.provider.provider_name,
                summary_runtime.model,
                metrics.scope,
                metrics.status,
                metrics.boundary,
                metrics.before_tokens,
                metrics.after_tokens,
                metrics.calls,
                usage.total_tokens if usage is not None else None,
                usage.input_tokens if usage is not None else None,
                usage.output_tokens if usage is not None else None,
                usage.cache_read_tokens if usage is not None else None,
                usage.cache_write_tokens if usage is not None else None,
                metrics.usage_unknown,
                metrics.measurement_source,
                metrics.selected_capacity,
                metrics.completion_reserve,
                metrics.safety_buffer,
                metrics.payload_bytes,
                metrics.latency_ms,
                metrics.root_reason,
                metrics.failure_reason,
                metrics.prefix_mode,
                metrics.prefix_fallback_reason,
                metrics.prefix_source_nodes,
                metrics.prefix_estimated_tokens,
                metrics.converted_prefix_match,
                metrics.summary_generation_allowance,
                metrics.summary_retained_tokens,
                metrics.summary_reserve_tokens,
                metrics.flatten_level,
                metrics.nudge_used,
                metrics.failure_status_code,
                metrics.failure_error_category,
            )
        if started_emitted:
            await emit_terminal('succeeded')
        return published

    async def compact_legacy_history(
        self: ContextGovernor,
        state: ModelRequestState,
        compaction: ContextCompactionState,
        messages: list[dict[str, Any]],
        pressure: tuple[int, str],
        *,
        tool_definitions: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        """Replace accepted history H with a checkpoint while preserving delta."""
        measured, _source = pressure
        compaction_id = uuid4().hex
        await state.events.emit(
            ContextCompactionEvent(compaction_id=compaction_id, phase="started"),
        )
        try:
            delta_messages = compaction.delta_after_accepted(messages)
            consolidation_prefix = self.prepare_messages_for_model(
                state.config,
                compaction.accepted_messages,
            )
            summary = await compaction.consolidate_history(
                deepcopy(consolidation_prefix),
                compaction.active_summary,
            )
            if not summary:
                raise ContextWindowExceededError(
                    session_key=state.config.session_key,
                    estimated_tokens=measured,
                    input_budget=self.input_budget(state.config),
                    source=_source,
                )

            compaction.active_summary = summary
            prepared = self.prepare_messages_for_model(
                state.config,
                [
                    *self._summary_transcript(compaction, summary),
                    {"role": "user", "content": SUMMARY_CONTINUATION_TEXT},
                    *delta_messages,
                ],
            )
            state.usage = None
            state.local_usage_anchor = None
            state.prompt_usage_anchor = None
            prepared = self.ensure_request_fits(
                state.config,
                prepared,
                tool_definitions=tool_definitions,
            )
            compaction.summary_checkpoint = SessionSummaryCheckpoint(
                summary=summary,
                transcript_boundary=compaction.raw_accepted_boundary,
            )
            state.invalidate_context_usage()
        except (Exception, asyncio.CancelledError) as exc:
            await state.events.emit(
                ContextCompactionEvent(
                    compaction_id=compaction_id,
                    phase="cancelled" if isinstance(exc, asyncio.CancelledError) else "failed",
                ),
            )
            raise
        await state.events.emit(
            ContextCompactionEvent(
                compaction_id=compaction_id,
                phase="succeeded",
            ),
        )
        return prepared

    def snip_history(
        self: ContextGovernor,
        config: ContextGovernanceConfig,
        messages: list[dict[str, Any]],
        *,
        tool_definitions: list[dict[str, Any]] | None,
        force: bool = False,
    ) -> list[dict[str, Any]]:
        if not messages or not config.context_window_tokens:
            return messages

        budget = self.input_budget(config)
        if budget <= 0:
            return messages

        if not force:
            estimate, _ = governance.estimate_prompt_tokens_chain(
                config.provider,
                config.model,
                messages,
                tool_definitions,
            )
            if estimate <= budget:
                return messages

        system_messages = [dict(msg) for msg in messages if msg.get("role") == "system"]
        non_system = [dict(msg) for msg in messages if msg.get("role") != "system"]
        if not non_system:
            return messages

        system_tokens = sum(governance.estimate_message_tokens(msg) for msg in system_messages)
        fixed_tokens, _ = governance.estimate_prompt_tokens_chain(
            config.provider,
            config.model,
            system_messages,
            tool_definitions,
        )
        remaining_budget = max(0, budget - max(system_tokens, fixed_tokens))
        anchor = next((msg for msg in non_system if msg.get("role") == "user"), None)
        pin_anchor = anchor is not None and (config.session_key or "").startswith(("delegated:", "child:"))
        if pin_anchor and anchor is not None:
            remaining_budget = max(0, remaining_budget - governance.estimate_message_tokens(anchor))
        kept: list[dict[str, Any]] = []
        kept_tokens = 0
        for message in reversed(non_system):
            msg_tokens = governance.estimate_message_tokens(message)
            if kept and kept_tokens + msg_tokens > remaining_budget:
                break
            kept.append(message)
            kept_tokens += msg_tokens
        kept.reverse()

        tail = self._legal_history_tail(kept, non_system)
        if pin_anchor and anchor is not None and all(row is not anchor for row in tail):
            tail.insert(0, anchor)
        return system_messages + tail


async def run_idle_compaction(
    sessions: SessionManager,
    settings: IdleCompactionConfig,
    compact: Callable[[str, datetime, int], Awaitable[bool]],
) -> None:
    """Inspect idle canonical sessions during the gateway lifetime."""
    checked: dict[str, str] = {}
    while True:
        cutoff = datetime.now(timezone.utc) - timedelta(minutes=settings.idle_minutes)
        rows = await asyncio.to_thread(sessions.list_sessions)
        observed: set[str] = set()
        for row in rows:
            key: object = row.get("key")
            updated: object = row.get("updated_at")
            if not isinstance(key, str) or not isinstance(updated, str):
                continue
            if key.startswith(("dream:", "delegated:", "child:", "ephemeral:")):
                continue
            observed.add(key)
            if checked.get(key) == updated:
                continue
            try:
                stamp = datetime.fromisoformat(updated)
                if stamp.tzinfo is None:
                    stamp = stamp.replace(tzinfo=timezone.utc)
                if stamp <= cutoff and await compact(key, cutoff, settings.min_messages):
                    checked[key] = updated
            except Exception:
                logger.exception("Could not compact an idle session.")
        checked = {key: stamp for key, stamp in checked.items() if key in observed}
        await asyncio.sleep(min(60, settings.idle_minutes * 60))

