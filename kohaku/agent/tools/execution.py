"""Execute tool calls and turn their outcomes into model observations."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from loguru import logger

from kohaku.agent.hook import AgentHook, AgentHookContext
from kohaku.agent.policy import ToolPolicy, ToolPolicyDecision
from kohaku.agent.tools.base import (
    PRIVATE_NETWORK_DENIAL_NOTE,
    Tool,
    ToolDenialKind,
    ToolDenialResult,
    ToolPreparationError,
    ToolPreparationErrorKind,
)
from kohaku.agent.tools.filesystem import (
    EditContentBinding,
    reset_assessed_write_target,
    set_assessed_write_target,
)
from kohaku.agent.tools.filesystem_effect import (
    FilesystemEffectCancelled,
    FilesystemEffectFact,
    FilesystemEffectReconciliationRequiredError,
)
from kohaku.agent.tools.mcp import bind_approved_mcp_call
from kohaku.agent.tools.progress import bind_tool_progress_sink
from kohaku.agent.tools.registry import ToolRegistry, is_tool_error_result
from kohaku.agent.tools.shell import ExecProcessStopped, ExecTool, bind_approved_exec_cwd
from kohaku.agent.turn import ToolOutcome, TurnContext
from kohaku.providers.base import ToolCallRequest
from kohaku.utils.cancellation import task_is_cancelling
from kohaku.utils.runtime import (
    repeated_external_lookup_error,
    repeated_workspace_violation_error,
)

if TYPE_CHECKING:
    from kohaku.agent.tools.artifact import ArtifactRetrievalReceipt
    from kohaku.agent.tools.read_provenance import FilesystemReadReceipt
    from kohaku.agent.turn_admission import EffectApprovalAuthority
    from kohaku.session.artifact_grants import ArtifactHandoffReceipt
    from kohaku.session.turn_writer import SourceToolIntentBinding


@dataclass(frozen=True, slots=True)
class KnownToolResult:
    """Detached evidence before projection normalization or observer callbacks."""

    ordinal: int
    tool_call_id: str
    name: str
    raw_result: Any
    result: Any
    event: dict[str, Any]
    dispatched: bool
    producer_receipt: FilesystemReadReceipt | None = None
    retrieval_receipt: ArtifactRetrievalReceipt | None = None
    handoff_receipt: ArtifactHandoffReceipt | None = None
    filesystem_effects: tuple[FilesystemEffectFact, ...] | None = None


ToolResultCallback = Callable[[KnownToolResult], Awaitable[None]]
ToolDispatchCallback = Callable[[int, bool], None]


def _copy_recorded_value(value: Any) -> Any:
    """Copy model-visible payloads without copying process-local authorities."""
    if isinstance(value, ToolOutcome):
        return ToolOutcome(
            content=deepcopy(value.content),
            stop_reason=value.stop_reason,
            policy_metadata=deepcopy(value.policy_metadata),
            media_artifacts=deepcopy(value.media_artifacts),
            session_artifacts=deepcopy(value.session_artifacts),
            producer_receipt=value.producer_receipt,
            retrieval_receipt=value.retrieval_receipt,
            handoff_receipt=value.handoff_receipt,
            recovery_kind=value.recovery_kind,
            filesystem_effects=value.filesystem_effects,
        )
    return deepcopy(value)


def _attach_artifact_references(
    event: dict[str, Any],
    outcome: ToolOutcome | None,
) -> dict[str, Any]:
    if outcome is not None and outcome.media_artifacts:
        event["media_artifacts"] = [dict(item) for item in outcome.media_artifacts]
    if outcome is not None and outcome.session_artifacts and event.get("status") == "ok":
        event["session_artifacts"] = [dict(item) for item in outcome.session_artifacts]
    return event


async def _record_result(callback: ToolResultCallback | None, ordinal: int,
                         call: ToolCallRequest, raw: Any, result: Any,
                         event: dict[str, Any], *, dispatched: bool,
                         producer_receipt: FilesystemReadReceipt | None = None,
                         retrieval_receipt: ArtifactRetrievalReceipt | None = None,
    handoff_receipt: ArtifactHandoffReceipt | None = None) -> None:
    effects = raw.filesystem_effects if isinstance(raw, ToolOutcome) else None
    if callback is not None:
        await callback(KnownToolResult(ordinal, call.id, call.name, _copy_recorded_value(raw),
                                       _copy_recorded_value(result), deepcopy(event), dispatched, producer_receipt,
                                       retrieval_receipt, handoff_receipt, effects))
    if any(fact.reconciliation_required for fact in effects or ()):
        raise FilesystemEffectReconciliationRequiredError()

_RETRY_HINT = "\n\n[Analyze the error above and try a different approach.]"
# SSRF is a hard security block at the tool boundary, but the agent turn
# should recover conversationally instead of aborting the runtime.
_SSRF_MARKERS: tuple[str, ...] = (
    "internal/private url detected",
    "private/internal address",
    "private address",
)
# Non-SSRF boundary markers returned to the model as recoverable tool errors.
_WORKSPACE_VIOLATION_MARKERS: tuple[str, ...] = (
    "outside the configured workspace",
    "outside allowed directory",
    "working_dir is outside",
    "working_dir could not be resolved",
    "path outside working dir",
    "path traversal detected",
)


def _with_retry_hint(payload: str) -> str:
    """Append the recovery hint exactly once."""
    if payload.endswith(_RETRY_HINT):
        return payload
    return payload + _RETRY_HINT


def strip_retry_hint(payload: str) -> str:
    """Remove the model-only retry hint before surfacing a terminal tool error as assistant text."""
    if payload.endswith(_RETRY_HINT):
        return payload[: -len(_RETRY_HINT)]
    return payload


def _merge_batch_terminal(
    current: ToolOutcome | None,
    candidate: ToolOutcome,
) -> ToolOutcome:
    """Select the highest-priority terminal outcome from a concurrent batch."""
    if current is None:
        return candidate
    if (
        current.stop_reason == "folder_access_required"
        and candidate.stop_reason != "folder_access_required"
    ):
        return candidate
    if current.stop_reason == "tool_error" and candidate.stop_reason not in {
        "tool_error",
        "folder_access_required",
    }:
        return candidate
    return current


async def _dispatch_post_hook(
    deferred_hooks: list[Callable[[], Awaitable[None]]] | None,
    callback: Callable[[], Awaitable[None]],
) -> None:
    if deferred_hooks is not None:
        deferred_hooks.append(callback)
    else:
        await callback()


async def execute_tool_calls(
    tools: ToolRegistry,
    tool_calls: list[ToolCallRequest],
    *,
    concurrent: bool,
    external_lookup_counts: dict[str, int],
    workspace_violation_counts: dict[str, int],
    hook: AgentHook,
    context: AgentHookContext,
    tool_policy: ToolPolicy | None = None,
    messages: list[dict[str, Any]] | None = None,
    turn_context: TurnContext | None = None,
    fail_on_tool_error: bool = False,
    tool_result_callback: ToolResultCallback | None = None,
    tool_intent_bindings: Sequence[SourceToolIntentBinding | None] | None = None,
    tool_dispatch_callback: ToolDispatchCallback | None = None,
) -> tuple[list[Any], list[dict[str, Any]]]:
    """Execute one model response's tool calls in stable result order."""
    if turn_context is not None and turn_context.execution_owner is not None and tool_result_callback is None:
        raise ValueError("Execution ownership requires durable tool-result recording")
    # Policy inspects the complete response before any side effect can begin.
    terminal: ToolOutcome | None = None
    auto_approved_ids: list[str] = []
    if tool_policy is not None:
        tool_policy = tool_policy.for_tools(tools)
        decision = await tool_policy.evaluate(messages=messages or [], tool_calls=tool_calls)
        if decision.action != "allow":
            if (
                decision.requires_approval
                and turn_context is not None
                and turn_context.request_live_approval is not None
            ):
                pass
            elif (
                decision.requires_approval
                and turn_context is not None
                and turn_context.auto_review_approval is not None
            ):
                blocked_calls = tool_policy.blocked_approval_calls()
                approved: list[tuple[str, EffectApprovalAuthority]] = []
                rejected: ToolPolicyDecision | None = None if blocked_calls else decision
                for blocked_call, blocked_decision in blocked_calls:
                    authority = await turn_context.auto_review_approval(
                        blocked_decision, blocked_call,
                    )
                    if authority is None:
                        rejected = blocked_decision
                        break
                    approved.append((blocked_call.id, authority))
                if rejected is None:
                    for call_id, authority in approved:
                        turn_context.live_effect_approvals[call_id] = authority
                        auto_approved_ids.append(call_id)
                else:
                    terminal = ToolOutcome(
                        rejected.response,
                        rejected.stop_reason or "policy_blocked",
                        rejected.metadata,
                    )
            else:
                terminal = ToolOutcome(
                    decision.response,
                    decision.stop_reason or "policy_blocked",
                    decision.metadata,
                )
    tool_results: list[tuple[Any, dict[str, Any]]] = []

    ordinal = 0
    for batch in _partition_tool_batches(tools, tool_calls, concurrent=concurrent):
        if concurrent and len(batch) > 1 and terminal is None:
            batch_start = ordinal
            pending_records: list[list[KnownToolResult]] = [[] for _ in batch]
            pending_hooks: list[list[Callable[[], Awaitable[None]]]] = [[] for _ in batch]

            def _capture_record(index: int) -> ToolResultCallback:
                async def _capture(record: KnownToolResult) -> None:
                    pending_records[index].append(record)

                return _capture

            async def _flush_records(index: int) -> bool:
                reconciliation_required = False
                if tool_result_callback is not None:
                    while pending_records[index]:
                        record = pending_records[index][0]
                        await tool_result_callback(record)
                        pending_records[index].pop(0)
                        if any(
                            fact.reconciliation_required
                            for fact in record.filesystem_effects or ()
                        ):
                            reconciliation_required = True
                return reconciliation_required

            async def _settle_cancelled_batch() -> None:
                await asyncio.gather(*tasks, return_exceptions=True)
                if tool_result_callback is not None:
                    for record_index in range(len(batch)):
                        try:
                            await _flush_records(record_index)
                        except asyncio.CancelledError:
                            raise
                        except Exception as flush_exc:
                            logger.warning(
                                "Cancelled batch tool record {} could not flush: {}",
                                record_index,
                                type(flush_exc).__name__,
                            )

            async def _await_cancelled_batch_settlement() -> None:
                try:
                    # The callback may persist source events through the
                    # registered execution owner, so flush on this task.
                    await _settle_cancelled_batch()
                except asyncio.CancelledError:
                    logger.warning(
                        "Cancelled tool batch settlement was interrupted",
                    )
                except Exception as settlement_error:
                    logger.warning(
                        "Cancelled tool batch results could not be settled: {}",
                        type(settlement_error).__name__,
                    )

            tasks: list[asyncio.Task[tuple[Any, dict[str, Any]]]] = []
            owner = turn_context.execution_owner if turn_context is not None else None
            try:
                for index, tool_call in enumerate(batch):
                    task = asyncio.create_task(
                        _execute_tool_call(
                            tools,
                            tool_call,
                            external_lookup_counts,
                            workspace_violation_counts,
                            hook,
                            context,
                            turn_context,
                            _capture_record(index) if tool_result_callback is not None else None,
                            batch_start + index,
                            tool_policy=tool_policy,
                            tool_intent_binding=(
                                tool_intent_bindings[batch_start + index]
                                if tool_intent_bindings is not None
                                and batch_start + index < len(tool_intent_bindings)
                                else None
                            ),
                            tool_dispatch_callback=tool_dispatch_callback,
                            deferred_hooks=pending_hooks[index],
                        )
                    )
                    tasks.append(task)
                    if owner is not None:
                        owner.track_task(cast(asyncio.Task[object], task))
            except BaseException:
                for task in tasks:
                    task.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
                raise
            try:
                batch_raw = await asyncio.gather(*tasks, return_exceptions=True)
            except asyncio.CancelledError:
                await _await_cancelled_batch_settlement()
                raise
            cancellation = next(
                (item for item in batch_raw if isinstance(item, asyncio.CancelledError)),
                None,
            )
            if cancellation is None and task_is_cancelling():
                cancellation = asyncio.CancelledError()
            first_exception: BaseException | None = None
            reconciliation_required = False
            try:
                for index, raw_item in enumerate(batch_raw):
                    try:
                        reconciliation_required |= await _flush_records(index)
                    except asyncio.CancelledError:
                        raise
                    except Exception as flush_exc:
                        if first_exception is None:
                            first_exception = flush_exc
                        for remaining_index in range(index + 1, len(batch_raw)):
                            try:
                                reconciliation_required |= await _flush_records(remaining_index)
                            except asyncio.CancelledError:
                                raise
                            except Exception:
                                pass
                        break
                    if isinstance(raw_item, BaseException):
                        if first_exception is None:
                            first_exception = raw_item
                        continue
                    if first_exception is None:
                        try:
                            for hook_cb in pending_hooks[index]:
                                await hook_cb()
                        except asyncio.CancelledError:
                            raise
                        except Exception as hook_exc:
                            if first_exception is None:
                                first_exception = hook_exc
                            for remaining_index in range(index + 1, len(batch_raw)):
                                try:
                                    reconciliation_required |= await _flush_records(remaining_index)
                                except asyncio.CancelledError:
                                    raise
                                except Exception:
                                    pass
                            break
                    outcome, event = raw_item
                    result_item: tuple[Any, dict[str, Any]] = (outcome, event)
                    if isinstance(outcome, ToolOutcome):
                        if outcome.stop_reason and (
                            outcome.stop_reason != "tool_error" or fail_on_tool_error
                        ):
                            terminal = _merge_batch_terminal(terminal, outcome)
                        else:
                            result_item = (outcome.content, event)
                    elif fail_on_tool_error and event.get("status") == "error":
                        wrapped = ToolOutcome(outcome, "tool_error")
                        terminal = _merge_batch_terminal(terminal, wrapped)
                        result_item = (wrapped, event)
                    tool_results.append(result_item)
            except asyncio.CancelledError:
                await _await_cancelled_batch_settlement()
                raise
            ordinal += len(batch)
            if cancellation is not None:
                raise cancellation
            if first_exception is not None:
                raise first_exception
            if reconciliation_required:
                raise FilesystemEffectReconciliationRequiredError()
        else:
            for tool_call in batch:
                if terminal is not None:
                    if (
                        terminal.stop_reason == "folder_access_required"
                        and fail_on_tool_error
                        and _is_safe_catalog_tail(tools, tool_call)
                    ):
                        result = await _execute_tool_call(
                            tools,
                            tool_call,
                            external_lookup_counts,
                            workspace_violation_counts,
                            hook,
                            context,
                            turn_context,
                            tool_result_callback,
                            ordinal,
                            tool_policy=tool_policy,
                            tool_intent_binding=(
                                tool_intent_bindings[ordinal]
                                if tool_intent_bindings is not None
                                and ordinal < len(tool_intent_bindings)
                                else None
                            ),
                            tool_dispatch_callback=tool_dispatch_callback,
                        )
                        ordinal += 1
                        outcome, event = result
                        if isinstance(outcome, ToolOutcome):
                            if outcome.stop_reason:
                                terminal = outcome
                        elif event.get("status") == "error":
                            terminal = ToolOutcome(outcome, "tool_error")
                            result = (terminal, event)
                        tool_results.append(result)
                        continue
                    payload = terminal if not tool_results else "Skipped: tool batch stopped."
                    event = {"name": tool_call.name, "status": "skipped", "detail": "tool batch stopped"}
                    await _record_result(tool_result_callback, ordinal, tool_call, payload,
                                         payload, event, dispatched=False)
                    ordinal += 1
                    tool_results.append((payload, event))
                    continue
                result = await _execute_tool_call(
                    tools,
                    tool_call,
                    external_lookup_counts,
                    workspace_violation_counts,
                    hook,
                    context,
                    turn_context,
                    tool_result_callback,
                    ordinal,
                    tool_policy=tool_policy,
                    tool_intent_binding=(
                        tool_intent_bindings[ordinal]
                        if tool_intent_bindings is not None
                        and ordinal < len(tool_intent_bindings)
                        else None
                    ),
                    tool_dispatch_callback=tool_dispatch_callback,
                )
                ordinal += 1
                outcome, event = result
                if isinstance(outcome, ToolOutcome):
                    if outcome.stop_reason and (outcome.stop_reason != "tool_error" or fail_on_tool_error):
                        terminal = outcome
                    else:
                        result = (outcome.content, event)
                elif fail_on_tool_error and event.get("status") == "error":
                    terminal = ToolOutcome(outcome, "tool_error")
                    result = (terminal, event)
                tool_results.append(result)

    if auto_approved_ids and turn_context is not None:
        for call_id in auto_approved_ids:
            turn_context.live_effect_approvals.pop(call_id, None)
    results = [result for result, _event in tool_results]
    events = [event for _result, event in tool_results]
    return results, events


def _is_safe_catalog_tail(tools: ToolRegistry, call: ToolCallRequest) -> bool:
    """Allow only a concrete first-party, already-queued filtered catalog read."""
    from kohaku.agent.tools.repositories import RepositoryCatalogTool

    registered = tools.get(call.name)
    if call.name != "repository_catalog" or type(registered) is not RepositoryCatalogTool:
        return False
    prepared = tools.prepare_call(call.name, call.arguments)
    tool, params, error = prepared
    return (
        error is None
        and type(tool) is RepositoryCatalogTool
        and type(params) is dict
        and params in ({"action": "list"}, {"action": "roots"})
    )


async def _execute_tool_call(
    tools: ToolRegistry,
    tool_call: ToolCallRequest,
    external_lookup_counts: dict[str, int],
    workspace_violation_counts: dict[str, int],
    hook: AgentHook,
    context: AgentHookContext,
    turn_context: TurnContext | None = None,
    tool_result_callback: ToolResultCallback | None = None,
    ordinal: int = 0,
    tool_policy: ToolPolicy | None = None,
    tool_intent_binding: SourceToolIntentBinding | None = None,
    tool_dispatch_callback: ToolDispatchCallback | None = None,
    deferred_hooks: list[Callable[[], Awaitable[None]]] | None = None,
) -> tuple[Any, dict[str, Any]]:
    lookup_error = repeated_external_lookup_error(
        tool_call.name,
        tool_call.arguments,
        external_lookup_counts,
    )
    if lookup_error:
        event = {
            "name": tool_call.name,
            "status": "error",
            "detail": "repeated external lookup blocked",
        }
        payload = _with_retry_hint(lookup_error)
        await _record_result(tool_result_callback, ordinal, tool_call, lookup_error,
                             payload, event, dispatched=False)
        return payload, event

    prepare_call = cast(
        Callable[[str, Any], object] | None,
        getattr(tools, "prepare_call", None),
    )
    tool, params, prep_error = None, tool_call.arguments, None
    if callable(prepare_call):
        prepared = prepare_call(tool_call.name, tool_call.arguments)
        if isinstance(prepared, tuple):
            prepared_tuple = cast(tuple[object, ...], prepared)
            if len(prepared_tuple) == 3:
                tool, params, prep_error = cast(tuple[Any, Any, str | None], prepared_tuple)
    if prep_error:
        preparation_error_kind = (
            prep_error.kind.value if isinstance(prep_error, ToolPreparationError) else None
        )
        payload = _with_retry_hint(prep_error)
        event = {
            "name": tool_call.name,
            "status": "error",
            "detail": prep_error.split(": ", 1)[-1][:120],
        }
        if preparation_error_kind is not None:
            event["_prepare_error_kind"] = preparation_error_kind
        handled = _classify_violation(
            raw_text=prep_error,
            soft_payload=payload,
            event=event,
            tool_call=tool_call,
            workspace_violation_counts=workspace_violation_counts,
        )
        if handled is not None:
            payload, event = handled
        if preparation_error_kind == ToolPreparationErrorKind.MANAGED_UNAVAILABLE.value:
            classified = ToolOutcome(
                payload,
                "tool_error",
                recovery_kind=ToolDenialKind.MANAGED_UNAVAILABLE,
            )
            await _record_result(tool_result_callback, ordinal, tool_call, prep_error,
                                 classified, event, dispatched=False)
            return classified, event
        await _record_result(tool_result_callback, ordinal, tool_call, prep_error,
                             payload, event, dispatched=False)
        return payload, event

    await hook.before_execute_tool(context, tool_call, tool, params)

    assessed_write_target: Path | None = None
    if tool_policy is not None:
        validation_tool = tool if tool is not None else tools.get(tool_call.name)
        target_error, assessed_write_target = tool_policy.validate_write_target_binding(
            tool_call, validation_tool, params,
        )
        if isinstance(target_error, ToolOutcome):
            if (
                target_error.stop_reason == "folder_access_required"
                and turn_context is not None
                and turn_context.request_live_folder_access is not None
            ):
                # The write never ran, so the model retries it once access is settled.
                answer = await turn_context.request_live_folder_access(target_error)
                paused = {
                    "name": tool_call.name,
                    "status": "denied",
                    "detail": "not run: folder access was requested",
                }
                await _record_result(tool_result_callback, ordinal, tool_call, answer,
                                     answer, paused, dispatched=False)
                return answer, paused
            if target_error.stop_reason == "tool_error":
                trusted_kind = _trusted_write_denial_kind(validation_tool, target_error)
                classified_target = (
                    target_error
                    if target_error.recovery_kind is trusted_kind
                    else ToolOutcome(
                        target_error.content,
                        target_error.stop_reason,
                        target_error.policy_metadata,
                        media_artifacts=target_error.media_artifacts,
                        session_artifacts=target_error.session_artifacts,
                        recovery_kind=trusted_kind,
                        filesystem_effects=target_error.filesystem_effects,
                    )
                )
                error_event = {
                    "name": tool_call.name,
                    "status": "error",
                    "detail": str(classified_target.content).replace("\n", " ").strip()[:120],
                }
                await _record_result(tool_result_callback, ordinal, tool_call, target_error,
                                     classified_target, error_event, dispatched=False)
                await _dispatch_post_hook(
                    deferred_hooks,
                    partial(
                        hook.on_execute_tool_error,
                        context,
                        tool_call,
                        tool,
                        params,
                        str(classified_target.content),
                    ),
                )
                return classified_target, error_event
            stopped = {"name": tool_call.name, "status": "stopped", "detail": target_error.stop_reason}
            await _record_result(tool_result_callback, ordinal, tool_call, target_error,
                                 target_error, stopped, dispatched=False)
            return target_error, stopped
        if target_error:
            payload = _with_retry_hint(target_error)
            event: dict[str, Any] = {
                "name": tool_call.name,
                "status": "error",
                "detail": target_error[:120],
            }
            handled = _classify_violation(
                raw_text=target_error,
                soft_payload=payload,
                event=event,
                tool_call=tool_call,
                workspace_violation_counts=workspace_violation_counts,
            )
            if handled is not None:
                payload, event = handled
            await _record_result(tool_result_callback, ordinal, tool_call,
                                 target_error, payload, event, dispatched=False)
            await _dispatch_post_hook(
                deferred_hooks,
                partial(hook.on_execute_tool_error, context, tool_call, tool, params, target_error),
            )
            return payload, event
    preflight_result: str | ToolOutcome | None = None
    edit_binding: EditContentBinding | None = None
    exec_cwd: Path | None = None
    exec_unsandboxed = False
    exec_private_network = False
    mcp_authorized = False
    mcp_requires_fresh_generation = False
    with tools.dispatch_admission(tool_call.name) as dispatch_error:
        if dispatch_error is not None:
            payload = _with_retry_hint(dispatch_error)
            event = {
                "name": tool_call.name,
                "status": "error",
                "detail": dispatch_error[:120],
            }
            captured_refusal = isinstance(dispatch_error, ToolPreparationError)
            if captured_refusal:
                event["_prepare_error_kind"] = dispatch_error.kind.value
            classified = ToolOutcome(
                payload,
                "tool_error",
                recovery_kind=(None if captured_refusal else ToolDenialKind.MANAGED_UNAVAILABLE),
            )
            await _record_result(tool_result_callback, ordinal, tool_call, dispatch_error,
                                 classified, event, dispatched=False)
            return classified, event
        if turn_context is not None and turn_context.execution_owner is not None:
            turn_context.execution_owner.validate_dispatch()
        if tool_policy is not None:
            decision = tool_policy.authorize_dispatch(tool_call, params, turn_context)
            if (
                decision.requires_approval
                and turn_context is not None
                and turn_context.request_live_approval is not None
            ):
                authority = await turn_context.request_live_approval(
                    decision,
                    ToolCallRequest(id=tool_call.id, name=tool_call.name, arguments=params),
                )
                if authority is not None:
                    turn_context.live_effect_approvals[tool_call.id] = authority
                    decision = tool_policy.authorize_dispatch(tool_call, params, turn_context)
                    turn_context.live_effect_approvals.pop(tool_call.id, None)
                if decision.requires_approval:
                    payload = {"status": "denied", "reason": "approval_not_granted"}
                    event = {"name": tool_call.name, "status": "denied"}
                    await _record_result(
                        tool_result_callback, ordinal, tool_call, payload, payload,
                        event, dispatched=False,
                    )
                    return payload, event
            if decision.action != "allow":
                refused = ToolOutcome(
                    decision.response, decision.stop_reason or "policy_blocked", decision.metadata,
                )
                event = {"name": tool_call.name, "status": "stopped", "detail": refused.stop_reason}
                await _record_result(tool_result_callback, ordinal, tool_call, refused,
                                     refused, event, dispatched=False)
                return refused, event
            preflight_result = decision.preflight_result
            edit_binding = decision.edit_binding
            exec_cwd = decision.exec_cwd
            exec_unsandboxed = decision.exec_unsandboxed
            exec_private_network = decision.exec_private_network
            mcp_authorized = decision.mcp_authorized
            mcp_requires_fresh_generation = decision.mcp_requires_fresh_generation
        dispatched = preflight_result is None
        if dispatched and tool_dispatch_callback is not None:
            tool_dispatch_callback(ordinal, bool(getattr(tool, "read_only", False)))
        progress_sink = hook.tool_progress_sink(tool_call) if dispatched else None
        try:
            binding_token = set_assessed_write_target(assessed_write_target, edit_binding)
            try:
                with (
                    turn_context.bind_tool_intent(tool_intent_binding)
                    if turn_context is not None
                    else nullcontext()
                ), bind_approved_exec_cwd(
                    exec_cwd,
                    unsandboxed=exec_unsandboxed,
                    private_network=exec_private_network,
                ), bind_approved_mcp_call(
                    tool if mcp_authorized else None,
                    requires_fresh_generation=mcp_requires_fresh_generation,
                ), bind_tool_progress_sink(progress_sink):
                    if preflight_result is not None:
                        result = preflight_result
                    elif tool is not None:
                        result = await tools.execute_prepared(tool, params, turn_context)
                    else:
                        result = await tools.execute(tool_call.name, params)
            finally:
                reset_assessed_write_target(binding_token)
        except FilesystemEffectCancelled as exc:
            raw = ToolOutcome(
                content={"exception_type": "CancelledError", "message": str(exc)},
                filesystem_effects=exc.facts,
            )
            event = {"name": tool_call.name, "status": "cancelled", "detail": "cancelled"}
            try:
                await _record_result(tool_result_callback, ordinal, tool_call, raw, raw,
                                     event, dispatched=True)
            except FilesystemEffectReconciliationRequiredError:
                pass
            raise
        except ExecProcessStopped:
            if type(tool) is ExecTool and tool_dispatch_callback is not None:
                tool_dispatch_callback(ordinal, True)
            raise
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if task_is_cancelling():
                raise asyncio.CancelledError() from exc
            event = {
                "name": tool_call.name,
                "status": "error",
                "detail": str(exc),
            }
            payload = _with_retry_hint(f"Error: {type(exc).__name__}: {exc}")
            handled = _classify_violation(
                raw_text=str(exc),
                soft_payload=payload,
                event=event,
                tool_call=tool_call,
                workspace_violation_counts=workspace_violation_counts,
            )
            if handled is not None:
                payload, event = handled
            await _record_result(tool_result_callback, ordinal, tool_call,
                                 {"exception_type": type(exc).__name__, "message": str(exc)},
                                 payload, event, dispatched=True)
            await _dispatch_post_hook(
                deferred_hooks,
                partial(hook.on_execute_tool_error, context, tool_call, tool, params, exc),
            )
            return payload, event

    if (
        isinstance(result, ToolOutcome)
        and result.stop_reason == "folder_access_required"
        and turn_context is not None
        and turn_context.request_live_folder_access is not None
    ):
        if tool_dispatch_callback is not None and not result.filesystem_effects:
            tool_dispatch_callback(ordinal, True)
        result = await turn_context.request_live_folder_access(result)
    raw_result = result
    outcome = result if isinstance(result, ToolOutcome) else None
    if outcome is not None and outcome.stop_reason == "kohaku_media_settled":
        from kohaku.agent.tools.mcp import is_kohaku_media_stop_settlement

        if is_kohaku_media_stop_settlement(outcome, tool):
            event = {
                "name": tool_call.name,
                "status": "stopped",
                "detail": f"Comfy media request settled as {outcome.disposition}",
            }
            _attach_artifact_references(event, outcome)
            await _record_result(
                tool_result_callback,
                ordinal,
                tool_call,
                raw_result,
                outcome,
                event,
                dispatched=True,
            )
            await _dispatch_post_hook(
                deferred_hooks,
                partial(hook.after_execute_tool, context, tool_call, tool, params, outcome.content),
            )
            return outcome, event
        # A plugin or generic registry result cannot mint the Comfy settlement.
        outcome = ToolOutcome(
            content=outcome.content,
            media_artifacts=outcome.media_artifacts,
            session_artifacts=outcome.session_artifacts,
        )
        raw_result = outcome
    if outcome is not None:
        result = outcome.content
        if outcome.stop_reason and outcome.stop_reason != "tool_error":
            event = {"name": tool_call.name, "status": "stopped", "detail": outcome.stop_reason}
            _attach_artifact_references(event, outcome)
            await _record_result(tool_result_callback, ordinal, tool_call, raw_result,
                                 outcome, event, dispatched=dispatched)
            await _dispatch_post_hook(
                deferred_hooks,
                partial(hook.after_execute_tool, context, tool_call, tool, params, result),
            )
            return outcome, event

    if is_tool_error_result(result) or (outcome is not None and outcome.stop_reason == "tool_error"):
        recovery_kind = _trusted_exec_denial_kind(tool, result)
        access_denied = isinstance(result, ToolDenialResult) and result.kind == ToolDenialKind.MCP_ACCESS
        result = str(result)
        payload = result if access_denied or (outcome and outcome.filesystem_effects) else _with_retry_hint(result)
        event = {
            "name": tool_call.name,
            "status": "error",
            "detail": result.replace("\n", " ").strip()[:120],
        }
        handled = _classify_violation(
            raw_text=result,
            soft_payload=payload,
            event=event,
            tool_call=tool_call,
            workspace_violation_counts=workspace_violation_counts,
        )
        if handled is not None:
            payload, event = handled
        classified = ToolOutcome(
            payload,
            "tool_error",
            outcome.policy_metadata if outcome else {},
            media_artifacts=outcome.media_artifacts if outcome else (),
            session_artifacts=outcome.session_artifacts if outcome else (),
            recovery_kind=recovery_kind,
            filesystem_effects=outcome.filesystem_effects if outcome else None,
        )
        _attach_artifact_references(event, classified)
        await _record_result(tool_result_callback, ordinal, tool_call, raw_result,
                             classified, event, dispatched=dispatched)
        await _dispatch_post_hook(
            deferred_hooks,
            partial(hook.on_execute_tool_error, context, tool_call, tool, params, result),
        )
        return classified, event

    detail = "" if result is None else str(result)
    detail = detail.replace("\n", " ").strip()
    if not detail:
        detail = "(empty)"
    elif len(detail) > 120:
        detail = detail[:120] + "..."
    event = {"name": tool_call.name, "status": "ok", "detail": detail}
    _attach_artifact_references(event, outcome)
    await _record_result(tool_result_callback, ordinal, tool_call, raw_result,
                         result, event, dispatched=dispatched,
                         producer_receipt=outcome.producer_receipt if outcome else None,
                         retrieval_receipt=outcome.retrieval_receipt if outcome else None,
                         handoff_receipt=outcome.handoff_receipt if outcome else None)
    await _dispatch_post_hook(
        deferred_hooks,
        partial(hook.after_execute_tool, context, tool_call, tool, params, result),
    )
    return result, event


def _trusted_exec_denial_kind(tool: Tool | None, result: Any) -> ToolDenialKind | None:
    """Return a recovery kind only for the concrete shell guard's typed denial."""
    if (
        tool is None
        or not isinstance(result, ToolDenialResult)
        or result.kind not in {
            ToolDenialKind.PRIVATE_NETWORK,
            ToolDenialKind.RESOURCE_POLICY,
        }
    ):
        return None
    from kohaku.agent.tools.shell import ExecTool

    return result.kind if type(tool) is ExecTool else None


def _trusted_write_denial_kind(tool: Any, outcome: ToolOutcome) -> ToolDenialKind | None:
    """Return a write-permission denial kind only for first-party file write tools."""
    if tool is None or outcome.recovery_kind is not ToolDenialKind.WRITE_PERMISSION:
        return None
    from kohaku.agent.tools.filesystem import EditFileTool, WriteFileTool

    return outcome.recovery_kind if type(tool) in {WriteFileTool, EditFileTool} else None


def is_ssrf_violation(text: str) -> bool:
    """Return whether a tool error describes a blocked private-network request."""
    if not text:
        return False
    lowered = text.lower()
    return any(marker in lowered for marker in _SSRF_MARKERS)


def _is_workspace_violation(text: str) -> bool:
    """Return whether text describes any workspace or network boundary rejection."""
    if not text:
        return False
    lowered = text.lower()
    if is_ssrf_violation(lowered):
        return True
    return any(marker in lowered for marker in _WORKSPACE_VIOLATION_MARKERS)


def _classify_violation(
    *,
    raw_text: str,
    soft_payload: str,
    event: dict[str, Any],
    tool_call: ToolCallRequest,
    workspace_violation_counts: dict[str, int],
) -> tuple[Any, dict[str, Any]] | None:
    if is_ssrf_violation(raw_text):
        logger.warning(
            "Tool {} blocked by SSRF guard; returning non-retryable tool error: {}",
            tool_call.name,
            raw_text.replace("\n", " ").strip()[:200],
        )
        event["detail"] = _event_detail("ssrf_violation: ", raw_text)
        return _ssrf_soft_payload(raw_text), event

    if _is_workspace_violation(raw_text):
        escalation = repeated_workspace_violation_error(
            tool_call.name,
            tool_call.arguments,
            workspace_violation_counts,
        )
        event["detail"] = _event_detail("workspace_violation: ", raw_text)
        if escalation is not None:
            logger.warning(
                "Tool {} hit workspace boundary repeatedly; escalating hint",
                tool_call.name,
            )
            event["detail"] = _event_detail(
                "workspace_violation_escalated: ",
                raw_text,
            )
            return escalation, event
        return soft_payload, event

    return None


def _ssrf_soft_payload(raw_text: str) -> str:
    text = raw_text.strip() or "Error: request blocked by SSRF guard"
    if PRIVATE_NETWORK_DENIAL_NOTE in text:
        return text
    return f"{text}\n\n{PRIVATE_NETWORK_DENIAL_NOTE}"


def _event_detail(prefix: str, text: str, limit: int = 160) -> str:
    return (prefix + text.replace("\n", " ").strip())[:limit]


def _partition_tool_batches(
    tools: ToolRegistry,
    tool_calls: list[ToolCallRequest],
    *,
    concurrent: bool,
) -> list[list[ToolCallRequest]]:
    if not concurrent:
        return [[tool_call] for tool_call in tool_calls]

    batches: list[list[ToolCallRequest]] = []
    current: list[ToolCallRequest] = []
    for tool_call in tool_calls:
        get_tool = cast(Callable[[str], Any] | None, getattr(tools, "get", None))
        tool = get_tool(tool_call.name) if callable(get_tool) else None
        can_batch = isinstance(tool, Tool) and tool.concurrency_safe is True
        if can_batch:
            current.append(tool_call)
            continue
        if current:
            batches.append(current)
            current = []
        batches.append([tool_call])
    if current:
        batches.append(current)
    return batches
