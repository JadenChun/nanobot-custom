"""Gateway admission for external harness turns."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from kohaku.agent.auto_review import (
    AutoReviewResult,
    build_auto_review_context,
    review_sandbox_escalation,
)
from kohaku.agent.runner import AgentRunResult
from kohaku.agent.tools.base import ToolResult
from kohaku.agent.tools.context import (
    ContextAware,
    ToolExecutionIdentity,
    current_request_context,
    request_context,
)
from kohaku.agent.turn import ToolOutcome
from kohaku.bus.outbound_events import ExternalApprovalEvent, SessionUpdatedEvent
from kohaku.events import NO_EVENTS
from kohaku.harness.anthropic_bridge import LoopbackAnthropicBridge
from kohaku.harness.backend import (
    BridgedToolCallHooks,
    ExternalBridgedTool,
    ExternalToolCall,
    ExternalToolPolicy,
    ExternalTurnOutcome,
    ExternalTurnRequest,
    HarnessCapabilityError,
    PendingExternalApproval,
)
from kohaku.harness.registry import ModelTransportMode, get_harness_spec
from kohaku.providers.base import ToolCallRequest
from kohaku.session.harness_binding import (
    EXTERNAL_ACTIVE_RUN_KEY,
    EXTERNAL_RECOVERY_KEY,
    HARNESS_BINDING_KEY,
    SessionHarnessBinding,
    external_binding,
)
from kohaku.session.source import validate_execution_links

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from kohaku.agent.child_backend import ChildTurnRequest
    from kohaku.agent.hook import AgentHook
    from kohaku.agent.tools.filesystem import ReadFileTool
    from kohaku.agent.tools.registry import CapturedToolBindings, ToolRegistry
    from kohaku.agent.turn import TurnContext
    from kohaku.config.schema import ToolPermissionsConfig
    from kohaku.events import EventSink
    from kohaku.harness.runner import ExternalHarnessRunner
    from kohaku.llm_usage.context import LLMUsageSource
    from kohaku.runtime_context import RuntimeContextBlock
    from kohaku.security.desktop_permissions import DesktopPermissionOwner
    from kohaku.security.workspace_access import WorkspaceScope
    from kohaku.session.artifact_reader import ArtifactReader
    from kohaku.session.turn_writer import SourceTurnWriter
    from kohaku.utils.llm_runtime import LLMRuntime


# File/shell tools that external harnesses already provide natively under their own
# sandbox and edit-tracking hooks, plus native-runner internal plumbing.
_CLAUDE_NATIVE_OVERLAP_TOOLS = frozenset({
    "read_file", "write_file", "edit_file", "list_dir", "find_files", "grep",
    "exec", "exec_session", "list_exec_sessions",
    "tool_search", "read_artifact", "artifact_handoff",
})


def _collect_bridged_tools(
    tools: ToolRegistry | None,
    *,
    harness: str | None = None,
    disabled_tools: frozenset[str] = frozenset(),
) -> tuple[ExternalBridgedTool, ...]:
    if tools is None:
        return ()
    spec = get_harness_spec(harness) if harness is not None else None
    overlap = spec.native_overlap_tools if spec is not None else _CLAUDE_NATIVE_OVERLAP_TOOLS
    bridged: list[ExternalBridgedTool] = []
    for tool in tools.iter_tools():
        if tool.name in overlap or tool.name in disabled_tools:
            continue
        check_available: object = getattr(tool, "available_for_request", None)
        if callable(check_available) and not check_available():
            continue
        bridged.append(ExternalBridgedTool(
            name=tool.name,
            description=tool.description,
            parameters=dict(tool.parameters),
        ))
    return tuple(bridged)


def _to_mcp_tool_result(raw: object) -> dict[str, object]:
    is_error = False
    content: object = raw
    if isinstance(raw, ToolOutcome):
        content = raw.content
        is_error = raw.stop_reason == "tool_error"
    if isinstance(content, ToolResult):
        is_error = is_error or content.is_error
        return {"content": [{"type": "text", "text": str(content)}], "is_error": is_error}
    if isinstance(content, str):
        return {"content": [{"type": "text", "text": content}], "is_error": is_error}
    if isinstance(content, list):
        blocks: list[dict[str, Any]] = []
        for item in cast(list[object], content):
            if isinstance(item, dict):
                entry = cast(dict[str, object], item)
                kind = entry.get("type")
                text_val = entry.get("text")
                if kind == "text" and isinstance(text_val, str):
                    blocks.append({"type": "text", "text": text_val})
                    continue
                data_val = entry.get("data")
                mime_val = entry.get("mimeType")
                if kind == "image" and isinstance(data_val, str) and isinstance(mime_val, str):
                    blocks.append({"type": "image", "data": data_val, "mimeType": mime_val})
                    continue
                image_url = entry.get("image_url")
                if kind == "image_url" and isinstance(image_url, dict):
                    url = cast(dict[str, object], image_url).get("url")
                    if isinstance(url, str) and url.startswith("data:") and ";base64," in url:
                        header, data = url.split(";base64,", 1)
                        mime = header.removeprefix("data:") or "image/png"
                        blocks.append({"type": "image", "data": data, "mimeType": mime})
                        continue
            blocks.append({"type": "text", "text": json.dumps(item, ensure_ascii=False, default=str)})
        return {"content": blocks or [{"type": "text", "text": ""}], "is_error": is_error}
    return {"content": [{"type": "text", "text": str(content)}], "is_error": is_error}


async def start_bridge(
    runtime: LLMRuntime, usage_source: LLMUsageSource | None,
) -> LoopbackAnthropicBridge:
    bridge = LoopbackAnthropicBridge(runtime, usage_source=usage_source)
    await bridge.start()
    return bridge


async def run_direct_turn(
    runner: ExternalHarnessRunner,
    *,
    context: TurnContext,
    binding: SessionHarnessBinding,
    scope: WorkspaceScope,
    prompt: str,
    image_paths: tuple[str, ...] = (),
    runtime: LLMRuntime,
    policy: ExternalToolPolicy,
    permissions: DesktopPermissionOwner,
    hook: AgentHook,
    events: EventSink,
    usage_source: LLMUsageSource,
    private_roots: tuple[Path, ...],
    is_closing: Callable[[], bool],
    workspace_is_authorized: Callable[[], bool],
    child: ChildTurnRequest | None = None,
    approval_events: EventSink | None = None,
    on_approval_state: Callable[[bool], Awaitable[None]] | None = None,
    drain_steer: Callable[[Callable[[], Awaitable[None]], bool], Awaitable[list[str]]] | None = None,
    authorize_tool: Callable[[str, dict[str, object]], bool] | None = None,
    tool_permissions: ToolPermissionsConfig | None = None,
    tools: ToolRegistry | None = None,
    disabled_tools: frozenset[str] = frozenset(),
    persist_session_binding: bool = True,
    on_session_id: Callable[[str], bool | None] | None = None,
    model_transport: ModelTransportMode = "kohaku_bridge",
    runtime_context: tuple[RuntimeContextBlock, ...] = (),
    artifact_reader_factory: Callable[
        [SourceTurnWriter, bool, ReadFileTool], ArtifactReader | None
    ] | None = None,
) -> AgentRunResult:
    writer = context.source_writer
    if writer is None or context.session_key is None:
        raise HarnessCapabilityError("External harness requires a durable session.")
    task = asyncio.current_task()
    assert task is not None
    workspace = scope.project_path.resolve(strict=True)
    if not workspace.is_dir() or (
        persist_session_binding and binding.locked_workspace not in (None, str(workspace))
    ):
        raise HarnessCapabilityError("The external harness working folder is locked or unavailable.")
    full = context.workspace_full_reference if policy.mode == "full_access" else None
    active = True

    def is_authorized() -> bool:
        return (
            active and not task.cancelling() and not is_closing()
            and not (context.explicit_stop_requested and context.explicit_stop_requested())
            and (full is None or permissions.is_current_full_reference(full))
            and workspace_is_authorized()
        )

    approvals = events if approval_events is None else approval_events
    child_id = child.admission.child_id if child is not None else None

    async def approval_requested(approval: PendingExternalApproval) -> None:
        if on_approval_state is not None:
            await on_approval_state(True)
        await approvals.emit(ExternalApprovalEvent(
            approval_id=approval.approval_id, approval=approval, child_id=child_id,
        ))

    async def approval_closed(approval_id: str) -> None:
        await approvals.emit(ExternalApprovalEvent(approval_id=approval_id, child_id=child_id))
        if on_approval_state is not None:
            await on_approval_state(False)

    first_turn = binding.locked_workspace is None
    if persist_session_binding:
        binding = replace(
            binding, locked_workspace=str(workspace), runtime_generation=binding.runtime_generation + 1,
        )
        writer.store.update_metadata(context.session_key, {
            HARNESS_BINDING_KEY: binding.payload(), EXTERNAL_ACTIVE_RUN_KEY: writer.run_id,
            **({"workspace_scope": scope.metadata()} if first_turn else {}),
        }, removals=(EXTERNAL_RECOVERY_KEY,))
    else:
        writer.store.update_metadata(context.session_key, {
            EXTERNAL_ACTIVE_RUN_KEY: writer.run_id,
        }, removals=(EXTERNAL_RECOVERY_KEY,))
    launched = False
    spec = get_harness_spec(binding.harness)
    display_name = spec.display_name if spec is not None else "External harness"
    prior_active_bindings = context.active_tool_bindings
    prior_artifact_reader = context.artifact_reader
    prior_artifact_grants = context.artifact_grants
    captured_bindings: CapturedToolBindings | None = None

    def revoke_full() -> bool:
        task.get_loop().call_soon_threadsafe(task.cancel)
        return True

    try:
        if child is None and persist_session_binding:
            await events.emit(SessionUpdatedEvent(scope="metadata", harness_binding=binding.payload()))
        if not is_authorized():
            raise HarnessCapabilityError(f"The {display_name} turn no longer has working folder access.")
        if full is not None:
            launched = permissions.register_native_stdin(
                full, task, revoke_full, lambda: (int(active), 0),
            )
            if not launched:
                raise HarnessCapabilityError("Full access is no longer available for this chat.")
        trusted_prompt = prompt
        if child is not None:
            prompt = f"{child.instructions}\n\n## Assignment\n{prompt}"

        history_messages = (
            context.source_history.messages() if context.source_history is not None else None
        )

        async def _auto_review(call: ExternalToolCall, reason: str) -> AutoReviewResult:
            review_context = build_auto_review_context(
                history_messages,
                current_user_prompt=trusted_prompt,
                tools_used=context.tools_used,
            )
            return await review_sandbox_escalation(
                runtime=runtime,
                permissions=tool_permissions,
                workspace=workspace,
                call=ToolCallRequest(
                    id=call.id,
                    name=call.name,
                    arguments=dict(call.arguments),
                ),
                summary=reason,
                user_prompt=trusted_prompt,
                review_context=review_context,
            )

        auto_review_fn = (
            _auto_review
            if policy.sandboxed and tool_permissions is not None and tool_permissions.sandbox_auto_review
            else None
        )
        bridged_tools = (
            _collect_bridged_tools(tools, harness=binding.harness, disabled_tools=disabled_tools)
            if child is None and policy.allow_bridged_tools
            else ()
        )
        if child is None and bridged_tools and tools is not None:
            capture_fn: object = getattr(tools, "capture_request_tools", None)
            if callable(capture_fn):
                captured_bindings = cast("CapturedToolBindings", capture_fn())
                context.active_tool_bindings = captured_bindings
            if artifact_reader_factory is not None and context.artifact_reader is None:
                from kohaku.agent.tools.filesystem import ReadFileTool as ReadFileToolCls
                from kohaku.session.artifact_grants import ArtifactGrantSet

                read_file_tool = tools.get("read_file")
                if type(read_file_tool) is ReadFileToolCls:
                    reader = artifact_reader_factory(writer, False, read_file_tool)
                    if reader is not None:
                        grants = ArtifactGrantSet.for_reader(reader)
                        context.artifact_reader = replace(reader, grants=grants)
                        context.artifact_grants = grants
        turn_hooks_slot: list[BridgedToolCallHooks] = []

        def _on_bridged_hooks_ready(hooks: BridgedToolCallHooks) -> None:
            turn_hooks_slot[:] = [hooks]

        turn_contextvars = contextvars.copy_context()

        def _turn_is_authorized() -> bool:
            return turn_contextvars.run(is_authorized)

        def _turn_authorize_tool(name: str, arguments: dict[str, object]) -> bool:
            assert authorize_tool is not None
            return turn_contextvars.run(authorize_tool, name, arguments)

        async def _execute_bridged_tool(name: str, arguments: dict[str, object]) -> dict[str, object]:
            assert tools is not None
            bound_tools = tools
            hooks = turn_hooks_slot[0] if turn_hooks_slot else None
            if hooks is not None:
                call_id, source_exec, intent_binding = await hooks.prepare_bridged_call(
                    name, arguments,
                )
            else:
                call_id = None
                source_exec = writer.mint_bridged_execution_identity(name)
                intent_binding = None
            tool_execution = (
                ToolExecutionIdentity(
                    execution_id=source_exec.execution_id,
                    event_id=source_exec.event_id,
                    ordinal=source_exec.ordinal,
                    run_id=source_exec.run_id,
                    stream_id=source_exec.stream_id,
                    tool_call_id=source_exec.tool_call_id,
                    tool_name=source_exec.tool_name,
                )
                if source_exec is not None
                else None
            )

            async def _invoke() -> object:
                outer_ctx = current_request_context()
                bound_ctx = (
                    replace(outer_ctx, tool_execution=tool_execution)
                    if outer_ctx is not None and tool_execution is not None
                    else outer_ctx
                )
                tool = bound_tools.get(name)
                ctx_aware = tool if isinstance(tool, ContextAware) else None
                if ctx_aware is not None and bound_ctx is not None and bound_ctx is not outer_ctx:
                    ctx_aware.set_context(bound_ctx)
                try:
                    with (
                        request_context(bound_ctx)
                        if bound_ctx is not None and bound_ctx is not outer_ctx
                        else contextlib.nullcontext()
                    ), context.bind_tool_intent(intent_binding):
                        return await bound_tools.execute(name, arguments, context=context)
                finally:
                    if ctx_aware is not None and outer_ctx is not None and bound_ctx is not outer_ctx:
                        ctx_aware.set_context(outer_ctx)

            if hooks is not None:
                raw = await hooks.run_bridged_task(_invoke, context=turn_contextvars.copy())
            else:
                raw = await asyncio.create_task(_invoke(), context=turn_contextvars.copy())
            if isinstance(raw, ToolOutcome) and hooks is not None and (
                raw.media_artifacts or raw.session_artifacts
            ):
                hooks.record_bridged_artifacts(
                    call_id,
                    name,
                    tuple(dict(item) for item in raw.media_artifacts),
                    tuple(dict(item) for item in raw.session_artifacts),
                )
            return _to_mcp_tool_result(raw)

        outcome = await runner.run(ExternalTurnRequest(
            context.session_key, writer.run_id, binding, workspace, prompt, runtime, hook, writer,
            _turn_is_authorized, policy=policy, usage_source=usage_source,
            on_approval=approval_requested if approvals is not NO_EVENTS else None,
            events=events, private_roots=private_roots,
            max_turns=child.max_iterations if child is not None else None,
            max_continuations=child.max_continuations if child is not None else 0,
            authorize_tool=_turn_authorize_tool if authorize_tool is not None else None,
            approval_session_key=child.admission.root_key if child is not None else None,
            prior_external_session_id=child.prior_external_session_id if child is not None else None,
            on_approval_closed=approval_closed, retain_process=False, drain_steer=drain_steer,
            auto_review=auto_review_fn,
            bridged_tools=bridged_tools,
            execute_bridged_tool=_execute_bridged_tool if bridged_tools else None,
            persist_session_binding=persist_session_binding,
            image_paths=image_paths,
            on_session_id=on_session_id,
            model_transport=model_transport,
            runtime_context=runtime_context,
            on_bridged_hooks_ready=_on_bridged_hooks_ready if bridged_tools else None,
        ))
        acknowledge = context.followup_request_acknowledged
        if child is not None and outcome.status == "completed" and acknowledge is not None:
            acknowledge(tuple(context.pending_followup_acknowledgments))
            context.pending_followup_acknowledgments.clear()
        content = _outcome_content(outcome) if child is not None else (outcome.content or outcome.error or "")
        details: dict[str, object] = {}
        if outcome.continuation_rounds:
            details["budget_continuations"] = outcome.continuation_rounds
        if child is not None and child.role == "worker":
            evidence, summary = _worker_evidence(outcome)
            details["implementation"] = evidence
            content = f"{content or ''}\n\n{summary}".strip()
        return AgentRunResult(
            content,
            writer.committed_events,
            stop_reason=(
                "external_effect_uncertain"
                if child is not None and validate_execution_links(writer.owner.read_snapshot().events)
                else _STOP_REASONS.get(outcome.status, outcome.status)
            ),
            tools_used=list(outcome.tools_used),
            policy_metadata=details,
            error=outcome.error,
        )
    except HarnessCapabilityError as exc:
        return AgentRunResult(
            str(exc), writer.committed_events, stop_reason="error", error=str(exc),
            failure_error_kind="harness_unavailable",
        )
    finally:
        active = False
        context.active_tool_bindings = prior_active_bindings
        context.artifact_reader = prior_artifact_reader
        context.artifact_grants = prior_artifact_grants
        if captured_bindings is not None:
            captured_bindings.release()
        if launched:
            permissions.unregister_native_stdin(full, task)
        # Keep the marker if source recording failed. Startup classifies the
        # interruption from the durable source instead of retrying the SDK.
        snapshot = writer.owner.read_snapshot()
        if not writer.failed and not validate_execution_links(snapshot.events):
            writer.store.update_metadata(context.session_key, {}, removals=(EXTERNAL_ACTIVE_RUN_KEY,))
        if persist_session_binding:
            saved = external_binding(snapshot.header["metadata"])
            if child is None and saved is not None and saved != binding:
                await events.emit(SessionUpdatedEvent(scope="metadata", harness_binding=saved.payload()))


# One vocabulary for both harnesses: running out of budget is "max_iterations".
_STOP_REASONS = {"failed": "error", "exhausted": "max_iterations"}


def _outcome_content(outcome: ExternalTurnOutcome) -> str | None:
    """Keep the outcome reason visible even when the harness streamed partial text."""
    if outcome.status == "exhausted":
        body = outcome.handoff or outcome.content
        reason = outcome.error or "The external harness reached its turn budget."
        return f"{reason}\n\n{body}".strip()
    if outcome.status == "failed":
        reason = f"Error: {outcome.error or 'The external harness failed.'}"
        return f"{reason}\n\n{outcome.content}".strip() if outcome.content else reason
    return outcome.content or outcome.error


def _worker_evidence(outcome: ExternalTurnOutcome) -> tuple[dict[str, object], str]:
    files = sorted({path for edit in outcome.file_edits if isinstance(path := edit.get("path"), str)})
    commands = [{"command": command, "outcome": status} for command, status in outcome.commands]
    failures = [row["command"] for row in commands if row["outcome"] == "error"]
    details: dict[str, object] = {
        "changed_files": files, "commands": commands, "failed_commands": failures,
    }
    lines = ["### Observed changed files", *(f"- {path}" for path in files)]
    if not files:
        lines.append("- No file edits reported.")
    lines.append("### Shell commands and outcomes")
    if commands:
        lines.extend(f"- {row['outcome']}: {row['command']}" for row in commands)
    else:
        lines.append("- No shell commands ran.")
    return details, "\n".join(lines)
