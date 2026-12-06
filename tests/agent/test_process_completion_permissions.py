"""Verify WebUI process continuations preserve Full access, loopback scope, and live approvals."""

from __future__ import annotations

import asyncio
from dataclasses import replace

from kohaku.agent.automation_turns import AutomationTurnCoordinator
from kohaku.agent.tools.context import RequestContext
from kohaku.agent.tools.exec_session import ExecCompletion
from kohaku.agent.turn import ApprovalDecision
from kohaku.bus.events import InboundMessage
from kohaku.bus.outbound_events import ExternalApprovalEvent
from kohaku.bus.runtime_events import TurnCompleted
from kohaku.process_completion import ProcessCompletionRuntime
from kohaku.providers.base import LLMResponse, ToolCallRequest
from kohaku.security.desktop_permissions import (
    SESSION_PERMISSION_MODE_METADATA_KEY,
    attach_full_permission_to_message,
    build_persisted_permission_mode,
    full_permission_from_message,
)
from kohaku.security.workspace_access import (
    build_workspace_scope,
    current_full_access,
    current_scope_allows_loopback,
    current_workspace_scope,
)
from tests.agent.test_exact_effect_approval import CountExec, risky_call
from tests.darwin.gate import requires_native_supervisor
from tests.migration.test_local_runtime_activation import (
    _config,
    _running_composition,
    _ScriptedProvider,
)


def _enable_persisted_full_access(handle, *, session_key: str, project_path):
    handle.sessions.admit_persistent_write(session_key)
    source = handle.sessions.read_existing_canonical_source(session_key)
    assert source is not None
    state = source[1].state
    binding = {
        "store_identity": state.store_identity,
        "incarnation": state.incarnation,
        "generation": state.generation,
    }
    scope = build_workspace_scope(project_path, "full", source_channel="websocket")
    assert handle.sessions.update_session_metadata(
        session_key,
        {
            "webui": True,
            "workspace_scope": scope.metadata(),
            SESSION_PERMISSION_MODE_METADATA_KEY: build_persisted_permission_mode("full", binding),
        },
    )
    ref = handle.sessions.desktop_permissions.enable_full(
        session_key=session_key,
        source_binding=binding,
        persistent=True,
        existing=True,
        local=True,
        idle=True,
        configured_sandbox=False,
        supervisor_available=True,
        stores_healthy=True,
    )
    return state, binding, scope, ref


@requires_native_supervisor
async def test_process_continuation_preserves_full_access_and_websocket_loopback(
    tmp_path, monkeypatch,
):
    config = _config(tmp_path)
    config.tools.permissions.profile = "autonomous"
    config.tools.webui_allow_local_service_access = True
    observed: dict[str, object] = {}

    class InspectExec(CountExec):
        async def execute(self, **kwargs):
            scope = current_workspace_scope()
            observed["full_active"] = current_full_access() is not None
            observed["source_channel"] = scope.source_channel if scope is not None else None
            observed["access_mode"] = scope.access_mode if scope is not None else None
            observed["allows_loopback"] = current_scope_allows_loopback(enabled=True)
            return await super().execute(**kwargs)

    provider = _ScriptedProvider([
        LLMResponse(
            content=None,
            tool_calls=[
                ToolCallRequest(
                    id="probe-full",
                    name="exec",
                    arguments={
                        "command": "echo http://127.0.0.1:8082/v1/models",
                        "unsandboxed": True,
                    },
                )
            ],
        ),
        LLMResponse(content="Process continuation finished in Full access."),
    ])
    async with _running_composition(config, provider, monkeypatch) as (handle, _):
        chat_id = "proc-full"
        key = f"websocket:{chat_id}"
        counter = InspectExec()
        handle.tools.replace(counter)
        state, _binding, scope, _ref = _enable_persisted_full_access(
            handle, session_key=key, project_path=config.workspace_path,
        )
        process = ProcessCompletionRuntime(tmp_path / "process-runtime", handle.agent)
        process.start()
        try:
            process.started(
                "job-full",
                "long-build",
                str(config.workspace_path),
                RequestContext(
                    channel="websocket",
                    chat_id=chat_id,
                    session_key=key,
                    turn_id="turn-full-1",
                    original_user_text="Build and verify service",
                    workspace=config.workspace_path,
                    workspace_scope=scope,
                    source_state=state,
                    metadata={"live_turn_controls": True},
                ),
            )
            process.finished("job-full", ExecCompletion("build ok", 0))
            async with asyncio.timeout(5):
                while process.get("job-full").state != "done":
                    await asyncio.sleep(0.01)
            assert counter.count == 1
            assert observed == {
                "full_active": True,
                "source_channel": "websocket",
                "access_mode": "full",
                "allows_loopback": True,
            }
            backend = handle.sessions.source_backend(key)
            assert backend is not None
            events = backend.source.load_source_snapshot(key).events
            assert not any("I'm about to take a risky action" in str(e.get("content")) for e in events)
        finally:
            await process.aclose()


@requires_native_supervisor
async def test_process_continuation_fails_closed_after_explicit_full_disable(
    tmp_path, monkeypatch,
):
    config = _config(tmp_path)
    config.tools.permissions.profile = "autonomous"
    observed: dict[str, object] = {}

    class InspectExec(CountExec):
        async def execute(self, **kwargs):
            scope = current_workspace_scope()
            observed["full_active"] = current_full_access() is not None
            observed["access_mode"] = scope.access_mode if scope is not None else None
            return await super().execute(**kwargs)

    provider = _ScriptedProvider([
        LLMResponse(
            content=None,
            tool_calls=[ToolCallRequest(id="probe-restricted", name="exec", arguments={"command": "echo hi"})],
        ),
        LLMResponse(content="Done in Sandbox."),
    ])
    async with _running_composition(config, provider, monkeypatch) as (handle, _):
        chat_id = "proc-downgraded"
        key = f"websocket:{chat_id}"
        counter = InspectExec()
        handle.tools.replace(counter)
        state, binding, scope, _ref = _enable_persisted_full_access(
            handle, session_key=key, project_path=config.workspace_path,
        )
        process = ProcessCompletionRuntime(tmp_path / "process-runtime", handle.agent)
        process.start()
        try:
            process.started(
                "job-down",
                "long-build",
                str(config.workspace_path),
                RequestContext(
                    channel="websocket",
                    chat_id=chat_id,
                    session_key=key,
                    turn_id="turn-down-1",
                    original_user_text="Build and verify",
                    workspace=config.workspace_path,
                    workspace_scope=scope,
                    source_state=state,
                    metadata={"live_turn_controls": True},
                ),
            )
            # User explicitly switches back to Sandbox before the background job completes.
            handle.sessions.desktop_permissions.disable_full(
                session_key=key,
                source_binding=binding,
                reason="mode_changed",
                active_turn=False,
                active_processes=0,
                unknown_processes=0,
            )
            assert handle.sessions.update_session_metadata(
                key,
                {
                    SESSION_PERMISSION_MODE_METADATA_KEY: build_persisted_permission_mode(
                        "restricted", binding,
                    ),
                },
            )
            process.finished("job-down", ExecCompletion("build ok", 0))
            async with asyncio.timeout(5):
                while process.get("job-down").state != "done":
                    await asyncio.sleep(0.01)
            assert counter.count == 1
            assert observed == {"full_active": False, "access_mode": "restricted"}
        finally:
            await process.aclose()


async def test_sandbox_process_continuation_uses_live_in_turn_approval(
    tmp_path, monkeypatch,
):
    config = _config(tmp_path)
    config.tools.permissions.profile = "balanced"
    provider = _ScriptedProvider([
        LLMResponse(content=None, tool_calls=[risky_call("proc-prompted")]),
        LLMResponse(content="Sandbox continuation completed in-turn."),
    ])
    async with _running_composition(config, provider, monkeypatch) as (handle, _):
        chat_id = "proc-live-approval"
        key = f"websocket:{chat_id}"
        handle.sessions.admit_persistent_write(key)
        assert handle.sessions.update_session_metadata(key, {"webui": True})
        source = handle.sessions.read_existing_canonical_source(key)
        assert source is not None
        counter = CountExec()
        handle.tools.replace(counter)
        completions: list[TurnCompleted] = []
        handle.bus.subscribe(completions.append, TurnCompleted)
        process = ProcessCompletionRuntime(tmp_path / "process-runtime", handle.agent)
        process.start()
        try:
            process.started(
                "job-sandbox",
                "long-build",
                str(config.workspace_path),
                RequestContext(
                    channel="websocket",
                    chat_id=chat_id,
                    session_key=key,
                    turn_id="turn-sandbox-1",
                    original_user_text="Finish after build",
                    workspace=config.workspace_path,
                    workspace_scope=build_workspace_scope(
                        config.workspace_path, "restricted", source_channel="websocket",
                    ),
                    source_state=source[1].state,
                    metadata={"live_turn_controls": True},
                ),
            )
            process.finished("job-sandbox", ExecCompletion("build ok", 0))
            async with asyncio.timeout(5):
                while True:
                    outbound = await handle.bus.consume_outbound()
                    if isinstance(outbound.event, ExternalApprovalEvent) and outbound.event.approval:
                        approval = outbound.event.approval
                        break
            assert counter.count == 0 and completions == []
            exact = ApprovalDecision(
                approval_id=approval.approval_id,
                decision="approve",
                session_key=key,
                session_incarnation=approval.session_incarnation,
                run_id=approval.run_id,
                effect_id=approval.tool_call_id,
                generation=approval.runtime_generation,
            )
            assert handle.agent.resolve_run_approval(key, exact)
            async with asyncio.timeout(5):
                while process.get("job-sandbox").state != "done":
                    await asyncio.sleep(0.01)
            assert counter.count == 1
            assert len(completions) == 1
            backend = handle.sessions.source_backend(key)
            assert backend is not None
            events = backend.source.load_source_snapshot(key).events
            assert not any("I'm about to take a risky action" in str(e.get("content")) for e in events)
            assert not any(e.get("content") == "approval_decision" for e in events)
        finally:
            await process.aclose()


def test_defer_if_active_preserves_full_permission_reference(tmp_path):
    from kohaku.security.desktop_permissions import DesktopPermissionOwner

    owner = DesktopPermissionOwner()
    ref = owner.enable_full(
        session_key="websocket:c1",
        source_binding={"store_identity": "s", "incarnation": "i", "generation": 0},
        persistent=True,
        existing=True,
        local=True,
        idle=True,
        configured_sandbox=False,
        supervisor_available=True,
        stores_healthy=True,
    )
    msg = InboundMessage(
        channel="websocket",
        chat_id="c1",
        sender_id="system:process",
        content="done",
    )
    attach_full_permission_to_message(msg, ref)
    coordinator = AutomationTurnCoordinator(
        publish_inbound=lambda m: asyncio.sleep(0),
        dispatch=lambda m: asyncio.sleep(0),
        is_running=lambda: True,
        turn_id=lambda m: "id-1",
        pending_id=lambda m: "id-1",
        should_defer_turn=lambda m, key, active: key in active,
        missing_id_error="missing",
        duplicate_id_error=lambda tid: tid,
    )
    assert coordinator.defer_if_active(
        msg, session_key="websocket:override", active_session_keys={"websocket:override"},
    )
    queued = coordinator.deferred_queues["websocket:override"][0]
    assert queued.session_key == "websocket:override"
    # session_key differs so reference must NOT be copied across different session keys
    assert full_permission_from_message(queued) is None

    # Same session key override preserves reference
    msg2 = replace(msg, session_key_override="websocket:c1")
    attach_full_permission_to_message(msg2, ref)
    msg3 = InboundMessage(
        channel="websocket",
        chat_id="c1",
        sender_id="system:process",
        content="done",
        session_key_override=None,
    )
    attach_full_permission_to_message(msg3, ref)
    assert coordinator.defer_if_active(
        msg3, session_key="websocket:c1", active_session_keys={"websocket:c1"},
    )
    queued_same = coordinator.deferred_queues["websocket:c1"][0]
    assert full_permission_from_message(queued_same) is ref
