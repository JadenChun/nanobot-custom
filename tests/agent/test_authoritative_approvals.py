"""Tests for authoritative live approval queries without WebSocket client caches."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from kohaku.agent.approvals import (
    AuthoritativeLiveApproval,
    LiveTurnApproval,
    PendingTurnApproval,
    TurnApprovalRegistry,
)
from kohaku.agent.hook import AgentHook
from kohaku.agent.loop import AgentLoop
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.agent.turn import ApprovalDecision, DeliveryTarget, RunStatus, TurnRequest
from kohaku.bus.events import InboundMessage
from kohaku.bus.outbound_events import ExternalApprovalEvent
from kohaku.bus.runtime_events import TurnCompleted
from kohaku.harness.backend import (
    ExternalToolCall,
    ExternalTurnRequest,
)
from kohaku.harness.runner import ExternalHarnessRunner
from kohaku.providers.base import LLMResponse
from kohaku.session.execution_owner import acquire_execution
from kohaku.session.harness_binding import HARNESS_BINDING_KEY, SessionHarnessBinding
from kohaku.session.turn_writer import SourceTurnWriter
from tests.agent.test_delegation_child_followups import _tool_call
from tests.agent.test_exact_effect_approval import CountExec, risky_call
from tests.agent.test_migration_engine import ScriptedProvider
from tests.agent.test_migration_source_engine import upgrade
from tests.harness.test_claude_sdk_adapter import check_tool, sdk
from tests.migration.test_local_runtime_activation import (
    _config,
    _running_composition,
    _ScriptedProvider,
)

pytest_plugins = (
    "tests.agent.test_migration_source_engine",
    "tests.harness.test_claude_sdk_adapter",
)


async def test_turn_approval_registry_pending_for_session_and_clearing() -> None:
    registry = TurnApprovalRegistry()
    root_key = "websocket:root-chat"
    child_key = "delegated:child-1"
    other_key = "websocket:other-chat"

    authorized = True
    seen: list[PendingTurnApproval] = []
    closed: list[str] = []

    async def on_approval(item: PendingTurnApproval) -> None:
        seen.append(item)

    async def on_closed(approval_id: str) -> None:
        closed.append(approval_id)

    approval = PendingTurnApproval(
        approval_id="app-child-1",
        session_key=child_key,
        session_incarnation="inc-child",
        run_id="run-child",
        runtime_generation=4,
        tool_call_id="eff-1",
        tool_name="exec",
        arguments_json=json.dumps({"command": "ls -la", "secret_token": "do-not-expose"}),
        reason="Run ls -la in workspace",
        save_exclusion_command="ls",
    )
    waiter_task = asyncio.create_task(registry.wait_for_decision(
        approval,
        is_authorized=lambda: authorized,
        control_session_key=root_key,
        on_approval=on_approval,
        on_closed=on_closed,
        require_exact_identity=True,
    ))
    await asyncio.sleep(0)
    assert len(seen) == 1

    for query_key in (root_key, child_key):
        items = registry.pending_for_session(query_key)
        assert items == (
            LiveTurnApproval(
                approval_id="app-child-1",
                control_session_key=root_key,
                session_key=child_key,
                session_incarnation="inc-child",
                run_id="run-child",
                effect_id="eff-1",
                generation=4,
                tool_name="exec",
                summary="Run ls -la in workspace",
                command="ls -la",
                save_exclusion_command="ls",
            ),
        )
    assert registry.pending_for_session(other_key) == ()

    # Revoking authorization immediately hides the waiter from pending_for_session.
    authorized = False
    assert registry.pending_for_session(root_key) == ()
    assert registry.pending_for_session(child_key) == ()

    # Re-authorizing restores visibility until resolved.
    authorized = True
    assert len(registry.pending_for_session(root_key)) == 1
    assert registry.resolve(
        ApprovalDecision(
            approval_id="app-child-1",
            decision="approve",
            session_key=child_key,
            session_incarnation="inc-child",
            run_id="run-child",
            effect_id="eff-1",
            generation=4,
        ),
        control_session_key=root_key,
    )
    assert await waiter_task == "approve"
    assert registry.pending_for_session(root_key) == ()
    assert registry.pending_for_session(child_key) == ()
    assert closed == ["app-child-1"]

    # Cancelling by run or session also clears pending waiters.
    second = replace(approval, approval_id="app-child-2", run_id="run-cancel")
    second_task = asyncio.create_task(registry.wait_for_decision(
        second,
        is_authorized=lambda: True,
        control_session_key=root_key,
        on_approval=on_approval,
        on_closed=on_closed,
    ))
    await asyncio.sleep(0)
    assert len(registry.pending_for_session(root_key)) == 1
    registry.cancel_for_run("run-cancel")
    assert await second_task == "deny"
    assert registry.pending_for_session(root_key) == ()


@pytest.mark.parametrize("action", ["approve", "deny", "stop"])
async def test_native_live_approval_queried_with_zero_websocket_clients(
    tmp_path, monkeypatch: pytest.MonkeyPatch, action: str,
) -> None:
    config = _config(tmp_path)
    config.tools.permissions.profile = "balanced"
    provider = _ScriptedProvider([
        LLMResponse(content=None, tool_calls=[risky_call("native-live-call")]),
        LLMResponse(content="Finished."),
    ])
    async with _running_composition(config, provider, monkeypatch) as (handle, _):
        # No WebSocketChannel or WebSocket clients exist in this composition.
        chat_id = "zero-ws-native-live"
        key = f"websocket:{chat_id}"
        turn_id = "turn-live-native"
        counter = CountExec()
        handle.tools.replace(counter)
        completions: list[TurnCompleted] = []
        handle.bus.subscribe(completions.append, TurnCompleted)

        await handle.bus.publish_inbound(InboundMessage(
            channel="websocket",
            sender_id="webui",
            chat_id=chat_id,
            content="Run risky command.",
            metadata={
                "webui": True,
                "webui_turn_id": turn_id,
                "live_turn_controls": True,
            },
        ))
        async with asyncio.timeout(5):
            while True:
                outbound = await handle.bus.consume_outbound()
                if isinstance(outbound.event, ExternalApprovalEvent) and outbound.event.approval:
                    emitted = outbound.event.approval
                    break

        pending = handle.agent.pending_approvals_for_key(key)
        assert len(pending) == 1
        item = pending[0]
        assert isinstance(item, AuthoritativeLiveApproval)
        assert item.kind == "native"
        assert item.approval_id == emitted.approval_id
        assert item.control_session_key == key
        assert item.session_key == key
        assert item.session_incarnation == emitted.session_incarnation
        assert item.run_id == emitted.run_id
        assert item.effect_id == emitted.tool_call_id
        assert item.generation == emitted.runtime_generation
        assert item.turn_id == turn_id
        assert item.summary == emitted.reason
        assert handle.agent.pending_approvals_for_key("websocket:unrelated") == ()

        if action == "stop":
            from tests.agent.test_original_chat_stop_target import stop_direct

            target = handle.agent.stop_target_for_key(key)
            assert target is not None
            await stop_direct(handle.agent, target, chat_id=chat_id)
        else:
            assert handle.agent.resolve_run_approval(
                key,
                ApprovalDecision(
                    approval_id=item.approval_id,
                    decision=action,
                    session_key=item.session_key,
                    session_incarnation=item.session_incarnation,
                    run_id=item.run_id,
                    effect_id=item.effect_id,
                    generation=item.generation,
                ),
            )
        assert handle.agent.pending_approvals_for_key(key) == ()
        async with asyncio.timeout(5):
            while not completions:
                await asyncio.sleep(0)


async def test_native_persisted_approval_queried_and_revoked_with_zero_ws_clients(
    tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    config.tools.permissions.profile = "balanced"
    provider = _ScriptedProvider([
        LLMResponse(content=None, tool_calls=[risky_call("persisted-call")]),
        LLMResponse(content="Approved and executed."),
    ])
    async with _running_composition(config, provider, monkeypatch) as (handle, _):
        chat_id = "zero-ws-persisted"
        key = f"websocket:{chat_id}"
        counter = CountExec()
        handle.tools.replace(counter)
        blocked = await handle.agent.execute_turn(TurnRequest(
            content="Run persisted approval command.",
            session_key=key,
            route=DeliveryTarget(channel="websocket", chat_id=chat_id),
            metadata={"webui": True, "webui_turn_id": "turn-persisted"},
        ))
        assert blocked.status is RunStatus.APPROVAL_REQUIRED

        pending = handle.agent.pending_approvals_for_key(key)
        assert len(pending) == 1
        item = pending[0]
        assert item.kind == "native"
        assert item.control_session_key == key
        assert item.session_key == key
        assert item.run_id == blocked.run_id
        assert item.turn_id == "turn-persisted"
        assert item.effect_id is not None and len(item.effect_id) == 64
        assert item.session_incarnation is not None
        assert item.generation is not None

        # Revocation clears it immediately.
        assert await handle.agent.approval_admission.revoke(key) == 1
        assert handle.agent.pending_approvals_for_key(key) == ()


async def test_external_harness_root_approval_queried_with_zero_ws_clients(
    engine_config, sdk_boundary, monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = ScriptedProvider([])
    loop = AgentLoop.from_config(engine_config, tool_registry=ToolRegistry(), provider=provider)
    await loop.external_harness.shutdown()
    backend, _ = sdk_boundary
    loop.external_harness = ExternalHarnessRunner(backend)
    try:
        key = "websocket:claude-root-approval"
        chat_id = "claude-root-approval"
        upgrade(loop, key)
        assert loop.sessions.upsert_session_metadata(key, {"webui": True})
        binding = SessionHarnessBinding(
            backend="external",
            harness="claude_sdk",
            external_session_id=None,
            locked_workspace=None,
            runtime_generation=0,
        )
        source_backend = loop.sessions.source_backend(key)
        assert source_backend is not None
        source_backend.source.update_metadata(key, {
            HARNESS_BINDING_KEY: binding.payload(),
        })

        prompted = asyncio.Event()

        original_request = TurnApprovalRegistry.request

        async def intercepting_request(self, request: ExternalTurnRequest, call: ExternalToolCall, reason: str, allow_save: bool):
            prompted.set()
            return await original_request(self, request, call, reason, allow_save)

        monkeypatch.setattr(TurnApprovalRegistry, "request", intercepting_request)

        # Wrap sdk.script so PreToolUse returns "ask" and can_use_tool triggers TurnApprovalRegistry.
        async def scripted_with_prompt(options):
            args = {"command": "echo hi", "dangerouslyDisableSandbox": True}
            yield sdk.AssistantMessage(content=[sdk.ToolUseBlock(id="bash-1", name="Bash", input=args)])
            hook_out = await check_tool(options, "Bash", args, "bash-1")
            assert hook_out["permissionDecision"] == "ask"
            decision = await options.can_use_tool(
                "Bash", args, SimpleNamespace(tool_use_id="bash-1"),
            )
            assert isinstance(decision, sdk.PermissionResultAllow)
            yield sdk.UserMessage(content=[sdk.ToolResultBlock(tool_use_id="bash-1", content="hi")])
            yield sdk.ResultMessage(
                session_id="ext-root-1", is_error=False, terminal_reason=None, result="done",
            )

        async def run_turn():
            return await loop.execute_turn(TurnRequest(
                content="Run dangerous bash.",
                session_key=key,
                route=DeliveryTarget(channel="websocket", chat_id=chat_id),
                metadata={"webui": True, "webui_turn_id": "claude-root-turn"},
            ))

        sdk.script = scripted_with_prompt
        turn_task = asyncio.create_task(run_turn())
        prompt_wait = asyncio.create_task(prompted.wait())
        done, _ = await asyncio.wait(
            {prompt_wait, turn_task},
            timeout=5,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if turn_task in done and prompt_wait not in done:
            prompt_wait.cancel()
            early = turn_task.result()
            pytest.fail(f"External turn finished before approval prompt: {early.status} {early.error!r}")
        assert prompt_wait in done, "Timed out waiting for external approval prompt"
        await asyncio.sleep(0)

        pending = loop.pending_approvals_for_key(key)
        assert len(pending) == 1
        item = pending[0]
        assert item.kind == "external_harness"
        assert item.control_session_key == key
        assert item.session_key == key
        assert item.session_incarnation is not None
        assert item.run_id
        assert item.effect_id
        assert item.generation is not None
        assert item.summary

        assert loop.resolve_run_approval(
            key,
            ApprovalDecision(
                approval_id=item.approval_id,
                decision="approve",
                session_key=item.session_key,
                session_incarnation=item.session_incarnation,
                run_id=item.run_id,
                effect_id=item.effect_id,
                generation=item.generation,
            ),
        )
        assert loop.pending_approvals_for_key(key) == ()
        res = await asyncio.wait_for(turn_task, timeout=5)
        assert res.status is RunStatus.COMPLETED
    finally:
        await loop.aclose()


async def test_delegated_child_native_and_external_approvals_with_zero_ws_clients(
    engine_config, sdk_boundary, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Native delegated child approval -> queried by both root_key and child_key -> cleared on resume & Stop
    engine_config.tools.permissions.rules["write_file"] = "ask"
    (engine_config.workspace_path / "out.txt").write_text("original line\n")
    provider = ScriptedProvider([
        _tool_call(
            "delegate_task",
            {"contract": "Update out.txt with the approved test content.", "write_scope": ["out.txt"]},
            "spawn-1",
        ),
        _tool_call("write_file", {"path": "out.txt", "content": "updated content\n"}, "child-write-call"),
        _tool_call("write_file", {"path": "out.txt", "content": "updated content\n"}, "child-write-approved"),
        LLMResponse(content="Child completed after approval."),
        LLMResponse(content="Parent completed after approval."),
    ])
    loop = AgentLoop.from_config(engine_config, tool_registry=ToolRegistry(), provider=provider)
    await loop.external_harness.shutdown()
    backend, _ = sdk_boundary
    loop.external_harness = ExternalHarnessRunner(backend)
    try:
        root_key = "websocket:parent-delegated"
        upgrade(loop, root_key)
        blocked = await loop.execute_turn(TurnRequest(
            content="Delegate risky work.",
            session_key=root_key,
            route=DeliveryTarget(channel="websocket", chat_id="parent-delegated"),
            metadata={"webui": True, "webui_turn_id": "parent-turn-1"},
        ))
        tree = loop._fork_dependencies.foreground_manager._delegation_tree
        [child] = tree.children_of(root_key)
        assert child.state == "waiting_approval"
        assert blocked.status in (RunStatus.APPROVAL_REQUIRED, RunStatus.COMPLETED)
        child_id = child.child_id
        child_key = child.session_key
        assert child_key != root_key

        root_pending = loop.pending_approvals_for_key(root_key)
        child_pending = loop.pending_approvals_for_key(child_key)
        assert len(root_pending) == 1
        assert root_pending == child_pending
        item = root_pending[0]
        assert item.kind == "delegated_child"
        assert item.control_session_key == root_key
        assert item.session_key == child_key
        assert item.child_id == child_id
        assert item.approval_id == child.pending_approval_id
        assert item.effect_id == child.pending_effect_id
        assert item.run_id == child.blocked_run_id
        assert item.session_incarnation == child.source_state.incarnation
        assert item.generation == child.source_state.generation
        assert item.summary

        # Resolving via foreground manager clears the pending approval.
        resumed = await loop._fork_dependencies.foreground_manager.resume_child_approval_decision(
            child_id=child_id,
            approval_id=item.approval_id,
            blocked_run_id=item.run_id or "",
            decision=ApprovalDecision(
                approval_id=item.approval_id,
                decision="approve",
                session_key=item.session_key,
                session_incarnation=item.session_incarnation,
                run_id=item.run_id,
                effect_id=item.effect_id,
                generation=item.generation,
            ),
            approval_target=DeliveryTarget(channel="websocket", chat_id="parent-delegated"),
        )
        assert resumed is not None
        assert (engine_config.workspace_path / "out.txt").read_text() == "updated content\n"
        assert loop.pending_approvals_for_key(root_key) == ()
        assert loop.pending_approvals_for_key(child_key) == ()

        # 2. External-harness (Claude SDK) delegated child approval -> queried with zero WS clients
        claude_child_key = "delegated:claude-child-live"
        claude_root_key = "websocket:claude-parent-live"
        upgrade(loop, claude_root_key)
        upgrade(loop, claude_child_key)
        child_session_backend = loop.sessions.source_backend(claude_root_key)
        assert child_session_backend is not None
        assert loop.sessions.upsert_session_metadata(claude_child_key, {"webui": False})
        child_backend = loop.sessions.source_backend(claude_child_key)
        assert child_backend is not None
        child_binding = SessionHarnessBinding(
            backend="external",
            harness="claude_sdk",
            external_session_id="ext-child-1",
            locked_workspace=str(engine_config.workspace_path),
            runtime_generation=7,
        )
        async with acquire_execution(child_backend, claude_child_key, run_id="child-ext-run") as owner:
            writer = SourceTurnWriter(child_backend.source, owner, run_id="child-ext-run")
            ext_authorized = True
            req = ExternalTurnRequest(
                session_key=claude_child_key,
                run_id="child-ext-run",
                binding=child_binding,
                workspace=engine_config.workspace_path,
                prompt="Run external child bash",
                runtime=loop.llm_runtime(),
                hook=AgentHook(),
                writer=writer,
                is_authorized=lambda: ext_authorized,
                approval_session_key=claude_root_key,
                on_approval=lambda _approval: asyncio.sleep(0),
            )
            wait_task = asyncio.create_task(loop.external_harness.approvals.request(
                req,
                ExternalToolCall(id="ext-child-eff-1", name="exec", arguments={"command": "pwd"}),
                "Claude child wants to run pwd",
                False,
            ))
            await asyncio.sleep(0)

            by_root = loop.pending_approvals_for_key(claude_root_key)
            by_child = loop.pending_approvals_for_key(claude_child_key)
            assert len(by_root) == 1
            assert by_root == by_child
            ext_item = by_root[0]
            assert ext_item.kind == "delegated_child"
            assert ext_item.control_session_key == claude_root_key
            assert ext_item.session_key == claude_child_key
            assert ext_item.session_incarnation == writer.committed_state.incarnation
            assert ext_item.run_id == "child-ext-run"
            assert ext_item.effect_id == "ext-child-eff-1"
            assert ext_item.generation == 7
            assert ext_item.summary == "Claude child wants to run pwd"

            # Stop / revocation clears it immediately.
            ext_authorized = False
            assert loop.pending_approvals_for_key(claude_root_key) == ()
            assert loop.pending_approvals_for_key(claude_child_key) == ()
            loop.external_harness.approvals.cancel_for_session(claude_child_key)
            assert await wait_task == "deny"
    finally:
        await loop.aclose()
