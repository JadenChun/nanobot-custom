"""Verify decisions and cancellation on a live native approval."""

from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

from kohaku.agent.turn import ApprovalDecision
from kohaku.bus.events import InboundMessage
from kohaku.bus.outbound_events import ExternalApprovalEvent
from kohaku.bus.runtime_events import TurnCompleted
from kohaku.providers.base import LLMResponse
from tests.agent.test_exact_effect_approval import CountExec, risky_call
from tests.migration.test_local_runtime_activation import (
    _config,
    _running_composition,
    _ScriptedProvider,
)


@pytest.mark.parametrize(("action", "effects"), [
    ("approve", 1), ("deny", 0), ("stop", 0),
])
async def test_live_approval_decision_or_stop_stays_in_the_original_turn(
    tmp_path, monkeypatch, action, effects,
):
    config = _config(tmp_path)
    config.tools.permissions.profile = "balanced"
    provider = _ScriptedProvider([
        LLMResponse(content=None, tool_calls=[risky_call("prompted")]),
        LLMResponse(content="The original turn continued."),
    ])
    async with _running_composition(config, provider, monkeypatch) as (handle, _):
        chat_id = "live-native-approval"
        key = f"websocket:{chat_id}"
        turn_id = "original-turn"
        counter = CountExec()
        handle.tools.replace(counter)
        completions: list[TurnCompleted] = []
        handle.bus.subscribe(completions.append, TurnCompleted)
        await handle.bus.publish_inbound(InboundMessage(
            channel="websocket",
            sender_id="webui",
            chat_id=chat_id,
            content="Perform the fixture effect.",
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
                    approval = outbound.event.approval
                    break
        assert counter.count == 0 and completions == []
        exact = ApprovalDecision(
            approval_id=approval.approval_id,
            decision=action if action != "stop" else "approve",
            session_key=key,
            session_incarnation=approval.session_incarnation,
            run_id=approval.run_id,
            effect_id=approval.tool_call_id,
            generation=approval.runtime_generation,
        )
        assert not handle.agent.resolve_run_approval(key, replace(exact, effect_id="wrong"))
        if action == "stop":
            from tests.agent.test_original_chat_stop_target import stop_direct

            target = handle.agent.stop_target_for_key(key)
            assert target is not None
            await stop_direct(handle.agent, target, chat_id=chat_id)
        else:
            assert handle.agent.resolve_run_approval(key, exact)
            assert not handle.agent.resolve_run_approval(key, exact)
        async with asyncio.timeout(5):
            while not completions:
                await asyncio.sleep(0)
        assert counter.count == effects
        assert len(completions) == 1
        assert completions[0].context.metadata["webui_turn_id"] == turn_id
        assert completions[0].outcome == ("cancelled" if action == "stop" else "completed")
        backend = handle.sessions.source_backend(key)
        assert backend is not None
        events = backend.source.load_source_snapshot(key).events
        user_messages = [event["content"] for event in events if event.get("role") == "user"]
        assert user_messages == ["Perform the fixture effect."]
        assert not any("I'm about to take a risky action" in str(event.get("content")) for event in events)


@pytest.mark.parametrize("folder", ["workspace", "project"])
async def test_live_folder_access_continues_the_original_turn(tmp_path, monkeypatch, folder):
    from kohaku.bus.outbound_events import SessionUpdatedEvent
    from kohaku.channels.websocket.runtime import WebSocketConfig
    from kohaku.providers.base import ToolCallRequest
    from kohaku.webui.gateway_services import build_gateway_services

    config = _config(tmp_path)
    # Selecting a project makes it writable even without a saved grant.
    selected = (tmp_path / folder).resolve()
    selected.mkdir(exist_ok=True)
    provider = _ScriptedProvider([
        LLMResponse(content=None, tool_calls=[
            ToolCallRequest(id="folder", name="request_folder_access", arguments={"purpose": "Read the chosen folder"}),
        ]),
        LLMResponse(content="The folder is available to the original turn."),
    ])
    async with _running_composition(config, provider, monkeypatch) as (handle, _):
        chat_id = "live-folder-approval"
        key = f"websocket:{chat_id}"
        turn_id = "folder-turn"
        gateway = build_gateway_services(
            config=WebSocketConfig(enabled=True),
            bus=handle.bus,
            session_manager=handle.sessions,
            workspace_path=config.workspace_path,
            default_restrict_to_workspace=True,
            config_path=tmp_path / "runtime" / "config.json",
            runtime_surface="browser",
            runtime_model_name=None,
            runtime_capabilities_overrides=None,
        )
        recovery = gateway.http.workspace_access_recovery
        assert recovery is not None
        completions: list[TurnCompleted] = []
        handle.bus.subscribe(completions.append, TurnCompleted)
        await handle.bus.publish_inbound(InboundMessage(
            channel="websocket", sender_id="webui", chat_id=chat_id,
            content="Use a folder I will select.",
            metadata={"webui": True, "webui_turn_id": turn_id, "live_turn_controls": True},
        ))
        async with asyncio.timeout(5):
            while True:
                outbound = await handle.bus.consume_outbound()
                if isinstance(outbound.event, SessionUpdatedEvent) and outbound.event.workspace_access_request:
                    request = outbound.event.workspace_access_request
                    break
        assert not completions
        assert request["blocked_turn_id"] == turn_id
        ready = recovery.resolve({
            "chat_id": chat_id,
            "access_request_id": request["access_request_id"],
            "expected_revision": request["revision"],
            "expected_grants_revision": gateway.workspaces.grant_snapshot().revision,
            "path": str(selected),
        })["workspace_access_request"]
        result = await recovery.continue_request({
            "chat_id": chat_id,
            "access_request_id": ready["access_request_id"],
            "expected_revision": ready["revision"],
        })
        assert result["workspace_access_request"]["continuation_turn_id"] == turn_id
        async with asyncio.timeout(5):
            while not completions:
                await asyncio.sleep(0)
        assert len(completions) == 1
        assert completions[0].context.metadata["webui_turn_id"] == turn_id
        assert completions[0].outcome == "completed"
        backend = handle.sessions.source_backend(key)
        assert backend is not None
        events = backend.source.load_source_snapshot(key).events
        assert [e["content"] for e in events if e.get("role") == "user"] == ["Use a folder I will select."]
        assert not any("Folder access is needed to continue this task" in str(e.get("content")) for e in events)
        tool_events = [e for e in events if e.get("role") == "tool" and e.get("name") == "request_folder_access"]
        assert len(tool_events) == 1
        assert isinstance(tool_events[0]["content"], str)
        import json

        assert json.loads(tool_events[0]["content"]) == {
            "status": "allowed",
            "project_path": str(selected),
            "access": "read_write",
        }


async def test_live_folder_access_updates_active_run_scope_for_subsequent_steer(tmp_path, monkeypatch):
    from kohaku.bus.outbound_events import SessionUpdatedEvent
    from kohaku.channels.websocket.runtime import WebSocketConfig
    from kohaku.providers.base import ToolCallRequest
    from kohaku.security.workspace_access import WORKSPACE_SCOPE_METADATA_KEY
    from kohaku.webui.gateway_services import build_gateway_services

    config = _config(tmp_path)
    chosen = config.workspace_path / "chosen-subdir"
    chosen.mkdir(parents=True, exist_ok=True)
    second_started = asyncio.Event()
    release_second = asyncio.Event()
    provider = _ScriptedProvider([
        LLMResponse(content=None, tool_calls=[
            ToolCallRequest(id="folder", name="request_folder_access", arguments={"purpose": "Inspect subdir"}),
        ]),
        LLMResponse(content="Opened subdir."),
        LLMResponse(content="Done after steer."),
    ])
    original_chat = provider.chat

    async def gated_chat(*args, **kwargs):
        if len(provider.requests) == 1:
            second_started.set()
            await release_second.wait()
        return await original_chat(*args, **kwargs)

    monkeypatch.setattr(provider, "chat", gated_chat)
    async with _running_composition(config, provider, monkeypatch) as (handle, _):
        chat_id = "live-folder-steer-scope"
        key = f"websocket:{chat_id}"
        turn_id = "folder-steer-turn"
        gateway = build_gateway_services(
            config=WebSocketConfig(enabled=True),
            bus=handle.bus,
            session_manager=handle.sessions,
            workspace_path=config.workspace_path,
            default_restrict_to_workspace=True,
            config_path=tmp_path / "runtime" / "config.json",
            runtime_surface="browser",
            runtime_model_name=None,
            runtime_capabilities_overrides=None,
        )
        recovery = gateway.http.workspace_access_recovery
        assert recovery is not None
        completions: list[TurnCompleted] = []
        handle.bus.subscribe(completions.append, TurnCompleted)
        initial_scope = {
            "project_path": str(config.workspace_path.resolve()),
            "access_mode": "read_write",
        }
        await handle.bus.publish_inbound(InboundMessage(
            channel="websocket", sender_id="webui", chat_id=chat_id,
            content="Open the chosen subdir.",
            metadata={
                "webui": True,
                "webui_turn_id": turn_id,
                "live_turn_controls": True,
                WORKSPACE_SCOPE_METADATA_KEY: initial_scope,
            },
        ))
        async with asyncio.timeout(5):
            while True:
                outbound = await handle.bus.consume_outbound()
                if isinstance(outbound.event, SessionUpdatedEvent) and outbound.event.workspace_access_request:
                    request = outbound.event.workspace_access_request
                    break
        ready = recovery.resolve({
            "chat_id": chat_id,
            "access_request_id": request["access_request_id"],
            "expected_revision": request["revision"],
            "expected_grants_revision": gateway.workspaces.grant_snapshot().revision,
            "path": str(chosen),
        })["workspace_access_request"]
        await recovery.continue_request({
            "chat_id": chat_id,
            "access_request_id": ready["access_request_id"],
            "expected_revision": ready["revision"],
        })
        await asyncio.wait_for(second_started.wait(), timeout=5)
        try:
            active_run = handle.agent.run_control.active_run(key)
            assert active_run is not None
            assert active_run.workspace_scope is not None
            assert active_run.workspace_scope["project_path"] == str(chosen.resolve())
            updated_scope = dict(active_run.workspace_scope)
            steer_msg = InboundMessage(
                channel="websocket",
                sender_id="webui",
                chat_id=chat_id,
                content="Also summarize the files.",
                metadata={
                    "webui": True,
                    WORKSPACE_SCOPE_METADATA_KEY: updated_scope,
                },
            )
            admitted = await handle.agent.run_control.enqueue_steer(
                key, steer_msg, turn_id=turn_id,
            )
            assert admitted is True
        finally:
            release_second.set()
        async with asyncio.timeout(5):
            while not completions:
                await asyncio.sleep(0)
        assert completions[0].outcome == "completed"


async def test_live_folder_access_continue_tolerates_concurrent_stop_cancellation(tmp_path, monkeypatch):
    from kohaku.bus.outbound_events import SessionUpdatedEvent
    from kohaku.channels.websocket.runtime import WebSocketConfig
    from kohaku.providers.base import ToolCallRequest
    from kohaku.webui.gateway_services import build_gateway_services

    config = _config(tmp_path)
    provider = _ScriptedProvider([
        LLMResponse(content=None, tool_calls=[
            ToolCallRequest(id="folder", name="request_folder_access", arguments={"purpose": "Read folder"}),
        ]),
        LLMResponse(content="Should not run after cancellation."),
    ])
    async with _running_composition(config, provider, monkeypatch) as (handle, _):
        chat_id = "live-folder-concurrent-stop"
        key = f"websocket:{chat_id}"
        turn_id = "folder-race-turn"
        gateway = build_gateway_services(
            config=WebSocketConfig(enabled=True),
            bus=handle.bus,
            session_manager=handle.sessions,
            workspace_path=config.workspace_path,
            default_restrict_to_workspace=True,
            config_path=tmp_path / "runtime" / "config.json",
            runtime_surface="browser",
            runtime_model_name=None,
            runtime_capabilities_overrides=None,
        )
        recovery = gateway.http.workspace_access_recovery
        assert recovery is not None
        completions: list[TurnCompleted] = []
        handle.bus.subscribe(completions.append, TurnCompleted)
        await handle.bus.publish_inbound(InboundMessage(
            channel="websocket", sender_id="webui", chat_id=chat_id,
            content="Pick a folder.",
            metadata={"webui": True, "webui_turn_id": turn_id, "live_turn_controls": True},
        ))
        async with asyncio.timeout(5):
            while True:
                outbound = await handle.bus.consume_outbound()
                if isinstance(outbound.event, SessionUpdatedEvent) and outbound.event.workspace_access_request:
                    request = outbound.event.workspace_access_request
                    break
        ready = recovery.resolve({
            "chat_id": chat_id,
            "access_request_id": request["access_request_id"],
            "expected_revision": request["revision"],
            "expected_grants_revision": gateway.workspaces.grant_snapshot().revision,
            "path": str(config.workspace_path),
        })["workspace_access_request"]
        live_waiter = handle.sessions.live_folder_access[key]
        original_commit = recovery._commit_action

        def cancel_during_commit(*args, **kwargs):
            result = original_commit(*args, **kwargs)
            live_waiter.decision.cancel()
            return result

        monkeypatch.setattr(recovery, "_commit_action", cancel_during_commit)
        result = await recovery.continue_request({
            "chat_id": chat_id,
            "access_request_id": ready["access_request_id"],
            "expected_revision": ready["revision"],
        })
        assert result["workspace_access_request"]["continuation_turn_id"] == turn_id
        async with asyncio.timeout(5):
            while not completions:
                await asyncio.sleep(0)
        assert completions[0].outcome == "cancelled"


@pytest.mark.parametrize("ask_first", [False, True])
async def test_a_refused_write_pauses_the_turn_until_write_access_is_granted(
    tmp_path, monkeypatch, ask_first,
):
    import json

    from kohaku.bus.outbound_events import SessionUpdatedEvent
    from kohaku.channels.websocket.runtime import WebSocketConfig
    from kohaku.providers.base import ToolCallRequest
    from kohaku.webui.gateway_services import build_gateway_services

    config = _config(tmp_path)
    # Entry points set this, which is how the agent and gateway share saved grants.
    monkeypatch.setattr(
        "kohaku.config.loader._current_config_path", tmp_path / "runtime" / "config.json",
    )
    project = (tmp_path / "project").resolve()
    project.mkdir()
    target = project / "note.txt"

    def write(call_id):
        return LLMResponse(content=None, tool_calls=[ToolCallRequest(
            id=call_id, name="write_file", arguments={"path": str(target), "content": "written"},
        )])

    first = {"purpose": "Change the project", "path": str(project)}
    if ask_first:
        first["access"] = "read_write"
    provider = _ScriptedProvider([
        LLMResponse(content=None, tool_calls=[
            ToolCallRequest(id="folder", name="request_folder_access", arguments=first),
        ]),
        write("refused"),
        write("retried"),
        LLMResponse(content="Written."),
    ])
    async with _running_composition(config, provider, monkeypatch) as (handle, _):
        chat_id = "live-folder-write"
        key = f"websocket:{chat_id}"
        gateway = build_gateway_services(
            config=WebSocketConfig(enabled=True),
            bus=handle.bus,
            session_manager=handle.sessions,
            workspace_path=config.workspace_path,
            default_restrict_to_workspace=True,
            config_path=tmp_path / "runtime" / "config.json",
            runtime_surface="browser",
            runtime_model_name=None,
            runtime_capabilities_overrides=None,
        )
        recovery = gateway.http.workspace_access_recovery
        assert recovery is not None
        completions: list[TurnCompleted] = []
        handle.bus.subscribe(completions.append, TurnCompleted)
        answered: set[str] = set()

        async def next_request():
            async with asyncio.timeout(10):
                while True:
                    outbound = await handle.bus.consume_outbound()
                    event = outbound.event
                    if not isinstance(event, SessionUpdatedEvent):
                        continue
                    request = event.workspace_access_request
                    if (
                        request and request["status"] == "pending"
                        and request["access_request_id"] not in answered
                    ):
                        answered.add(request["access_request_id"])
                        return request

        async def grant(request, file_access):
            snapshot = gateway.workspaces.upsert_grant({
                "path": str(project), "file_access": file_access, "commands": False,
                "expected_revision": gateway.workspaces.grant_snapshot().revision,
            })
            ready = recovery.resolve({
                "chat_id": chat_id,
                "access_request_id": request["access_request_id"],
                "expected_revision": request["revision"],
                "expected_grants_revision": snapshot.revision,
                "path": str(project),
            })["workspace_access_request"]
            await recovery.continue_request({
                "chat_id": chat_id,
                "access_request_id": ready["access_request_id"],
                "expected_revision": ready["revision"],
            })

        await handle.bus.publish_inbound(InboundMessage(
            channel="websocket", sender_id="webui", chat_id=chat_id,
            content="Change the project.",
            metadata={"webui": True, "webui_turn_id": "write-turn", "live_turn_controls": True},
        ))
        request = await next_request()
        assert request["operation"] == ("write" if ask_first else "locate")
        await grant(request, "read_only")

        request = await next_request()
        assert not completions and not target.exists()
        assert request["blocked_turn_id"] == "write-turn"
        assert request["operation"] == "write"
        # The first grant moved the chat here, so Continue must expect this folder.
        backend = handle.sessions.source_backend(key)
        assert backend is not None
        saved = backend.source.load_source_snapshot(key).header["metadata"]
        assert saved["workspace_access_request"]["expected_scope"]["project_path"] == str(project)
        await grant(request, "read_write")

        async with asyncio.timeout(10):
            while not completions:
                await asyncio.sleep(0.01)
        assert [item.outcome for item in completions] == ["completed"]
        assert target.read_text(encoding="utf-8") == "written"
        results = [
            event["content"] for event in backend.source.load_source_snapshot(key).events
            if event.get("role") == "tool"
        ]
        assert len(results) == 3
        read_only = {"project_path": str(project), "access": "read_only"}
        assert json.loads(results[0]) == (
            {"status": "denied", "reason": "write_not_granted", **read_only} if ask_first
            else {"status": "allowed", **read_only}
        )
        assert json.loads(results[1]) == {
            "status": "allowed", "project_path": str(project), "access": "read_write",
            "next_step": "The blocked call did not run. Retry it.",
        }
