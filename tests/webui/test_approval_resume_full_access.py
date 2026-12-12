"""Verify legacy approval_decision resumes keep Full access, live controls, and hidden history."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

from kohaku.channels.websocket.runtime import WebSocketChannel, WebSocketConfig
from kohaku.channels.websocket.tests.test_websocket_channel import (
    _authenticate_local_webui_connection,
)
from kohaku.providers.base import LLMResponse, ToolCallRequest
from kohaku.security.desktop_permissions import (
    SESSION_PERMISSION_MODE_METADATA_KEY,
    build_persisted_permission_mode,
)
from kohaku.security.workspace_access import (
    build_workspace_scope,
    current_full_access,
    current_workspace_scope,
)
from kohaku.session.history_visibility import is_hidden_history_message
from kohaku.webui.gateway_services import build_gateway_services
from kohaku.webui.transcript import _session_transcript_rows
from tests.agent.test_exact_effect_approval import CountExec
from tests.darwin.gate import requires_native_supervisor
from tests.migration.test_local_runtime_activation import (
    _config,
    _running_composition,
    _ScriptedProvider,
)


def _make_channel(handle, config, tmp_path):
    ws_config = WebSocketConfig.model_validate(
        {"enabled": True, "allowFrom": ["*"], "websocketRequiresToken": False}
    )
    gateway = build_gateway_services(
        config=ws_config,
        bus=handle.bus,
        session_manager=handle.sessions,
        workspace_path=config.workspace_path,
        default_restrict_to_workspace=True,
        config_path=tmp_path / "runtime" / "config.json",
        runtime_surface="browser",
        runtime_model_name=None,
        runtime_capabilities_overrides=None,
        resolve_run_approval=handle.agent.resolve_run_approval,
    )
    channel = WebSocketChannel(
        ws_config,
        handle.bus,
        gateway=gateway,
    )
    return channel, gateway


@requires_native_supervisor
async def test_approval_decision_resume_preserves_full_access_live_controls_and_hides_user_bubble(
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
            tool_calls=[
                ToolCallRequest(
                    id="resume-exec",
                    name="exec",
                    arguments={"command": "echo resumed", "unsandboxed": True},
                )
            ],
        ),
        LLMResponse(content="Resumed cleanly in Full access."),
    ])
    async with _running_composition(config, provider, monkeypatch) as (handle, _):
        chat_id = "resume-full"
        key = f"websocket:{chat_id}"
        counter = InspectExec()
        handle.tools.replace(counter)
        handle.sessions.admit_persistent_write(key)
        source = handle.sessions.read_existing_canonical_source(key)
        assert source is not None
        state = source[1].state
        binding = {
            "store_identity": state.store_identity,
            "incarnation": state.incarnation,
            "generation": state.generation,
        }
        scope = build_workspace_scope(config.workspace_path, "full", source_channel="websocket")
        assert handle.sessions.update_session_metadata(
            key,
            {
                "webui": True,
                "workspace_scope": scope.metadata(),
                SESSION_PERMISSION_MODE_METADATA_KEY: build_persisted_permission_mode("full", binding),
            },
        )
        handle.sessions.desktop_permissions.enable_full(
            session_key=key,
            source_binding=binding,
            persistent=True,
            existing=True,
            local=True,
            idle=True,
            configured_sandbox=False,
            supervisor_available=True,
            stores_healthy=True,
        )
        pending = await handle.agent.approval_admission.store(
            session_key=key,
            channel="websocket",
            chat_id=chat_id,
            summary="legacy pending approval",
            session_incarnation=state.incarnation,
            generation=state.generation,
            source_state=state,
        )
        channel, _gateway = _make_channel(handle, config, tmp_path)
        connection = AsyncMock()
        connection.remote_address = ("127.0.0.1", 55555)
        _authenticate_local_webui_connection(channel, connection)
        envelope = {
            "type": "message",
            "chat_id": chat_id,
            "content": "approval_decision",
            "webui": True,
            "turn_id": "decide-full-1",
            "request_settings_version": 1,
            "request_intent": "new",
            "live_turn_controls": True,
            "approval_decision": {
                "approval_id": pending.approval_id,
                "decision": "approve",
                "session_key": key,
                "session_incarnation": state.incarnation,
                "generation": state.generation,
            },
        }
        await channel._dispatch_envelope(connection, "webui", envelope)
        async with asyncio.timeout(5):
            while counter.count < 1:
                await asyncio.sleep(0.01)
            # Wait for assistant reply to commit
            backend = handle.sessions.source_backend(key)
            assert backend is not None
            while not any(
                e.get("role") == "assistant" and "Resumed cleanly" in str(e.get("content"))
                for e in backend.source.load_source_snapshot(key).events
            ):
                await asyncio.sleep(0.01)

        assert observed == {"full_active": True, "access_mode": "full"}
        events = backend.source.load_source_snapshot(key).events
        approval_rows = [
            e for e in events if e.get("role") == "user" and e.get("content") == "approval_decision"
        ]
        assert len(approval_rows) == 1
        assert is_hidden_history_message(approval_rows[0])
        visible_rows = _session_transcript_rows(key, events)
        assert not any(
            row.get("event") == "user" and row.get("text") == "approval_decision"
            for row in visible_rows
        )


@requires_native_supervisor
async def test_approval_decision_resume_downgrades_scope_when_full_access_disabled(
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
            tool_calls=[ToolCallRequest(id="resume-sandbox", name="exec", arguments={"command": "echo hi"})],
        ),
        LLMResponse(content="Resumed in Sandbox."),
    ])
    async with _running_composition(config, provider, monkeypatch) as (handle, _):
        chat_id = "resume-downgraded"
        key = f"websocket:{chat_id}"
        counter = InspectExec()
        handle.tools.replace(counter)
        handle.sessions.admit_persistent_write(key)
        source = handle.sessions.read_existing_canonical_source(key)
        assert source is not None
        state = source[1].state
        binding = {
            "store_identity": state.store_identity,
            "incarnation": state.incarnation,
            "generation": state.generation,
        }
        # Metadata still has stale workspace_scope.access_mode="full", but Full access is disabled.
        stale_full = build_workspace_scope(config.workspace_path, "full", source_channel="websocket")
        assert handle.sessions.update_session_metadata(
            key,
            {
                "webui": True,
                "workspace_scope": stale_full.metadata(),
                SESSION_PERMISSION_MODE_METADATA_KEY: build_persisted_permission_mode(
                    "restricted", binding,
                ),
            },
        )
        pending = await handle.agent.approval_admission.store(
            session_key=key,
            channel="websocket",
            chat_id=chat_id,
            summary="legacy pending approval",
            session_incarnation=state.incarnation,
            generation=state.generation,
            source_state=state,
        )
        channel, _gateway = _make_channel(handle, config, tmp_path)
        connection = AsyncMock()
        connection.remote_address = ("127.0.0.1", 55555)
        _authenticate_local_webui_connection(channel, connection)
        envelope = {
            "type": "message",
            "chat_id": chat_id,
            "content": "approval_decision",
            "webui": True,
            "turn_id": "decide-down-1",
            "request_settings_version": 1,
            "request_intent": "new",
            "live_turn_controls": True,
            "approval_decision": {
                "approval_id": pending.approval_id,
                "decision": "approve",
                "session_key": key,
                "session_incarnation": state.incarnation,
                "generation": state.generation,
            },
        }
        await channel._dispatch_envelope(connection, "webui", envelope)
        async with asyncio.timeout(5):
            while counter.count < 1:
                await asyncio.sleep(0.01)
        assert observed == {"full_active": False, "access_mode": "restricted"}


async def test_approval_decision_resume_switches_back_to_live_in_turn_approval(
    tmp_path, monkeypatch,
):
    from kohaku.agent.turn import ApprovalDecision
    from kohaku.bus.outbound_events import ExternalApprovalEvent
    from tests.agent.test_exact_effect_approval import risky_call

    config = _config(tmp_path)
    config.tools.permissions.profile = "balanced"
    provider = _ScriptedProvider([
        LLMResponse(content=None, tool_calls=[risky_call("second-risky")]),
        LLMResponse(content="Second risky call resolved live in-turn."),
    ])
    async with _running_composition(config, provider, monkeypatch) as (handle, _):
        chat_id = "resume-live-loop"
        key = f"websocket:{chat_id}"
        counter = CountExec()
        handle.tools.replace(counter)
        handle.sessions.admit_persistent_write(key)
        source = handle.sessions.read_existing_canonical_source(key)
        assert source is not None
        state = source[1].state
        assert handle.sessions.update_session_metadata(key, {"webui": True})
        pending = await handle.agent.approval_admission.store(
            session_key=key,
            channel="websocket",
            chat_id=chat_id,
            summary="initial legacy approval",
            session_incarnation=state.incarnation,
            generation=state.generation,
            source_state=state,
        )
        channel, _gateway = _make_channel(handle, config, tmp_path)
        connection = AsyncMock()
        connection.remote_address = ("127.0.0.1", 55555)
        _authenticate_local_webui_connection(channel, connection)
        envelope = {
            "type": "message",
            "chat_id": chat_id,
            "content": "approval_decision",
            "webui": True,
            "turn_id": "decide-live-1",
            "request_settings_version": 1,
            "request_intent": "new",
            "live_turn_controls": True,
            "approval_decision": {
                "approval_id": pending.approval_id,
                "decision": "approve",
                "session_key": key,
                "session_incarnation": state.incarnation,
                "generation": state.generation,
            },
        }
        await channel._dispatch_envelope(connection, "webui", envelope)
        async with asyncio.timeout(5):
            while True:
                outbound = await handle.bus.consume_outbound()
                if isinstance(outbound.event, ExternalApprovalEvent) and outbound.event.approval:
                    approval = outbound.event.approval
                    break
        assert counter.count == 0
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
        backend = handle.sessions.source_backend(key)
        assert backend is not None
        async with asyncio.timeout(5):
            while not any(
                e.get("role") == "assistant" and "resolved live in-turn" in str(e.get("content"))
                for e in backend.source.load_source_snapshot(key).events
            ):
                await asyncio.sleep(0.01)
        assert counter.count == 1
        events = backend.source.load_source_snapshot(key).events
        assert not any("I'm about to take a risky action" in str(e.get("content")) for e in events)
