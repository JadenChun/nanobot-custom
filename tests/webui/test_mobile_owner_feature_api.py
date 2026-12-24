from __future__ import annotations

from pathlib import Path

import pytest

from kohaku.bus.queue import MessageBus
from kohaku.channels.websocket.runtime import WebSocketConfig
from kohaku.remote.edge import AccessIdentity
from kohaku.security.workspace_access import default_workspace_scope
from kohaku.session.manager import Session, SessionManager
from kohaku.webui.gateway_services import build_gateway_services
from tests.webui.mobile_mutation_helper import mobile_mutation_payload


@pytest.fixture
def gateway(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    instance = tmp_path / "instance"
    home = instance / "workspace"
    home.mkdir(parents=True)
    config_path = instance / "config.json"
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)
    session_manager = SessionManager(home, sessions_root=instance / "sessions")
    config = WebSocketConfig.model_validate({
        "enabled": True,
        "allowFrom": ["*"],
        "host": "127.0.0.1",
        "port": 0,
        "path": "/ws",
        "websocketRequiresToken": True,
    })
    return build_gateway_services(
        config=config,
        bus=MessageBus(),
        session_manager=session_manager,
        static_dist_path=None,
        workspace_path=home,
        default_restrict_to_workspace=True,
        config_path=config_path,
        runtime_model_name=None,
        runtime_surface="browser",
        runtime_capabilities_overrides=None,
    )


def test_owner_workspace_projection_enables_management(gateway) -> None:
    legacy = gateway.http.mobile_workspaces_payload(owner=False)
    owner = gateway.http.mobile_workspaces_payload(owner=True)
    assert legacy["controls"]["can_manage_folders"] is False
    assert owner["controls"]["can_manage_folders"] is True
    assert owner["controls"]["can_manage_catalog"] is True
    assert owner["management"] is not None
    assert legacy.get("management") is None


@pytest.mark.asyncio
async def test_owner_feature_reads_follow_standard_handlers(gateway) -> None:
    settings_status, settings = await gateway.http.mobile_feature_payload("/api/settings")
    assert settings_status == 200
    assert "agent" in settings or "providers" in settings

    roots_status, roots = await gateway.http.mobile_feature_payload(
        "/api/workspace-directories/roots"
    )
    assert roots_status == 200
    assert roots["roots"] == []
    assert roots["empty"] is True


@pytest.mark.asyncio
async def test_owner_mutation_payload_denies_local_only_and_unregistered(gateway) -> None:
    owner = AccessIdentity(
        "install-owner",
        ("chat.read", "chat.write", "owner"),
        1e12,
        1,
    )
    status, payload = await mobile_mutation_payload(gateway.http,
        owner, "settings.remote_access.enable", {"enabled": True}
    )
    assert status == 403
    assert payload["error"] == "operation_not_allowed"

    status, payload = await mobile_mutation_payload(gateway.http,
        owner, "workspace.pick_folder", {}
    )
    assert status == 403
    assert payload["error"] == "operation_not_allowed"

    legacy = AccessIdentity("install-legacy", ("chat.read", "chat.write"), 1e12, 1)
    status, payload = await mobile_mutation_payload(gateway.http,
        legacy, "settings.agent.update", {}
    )
    assert status == 403
    assert payload["error"] == "owner_required"


def test_owner_mobile_thread_projection_can_enable_full(gateway) -> None:
    manager = gateway.http.session_manager
    workspaces = gateway.http.workspaces
    home = workspaces._default_workspace
    workspaces._native_supervisor_available = True
    key = "websocket:owner-thread"
    scope = default_workspace_scope(home, True)
    session = Session(key, metadata={"webui": True, "workspace_scope": scope.metadata()})
    manager._jsonl_store.save(session)
    manager._jsonl_store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )

    owner_status, owner_payload = gateway.http.mobile_thread_payload(
        key,
        {},
        owner=True,
    )
    assert owner_status == 200
    owner_permissions = owner_payload["workspace_permissions"]
    assert owner_permissions["can_enable_full"] is True
    assert owner_permissions["full_access_unavailable_reason"] is None

    legacy_status, legacy_payload = gateway.http.mobile_thread_payload(
        key,
        {},
        owner=False,
    )
    assert legacy_status == 200
    legacy_permissions = legacy_payload["workspace_permissions"]
    assert legacy_permissions["can_enable_full"] is False
    assert legacy_permissions["full_access_unavailable_reason"] == "controls_unavailable"


async def test_mcp_cards_use_owner_read_and_write_scopes(gateway) -> None:
    from unittest.mock import AsyncMock, Mock

    owner = AccessIdentity("install-owner", ("owner", "chat.write", "chat.read"), 1e12, 1)
    handler = gateway.http
    handler.mobile_revalidator = AsyncMock(return_value=True)
    handler.mcp_cards = Mock()
    handler.mcp_cards.pending.return_value = [{"request_id": "request-1"}]
    handler.mcp_cards.reply.side_effect = [True, False]
    assert (await handler.mobile_feature_payload("/api/mcp-changes"))[0] == 403
    status, body = await handler.mobile_feature_payload("/api/mcp-changes", owner)
    assert status == 200 and body == {"items": [{"request_id": "request-1"}]}
    payload = {"request_id": "request-1", "session_key": "websocket:home", "approve": False}
    for scopes in (("chat.read", "chat.write"), ("owner", "chat.read")):
        limited = AccessIdentity("limited", scopes, 1e12, 1)
        status, _ = await mobile_mutation_payload(handler, limited, "mcp.change.reply", payload)
        assert status == 403
    handler.mcp_cards.reply.assert_not_called()
    status, body = await mobile_mutation_payload(handler, owner, "mcp.change.reply", payload)
    assert status == 200 and body == {"answered": True}
    handler.mcp_cards.reply.assert_called_once_with(payload)
    status, _ = await mobile_mutation_payload(handler, owner, "mcp.change.reply", payload)
    assert status == 409
