"""The agent loop's grant view and the gateway WebUI store share one authority.

Regression for a gateway where a WebUI folder-access change latched the agent
loop's grant view unavailable, failing every later turn before any LLM call.
"""

from __future__ import annotations

from pathlib import Path

from kohaku.agent.foreground import build_foreground_dependencies
from kohaku.bus.queue import MessageBus
from kohaku.channels.websocket.runtime import WebSocketConfig
from kohaku.config.loader import get_config_path, set_config_path
from kohaku.config.schema import ToolsConfig
from kohaku.utils.llm_runtime import LLMRuntime
from kohaku.webui.gateway_services import build_gateway_services

from .test_migration_engine import ScriptedProvider


async def test_webui_grant_commit_is_live_for_agent_foreground_policy(tmp_path: Path) -> None:
    instance = tmp_path / "instance"
    workspace = instance / "workspace"
    sessions_root = instance / "sessions"
    workspace.mkdir(parents=True)
    sessions_root.mkdir()
    config_path = instance / "config.json"
    config_path.write_text("{}\n", encoding="utf-8")
    granted = tmp_path / "project"
    granted.mkdir()
    prior_config_path = get_config_path()
    # The gateway binds its instance config process-wide before composing services.
    set_config_path(config_path)
    try:
        await _assert_webui_commit_reaches_agent(
            workspace, sessions_root, config_path, granted,
        )
    finally:
        set_config_path(prior_config_path)


async def _assert_webui_commit_reaches_agent(
    workspace: Path, sessions_root: Path, config_path: Path, granted: Path,
) -> None:
    services = build_gateway_services(
        config=WebSocketConfig(),
        bus=MessageBus(),
        session_manager=None,
        static_dist_path=None,
        workspace_path=workspace,
        default_restrict_to_workspace=True,
        config_path=config_path,
        runtime_model_name=None,
        runtime_surface="webui",
        runtime_capabilities_overrides=None,
    )
    webui_store = services.workspaces.grant_store
    assert webui_store is not None
    runtime = LLMRuntime.capture(ScriptedProvider([]), "baseline", context_window_tokens=9000)
    deps = build_foreground_dependencies(
        workspace=workspace,
        runtime=runtime,
        tools_config=ToolsConfig(),
        restrict_to_workspace=True,
        sessions_root=sessions_root,
    )
    try:
        agent_view = deps.resource_policy.folder_grants
        assert agent_view is not None
        assert agent_view.sandbox_instance_root == webui_store.view.sandbox_instance_root
        assert agent_view.sandbox_private_roots == webui_store.view.sandbox_private_roots
        assert agent_view.snapshot().revision == 0

        webui_store.upsert(
            {"path": str(granted), "file_access": "read_write", "commands": True},
            expected_revision=0,
        )

        assert agent_view.snapshot().revision == 1
        assert agent_view.effective_grant_for(granted / "notes.md") is not None
    finally:
        await deps.foreground_manager.close()
