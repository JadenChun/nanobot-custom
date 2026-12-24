"""Home's view of configured MCP servers: list, test and reconnect.

Every value returned here reaches the model, so it is built from an allowlist: no
keys, arguments, address paths or raw error text.
"""

from __future__ import annotations

import asyncio
import json
import re
import urllib.parse
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from kohaku.agent.plugins import discover_agent_plugins
from kohaku.agent.tools.base import Tool, ToolResult
from kohaku.agent.tools.mcp import MCP_FAILURE_TEXT
from kohaku.agent.tools.schema import StringSchema, tool_parameters_schema
from kohaku.webui.mcp_presets_api import MCP_PRESETS, preset_missing_key

if TYPE_CHECKING:
    from kohaku.agent.tools.mcp import MCPFailureReason, MCPProvider
    from kohaku.config.schema import MCPServerConfig

MCP_TOOL_NAME = "mcp_servers"
_PROGRAM_RE = re.compile(r"^[A-Za-z0-9._+-]{1,64}$")
_TEST_TIMEOUT_SECONDS = 20


def _target(cfg: MCPServerConfig) -> dict[str, str]:
    """Name the program or host only; anything else in the setup may hold a key."""
    if cfg.command:
        program = Path(cfg.command.replace("\\", "/")).name
        shown = {"kind": "local program"}
        if _PROGRAM_RE.match(program):
            shown["program"] = program
        return shown
    shown = {"kind": "remote service"}
    try:
        host = urllib.parse.urlsplit(cfg.url).hostname
    except ValueError:
        host = None
    if host:
        shown["host"] = host
    return shown


class McpServersTool(Tool):
    """Registered by the gateway for Home only."""

    _plugin_discoverable = False

    def __init__(self, provider: MCPProvider, workspace: Path) -> None:
        self._provider = provider
        self._workspace = workspace

    @property
    def name(self) -> str:
        return MCP_TOOL_NAME

    @property
    def description(self) -> str:
        return (
            "See configured MCP servers and why one is not working. action='list' shows every "
            "server, or one with its tool names when name is given; 'test' tries a server "
            "without touching its live connection; 'reconnect' retries it. Use this instead "
            "of reading config files. Never ask the user to type a key into the chat."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return tool_parameters_schema(
            action=StringSchema("What to do.", enum=["list", "test", "reconnect"]),
            name=StringSchema("Server name from list.", max_length=200),
            required=["action"],
        )

    def _row(self, name: str, cfg: MCPServerConfig, plugins: set[str]) -> dict[str, Any]:
        preset = next((item for item in MCP_PRESETS if item.name == name), None)
        status = self._provider.runtime_status().get(name)
        reason: MCPFailureReason | None = self._provider.failure_reasons().get(name)
        if preset is not None and preset_missing_key(preset, cfg):
            status, reason = "failed", "key_missing"
        row: dict[str, Any] = {
            "name": name,
            "source": "plugin" if name in plugins else "built-in" if preset else "custom",
            **_target(cfg),
            "state": status or "failed",
            "tool_count": len(self._provider.server_tool_names(name)),
        }
        if row["state"] == "failed":
            label, next_step = MCP_FAILURE_TEXT[reason or "unknown"]
            row["reason"] = label
            row["next_step"] = next_step
        return row

    def _inventory(self) -> tuple[list[dict[str, Any]], set[str]]:
        configs = self._provider.server_configs()
        plugins = discover_agent_plugins(self._workspace)
        plugin_hosts = {
            name
            for name in configs
            if any(name == p.name or name.startswith(f"{p.name}--") for p in plugins)
        }
        rows = [self._row(name, cfg, plugin_hosts) for name, cfg in sorted(configs.items())]
        rows += [
            {"name": p.name, "source": "plugin", "state": "turned off"}
            for p in plugins
            if not p.enabled and p.mcp_servers and p.name not in configs
        ]
        return rows, set(configs)

    async def execute(self, **kwargs: Any) -> str:
        try:
            return await self._run(str(kwargs.get("action") or ""), kwargs)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("MCP servers tool failed")
            return ToolResult.error("The MCP request failed. See the gateway log.")

    async def _run(self, action: str, kwargs: dict[str, Any]) -> str:
        name = str(kwargs.get("name") or "").strip()
        rows, configured = self._inventory()
        if action == "list":
            if not name:
                return json.dumps({"servers": rows}, ensure_ascii=False)
            row = next((item for item in rows if item["name"] == name), None)
            if row is None:
                return ToolResult.error("No server has that name. List the servers first.")
            tools = self._provider.server_tool_names(name)
            return json.dumps({**row, "tools": tools}, ensure_ascii=False)
        if action not in {"test", "reconnect"}:
            return ToolResult.error("Unknown action.")
        if name not in configured:
            return ToolResult.error("No running server has that name. List the servers first.")
        if action == "test":
            try:
                reason, tools = await asyncio.wait_for(
                    self._provider.test_server(name), _TEST_TIMEOUT_SECONDS
                )
            except asyncio.TimeoutError:
                reason, tools = "timed_out", []
        else:
            reason = await self._provider.reconnect_server(name)
            tools = self._provider.server_tool_names(name)
        result: dict[str, Any] = {"name": name, "ok": reason is None}
        if reason is None:
            result["tools"] = tools
        else:
            result["reason"], result["next_step"] = MCP_FAILURE_TEXT[reason]
        return json.dumps(result, ensure_ascii=False)
