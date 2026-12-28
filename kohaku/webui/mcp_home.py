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
from typing import TYPE_CHECKING, Any, cast

from loguru import logger

from kohaku.agent.plugins import discover_agent_plugins
from kohaku.agent.tools.base import Tool, ToolResult
from kohaku.agent.tools.context import current_request_context
from kohaku.agent.tools.mcp import MCP_FAILURE_TEXT
from kohaku.agent.tools.schema import (
    ArraySchema,
    BooleanSchema,
    StringSchema,
    tool_parameters_schema,
)
from kohaku.webui.mcp_cards import CardError
from kohaku.webui.mcp_presets_api import MCP_PRESETS, preset_matches_target, preset_missing_key

if TYPE_CHECKING:
    from kohaku.agent.tools.mcp import MCPFailureReason, MCPProvider
    from kohaku.config.schema import MCPServerConfig
    from kohaku.webui.mcp_cards import ChangeAction, McpChangeCards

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

    def __init__(
        self, provider: MCPProvider, workspace: Path, cards: McpChangeCards | None = None
    ) -> None:
        self._provider = provider
        self._workspace = workspace
        self._cards = cards

    @property
    def name(self) -> str:
        return MCP_TOOL_NAME

    @property
    def description(self) -> str:
        return (
            "See configured MCP servers and why one is not working. action='list' shows every "
            "server, or one with its tool names when name is given; 'test' tries a server "
            "without touching its live connection; 'reconnect' retries it. 'add', 'change' and "
            "'remove' show the user a card and wait for their answer; 'change' takes the full "
            "new setup. Use sign_in to retry browser authorization. For a built-in catalog server give only its name. For a custom one "
            "give command and args, or url. Name the keys it needs in env_keys or "
            "header_names: the user types the values into the card. Never ask for a key in "
            "chat or put one in any argument. Use this instead of reading or editing config files."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return tool_parameters_schema(
            action=StringSchema(
                "What to do.", enum=["list", "test", "reconnect", "add", "change", "remove", "sign_in"]
            ),
            name=StringSchema("Server name.", max_length=200),
            command=StringSchema("Program for a custom local server.", max_length=500),
            args=ArraySchema(StringSchema("Argument", max_length=2000), max_items=50),
            url=StringSchema("Address for a custom remote server.", max_length=2000),
            custom=BooleanSchema(description="Use a custom setup even for a catalog name."),
            transport=StringSchema("Remote transport.", enum=["streamableHttp", "sse"]),
            query_params=ArraySchema(
                StringSchema("Public URL option as name=value. Never include credentials.", max_length=500),
                max_items=20,
            ),
            oauth=BooleanSchema(description="The remote service uses browser sign-in."),
            env_keys=ArraySchema(
                StringSchema("Environment variable name holding a key.", max_length=128),
                max_items=20,
            ),
            header_names=ArraySchema(
                StringSchema("HTTP header name holding a key.", max_length=128), max_items=20
            ),
            required=["action"],
        )

    def _row(self, name: str, cfg: MCPServerConfig, plugins: set[str]) -> dict[str, Any]:
        preset = next((item for item in MCP_PRESETS if item.name == name), None)
        if preset and not preset_matches_target(preset, cfg):
            preset = None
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
        except Exception as exc:
            logger.error("MCP servers tool failed: {}", type(exc).__name__)
            return ToolResult.error("The MCP request failed. See the gateway log.")

    async def _propose(self, action: str, kwargs: dict[str, Any]) -> str:
        ctx = current_request_context()
        if (
            self._cards is None
            or not ctx
            or not ctx.persistent_session
            or not ctx.session_key
            or ctx.channel != "websocket"
        ):
            return ToolResult.error("Changing MCP servers needs the user in the Kohaku app.")
        try:
            if action == "sign_in":
                result = await self._cards.sign_in(str(kwargs.get("name") or ""), ctx.session_key)
            else:
                result = await self._cards.propose(cast("ChangeAction", action), ctx.session_key, kwargs)
                if result.get("reason") == "sign_in_needed":
                    result = await self._cards.sign_in(result["name"], ctx.session_key)
                    result["saved"] = True
        except CardError as exc:
            return ToolResult.error(str(exc))
        reason = result.pop("reason", None)
        if reason is not None:
            result["state"] = "failed"
            result["reason"], result["next_step"] = MCP_FAILURE_TEXT[reason]
        return json.dumps(result, ensure_ascii=False)

    async def _run(self, action: str, kwargs: dict[str, Any]) -> str:
        name = str(kwargs.get("name") or "").strip()
        if action in {"add", "change", "remove", "sign_in"}:
            return await self._propose(action, kwargs)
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
