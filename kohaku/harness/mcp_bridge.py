"""Per-session authenticated loopback HTTP MCP server for external harnesses."""

from __future__ import annotations

import hmac
import secrets
from collections.abc import Awaitable, Callable
from typing import cast

from aiohttp import web
from loguru import logger

from kohaku.harness.backend import ExternalBridgedTool


def _normalize_mcp_input_schema(schema: dict[str, object]) -> dict[str, object]:
    normalized: dict[str, object] = dict(schema)
    if not isinstance(normalized.get("type"), str):
        normalized["type"] = "object"
    if not isinstance(normalized.get("properties"), dict):
        normalized["properties"] = {}
    return normalized


def _as_str_dict(value: object) -> dict[str, object]:
    if isinstance(value, dict):
        raw = cast(dict[object, object], value)
        if all(isinstance(key, str) for key in raw):
            return cast(dict[str, object], raw)
    return {}


class LoopbackMCPBridge:
    """Expose one turn's bridged Kohaku tools over an ephemeral localhost MCP endpoint."""

    def __init__(
        self,
        tools: tuple[ExternalBridgedTool, ...],
        execute_tool: Callable[[str, dict[str, object]], Awaitable[dict[str, object]]],
        *,
        server_name: str = "kohaku",
    ) -> None:
        self._tools = tools
        self._allowed_names = frozenset(tool.name for tool in tools)
        self._execute_tool = execute_tool
        self._server_name = server_name
        self.auth_token = secrets.token_urlsafe(32)
        self._runner: web.AppRunner | None = None
        self._url: str | None = None

    @property
    def url(self) -> str:
        if self._url is None:
            raise RuntimeError("LoopbackMCPBridge has not been started.")
        return self._url

    def mcp_server_entry(self) -> dict[str, object]:
        """Build the ACP ``mcpServers`` descriptor for this bridge."""
        return {
            "type": "http",
            "name": self._server_name,
            "url": self.url,
            "headers": [{"name": "Authorization", "value": f"Bearer {self.auth_token}"}],
        }

    async def start(self) -> None:
        if self._runner is not None:
            return
        app = web.Application(client_max_size=4 * 1024 * 1024)
        app.router.add_post("/mcp", self._handle_post)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        try:
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            server = getattr(site, "_server", None)
            sockets = getattr(server, "sockets", None) if server is not None else None
            if not sockets:
                raise RuntimeError("LoopbackMCPBridge failed to bind a TCP port.")
            port = int(sockets[0].getsockname()[1])
        except Exception:
            await runner.cleanup()
            raise
        self._runner = runner
        self._url = f"http://127.0.0.1:{port}/mcp"

    async def close(self) -> None:
        runner = self._runner
        self._runner = None
        self._url = None
        if runner is not None:
            await runner.cleanup()

    def _authorized(self, request: web.Request) -> bool:
        expected = f"Bearer {self.auth_token}"
        supplied = request.headers.get("Authorization", "")
        return hmac.compare_digest(supplied, expected)

    async def _handle_post(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return web.json_response({"error": "unauthorized"}, status=401)
        try:
            raw_body: object = await request.json()
        except Exception:
            return web.json_response(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}},
                status=400,
            )
        body = _as_str_dict(raw_body)
        method = body.get("method")
        req_id = body.get("id")
        if method in {"notifications/initialized", "notifications/roots/list_changed"}:
            return web.Response(status=202)
        if not isinstance(method, str):
            return web.json_response(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32600, "message": "Invalid Request"},
                },
                status=400,
            )
        if method == "server/discover":
            return web.json_response({"jsonrpc": "2.0", "id": req_id, "result": {}})
        if method == "initialize":
            return web.json_response(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": self._server_name, "version": "1.0.0"},
                    },
                }
            )
        if method == "tools/list":
            listed = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "inputSchema": _normalize_mcp_input_schema(tool.parameters),
                }
                for tool in self._tools
            ]
            return web.json_response({"jsonrpc": "2.0", "id": req_id, "result": {"tools": listed}})
        if method == "tools/call":
            params = _as_str_dict(body.get("params"))
            name = params.get("name")
            arguments = _as_str_dict(params.get("arguments"))
            if not isinstance(name, str) or name not in self._allowed_names:
                return web.json_response(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": f"Unknown tool: {name!r}"}],
                            "isError": True,
                        },
                    }
                )
            try:
                result = await self._execute_tool(name, arguments)
            except Exception as exc:
                logger.opt(exception=True).warning(
                    "LoopbackMCPBridge tool call failed for tool={!r}: {}",
                    name,
                    type(exc).__name__,
                )
                return web.json_response(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": f"Tool error: {exc}"}],
                            "isError": True,
                        },
                    }
                )
            content = result.get("content")
            blocks: list[object] = cast(list[object], content) if isinstance(content, list) else []
            return web.json_response(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": blocks,
                        "isError": bool(result.get("is_error", False)),
                    },
                }
            )
        return web.json_response({"jsonrpc": "2.0", "id": req_id, "result": {}})
