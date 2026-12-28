"""Owner cards for adding, changing or removing an MCP server.

A proposal waits in memory until the owner answers its card. Keys travel from the
card to the saved config only: they are never part of the proposal, the tool
result or the chat history.
"""

from __future__ import annotations

import asyncio
import json
import re
import urllib.parse
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import uuid4

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

from kohaku.agent.auto_review import review_mcp_tool_call
from kohaku.agent.tools.context import current_request_context
from kohaku.providers.base import ToolCallRequest
from kohaku.security.network import NetworkPolicy, validate_url_target
from kohaku.webui.mcp_presets_api import (
    MCP_PRESETS,
    McpPreset,
    custom_mcp_action,
    implied_oauth_url,
    mcp_presets_action,
    preset_field_configured,
    preset_matches_target,
)

if TYPE_CHECKING:
    from pathlib import Path

    from kohaku.agent.tools.mcp import MCPProvider
    from kohaku.config.schema import MCPServerConfig
    from kohaku.webui.settings_services import WebUISettingsConfig

ChangeAction = Literal["add", "change", "remove"]
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_ENV_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
_HEADER_RE = re.compile(r"^[A-Za-z0-9-]{1,128}$")
_SECRET_IN_TEXT_RE = re.compile(
    r"(api[_-]?key|token|secret|password|bearer|authorization)[a-z_-]*\s*[=:]\s*\S",
    re.IGNORECASE,
)


class CardError(Exception):
    """A proposal that cannot become a card. The message is safe for the model."""


class CardField(BaseModel):
    id: str
    label: str
    secret: bool = True
    required: bool = True


class PendingChange(BaseModel):
    request_id: str
    session_key: str
    action: Literal["add", "change", "remove", "sign_in", "approve_call"]
    tool: str = ""
    arguments: str = ""
    name: str
    catalog: bool
    replaces: bool
    command: list[str] = Field(default_factory=list)
    url: str = ""
    transport: str = ""
    oauth: bool = False
    fields: list[CardField] = Field(default_factory=list)
    kept_keys: list[str] = Field(default_factory=list)


class Reply(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    request_id: str
    session_key: str
    approve: bool
    values: dict[str, str] = Field(default_factory=dict, max_length=40)


def _plain(value: object, limit: int) -> str:
    """Text shown on a card must be what runs: no control or direction characters."""
    if not isinstance(value, str) or len(value) > limit or not value.isprintable():
        raise CardError("Use plain, printable text of a reasonable length.")
    if "${" in value:
        raise CardError("Environment references are not allowed in a proposal.")
    if _SECRET_IN_TEXT_RE.search(value):
        raise CardError(
            "Leave keys out. Name them in env_keys or header_names; the user types them in the card."
        )
    return value


def _names(value: object, pattern: re.Pattern[str]) -> list[str]:
    items = cast(list[object], value) if isinstance(value, list) else []
    names: list[str] = []
    for item in items:
        if not isinstance(item, str) or not pattern.fullmatch(item):
            raise CardError("A key name is not valid.")
        if item not in names:
            names.append(item)
    if len(names) > 20:
        raise CardError("Too many key names.")
    return names


class _Plan:
    """What an approved card will save. Never serialized."""

    def __init__(self, existing: MCPServerConfig | None) -> None:
        self.before = existing.model_dump(mode="json") if existing is not None else None
        self.kept_env: dict[str, str] = {}
        self.kept_headers: dict[str, str] = {}
        self.reuse_existing_fields = False
        self.cwd = ""
        self.transport = ""
        self.args: list[str] = []


class McpChangeCards:
    def __init__(
        self,
        provider: MCPProvider,
        config: WebUISettingsConfig | None,
        invalidate: Callable[[], Awaitable[None]],
        home_key: Callable[[], str | None],
    ) -> None:
        self._provider = provider
        self._config = config
        self._invalidate = invalidate
        self._home_key = home_key
        self._pending: dict[str, tuple[PendingChange, asyncio.Future[Reply]]] = {}

    def pending(self) -> list[dict[str, Any]]:
        return [item.model_dump() for item, future in self._pending.values() if not future.done()]

    def reply(self, payload: dict[str, Any]) -> bool:
        reply = Reply.model_validate(payload)
        pair = self._pending.get(reply.request_id)
        if not pair or pair[1].done() or pair[0].session_key != reply.session_key:
            return False
        if reply.approve and pair[0].action != "approve_call" and self._home_key() != reply.session_key:
            pair[1].set_exception(CardError("Home changed. Nothing was saved."))
            return False
        if reply.approve:
            fields = {field.id: field for field in pair[0].fields}
            if set(reply.values) - set(fields) or any(
                len(v) > 8000 or "${" in v for v in reply.values.values()
            ):
                raise ValueError("Invalid values")
            if any(f.required and not reply.values.get(f.id, "").strip() for f in fields.values()):
                raise ValueError("A required value is missing")
        pair[1].set_result(reply)
        return True

    async def _notify(self) -> None:
        try:
            await self._invalidate()
        except Exception:
            logger.warning("The gateway could not refresh the MCP cards.")

    def _plan(
        self, action: ChangeAction, session_key: str, args: dict[str, Any]
    ) -> tuple[PendingChange, _Plan]:
        name = str(args.get("name") or "").strip().lower()
        if not _NAME_RE.match(name) or name.startswith("plugin-"):
            raise CardError("Server names use letters, digits, '-' and '_'.")
        if self._config is None:
            raise CardError("MCP configuration is unavailable.")
        existing = self._config.load().tools.mcp_servers.get(name)
        if existing is None and name in self._provider.server_configs():
            raise CardError("That server comes from a plugin. Manage it in Settings.")
        if existing is None and action != "add":
            raise CardError("No saved server has that name.")
        preset = next((item for item in MCP_PRESETS if item.name == name), None)
        if args.get("custom") is True and action != "remove":
            preset = None
        plan = _Plan(existing)
        card = PendingChange(
            request_id=uuid4().hex,
            session_key=session_key,
            action=action,
            name=name,
            catalog=preset is not None,
            replaces=action == "add" and existing is not None,
        )
        command = args.get("command")
        url = args.get("url")
        if action == "remove":
            # Saved arguments and URL parameters can contain credentials.
            card.catalog = bool(preset and existing and preset_matches_target(preset, existing))
            return card, plan
        if preset is not None:
            if command or url:
                raise CardError(
                    "That name is in the built-in catalog. Omit command and url to use it, "
                    "set custom=true to override it, or pick another name."
                )
            return self._plan_catalog(card, plan, preset, existing), plan
        return self._plan_custom(card, plan, existing, args), plan

    def _plan_catalog(
        self,
        card: PendingChange,
        plan: _Plan,
        preset: McpPreset,
        existing: MCPServerConfig | None,
    ) -> PendingChange:
        server = preset.server
        if server is None or not preset.install_supported:
            raise CardError("That catalog server is not supported yet.")
        if existing is not None and not preset_matches_target(preset, existing):
            existing = None
            card.replaces = True
        plan.reuse_existing_fields = existing is not None
        card.command = [server.command, *server.args] if server.command else []
        card.url = "" if server.command else server.url
        card.transport = "" if server.command else (server.type or "")
        card.oauth = server.auth == "oauth"
        card.fields = [
            CardField(
                id=field.name,
                label=field.label,
                secret=field.secret,
                required=field.required and not preset_field_configured(field, existing),
            )
            for field in preset.fields
        ]
        card.kept_keys = [
            field.label for field in preset.fields if preset_field_configured(field, existing)
        ]
        return card

    def _plan_custom(
        self,
        card: PendingChange,
        plan: _Plan,
        existing: MCPServerConfig | None,
        args: dict[str, Any],
    ) -> PendingChange:
        command = _plain(args.get("command") or "", 500).strip()
        url = _plain(args.get("url") or "", 2000).strip()
        if bool(command) == bool(url):
            raise CardError("Give either a command or a url.")
        env_keys = _names(args.get("env_keys"), _ENV_RE)
        header_names = _names(args.get("header_names"), _HEADER_RE)
        card.oauth = args.get("oauth") is True
        if command:
            if header_names or card.oauth or args.get("query_params") or args.get("transport"):
                raise CardError("Headers and sign-in are for remote services only.")
            raw_args: object = args.get("args") or []
            items = cast(list[object], raw_args) if isinstance(raw_args, list) else None
            if items is None or len(items) > 50:
                raise CardError("args must be a short list of strings.")
            plan.args = [_plain(item, 2000) for item in items]
            if not all(item.strip() for item in plan.args):
                raise CardError("Arguments cannot be blank.")
            plan.transport = "stdio"
            card.command = [command, *plan.args]
            same = existing is not None and [existing.command, *existing.args] == card.command
        else:
            if env_keys:
                raise CardError("Use header_names for a remote service.")
            parts = urllib.parse.urlsplit(url)
            if parts.username is not None or parts.password is not None or parts.fragment:
                raise CardError(
                    "Give the address without a user name, sign-in details or a fragment."
                )
            raw_params: object = args.get("query_params", [])
            if not isinstance(raw_params, list) or len(cast(list[object], raw_params)) > 20:
                raise CardError("Give the public parameters as a list.")
            try:
                params = urllib.parse.parse_qsl(
                    parts.query, keep_blank_values=True, strict_parsing=True,
                    max_num_fields=20, errors="strict",
                )
            except ValueError:
                raise CardError("Invalid public URL parameters.") from None
            for item in cast(list[object], raw_params):
                key, sep, value = _plain(item, 500).partition("=")
                if not sep:
                    raise CardError("Give each public parameter as name=value.")
                params.append((key, value))
            if len(params) > 20:
                raise CardError("Too many URL parameters.")
            for key, value in params:
                if not _ENV_RE.fullmatch(key.replace("-", "_")) or re.search(
                    r"key|token|secret|passw|bearer|^auth|signature|credential|^sig$|^code$|cookie|session",
                    key, re.I,
                ):
                    raise CardError("Use public URL parameters only. Enter keys in the card.")
                _plain(value, 500)
            if params:
                url = parts._replace(query=urllib.parse.urlencode(params)).geturl()
                if len(url) > 2000:
                    raise CardError("The server address is too long.")
            ok, error = validate_url_target(url, policy=NetworkPolicy())
            if not ok:
                raise CardError(
                    "That address cannot be resolved."
                    if error.startswith("Cannot resolve")
                    else "That address is blocked. Local and private addresses are not allowed."
                )
            transport = args.get("transport") or (
                "sse" if parts.path.rstrip("/").endswith("/sse") else "streamableHttp"
            )
            if transport not in ("sse", "streamableHttp"):
                raise CardError("Select sse or streamableHttp.")
            card.transport = plan.transport = transport
            card.url = url
            same = existing is not None and not existing.command and existing.url == url
        # Saved keys follow only the exact command or address they were saved for.
        if same and existing is not None:
            plan.cwd = existing.cwd
            plan.kept_env = dict(existing.env)
            plan.kept_headers = dict(existing.headers)
        # Saving turns sign-in on for some known addresses, so the card has to say so.
        if url and not header_names and not plan.kept_headers and implied_oauth_url(url):
            card.oauth = True
        card.kept_keys = [*plan.kept_env, *plan.kept_headers]
        card.fields = [
            CardField(id=f"env:{key}", label=key, required=key not in plan.kept_env)
            for key in env_keys
        ] + [
            CardField(id=f"header:{key}", label=key, required=key not in plan.kept_headers)
            for key in header_names
        ]
        return card

    def _save(self, path: Path, card: PendingChange, plan: _Plan, values: dict[str, str]) -> MCPServerConfig | None:
        """Write through the Settings actions, under the config-file lock."""
        from kohaku.config.loader import load_config

        if self._home_key() != card.session_key:
            raise CardError("Home changed. Nothing was saved.")
        current = load_config(path, apply_network_policy=False).tools.mcp_servers.get(card.name)
        if (current.model_dump(mode="json") if current is not None else None) != plan.before:
            raise CardError("The server changed while the card was open. Nothing was saved.")

        def query(items: dict[str, str]) -> dict[str, list[str]]:
            return {key: [value] for key, value in items.items()}

        if card.action == "remove":
            mcp_presets_action("remove", query({"name": card.name}), config_path=path)
        elif card.catalog:
            entered = {key: value for key, value in values.items() if value.strip()}
            mcp_presets_action(
                "enable", query({**entered, "name": card.name}), config_path=path,
                reuse_existing_fields=plan.reuse_existing_fields,
            )
        else:
            env, headers = dict(plan.kept_env), dict(plan.kept_headers)
            for key, value in values.items():
                kind, _, key_name = key.partition(":")
                if value.strip():
                    (env if kind == "env" else headers)[key_name] = value
            old = plan.before or {}
            custom_mcp_action(
                "custom",
                query({
                    "name": card.name,
                    "transport": plan.transport,
                    "command": card.command[0] if card.command else "",
                    "args": json.dumps(plan.args),
                    "url": card.url,
                    "cwd": plan.cwd,
                    "env": json.dumps(env),
                    "headers": json.dumps(headers),
                    "auth": "oauth" if card.oauth else "",
                    "tool_timeout": str(old.get("tool_timeout") or ""),
                    "enabled_tools": json.dumps(old.get("enabled_tools", ["*"])),
                }),
                config_path=path,
            )

        return load_config(path, apply_network_policy=False).tools.mcp_servers.get(card.name)

    async def _ask(self, card: PendingChange) -> Reply:
        if card.action != "approve_call" and any(
            item.action != "approve_call" for item, _ in self._pending.values()
        ):
            raise CardError("Another MCP card is waiting for an answer.")
        future: asyncio.Future[Reply] = asyncio.get_running_loop().create_future()
        self._pending[card.request_id] = card, future
        try:
            await self._notify()
            reply = await future
        finally:
            self._pending.pop(card.request_id, None)
            await self._notify()
        return reply

    async def approve_call(self, server: str, tool: str, arguments: dict[str, Any]) -> bool:
        """Ask the owner once. Keep the arguments out of logs and chat history."""
        ctx = current_request_context()
        if not ctx or ctx.channel != "websocket" or not ctx.session_key or not ctx.persistent_session:
            return False
        cfg = self._provider.server_configs().get(server)
        if cfg is None:
            return False
        if cfg.access_mode == "ask_changes" and ctx.runtime is not None and self._config is not None:
            try:
                loaded = await asyncio.to_thread(self._config.load)
            except Exception as exc:
                logger.warning("Could not load permissions for MCP auto-review: {}", type(exc).__name__)
                loaded = None
            if loaded is not None and loaded.tools.permissions.sandbox_auto_review:
                wrapper = self._provider.tool_for(server, tool)
                call = ToolCallRequest(
                    id=f"mcp:{server}:{tool}",
                    name=wrapper.name if wrapper is not None else f"mcp_{server}_{tool}",
                    arguments=dict(arguments),
                )
                review = await review_mcp_tool_call(
                    runtime=ctx.runtime,
                    permissions=loaded.tools.permissions,
                    workspace=ctx.workspace or loaded.workspace_path,
                    server_name=server,
                    original_tool_name=tool,
                    tool_description=wrapper.description if wrapper is not None else "",
                    call=call,
                    user_prompt=ctx.original_user_text or "",
                    read_only_hint=wrapper.mcp_metadata.read_only_hint if wrapper is not None else None,
                    destructive_hint=wrapper.mcp_metadata.destructive_hint if wrapper is not None else None,
                )
                if review.decision == "approve":
                    logger.info(
                        "MCP auto-review approved server={!r} tool={!r} session={!r} reason={!r}",
                        server, tool, ctx.session_key, review.reason,
                    )
                    return True
                logger.info(
                    "MCP auto-review deferred server={!r} tool={!r} stage={} session={!r} reason={!r}",
                    server, tool, review.stage, ctx.session_key, review.reason,
                )
        target = urllib.parse.urlsplit(cfg.url).hostname if cfg.url else cfg.command
        details = json.dumps(arguments, ensure_ascii=True, indent=2, allow_nan=False)
        if len(details) > 32000 or len(self._pending) >= 12:
            return False
        card = PendingChange(
            request_id=uuid4().hex, session_key=ctx.session_key, action="approve_call",
            name=server, tool=tool, arguments=details, url=target or "",
            catalog=False, replaces=False,
        )
        decision = "cancelled"
        try:
            reply = await asyncio.wait_for(self._ask(card), timeout=180)
            decision = "approved" if reply.approve else "denied"
            return reply.approve
        except asyncio.TimeoutError:
            decision = "expired"
            return False
        finally:
            logger.info("MCP owner decision={} request={} server={!r} tool={!r} session={!r}",
                        decision, card.request_id, server, tool, ctx.session_key)

    async def sign_in(self, name: str, session_key: str) -> dict[str, Any]:
        if self._home_key() != session_key:
            raise CardError("Only Home can request sign-in.")
        cfg = self._provider.server_configs().get(name)
        if not cfg or not cfg.url or (
            cfg.auth != "oauth" and self._provider.failure_reasons().get(name) != "sign_in_needed"
        ):
            raise CardError("This server does not require browser sign-in.")
        if self._provider.runtime_status().get(name) != "connected":
            reply = await self._ask(PendingChange(
                request_id=uuid4().hex, session_key=session_key, action="sign_in",
                name=name, catalog=False, replaces=False, oauth=True,
                url=urllib.parse.urlsplit(cfg.url).hostname or "",
            ))
            if not reply.approve:
                return {"name": name, "state": "cancelled"}
        if self._provider.runtime_status().get(name) == "connected":
            return {"name": name, "state": "connected", "tools": self._provider.server_tool_names(name)}
        return {"name": name, "reason": self._provider.failure_reasons().get(name, "unknown")}

    async def propose(
        self, action: ChangeAction, session_key: str, args: dict[str, Any]
    ) -> dict[str, Any]:
        """Show a card, wait for the owner, then apply exactly what it showed."""
        if self._home_key() != session_key:
            raise CardError("Only the current Home session can request an MCP change.")
        card, plan = self._plan(action, session_key, args)
        reply = await self._ask(card)
        if not reply.approve:
            return {"name": card.name, "saved": False, "declined": True}
        config_store = self._config
        if config_store is None:
            raise CardError("MCP configuration is unavailable.")
        try:
            saved = await asyncio.to_thread(
                config_store.run_serialized,
                lambda path: self._save(path, card, plan, reply.values),
            )
        except CardError:
            raise
        except Exception as exc:
            # The message or traceback may quote a key, so log the type only.
            logger.error("Saving an MCP server failed: {}", type(exc).__name__)
            raise CardError("The server could not be saved. Check it in Settings.") from None
        try:
            from kohaku.config.loader import resolve_config_env_vars
            from kohaku.config.schema import Config

            if saved is not None:
                snapshot = Config()
                snapshot.tools.mcp_servers = {card.name: saved}
                saved = resolve_config_env_vars(snapshot).tools.mcp_servers[card.name]
            reason = await self._provider.apply_server(card.name, saved)
        except Exception as exc:
            logger.error("Applying a saved MCP server failed: {}", type(exc).__name__)
            reason = "unknown"
        return {"name": card.name, "saved": True, "reason": reason}
