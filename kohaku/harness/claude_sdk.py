"""Adapt the Claude Agent SDK to Kohaku's external harness contract."""

from __future__ import annotations

import asyncio
import base64
import contextvars
import json
import os
import shutil
import signal
import sys
import time
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import suppress
from dataclasses import dataclass, field
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType
from typing import Any, cast

from loguru import logger

from kohaku.agent.permission_rules import (
    extract_saveable_sandbox_command,
    sandbox_exec_risk_reason,
)
from kohaku.agent.tools.sandbox import managed_bwrap_available
from kohaku.harness.backend import (
    HOME_DISPATCH_GUIDANCE,
    BridgeFactory,
    ExternalBridgedTool,
    ExternalEvent,
    ExternalReasoning,
    ExternalSessionStarted,
    ExternalSteerAvailable,
    ExternalText,
    ExternalToolBatchReady,
    ExternalToolCall,
    ExternalToolIntent,
    ExternalToolResult,
    ExternalTurnFinished,
    ExternalTurnRequest,
    HarnessCapabilityError,
    LoopbackBridgeHandle,
    RequestApproval,
    format_runtime_context_blocks,
)
from kohaku.harness.policy import ExternalPathPolicy, build_private_roots
from kohaku.harness.registry import (
    CLAUDE_SDK_SPEC,
)
from kohaku.harness.registry import (
    KOHAKU_MCP_SERVER_NAME as KOHAKU_MCP_SERVER_NAME,
)
from kohaku.harness.registry import (
    KOHAKU_MCP_TOOL_PREFIX as KOHAKU_MCP_TOOL_PREFIX,
)
from kohaku.harness.registry import (
    child_harness_parameter as _registry_child_harness_parameter,
)
from kohaku.harness.registry import (
    harness_capabilities as _registry_harness_capabilities,
)
from kohaku.llm_usage import LLMCallRecord, record_llm_call
from kohaku.providers.base import LLMUsage
from kohaku.utils.file_edit_events import (
    FileEditTracker,
    build_file_edit_end_event,
    display_file_edit_path,
    read_file_snapshot,
)
from kohaku.utils.helpers import detect_image_mime

_READ_TOOLS = ("Read", "Glob", "Grep")
_EDIT_TOOLS = {"Write": "write_file", "Edit": "edit_file", "NotebookEdit": "edit_file"}
_SAFE_ENV = {
    "HOME", "USER", "LOGNAME", "PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ",
    "USERPROFILE", "APPDATA", "LOCALAPPDATA", "SYSTEMROOT", "WINDIR",
    "PATHEXT", "COMSPEC", "TEMP", "TMP", "TMPDIR",
}
_NATIVE_AUTH_EXTRA_ENV = {
    "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_RUNTIME_DIR",
    "DBUS_SESSION_BUS_ADDRESS", "GNOME_KEYRING_CONTROL",
}


def _normalize_mcp_input_schema(schema: dict[str, object]) -> dict[str, object]:
    normalized: dict[str, object] = dict(schema)
    if not isinstance(normalized.get("type"), str):
        normalized["type"] = "object"
    if not isinstance(normalized.get("properties"), dict):
        normalized["properties"] = {}
    return normalized


def _bridged_tools_guidance(tool_names: tuple[str, ...]) -> str:
    joined = ", ".join(tool_names)
    lines = [
        "## Kohaku Tools",
        f"You also have Kohaku capabilities exposed as MCP tools (`{KOHAKU_MCP_TOOL_PREFIX}*`): {joined}.",
    ]
    if "manage_chats" in tool_names:
        lines.append(HOME_DISPATCH_GUIDANCE)
    if "agent_browser" in tool_names:
        lines.append(
            "For interactive websites, logged-in pages, JS-rendered feeds, or inspecting the user's open browser, "
            f"prefer `{KOHAKU_MCP_TOOL_PREFIX}agent_browser` instead of scraping with curl in Bash."
        )
    if "web_search" in tool_names or "web_fetch" in tool_names:
        lines.append(
            "Use the bridged `web_search` / `web_fetch` tools for web lookups rather than bypassing the sandbox with curl."
        )
    return "\n".join(lines)


def _object(value: object) -> dict[str, object]:
    if isinstance(value, dict):
        data = cast(dict[object, object], value)
        if all(isinstance(key, str) for key in data):
            return cast(dict[str, object], data)
    return {}


def _string(value: object) -> str:
    return value if isinstance(value, str) else ""


def claude_sdk_available() -> bool:
    """Check whether the optional SDK is installed without loading it."""
    return find_spec("claude_agent_sdk") is not None


def harness_capabilities() -> dict[str, dict[str, bool | str]]:
    return _registry_harness_capabilities()


def child_harness_parameter() -> dict[str, object]:
    return _registry_child_harness_parameter()


def _as_non_neg_int(value: object) -> int:
    return value if type(value) is int and value >= 0 else 0


def _strip_provider_prefix(model: str) -> str:
    cleaned = model.strip()
    for prefix in ("claude_code/", "claude_subscription/", "anthropic/"):
        if cleaned.startswith(prefix):
            return cleaned[len(prefix) :]
    return cleaned


def _record_native_auth_usage(
    request: ExternalTurnRequest,
    message: object,
    *,
    started_at_ms: int,
    duration_ms: int,
    model: str,
    finish_reason: str,
) -> None:
    raw_usage = _object(getattr(message, "usage", None))
    input_tokens = _as_non_neg_int(raw_usage.get("input_tokens"))
    output_tokens = _as_non_neg_int(raw_usage.get("output_tokens"))
    cache_read = _as_non_neg_int(raw_usage.get("cache_read_input_tokens"))
    cache_write = _as_non_neg_int(raw_usage.get("cache_creation_input_tokens"))
    if not raw_usage:
        model_usage = _object(getattr(message, "model_usage", None))
        for raw_entry in model_usage.values():
            entry = _object(raw_entry)
            input_tokens += _as_non_neg_int(entry.get("inputTokens") or entry.get("input_tokens"))
            output_tokens += _as_non_neg_int(entry.get("outputTokens") or entry.get("output_tokens"))
            cache_read += _as_non_neg_int(
                entry.get("cacheReadInputTokens") or entry.get("cache_read_input_tokens")
            )
            cache_write += _as_non_neg_int(
                entry.get("cacheCreationInputTokens") or entry.get("cache_creation_input_tokens")
            )
    logical_input = input_tokens + cache_read + cache_write
    if logical_input == 0 and output_tokens == 0:
        return
    usage = LLMUsage.reported(
        input_tokens=logical_input,
        output_tokens=output_tokens,
        total_tokens=logical_input + output_tokens,
        cache_read_tokens=cache_read or None,
        cache_write_tokens=cache_write or None,
    )
    record_llm_call(
        LLMCallRecord(
            started_at_ms=started_at_ms,
            duration_ms=max(0, duration_ms),
            provider=request.runtime.provider.provider_name or "claude_code",
            model=model,
            source=request.usage_source or "user",
            stream=True,
            finish_reason=finish_reason,
            usage=usage,
        )
    )


async def _single_multimodal_prompt(
    content_blocks: list[dict[str, object]],
) -> AsyncIterator[dict[str, Any]]:
    yield {
        "type": "user",
        "message": {"role": "user", "content": content_blocks},
        "parent_tool_use_id": None,
    }


def _load_sdk() -> ModuleType:
    try:
        return import_module("claude_agent_sdk")
    except ImportError as exc:
        raise HarnessCapabilityError(
            "Claude Code requires the Claude Agent SDK. Reinstall Kohaku or install claude-agent-sdk."
        ) from exc


class ClaudeSDKBackend:
    """Start Claude Code with either the loopback bridge or isolated native auth."""

    def __init__(
        self,
        bridge_factory: BridgeFactory,
        *,
        state_dir: Path,
        native_auth_dir: Path | None = None,
    ) -> None:
        self._bridge_factory = bridge_factory
        self._state_dir = state_dir.resolve()
        self._native_auth_dir = (
            native_auth_dir.resolve()
            if native_auth_dir is not None
            else (self._state_dir.parent / ".claude-native-auth").resolve()
        )

    async def start(
        self, request: ExternalTurnRequest, *, resume: str | None, fork_session: bool,
    ) -> _ClaudeProcess:
        sdk = _load_sdk()
        sandboxed = request.policy.sandboxed
        allowed = CLAUDE_SDK_SPEC.normalize_allowed_tools(request.policy.allowed_tools)
        if sandboxed and request.policy.write_scope != () and (allowed is None or "Bash" in allowed):
            if sys.platform.startswith("linux"):
                if not await asyncio.to_thread(managed_bwrap_available) or shutil.which("socat") is None:
                    raise HarnessCapabilityError(
                        "Claude Code Sandbox requires a working bubblewrap and socat. Install or enable them."
                    )
            elif sys.platform != "darwin":
                raise HarnessCapabilityError("Claude Code Sandbox requires Linux or macOS.")
        use_native_auth = request.model_transport == "harness_native_auth"
        active_state_dir = self._native_auth_dir if use_native_auth else self._state_dir
        active_state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        bridge: LoopbackBridgeHandle | None = (
            None
            if use_native_auth
            else await self._bridge_factory(request.runtime, request.usage_source)
        )
        process: _ClaudeProcess | None = None
        try:
            process = _ClaudeProcess(
                sdk, bridge, request, active_state_dir, resume, fork_session,
                native_auth=use_native_auth,
                other_state_dir=self._state_dir if use_native_auth else self._native_auth_dir,
            )
            await process.connect()
        except BaseException:
            if process is None:
                if bridge is not None:
                    try:
                        await bridge.close()
                    except BaseException as cleanup_error:
                        logger.warning(
                            "Claude SDK bridge cleanup failed after connect stopped: {}",
                            type(cleanup_error).__name__,
                        )
            else:
                await process.close()
            raise
        return process


@dataclass(slots=True)
class _SDKTurn:
    request: ExternalTurnRequest
    approve: RequestApproval
    trackers: dict[str, FileEditTracker] = field(default_factory=dict)
    edits: dict[str, dict[str, object]] = field(default_factory=dict)
    denied: set[str] = field(default_factory=set)
    accepting_steer: bool = True


@dataclass(slots=True)
class _SDKCommand:
    request: ExternalTurnRequest
    approve: RequestApproval
    events: asyncio.Queue[object]


@dataclass(frozen=True, slots=True)
class _SDKFailure:
    error: BaseException


_SDK_END = object()


class _ClaudeProcess:
    def __init__(
        self,
        sdk: ModuleType,
        bridge: LoopbackBridgeHandle | None,
        request: ExternalTurnRequest,
        state_dir: Path,
        resume: str | None,
        fork_session: bool,
        *,
        native_auth: bool = False,
        other_state_dir: Path | None = None,
    ) -> None:
        self._sdk = sdk
        self._fork_parent_id = resume if fork_session else None
        self._bridge = bridge
        self._native_auth = native_auth
        self._active: _SDKTurn | None = None
        self._workspace = request.workspace.resolve()
        scope = request.policy.write_scope
        extra_private: tuple[Path, ...] = (
            (*request.private_roots, other_state_dir)
            if other_state_dir is not None
            else request.private_roots
        )
        private = build_private_roots(state_dir, extra_private)
        bridged: tuple[ExternalBridgedTool, ...] = (
            request.bridged_tools
            if request.policy.allow_bridged_tools
            and request.bridged_tools
            and request.execute_bridged_tool is not None
            else ()
        )
        bridged_mcp_names = frozenset(f"{KOHAKU_MCP_TOOL_PREFIX}{tool.name}" for tool in bridged)
        normalized_allowed = CLAUDE_SDK_SPEC.normalize_allowed_tools(request.policy.allowed_tools)
        if normalized_allowed is not None:
            bridged_mcp_names = frozenset(
                name for name in bridged_mcp_names
                if name in normalized_allowed
                or name.removeprefix(KOHAKU_MCP_TOOL_PREFIX) in normalized_allowed
            )
            bridged = tuple(
                tool for tool in bridged
                if f"{KOHAKU_MCP_TOOL_PREFIX}{tool.name}" in bridged_mcp_names
            )
        extra_dirs: list[str] = []
        extra_dir_paths: list[Path] = []
        if request.policy.sandboxed and scope is None:
            for root in request.policy.sandbox_command_dirs:
                if root.is_relative_to(self._workspace):
                    continue
                if not root.is_dir() or root.resolve(strict=True) != root:
                    raise HarnessCapabilityError("The approved folder changed before launch.")
                extra_dirs.append(str(root))
                extra_dir_paths.append(root)
        self._policy = ExternalPathPolicy(
            spec=CLAUDE_SDK_SPEC,
            workspace=self._workspace,
            private_roots=private,
            write_scope=(
                None if scope is None else tuple(
                    root if root.is_absolute() else (self._workspace / root).resolve()
                    for root in scope
                )
            ),
            sandboxed=request.policy.sandboxed,
            sandbox_excluded_commands=(
                request.policy.sandbox_excluded_commands if scope is None else ()
            ),
            exact_write_paths=request.policy.exact_write_paths,
            allowed_tools=normalized_allowed,
            bridged_tools=bridged_mcp_names,
            allow_bridged_tools=request.policy.allow_bridged_tools,
            extra_read_dirs=tuple(extra_dir_paths),
        )
        tools: list[str] = list(_READ_TOOLS)
        if scope != ():
            tools.extend((*_EDIT_TOOLS, "Bash"))
        if self._policy.allowed_tools is not None:
            tools = [name for name in tools if name in self._policy.allowed_tools]
        allowed_env_keys = _SAFE_ENV | _NATIVE_AUTH_EXTRA_ENV if native_auth else _SAFE_ENV
        env = {
            key: value for key, value in os.environ.items()
            if key.upper() in allowed_env_keys
            or (native_auth and (key.startswith("XDG_") or key.startswith("LC_")))
        }
        env.update({
            "CLAUDE_CONFIG_DIR": str(state_dir),
            "CLAUDE_CODE_ENTRYPOINT": "sdk-py",
            "CLAUDE_CODE_SDK_READS_SESSION_STATE": "1",
            "DISABLE_TELEMETRY": "1",
            "DISABLE_ERROR_REPORTING": "1",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        })
        effective_model = (
            _strip_provider_prefix(request.runtime.model)
            if native_auth
            else request.runtime.model
        )
        if bridge is not None:
            env.update({
                "ANTHROPIC_BASE_URL": bridge.base_url,
                "ANTHROPIC_AUTH_TOKEN": bridge.auth_token,
                "ANTHROPIC_API_KEY": bridge.auth_token,
                "ANTHROPIC_MODEL": effective_model,
                "ANTHROPIC_SMALL_FAST_MODEL": effective_model,
            })
        network: dict[str, Any] = {
            "allowLocalBinding": request.policy.sandbox_allow_local_binding,
            "allowUnixSockets": list(request.policy.sandbox_allow_unix_sockets) if scope is None else [],
        }
        if request.policy.sandbox_allowed_domains:
            network["allowedDomains"] = list(request.policy.sandbox_allowed_domains)
        sandbox = {
            "enabled": self._policy.sandboxed and "Bash" in tools,
            "autoAllowBashIfSandboxed": True,
            "allowUnsandboxedCommands": scope is None,
            "network": network,
            "filesystem": {
                "denyRead": [str(root) for root in private],
                "denyWrite": [str(root) for root in private],
            },
        }
        mcp_servers: dict[str, Any] = {}
        system_prompt: dict[str, Any] = {"type": "preset", "preset": "claude_code"}
        if bridged and hasattr(sdk, "create_sdk_mcp_server") and hasattr(sdk, "SdkMcpTool"):
            sdk_tools = [
                sdk.SdkMcpTool(
                    name=tool.name,
                    description=tool.description,
                    input_schema=_normalize_mcp_input_schema(tool.parameters),
                    handler=self._make_bridged_handler(tool.name),
                )
                for tool in bridged
            ]
            mcp_servers[KOHAKU_MCP_SERVER_NAME] = sdk.create_sdk_mcp_server(
                KOHAKU_MCP_SERVER_NAME, tools=sdk_tools,
            )
            system_prompt["append"] = _bridged_tools_guidance(tuple(tool.name for tool in bridged))
        # The CLI's exclusion matcher has different semantics from Stage 1B.
        # Apply saved exclusions in PreToolUse after the complete command matches.
        option_kwargs: dict[str, Any] = {
            "cwd": self._workspace, "model": effective_model, "env": env, "resume": resume,
            "max_turns": request.max_turns,
            "fork_session": fork_session, "setting_sources": [], "strict_mcp_config": True,
            "include_partial_messages": True, "tools": tools, "verbatim_prompts": True,
            "system_prompt": system_prompt,
            "settings": json.dumps({"sandbox": sandbox}),
            "can_use_tool": self._can_use_tool,
            "hooks": {
                "PreToolUse": [sdk.HookMatcher(matcher=None, hooks=[self._pre_tool], on_failure="block")],
                "PostToolUse": [sdk.HookMatcher(matcher=None, hooks=[self._post_tool])],
            },
        }
        if extra_dirs:
            option_kwargs["add_dirs"] = extra_dirs
        if mcp_servers:
            option_kwargs["mcp_servers"] = mcp_servers
        self._effective_model = effective_model
        options: Any = sdk.ClaudeAgentOptions(**option_kwargs)
        self._transport = _RestrictedTransport(options, env, self._workspace)
        self._client: Any = sdk.ClaudeSDKClient(options=options, transport=self._transport)
        self._owner_task: asyncio.Task[None] | None = None
        self._owner_ready: asyncio.Future[None] | None = None
        self._commands: asyncio.Queue[_SDKCommand] = asyncio.Queue()
        self._turn_events: asyncio.Queue[object] | None = None
        self._running = False
        self._closing = False

    async def connect(self) -> None:
        if self._owner_task is not None:
            raise RuntimeError("The Claude Code process is already connected.")
        self._owner_ready = asyncio.get_running_loop().create_future()
        self._owner_task = asyncio.create_task(
            self._own_sdk_lifecycle(), context=contextvars.Context(),
        )
        try:
            await asyncio.shield(self._owner_ready)
        except BaseException:
            await self.close()
            raise

    async def close(self) -> None:
        self._closing = True
        owner = self._owner_task
        if owner is not None and not owner.done():
            owner.cancel()
        if owner is not None:
            try:
                await asyncio.shield(owner)
            except asyncio.CancelledError:
                if not owner.cancelled():
                    raise
            except BaseException as cleanup_error:
                logger.warning(
                    "Claude SDK lifecycle owner stopped with an error: {}",
                    type(cleanup_error).__name__,
                )

    async def _own_sdk_lifecycle(self) -> None:
        ready = self._owner_ready
        active_events: asyncio.Queue[object] | None = None
        command: _SDKCommand | None = None
        try:
            await self._client.connect()
            if ready is not None and not ready.done():
                ready.set_result(None)
            while not self._closing:
                command = await self._commands.get()
                active_events = command.events
                try:
                    async for event in self._run_turn(command.request, command.approve):
                        await command.events.put(event)
                except asyncio.CancelledError:
                    raise
                except BaseException as exc:
                    await command.events.put(_SDKFailure(exc))
                finally:
                    await command.events.put(_SDK_END)
                    active_events = None
                    command = None
        except BaseException as exc:
            if ready is not None and not ready.done():
                ready.set_exception(exc)
            elif active_events is not None:
                await active_events.put(_SDKFailure(exc))
                await active_events.put(_SDK_END)
        finally:
            try:
                await self._client.disconnect()
            except BaseException as cleanup_error:
                logger.warning(
                    "Claude SDK disconnect failed during lifecycle cleanup: {}",
                    type(cleanup_error).__name__,
                )
            try:
                await self._transport.close()
            except BaseException as cleanup_error:
                logger.warning(
                    "Claude SDK transport failed during lifecycle cleanup: {}",
                    type(cleanup_error).__name__,
                )
            if self._bridge is not None:
                try:
                    await self._bridge.close()
                except BaseException as cleanup_error:
                    logger.warning(
                        "Claude SDK bridge failed during lifecycle cleanup: {}",
                        type(cleanup_error).__name__,
                    )

    async def _pre_tool(
        self, hook_input: object, _tool_use_id: object, _context: object,
    ) -> dict[str, object]:
        input_data = _object(hook_input)
        name = _string(input_data.get("tool_name"))
        call_id = _string(input_data.get("tool_use_id"))
        active = self._active
        if not call_id or active is None or not active.request.is_authorized():
            decision, reason, arguments = "deny", "The turn has no current permission to run.", {}
        else:
            decision, reason, arguments = self._policy.check_tool(name, _object(input_data.get("tool_input")))
            authorize = active.request.authorize_tool
            if decision != "deny" and authorize is not None and not authorize(name, arguments):
                decision, reason = "deny", "The child tool no longer has access."
            if decision == "deny":
                active.denied.add(call_id)
            if decision == "allow" and name in _EDIT_TOOLS:
                key = "notebook_path" if name == "NotebookEdit" else "file_path"
                target = Path(_string(arguments.get(key)))
                active.trackers[call_id] = FileEditTracker(
                    call_id, _EDIT_TOOLS[name], target,
                    display_file_edit_path(target, self._workspace), read_file_snapshot(target),
                )
        output: dict[str, object] = {
            "hookEventName": "PreToolUse", "permissionDecision": decision,
        }
        if reason:
            output["permissionDecisionReason"] = reason
        if decision == "allow":
            output["updatedInput"] = arguments
        return {"hookSpecificOutput": output}

    async def _post_tool(
        self, hook_input: object, _tool_use_id: object, _context: object,
    ) -> dict[str, object]:
        call_id = _string(_object(hook_input).get("tool_use_id"))
        if self._active is not None and (tracker := self._active.trackers.pop(call_id, None)):
            if self._policy.resolve_path(str(tracker.path), allow_extra_dirs=True) == tracker.path:
                after = read_file_snapshot(tracker.path)
                if after.exists != tracker.before.exists or (
                    after.countable and tracker.before.countable and after.text != tracker.before.text
                ):
                    self._active.edits[call_id] = build_file_edit_end_event(tracker)
        return {}

    async def _can_use_tool(self, name: str, raw: object, context: object) -> object:
        active = self._active
        call_id = _string(getattr(context, "tool_use_id", None))
        if not call_id or active is None or not active.request.is_authorized():
            return self._sdk.PermissionResultDeny(message="The turn has no current permission to run.")
        arguments = _object(raw)
        decision, reason, args = self._policy.check_tool(name, arguments)
        authorize = active.request.authorize_tool
        if decision != "deny" and authorize is not None and not authorize(name, args):
            decision, reason = "deny", "The child tool no longer has access."
        if decision == "ask":
            allow_save = (
                self._policy.sandboxed and self._policy.write_scope is None
                and arguments.get("dangerouslyDisableSandbox") is True
                and sandbox_exec_risk_reason(_string(arguments.get("command"))) is None
            )
            action = await active.approve(ExternalToolCall(call_id, name, arguments), reason, allow_save)
            if action != "deny":
                decision = "allow"
            if action == "approve_and_save" and allow_save:
                saved = extract_saveable_sandbox_command(_string(arguments.get("command")))
                if saved and saved not in self._policy.sandbox_excluded_commands:
                    self._policy.sandbox_excluded_commands += (saved,)
        if (
            decision == "allow" and self._active is active and active.request.is_authorized()
            and (authorize is None or authorize(name, args))
        ):
            return self._sdk.PermissionResultAllow(updated_input=args)
        active.denied.add(call_id)
        return self._sdk.PermissionResultDeny(message=reason or "The tool request was denied.")

    async def run(
        self, request: ExternalTurnRequest, approve: RequestApproval,
    ) -> AsyncGenerator[ExternalEvent, None]:
        if self._closing or self._owner_task is None or self._owner_task.done():
            raise RuntimeError("The Claude Code process is closed.")
        if self._running:
            raise RuntimeError("The Claude Code process already has an active turn.")
        self._running = True
        events: asyncio.Queue[object] = asyncio.Queue()
        self._turn_events = events
        await self._commands.put(_SDKCommand(request, approve, events))
        try:
            while True:
                event = await events.get()
                if event is _SDK_END:
                    return
                if isinstance(event, _SDKFailure):
                    raise event.error
                yield cast(ExternalEvent, event)
        finally:
            self._running = False
            self._turn_events = None

    def _make_bridged_handler(self, tool_name: str) -> Any:
        async def _handler(arguments: dict[str, Any]) -> dict[str, Any]:
            active = self._active
            if self._closing or active is None or not active.request.is_authorized():
                return {
                    "content": [{"type": "text", "text": "The turn has no current permission to run."}],
                    "is_error": True,
                }
            executor = active.request.execute_bridged_tool
            if executor is None:
                return {
                    "content": [{"type": "text", "text": f"Bridged tool '{tool_name}' is unavailable."}],
                    "is_error": True,
                }
            args = _object(arguments)
            authorize = active.request.authorize_tool
            if authorize is not None and not authorize(f"{KOHAKU_MCP_TOOL_PREFIX}{tool_name}", args):
                return {
                    "content": [{"type": "text", "text": "The tool no longer has access."}],
                    "is_error": True,
                }
            return await executor(tool_name, args)

        return _handler

    def notify_steer(self) -> None:
        events = self._turn_events
        if events is not None:
            events.put_nowait(ExternalSteerAvailable())

    async def send_steer(self, prompt: str) -> bool:
        """Submit input on the same SDK stream into the currently active turn.

        Claude Code CLI folds mid-turn streaming user messages into the active
        turn (as a queued_command attachment) and emits a single ResultMessage
        when the turn finishes, so this must not expect a second ResultMessage.
        """
        active = self._active
        if self._closing or active is None or not active.accepting_steer:
            return False
        if not active.request.is_authorized():
            return False
        await self._client.query(prompt)
        return True

    async def _run_turn(
        self, request: ExternalTurnRequest, approve: RequestApproval,
    ) -> AsyncGenerator[ExternalEvent, None]:
        if self._active is not None:
            raise RuntimeError("The Claude Code process already has an active turn.")
        # A saved exclusion is live for this turn. The next admission supplies
        # the current exclusions, including any that the owner has removed.
        self._policy.sandbox_excluded_commands = (
            request.policy.sandbox_excluded_commands if self._policy.write_scope is None else ()
        )
        active = _SDKTurn(request, approve)
        self._active = active
        sdk = self._sdk
        partial: dict[str, deque[list[str]]] = {"text": deque(), "thinking": deque()}
        current_blocks: dict[int, tuple[str, list[str]]] = {}
        session_id = None
        started_ms = int(time.time() * 1000)
        start_mono = time.monotonic()
        try:
            runtime_preamble = format_runtime_context_blocks(request.runtime_context)
            turn_prompt = (
                f"{runtime_preamble}\n\n{request.prompt}"
                if runtime_preamble
                else request.prompt
            )
            if request.image_paths:
                content_blocks: list[dict[str, object]] = [{"type": "text", "text": turn_prompt}]
                for path in request.image_paths:
                    try:
                        raw_bytes = await asyncio.to_thread(Path(path).read_bytes)
                    except OSError:
                        yield ExternalTurnFinished(error="Kohaku cannot read the attached image.")
                        return
                    mime = detect_image_mime(raw_bytes)
                    if mime is None:
                        yield ExternalTurnFinished(error="Kohaku cannot identify the attached image format.")
                        return
                    content_blocks.append({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": mime,
                            "data": base64.b64encode(raw_bytes).decode("ascii"),
                        },
                    })
                await self._client.query(_single_multimodal_prompt(content_blocks))
            else:
                await self._client.query(turn_prompt)
            async for message in self._client.receive_response():
                if getattr(message, "parent_tool_use_id", None) is not None:
                    continue
                observed_id = _string(getattr(message, "session_id", None))
                if isinstance(message, sdk.SystemMessage) and message.subtype == "init":
                    observed_id = _string(_object(message.data).get("session_id"))
                if observed_id and observed_id != session_id:
                    if observed_id == self._fork_parent_id:
                        yield ExternalTurnFinished(error="Claude Code did not create a distinct fork.")
                        return
                    session_id = observed_id
                    yield ExternalSessionStarted(observed_id)
                if isinstance(message, sdk.StreamEvent):
                    raw = _object(message.event)
                    index = raw.get("index")
                    if not isinstance(index, int):
                        continue
                    if raw.get("type") == "content_block_start":
                        kind = _string(_object(raw.get("content_block")).get("type"))
                        if kind in partial:
                            parts: list[str] = []
                            current_blocks[index] = kind, parts
                            partial[kind].append(parts)
                    elif index in current_blocks:
                        kind, parts = current_blocks[index]
                        if raw.get("type") == "content_block_delta":
                            delta = _string(_object(raw.get("delta")).get(kind))
                            if delta:
                                parts.append(delta)
                                if kind == "text":
                                    yield ExternalText(delta)
                                else:
                                    yield ExternalReasoning(delta)
                        elif raw.get("type") == "content_block_stop":
                            del current_blocks[index]
                            if kind == "thinking" and parts:
                                yield ExternalReasoning(None)
                elif isinstance(message, sdk.AssistantMessage):
                    emitted_tool_intent = False
                    for block in message.content:
                        if isinstance(block, sdk.TextBlock):
                            text = _remaining(_string(block.text), partial["text"])
                            if text:
                                yield ExternalText(text)
                        elif isinstance(block, sdk.ThinkingBlock):
                            thinking = _remaining(_string(block.thinking), partial["thinking"])
                            if thinking:
                                yield ExternalReasoning(thinking)
                                yield ExternalReasoning(None)
                        elif isinstance(block, sdk.ToolUseBlock):
                            emitted_tool_intent = True
                            yield ExternalToolIntent(ExternalToolCall(
                                _string(block.id), _string(block.name), _object(block.input),
                            ))
                    if emitted_tool_intent:
                        yield ExternalToolBatchReady()
                elif isinstance(message, sdk.UserMessage):
                    content: object = message.content
                    if isinstance(content, list):
                        for block in cast(list[object], content):
                            if isinstance(block, sdk.ToolResultBlock):
                                call_id = _string(getattr(block, "tool_use_id", None))
                                yield ExternalToolResult(
                                    call_id, getattr(block, "content", None),
                                    bool(getattr(block, "is_error", False)),
                                    call_id not in active.denied, active.edits.pop(call_id, None),
                                )
                elif isinstance(message, sdk.ResultMessage):
                    active.accepting_steer = False
                    subtype = _string(getattr(message, "subtype", None))
                    exhausted = subtype == "error_max_turns"
                    if self._bridge is None:
                        _record_native_auth_usage(
                            request,
                            message,
                            started_at_ms=started_ms,
                            duration_ms=int((time.monotonic() - start_mono) * 1000),
                            model=self._effective_model,
                            finish_reason=subtype or "end_turn",
                        )
                    yield ExternalTurnFinished(
                        error=_result_error(message, subtype) if message.is_error or exhausted else None,
                        cancelled=message.terminal_reason in {"aborted_streaming", "aborted_tools"},
                        final_text=_string(message.result) or None,
                        exhausted=exhausted,
                    )
                    return
        finally:
            self._active = None


def _result_error(message: object, subtype: str) -> str:
    """Name why Claude Code ended a turn so callers can distinguish budget from failure."""
    if subtype == "error_max_turns":
        turns = getattr(message, "num_turns", None)
        used = f" after {turns} turns" if isinstance(turns, int) else ""
        return f"Claude Code reached its turn budget{used} (error_max_turns)."
    details = [
        detail.strip() for detail in (getattr(message, "errors", None) or ())
        if isinstance(detail, str) and detail.strip()
    ]
    status = getattr(message, "api_error_status", None)
    if isinstance(status, int):
        details.append(f"API status {status}")
    label = subtype or "unknown"
    suffix = f": {'; '.join(details)[:500]}" if details else ""
    return f"Claude Code reported a turn error ({label}){suffix}."


def _remaining(full: str, partial: deque[list[str]]) -> str:
    streamed = "".join(partial.popleft()) if partial else ""
    return full[len(streamed):] if full.startswith(streamed) else full


class _RestrictedTransport:
    """Use SDK framing and CLI arguments with an explicitly owned subprocess."""

    def __init__(self, options: Any, env: dict[str, str], cwd: Path) -> None:
        self._options = options
        self._env = env
        self._cwd = cwd
        self._process: asyncio.subprocess.Process | None = None

    async def connect(self) -> None:
        # SDK 0.2.188 merges all of os.environ in its transport. Reuse its CLI
        # argument builder, but start the process with only the admitted env.
        sdk_transport = import_module("claude_agent_sdk._internal.transport.subprocess_cli")
        options = import_module("claude_agent_sdk.types")._configure_can_use_tool(self._options)
        builder: Any = sdk_transport.SubprocessCLITransport(prompt="", options=options)
        cli: str = await asyncio.to_thread(builder._find_cli)
        builder._reject_windows_batch_cli(cli)
        builder._cli_path = cli
        command: list[str] = builder._build_command()
        self._process = await asyncio.create_subprocess_exec(
            *command, cwd=self._cwd, env=self._env,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL, limit=1024 * 1024 * 16,
            start_new_session=os.name == "posix",
        )

    def is_ready(self) -> bool:
        return self._process is not None and self._process.returncode is None

    async def write(self, data: str) -> None:
        process = self._process
        if process is None or process.stdin is None:
            raise RuntimeError("The Claude Code process is closed.")
        process.stdin.write(data.encode())
        await process.stdin.drain()

    async def read_messages(self) -> AsyncIterator[dict[str, object]]:
        process = self._process
        assert process is not None and process.stdout is not None
        async for line in process.stdout:
            stripped = line.strip()
            if not stripped:
                continue
            message = _object(json.loads(stripped))
            if message:
                yield message

    async def end_input(self) -> None:
        if self._process is not None and self._process.stdin is not None:
            self._process.stdin.close()

    async def close(self) -> None:
        process = self._process
        if process is None:
            return
        await self.end_input()
        try:
            if os.name == "nt" and process.returncode is None:
                killer = await asyncio.create_subprocess_exec(
                    "taskkill", "/T", "/F", "/PID", str(process.pid),
                    stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
                )
                await asyncio.wait_for(killer.wait(), timeout=3)
            await asyncio.wait_for(process.wait(), timeout=2)
        except TimeoutError:
            pass
        finally:
            with suppress(ProcessLookupError):
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                elif process.returncode is None:
                    process.kill()
        await asyncio.wait_for(process.wait(), timeout=3)
        self._process = None
