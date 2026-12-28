"""Adapt the Google Antigravity ACP server (``agy acp --stdio``) to Kohaku's harness contract."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import time
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import cast

from loguru import logger

from kohaku.harness.acp_client import ACPClient, ACPError
from kohaku.harness.backend import (
    HOME_DISPATCH_GUIDANCE,
    ExternalEvent,
    ExternalReasoning,
    ExternalSessionStarted,
    ExternalText,
    ExternalToolCall,
    ExternalToolIntent,
    ExternalToolResult,
    ExternalTurnFinished,
    ExternalTurnRequest,
    HarnessCapabilityError,
    RequestApproval,
)
from kohaku.harness.mcp_bridge import LoopbackMCPBridge
from kohaku.llm_usage import LLMCallRecord, record_llm_call
from kohaku.providers.antigravity_auth import (
    INSTALL_HINT,
    find_agy_binary,
    split_antigravity_model,
)
from kohaku.providers.base import LLMUsage
from kohaku.utils.file_edit_events import (
    FileEditTracker,
    build_file_edit_end_event,
    display_file_edit_path,
    read_file_snapshot,
)
from kohaku.utils.helpers import detect_image_mime

ANTIGRAVITY_TOOL_NAMES: dict[str, str] = {
    "view_file": "read_file",
    "read_file": "read_file",
    "write_to_file": "write_file",
    "write_file": "write_file",
    "replace_file_content": "edit_file",
    "multi_replace_file_content": "edit_file",
    "notebook_edit": "edit_file",
    "run_command": "exec",
    "find_by_name": "find_files",
    "grep_search": "grep",
    "list_dir": "list_dir",
}

_EDIT_TOOL_NAMES = frozenset({
    "write_to_file", "write_file", "replace_file_content",
    "multi_replace_file_content", "notebook_edit",
})
_READ_ONLY_TOOL_NAMES = frozenset({
    "view_file", "read_file", "find_by_name", "grep_search", "list_dir",
    "read_url_content", "search_web", "read_resource", "list_resources",
})
_SUPPORTED_THOUGHT_LEVELS = frozenset({"low", "medium", "high", "xhigh"})


def antigravity_acp_available(cli_path: str | None = None) -> bool:
    """Return True when the official ``agy`` CLI binary is installed."""
    return find_agy_binary(cli_path) is not None


def _as_str_dict(value: object) -> dict[str, object]:
    if isinstance(value, dict):
        raw = cast(dict[object, object], value)
        if all(isinstance(key, str) for key in raw):
            return cast(dict[str, object], raw)
    return {}


def _as_int(value: object) -> int:
    return value if type(value) is int and value >= 0 else 0


def _unwrap_tool_call(raw_name: str, raw_args: dict[str, object]) -> tuple[str, dict[str, object], bool]:
    """Unwrap ``call_mcp_tool`` calls targeting Kohaku's bridged MCP server."""
    if raw_name == "call_mcp_tool" and raw_args.get("ServerName") == "kohaku":
        tool_name = raw_args.get("ToolName")
        if isinstance(tool_name, str) and tool_name:
            inner_args = _as_str_dict(raw_args.get("Arguments"))
            return tool_name, inner_args, True
    return raw_name, raw_args, False


def _extract_target_path(args: dict[str, object]) -> str | None:
    for key in ("TargetFile", "Path", "path", "file_path", "AbsolutePath"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _select_permission_option(options: object, *, allow: bool) -> dict[str, object]:
    if isinstance(options, list):
        wanted = ("allow",) if allow else ("reject", "deny")
        for raw_opt in cast(list[object], options):
            opt = _as_str_dict(raw_opt)
            kind = str(opt.get("kind", "")).lower()
            opt_id = opt.get("optionId")
            if isinstance(opt_id, str) and any(token in kind for token in wanted):
                return {"outcome": {"outcome": "selected", "optionId": opt_id}}
        for raw_opt in cast(list[object], options):
            opt = _as_str_dict(raw_opt)
            opt_id = opt.get("optionId")
            if isinstance(opt_id, str) and (
                (allow and "allow" in opt_id.lower())
                or (not allow and ("deny" in opt_id.lower() or "reject" in opt_id.lower()))
            ):
                return {"outcome": {"outcome": "selected", "optionId": opt_id}}
    return {"outcome": {"outcome": "cancelled"}}


def _bridged_tools_guidance(tool_names: tuple[str, ...]) -> str:
    if not tool_names:
        return ""
    joined = ", ".join(tool_names)
    guidance = (
        "## Kohaku Tools\n"
        f"You have Kohaku capabilities exposed via the `kohaku` MCP server: {joined}. "
        "Prefer these tools for Kohaku Board notes/reminders, project work lookup, "
        "browser automation, web lookup, and delegating subtasks to configured Kohaku presets."
    )
    if "manage_chats" in tool_names:
        guidance += "\n" + HOME_DISPATCH_GUIDANCE
    return guidance


def _extract_content_text(update: dict[str, object]) -> str:
    content = _as_str_dict(update.get("content"))
    text = content.get("text")
    return text if isinstance(text, str) else ""


def _record_usage(
    request: ExternalTurnRequest,
    *,
    started_at_ms: int,
    duration_ms: int,
    raw_usage: dict[str, object],
    model: str,
    finish_reason: str,
) -> None:
    if not raw_usage:
        return
    raw_input = _as_int(raw_usage.get("inputTokens"))
    output_tokens = _as_int(raw_usage.get("outputTokens"))
    cache_read = _as_int(raw_usage.get("cachedReadTokens"))
    cache_write = _as_int(raw_usage.get("cachedWriteTokens"))
    thought_tokens = _as_int(raw_usage.get("thoughtTokens"))
    raw_total = _as_int(raw_usage.get("totalTokens"))
    cache_total = cache_read + cache_write
    if (
        raw_total > 0
        and raw_input >= cache_total
        and raw_input + output_tokens + thought_tokens == raw_total
    ):
        logical_input = raw_input
    else:
        logical_input = raw_input + cache_total
    usage = LLMUsage.reported(
        input_tokens=logical_input,
        output_tokens=output_tokens,
        total_tokens=raw_total or None,
        cache_read_tokens=cache_read or None,
        cache_write_tokens=cache_write or None,
        reasoning_tokens=thought_tokens or None,
    )
    record_llm_call(
        LLMCallRecord(
            started_at_ms=started_at_ms,
            duration_ms=max(0, duration_ms),
            provider=request.runtime.provider.provider_name or "antigravity",
            model=model,
            source=request.usage_source or "user",
            stream=True,
            finish_reason=finish_reason,
            usage=usage,
        )
    )


class AntigravityACPBackend:
    """Launch ``agy acp --stdio`` with an optional per-session loopback HTTP MCP bridge."""

    def __init__(self, *, cli_path: str | None = None) -> None:
        self._cli_path = cli_path

    async def start(
        self,
        request: ExternalTurnRequest,
        *,
        resume: str | None,
        fork_session: bool,
    ) -> _AntigravityACPProcess:
        binary = find_agy_binary(self._cli_path)
        if binary is None:
            raise HarnessCapabilityError(INSTALL_HINT)
        bridge: LoopbackMCPBridge | None = None
        if request.bridged_tools and request.execute_bridged_tool is not None:
            bridge = LoopbackMCPBridge(request.bridged_tools, request.execute_bridged_tool)
            await bridge.start()

        cmd = [binary, "acp", "--stdio"]
        if request.policy.sandboxed:
            cmd.append("--sandbox")
        extra_dirs: list[str] = []
        ws = request.workspace.resolve(strict=False)
        if request.policy.sandboxed and request.policy.write_scope is None:
            for root in request.policy.sandbox_command_dirs:
                if root.is_relative_to(ws):
                    continue
                if not root.is_dir() or root.resolve(strict=True) != root:
                    raise HarnessCapabilityError("The approved folder changed before launch.")
                extra_dirs.append(str(root))
                cmd.extend(["--add-dir", str(root)])
        if request.policy.write_scope:
            for target in request.policy.write_scope:
                resolved = target.resolve(strict=False)
                parent = resolved if resolved.is_dir() else resolved.parent
                if parent != ws and not parent.is_relative_to(ws):
                    dir_str = str(parent)
                    if dir_str not in extra_dirs:
                        extra_dirs.append(dir_str)
                        cmd.extend(["--add-dir", dir_str])

        process = _AntigravityACPProcess(
            cmd=cmd,
            bridge=bridge,
            workspace=request.workspace,
            extra_dirs=extra_dirs,
            resume=resume,
            fork_session=fork_session,
        )
        try:
            await process.start()
        except Exception:
            await process.close()
            raise
        return process


class _AntigravityACPProcess:
    def __init__(
        self,
        *,
        cmd: list[str],
        bridge: LoopbackMCPBridge | None,
        workspace: Path,
        extra_dirs: list[str],
        resume: str | None,
        fork_session: bool,
    ) -> None:
        self._cmd = cmd
        self._bridge = bridge
        self._workspace = workspace
        self._extra_dirs = extra_dirs
        self._resume = resume
        self._fork_session = fork_session
        self._session_id: str | None = None
        self._active_request: ExternalTurnRequest | None = None
        self._active_approve: RequestApproval | None = None
        self._client = ACPClient(
            cmd,
            cwd=str(workspace),
            request_handler=self._handle_inbound,
        )

    async def start(self) -> None:
        await self._client.start()
        await self._client.initialize()

    async def _handle_inbound(self, method: str, params: dict[str, object]) -> dict[str, object]:
        if method != "session/request_permission":
            return {}
        request = self._active_request
        approve = self._active_approve
        options = params.get("options")
        if request is None or not request.is_authorized():
            return _select_permission_option(options, allow=False)
        tool_call = _as_str_dict(params.get("toolCall"))
        raw_name = str(tool_call.get("name") or "")
        raw_args = _as_str_dict(tool_call.get("args") or tool_call.get("rawInput"))
        name, args, is_kohaku_mcp = _unwrap_tool_call(raw_name, raw_args)
        # Kohaku's own tools.execute() enforces permissions & approvals on bridged tools.
        if is_kohaku_mcp:
            return _select_permission_option(options, allow=True)
        # Read-only roles (e.g. planner/explorer/Home without repo) deny non-read built-ins.
        if request.policy.write_scope == () and raw_name not in _READ_ONLY_TOOL_NAMES:
            return _select_permission_option(options, allow=False)
        if request.authorize_tool is not None and not request.authorize_tool(raw_name, raw_args):
            return _select_permission_option(options, allow=False)
        if approve is None:
            return _select_permission_option(options, allow=False)
        call_id = str(tool_call.get("toolCallId") or f"acp-{time.monotonic_ns()}")
        title = str(tool_call.get("title") or name)
        call = ExternalToolCall(id=call_id, name=name, arguments=args)
        decision = await approve(call, title, False)
        return _select_permission_option(options, allow=(decision in {"approve", "approve_and_save"}))

    async def _ensure_session(self, request: ExternalTurnRequest) -> str:
        if self._session_id is not None:
            return self._session_id
        mcp_servers = [self._bridge.mcp_server_entry()] if self._bridge is not None else []
        cwd = str(request.workspace)
        guidance = _bridged_tools_guidance(tuple(tool.name for tool in request.bridged_tools))
        result: dict[str, object] | None = None
        if self._resume and self._fork_session:
            try:
                result = await self._client.session_fork(self._resume, cwd, mcp_servers)
            except ACPError as exc:
                logger.warning("Antigravity session/fork failed, starting fresh: {}", exc)
        elif self._resume:
            try:
                result = await self._client.session_resume(self._resume, cwd, mcp_servers)
            except ACPError as exc:
                logger.warning("Antigravity session/resume failed, starting fresh: {}", exc)
        if result is None:
            self._resume = None
            result = await self._client.session_new(
                cwd,
                mcp_servers,
                additional_directories=self._extra_dirs or None,
                system_prompt_append=guidance or None,
            )
        sid = result.get("sessionId")
        if not isinstance(sid, str) or not sid:
            raise HarnessCapabilityError("Antigravity ACP server did not return a session ID.")
        self._session_id = sid
        return sid

    async def _configure_session(self, sid: str, request: ExternalTurnRequest) -> str:
        base_model, implicit_effort = split_antigravity_model(request.runtime.model)
        if base_model:
            await self._client.set_config_option(sid, "model", base_model)
        effort = (request.runtime.generation.reasoning_effort or implicit_effort or "").strip().lower()
        if effort in _SUPPORTED_THOUGHT_LEVELS:
            with contextlib.suppress(ACPError):
                await self._client.set_config_option(sid, "thought_level", effort)
        mode = "auto" if request.policy.mode == "full_access" else "default"
        with contextlib.suppress(ACPError):
            await self._client.set_config_option(sid, "mode", mode)
        return base_model

    async def run(
        self,
        request: ExternalTurnRequest,
        approve: RequestApproval,
    ) -> AsyncGenerator[ExternalEvent, None]:
        self._active_request = request
        self._active_approve = approve
        started_ms = int(time.time() * 1000)
        start_mono = time.monotonic()
        active_calls: dict[str, tuple[str, dict[str, object], FileEditTracker | None]] = {}
        last_usage: dict[str, object] = {}
        configured_model = split_antigravity_model(request.runtime.model)[0]
        try:
            sid = await self._ensure_session(request)
            yield ExternalSessionStarted(sid)
            configured_model = await self._configure_session(sid, request)
            prompt_blocks: list[dict[str, object]] = [{"type": "text", "text": request.prompt}]
            # ACP only accepts the system prompt append on session/new.
            if self._resume and any(tool.name == "manage_chats" for tool in request.bridged_tools):
                prompt_blocks.insert(0, {"type": "text", "text": HOME_DISPATCH_GUIDANCE})
            for path in request.image_paths:
                try:
                    raw = await asyncio.to_thread(Path(path).read_bytes)
                except OSError:
                    yield ExternalTurnFinished(error="Kohaku cannot read the attached image.")
                    return
                mime = detect_image_mime(raw)
                if mime is None:
                    yield ExternalTurnFinished(error="Kohaku cannot identify the attached image format.")
                    return
                prompt_blocks.append({
                    "type": "image", "mimeType": mime, "data": base64.b64encode(raw).decode("ascii"),
                })
            async for kind, payload in self._client.stream_prompt(sid, prompt_blocks):
                if kind == "result":
                    raw_usage = _as_str_dict(payload.get("usage"))
                    if raw_usage:
                        last_usage = raw_usage
                    stop_reason = str(payload.get("stopReason") or "end_turn")
                    _record_usage(
                        request,
                        started_at_ms=started_ms,
                        duration_ms=int((time.monotonic() - start_mono) * 1000),
                        raw_usage=last_usage,
                        model=configured_model,
                        finish_reason=stop_reason,
                    )
                    yield ExternalTurnFinished(cancelled=(stop_reason == "cancelled"))
                    return
                update = _as_str_dict(payload.get("update"))
                update_kind = update.get("sessionUpdate")
                if update_kind == "agent_message_chunk":
                    text = _extract_content_text(update)
                    if text:
                        yield ExternalText(text)
                elif update_kind == "agent_thought_chunk":
                    text = _extract_content_text(update)
                    if text:
                        yield ExternalReasoning(text)
                elif update_kind == "tool_call":
                    call_id = str(update.get("toolCallId") or "")
                    raw_name = str(update.get("name") or "")
                    raw_args = _as_str_dict(update.get("args") or update.get("rawInput"))
                    name, args, is_kohaku_mcp = _unwrap_tool_call(raw_name, raw_args)
                    tracker: FileEditTracker | None = None
                    if not is_kohaku_mcp and raw_name in _EDIT_TOOL_NAMES:
                        target = _extract_target_path(raw_args)
                        if target is not None:
                            abs_path = Path(target)
                            if not abs_path.is_absolute():
                                abs_path = request.workspace / abs_path
                            tracker = FileEditTracker(
                                call_id=call_id,
                                tool=ANTIGRAVITY_TOOL_NAMES.get(raw_name, "edit_file"),
                                path=abs_path,
                                display_path=display_file_edit_path(abs_path, request.workspace),
                                before=read_file_snapshot(abs_path),
                            )
                    if call_id:
                        active_calls[call_id] = (raw_name, args, tracker)
                        yield ExternalToolIntent(ExternalToolCall(id=call_id, name=name, arguments=args))
                elif update_kind == "tool_call_update":
                    call_id = str(update.get("toolCallId") or "")
                    status = str(update.get("status") or "").lower()
                    if call_id and status in {"completed", "failed", "error"}:
                        raw_name, _args, tracker = active_calls.pop(call_id, ("", {}, None))
                        file_edit: dict[str, object] | None = None
                        if tracker is not None and status == "completed":
                            after = read_file_snapshot(tracker.path)
                            if after.exists != tracker.before.exists or (
                                after.countable
                                and tracker.before.countable
                                and after.text != tracker.before.text
                            ):
                                file_edit = dict(build_file_edit_end_event(tracker))
                        content: object = update.get("content") or update.get("title") or status
                        yield ExternalToolResult(
                            call_id=call_id,
                            content=content,
                            is_error=(status != "completed"),
                            file_edit=file_edit,
                        )
        except asyncio.CancelledError:
            if self._session_id is not None:
                await self._client.cancel(self._session_id)
            raise
        except ACPError as exc:
            yield ExternalTurnFinished(error=str(exc))
        finally:
            self._active_request = None
            self._active_approve = None

    async def close(self) -> None:
        try:
            await self._client.close()
        finally:
            if self._bridge is not None:
                await self._bridge.close()
