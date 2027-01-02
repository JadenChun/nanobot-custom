"""Adapt the Google Antigravity ACP server (``agy acp --stdio``) to Kohaku's harness contract."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import sys
import time
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import cast

from loguru import logger

from kohaku.agent.tools.sandbox import managed_bwrap_available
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
    format_runtime_context_blocks,
)
from kohaku.harness.mcp_bridge import LoopbackMCPBridge
from kohaku.harness.policy import ExternalPathPolicy, build_private_roots
from kohaku.harness.registry import (
    ANTIGRAVITY_ACP_SPEC,
    KOHAKU_MCP_TOOL_PREFIX,
)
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

ANTIGRAVITY_TOOL_NAMES: dict[str, str] = dict(ANTIGRAVITY_ACP_SPEC.native_to_canonical)
_FILE_GUIDANCE = (
    "Keep project files in the approved project folder. "
    "Kohaku protects ~/.kohaku, ~/.ssh, and ~/.aws even with full access. "
    "If Kohaku denies access, report the blocked path and stop that operation."
)
_EDIT_TOOL_NAMES = frozenset(ANTIGRAVITY_ACP_SPEC.edit_tools)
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


def _unwrap_tool_call(
    raw_name: str,
    raw_args: dict[str, object],
    *,
    bridged_names: frozenset[str] = frozenset(),
) -> tuple[str, dict[str, object], bool]:
    """Unwrap calls targeting Kohaku's bridged MCP server."""
    if raw_name == "call_mcp_tool" and raw_args.get("ServerName") == "kohaku":
        tool_name = raw_args.get("ToolName")
        if isinstance(tool_name, str) and tool_name:
            inner_args = _as_str_dict(raw_args.get("Arguments"))
            return tool_name, inner_args, True
    if raw_name.startswith(KOHAKU_MCP_TOOL_PREFIX):
        tool_name = raw_name.removeprefix(KOHAKU_MCP_TOOL_PREFIX)
        if tool_name and (not bridged_names or tool_name in bridged_names):
            return tool_name, raw_args, True
    if bridged_names and raw_name in bridged_names and raw_name not in ANTIGRAVITY_TOOL_NAMES:
        return raw_name, raw_args, True
    return raw_name, raw_args, False


def _extract_target_path(args: dict[str, object]) -> str | None:
    for key in ("TargetFile", "Path", "path", "file_path", "AbsolutePath"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _select_permission_option(options: object, *, allow: bool) -> dict[str, object]:
    if isinstance(options, list):
        wanted = {"allow_once", "allow"} if allow else {"reject_once", "deny_once", "reject", "deny"}
        for raw_opt in cast(list[object], options):
            opt = _as_str_dict(raw_opt)
            opt_id = opt.get("optionId")
            kind = str(opt.get("kind") or opt_id).lower()
            if isinstance(opt_id, str) and kind in wanted:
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

        # Antigravity can execute native edits without an ACP permission request.
        read_only: tuple[Path, ...] = ()
        if sys.platform.startswith("linux") and await asyncio.to_thread(managed_bwrap_available):
            roots = build_private_roots(None, request.private_roots)
            if request.policy.write_scope == ():
                roots = (*roots, ws)
            read_only = tuple(sorted(
                {root.resolve() for root in roots if root.exists()}, key=lambda p: len(p.parts),
            ))
            if read_only:
                wrapper = [
                    "bwrap", "--die-with-parent", "--unshare-pid", "--bind", "/", "/",
                    "--proc", "/proc", "--dev-bind", "/dev", "/dev",
                ]
                for root in read_only:
                    wrapper.extend(["--ro-bind", str(root), str(root)])
                cmd = [*wrapper, "--", *cmd]

        bridge: LoopbackMCPBridge | None = None
        if request.bridged_tools and request.execute_bridged_tool is not None:
            bridge = LoopbackMCPBridge(request.bridged_tools, request.execute_bridged_tool)
            await bridge.start()

        process = _AntigravityACPProcess(
            cmd=cmd,
            read_only=read_only,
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
        read_only: tuple[Path, ...] = (),
    ) -> None:
        self._read_only = read_only
        self._cmd = cmd
        self._bridge = bridge
        self._workspace = workspace
        self._extra_dirs = extra_dirs
        self._resume = resume
        self._fork_session = fork_session
        self._session_id: str | None = None
        self._active_request: ExternalTurnRequest | None = None
        self._active_policy: ExternalPathPolicy | None = None
        self._active_approve: RequestApproval | None = None
        self._denied_calls: dict[str, str] = {}
        self._approved_calls: set[str] = set()
        self._client = ACPClient(
            cmd,
            cwd=str(workspace),
            request_handler=self._handle_inbound,
        )

    def _build_policy(self, request: ExternalTurnRequest) -> ExternalPathPolicy:
        workspace = request.workspace.resolve(strict=False)
        scope = request.policy.write_scope
        resolved_scope = (
            None
            if scope is None
            else tuple(
                root if root.is_absolute() else (workspace / root).resolve(strict=False)
                for root in scope
            )
        )
        bridged_names: frozenset[str] = (
            frozenset(tool.name for tool in request.bridged_tools)
            if request.policy.allow_bridged_tools
            else frozenset()
        )
        return ExternalPathPolicy(
            spec=ANTIGRAVITY_ACP_SPEC,
            workspace=workspace,
            private_roots=build_private_roots(None, request.private_roots),
            write_scope=resolved_scope,
            sandboxed=request.policy.sandboxed,
            sandbox_excluded_commands=(
                request.policy.sandbox_excluded_commands if scope is None else ()
            ),
            exact_write_paths=request.policy.exact_write_paths,
            allowed_tools=ANTIGRAVITY_ACP_SPEC.normalize_allowed_tools(
                request.policy.allowed_tools,
            ),
            bridged_tools=bridged_names,
            allow_bridged_tools=request.policy.allow_bridged_tools,
            extra_read_dirs=request.policy.sandbox_command_dirs,
        )

    async def start(self) -> None:
        await self._client.start()
        await self._client.initialize()

    async def _handle_inbound(self, method: str, params: dict[str, object]) -> dict[str, object]:
        if method != "session/request_permission":
            return {}
        request = self._active_request
        policy = self._active_policy
        approve = self._active_approve
        options = params.get("options")
        tool_call = _as_str_dict(params.get("toolCall"))
        call_id = str(tool_call.get("toolCallId") or f"acp-{time.monotonic_ns()}")

        def deny(reason: str) -> dict[str, object]:
            self._denied_calls[call_id] = reason
            return _select_permission_option(options, allow=False)

        def allow_once() -> dict[str, object]:
            reply = _select_permission_option(options, allow=True)
            if _as_str_dict(reply.get("outcome")).get("outcome") != "selected":
                return deny("Antigravity did not offer an approval option.")
            self._approved_calls.add(call_id)
            return reply

        if request is None or params.get("sessionId", self._session_id) != self._session_id:
            return _select_permission_option(options, allow=False)
        if not request.is_authorized():
            return deny("This turn no longer has permission to run tools.")
        raw_name = str(tool_call.get("name") or "")
        raw_args = _as_str_dict(tool_call.get("args") or tool_call.get("rawInput"))
        bridged_names: frozenset[str] = policy.bridged_tools if policy is not None else frozenset()
        name, args, is_kohaku_mcp = _unwrap_tool_call(
            raw_name, raw_args, bridged_names=bridged_names,
        )
        # Kohaku's own tools.execute() enforces permissions & approvals on bridged tools.
        if is_kohaku_mcp:
            if policy is not None and not policy.allow_bridged_tools:
                return deny("Kohaku did not authorize this tool.")
            if request.authorize_tool is not None and not request.authorize_tool(name, args):
                return deny("Kohaku did not authorize this tool.")
            return allow_once()
        # Shared ExternalPathPolicy guard (private_roots, write_scope, allowed_tools).
        if policy is not None:
            decision, reason, _updated = policy.check_tool(raw_name, raw_args)
            if decision == "deny":
                logger.info(
                    "Antigravity ACP policy denied tool={} session={} reason={!r}",
                    raw_name,
                    request.session_key,
                    reason,
                )
                if raw_name in _EDIT_TOOL_NAMES:
                    reason += " Use a writable file in the approved project folder."
                return deny(f"Kohaku denied this tool. {reason}")
        if request.authorize_tool is not None and not request.authorize_tool(raw_name, raw_args):
            logger.info(
                "Antigravity ACP authorize_tool denied tool={} session={}",
                raw_name,
                request.session_key,
            )
            return deny("Kohaku did not authorize this tool.")
        if approve is None:
            return deny("Kohaku did not authorize this tool.")
        title = str(tool_call.get("title") or name)
        call = ExternalToolCall(id=call_id, name=name, arguments=args)
        decision = await approve(call, title, False)
        if decision not in {"approve", "approve_and_save"} or not request.is_authorized():
            return deny("Kohaku did not receive approval for this tool.")
        return allow_once()

    async def _ensure_session(self, request: ExternalTurnRequest) -> str:
        if self._session_id is not None:
            return self._session_id
        mcp_servers = [self._bridge.mcp_server_entry()] if self._bridge is not None else []
        cwd = str(request.workspace)
        guidance = _bridged_tools_guidance(tuple(tool.name for tool in request.bridged_tools))
        guidance = f"{guidance}\n{_FILE_GUIDANCE}".strip()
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
        mode = (
            "auto"
            if request.policy.mode == "full_access" and request.policy.write_scope is None
            else "default"
        )
        with contextlib.suppress(ACPError):
            await self._client.set_config_option(sid, "mode", mode)
        return base_model

    async def run(
        self,
        request: ExternalTurnRequest,
        approve: RequestApproval,
    ) -> AsyncGenerator[ExternalEvent, None]:
        self._active_request = request
        policy = self._build_policy(request)
        self._active_policy = policy
        self._active_approve = approve
        started_ms = int(time.time() * 1000)
        start_mono = time.monotonic()
        active_calls: dict[str, FileEditTracker | None] = {}
        pending: set[str] = set()
        protected_edits: set[str] = set()
        last_denial: str | None = None
        reply: list[str] = []

        def unresolved_denials() -> list[ExternalToolResult]:
            return [
                ExternalToolResult(call_id, reason, is_error=True, dispatched=False)
                for call_id, reason in self._denied_calls.items()
                if call_id in active_calls and call_id not in self._approved_calls
            ]

        last_usage: dict[str, object] = {}
        configured_model = split_antigravity_model(request.runtime.model)[0]
        bridged_names = policy.bridged_tools
        try:
            sid = await self._ensure_session(request)
            yield ExternalSessionStarted(sid)
            configured_model = await self._configure_session(sid, request)
            prompt_blocks: list[dict[str, object]] = [{"type": "text", "text": request.prompt}]
            runtime_preamble = format_runtime_context_blocks(request.runtime_context)
            if runtime_preamble:
                prompt_blocks.insert(0, {"type": "text", "text": runtime_preamble})
            # ACP only accepts the system prompt append on session/new.
            if self._resume:
                prompt_blocks.insert(0, {"type": "text", "text": _FILE_GUIDANCE})
                if any(tool.name == "manage_chats" for tool in request.bridged_tools):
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
                    for result in unresolved_denials():
                        last_denial = str(result.content)
                        yield result
                    yield ExternalTurnFinished(
                        cancelled=stop_reason in {"cancelled", "canceled"},
                        final_text="".join(reply) or last_denial,
                    )
                    return
                update = _as_str_dict(payload.get("update"))
                if payload.get("sessionId", sid) != sid:
                    continue
                update_kind = update.get("sessionUpdate")
                if update_kind == "agent_message_chunk":
                    text = _extract_content_text(update)
                    if text:
                        reply.append(text)
                        yield ExternalText(text)
                elif update_kind == "agent_thought_chunk":
                    text = _extract_content_text(update)
                    if text:
                        yield ExternalReasoning(text)
                elif update_kind == "tool_call":
                    call_id = str(update.get("toolCallId") or "")
                    raw_name = str(update.get("name") or "")
                    raw_args = _as_str_dict(update.get("args") or update.get("rawInput"))
                    name, args, is_kohaku_mcp = _unwrap_tool_call(
                        raw_name, raw_args, bridged_names=bridged_names,
                    )
                    tracker: FileEditTracker | None = None
                    if not is_kohaku_mcp and raw_name in _EDIT_TOOL_NAMES:
                        decision, _, checked = policy.check_tool(raw_name, raw_args)
                        target = _extract_target_path(checked)
                        if target and self._read_only:
                            path = request.workspace / target
                            with contextlib.suppress(OSError, ValueError, RuntimeError):
                                if path == path.resolve() and any(
                                    path.is_relative_to(root) for root in self._read_only
                                ):
                                    protected_edits.add(call_id)
                        if decision == "allow" and target is not None:
                            abs_path = Path(target)
                            tracker = FileEditTracker(
                                call_id=call_id,
                                tool=ANTIGRAVITY_TOOL_NAMES.get(raw_name, "edit_file"),
                                path=abs_path,
                                display_path=display_file_edit_path(abs_path, request.workspace),
                                before=read_file_snapshot(abs_path),
                            )
                    if call_id:
                        active_calls[call_id] = tracker
                        if update.get("status") == "pending":
                            pending.add(call_id)
                        yield ExternalToolIntent(ExternalToolCall(id=call_id, name=name, arguments=args))
                if update_kind in {"tool_call", "tool_call_update"}:
                    call_id = str(update.get("toolCallId") or "")
                    status = str(update.get("status") or "").lower()
                    if status == "in_progress":
                        pending.discard(call_id)
                    if call_id in active_calls and status in {
                        "completed",
                        "failed",
                        "error",
                        "cancelled",
                        "canceled",
                        "denied",
                        "rejected",
                    }:
                        tracker = active_calls.pop(call_id)
                        file_edit: dict[str, object] | None = None
                        if (
                            tracker is not None and status == "completed"
                            and policy.resolve_path(str(tracker.path), allow_extra_dirs=True) == tracker.path
                        ):
                            after = read_file_snapshot(tracker.path)
                            if after.exists != tracker.before.exists or (
                                after.countable
                                and tracker.before.countable
                                and after.text != tracker.before.text
                            ):
                                file_edit = dict(build_file_edit_end_event(tracker))
                        reason = self._denied_calls.pop(call_id, None)
                        # Only a cancellation before start or a confirmed refusal rules out dispatch.
                        denied = status in {"denied", "rejected"} or (
                            status != "completed" and call_id not in self._approved_calls
                            and (
                                reason is not None
                                or (status in {"cancelled", "canceled"} and call_id in pending)
                            )
                        )
                        pending.discard(call_id)
                        self._approved_calls.discard(call_id)
                        content: object = update.get("content") or update.get("title") or status
                        blocked = call_id in protected_edits and status != "completed" and not denied
                        protected_edits.discard(call_id)
                        if blocked or (denied and reason):
                            reason = reason or (
                                "Kohaku protects this path. Use a writable file in the approved project folder."
                            )
                            last_denial = reason
                            content = reason
                        yield ExternalToolResult(
                            call_id=call_id,
                            content=content,
                            is_error=(status != "completed"),
                            dispatched=not denied,
                            read_only_failure=blocked,
                            file_edit=file_edit,
                        )
        except asyncio.CancelledError:
            if self._session_id is not None:
                await self._client.cancel(self._session_id)
            raise
        except ACPError as exc:
            for result in unresolved_denials():
                yield result
            yield ExternalTurnFinished(error=str(exc))
        finally:
            self._active_request = None
            self._active_policy = None
            self._active_approve = None
            self._denied_calls.clear()
            self._approved_calls.clear()

    async def close(self) -> None:
        try:
            await self._client.close()
        finally:
            if self._bridge is not None:
                await self._bridge.close()
