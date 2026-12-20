"""Async JSON-RPC 2.0 stdio client for the Agent Client Protocol (ACP)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
from collections.abc import AsyncGenerator, Awaitable, Callable
from typing import cast

from loguru import logger

_STDIO_LINE_LIMIT = 8 * 1024 * 1024
_SAFE_ENV_KEYS = frozenset({
    "HOME", "USER", "LOGNAME", "PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ",
    "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_RUNTIME_DIR",
    "DBUS_SESSION_BUS_ADDRESS", "GNOME_KEYRING_CONTROL",
    "USERPROFILE", "APPDATA", "LOCALAPPDATA", "SYSTEMROOT", "WINDIR",
    "PATHEXT", "COMSPEC", "TEMP", "TMP", "TMPDIR",
})

InboundRequestHandler = Callable[[str, dict[str, object]], Awaitable[dict[str, object]]]


def _as_str_dict(value: object) -> dict[str, object]:
    if isinstance(value, dict):
        raw = cast(dict[object, object], value)
        if all(isinstance(key, str) for key in raw):
            return cast(dict[str, object], raw)
    return {}


class ACPError(RuntimeError):
    """JSON-RPC error returned by an ACP server."""

    def __init__(self, message: str, *, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


def build_acp_env() -> dict[str, str]:
    """Keep user/auth/locale env needed by ``agy`` without leaking unrelated API secrets."""
    env: dict[str, str] = {}
    for key, value in os.environ.items():
        if key in _SAFE_ENV_KEYS or key.startswith("LC_") or key.startswith("XDG_"):
            env[key] = value
    home_local_bin = os.path.expanduser("~/.local/bin")
    path = env.get("PATH", "")
    if home_local_bin and home_local_bin not in path.split(os.pathsep):
        env["PATH"] = f"{home_local_bin}{os.pathsep}{path}" if path else home_local_bin
    return env


class ACPClient:
    """Own one ``agy acp --stdio`` subprocess and multiplex JSON-RPC requests/updates."""

    def __init__(
        self,
        command: list[str],
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        request_handler: InboundRequestHandler | None = None,
    ) -> None:
        self._command = command
        self._cwd = cwd
        self._env = env if env is not None else build_acp_env()
        self._request_handler = request_handler
        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._inbound_tasks: set[asyncio.Task[None]] = set()
        self._write_lock = asyncio.Lock()
        self._next_id = 1
        self._pending: dict[int, asyncio.Future[dict[str, object]]] = {}
        self._updates: asyncio.Queue[dict[str, object] | None] = asyncio.Queue()
        self._closed = False

    async def start(self) -> None:
        if self._proc is not None:
            return
        self._proc = await asyncio.create_subprocess_exec(
            *self._command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            cwd=self._cwd,
            env=self._env,
            limit=_STDIO_LINE_LIMIT,
            start_new_session=(os.name == "posix"),
        )
        self._reader_task = asyncio.create_task(self._read_loop(), name="acp-reader")

    async def _send(self, payload: dict[str, object]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or self._closed:
            raise ACPError("ACP process is not running.")
        data = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        async with self._write_lock:
            proc.stdin.write(data)
            await proc.stdin.drain()

    async def _read_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            while True:
                raw_line = await proc.stdout.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    parsed: object = json.loads(line)
                except json.JSONDecodeError:
                    logger.debug("Ignoring non-JSON ACP line: {}", line[:200])
                    continue
                msg = _as_str_dict(parsed)
                if not msg:
                    continue
                method = msg.get("method")
                msg_id = msg.get("id")
                if isinstance(method, str) and msg_id is not None:
                    task = asyncio.create_task(
                        self._handle_inbound_request(msg_id, method, _as_str_dict(msg.get("params"))),
                        name=f"acp-inbound-{msg_id}",
                    )
                    self._inbound_tasks.add(task)
                    task.add_done_callback(self._inbound_tasks.discard)
                elif isinstance(method, str):
                    if method == "session/update":
                        await self._updates.put(_as_str_dict(msg.get("params")))
                elif type(msg_id) is int:
                    future = self._pending.pop(msg_id, None)
                    if future is not None and not future.done():
                        future.set_result(msg)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("ACP read loop stopped: {}", type(exc).__name__)
        finally:
            await self._updates.put(None)
            err = ACPError("ACP connection closed.")
            for future in list(self._pending.values()):
                if not future.done():
                    future.set_exception(err)
            self._pending.clear()

    async def _handle_inbound_request(
        self,
        msg_id: object,
        method: str,
        params: dict[str, object],
    ) -> None:
        try:
            if self._request_handler is None:
                result: dict[str, object] = {}
            else:
                result = await self._request_handler(method, params)
            await self._send({"jsonrpc": "2.0", "id": msg_id, "result": result})
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):
                await self._send({
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {"outcome": {"outcome": "cancelled"}},
                })
        except Exception as exc:
            with contextlib.suppress(Exception):
                await self._send({
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32000, "message": str(exc)},
                })

    async def request(
        self,
        method: str,
        params: dict[str, object],
        *,
        timeout: float = 60.0,
    ) -> dict[str, object]:
        req_id = self._next_id
        self._next_id += 1
        loop = asyncio.get_running_loop()
        future: asyncio.Future[dict[str, object]] = loop.create_future()
        self._pending[req_id] = future
        try:
            await self._send({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
            message = await asyncio.wait_for(future, timeout=timeout)
        except Exception:
            self._pending.pop(req_id, None)
            raise
        error = _as_str_dict(message.get("error"))
        if error:
            raw_code = error.get("code")
            code = raw_code if type(raw_code) is int else None
            msg = error.get("message")
            raise ACPError(msg if isinstance(msg, str) else "ACP request failed", code=code)
        return _as_str_dict(message.get("result"))

    async def notify(self, method: str, params: dict[str, object]) -> None:
        await self._send({"jsonrpc": "2.0", "method": method, "params": params})

    async def initialize(self) -> dict[str, object]:
        return await self.request(
            "initialize",
            {
                "protocolVersion": 1,
                "clientCapabilities": {
                    "fs": {"readTextFile": False, "writeTextFile": False},
                    "terminal": False,
                },
                "clientInfo": {"name": "kohaku", "version": "1.0.0"},
            },
        )

    async def session_new(
        self,
        cwd: str,
        mcp_servers: list[dict[str, object]],
        *,
        additional_directories: list[str] | None = None,
        system_prompt_append: str | None = None,
    ) -> dict[str, object]:
        params: dict[str, object] = {"cwd": cwd, "mcpServers": mcp_servers}
        if additional_directories:
            params["additionalDirectories"] = additional_directories
        if system_prompt_append:
            params["_meta"] = {"antigravity": {"systemPrompt": {"append": system_prompt_append}}}
        return await self.request("session/new", params)

    async def session_resume(
        self,
        session_id: str,
        cwd: str,
        mcp_servers: list[dict[str, object]],
    ) -> dict[str, object]:
        return await self.request(
            "session/resume",
            {"sessionId": session_id, "cwd": cwd, "mcpServers": mcp_servers},
        )

    async def session_fork(
        self,
        session_id: str,
        cwd: str,
        mcp_servers: list[dict[str, object]],
    ) -> dict[str, object]:
        return await self.request(
            "session/fork",
            {"sessionId": session_id, "cwd": cwd, "mcpServers": mcp_servers},
        )

    async def set_config_option(
        self,
        session_id: str,
        config_id: str,
        value: str,
    ) -> dict[str, object]:
        return await self.request(
            "session/set_config_option",
            {"sessionId": session_id, "configId": config_id, "value": value},
        )

    async def cancel(self, session_id: str) -> None:
        with contextlib.suppress(Exception):
            await self.notify("session/cancel", {"sessionId": session_id})

    async def stream_prompt(
        self,
        session_id: str,
        prompt_blocks: list[dict[str, object]],
    ) -> AsyncGenerator[tuple[str, dict[str, object]], None]:
        """Yield ``("update", params)`` notifications followed by ``("result", result)``."""
        req_id = self._next_id
        self._next_id += 1
        loop = asyncio.get_running_loop()
        future: asyncio.Future[dict[str, object]] = loop.create_future()
        self._pending[req_id] = future
        await self._send({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "session/prompt",
            "params": {"sessionId": session_id, "prompt": prompt_blocks},
        })
        try:
            while not future.done():
                wait_update = asyncio.create_task(self._updates.get())
                done, pending = await asyncio.wait(
                    {future, wait_update},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if wait_update in done:
                    item = wait_update.result()
                    if item is None:
                        break
                    yield ("update", item)
                else:
                    wait_update.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await wait_update
                for task in pending:
                    if task is not future:
                        task.cancel()
            while not self._updates.empty():
                item = self._updates.get_nowait()
                if item is not None:
                    yield ("update", item)
            message = await future
            error = _as_str_dict(message.get("error"))
            if error:
                raw_code = error.get("code")
                code = raw_code if type(raw_code) is int else None
                msg = error.get("message")
                raise ACPError(msg if isinstance(msg, str) else "ACP prompt failed", code=code)
            yield ("result", _as_str_dict(message.get("result")))
        finally:
            self._pending.pop(req_id, None)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for task in list(self._inbound_tasks):
            task.cancel()
        if self._inbound_tasks:
            await asyncio.gather(*self._inbound_tasks, return_exceptions=True)
        proc = self._proc
        self._proc = None
        if proc is not None and proc.returncode is None:
            try:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGTERM)
                else:
                    proc.terminate()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except asyncio.TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    if os.name == "posix":
                        os.killpg(proc.pid, signal.SIGKILL)
                    else:
                        proc.kill()
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
        if self._reader_task is not None:
            self._reader_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reader_task
            self._reader_task = None
