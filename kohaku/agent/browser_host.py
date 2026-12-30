"""The gateway's client for Kohaku Desktop's in-app browser.

Desktop publishes a descriptor (loopback URL, host token, pid) beside the gateway's state file.
This module finds it, asks the host for one view per root session, and follows the host's event
stream so the agent knows when the user took control or a view closed.

Nothing here logs or returns a token. A view's CDP URL is a secret too (it authorizes the page
socket), so ``ViewHandle`` hides it from ``repr`` and callers must redact it from results.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Generator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import httpx
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

if TYPE_CHECKING:
    # ``kohaku.desktop`` imports the whole WebSocket stack, which imports this module back, so the
    # descriptor helpers are loaded where they are used.
    from kohaku.desktop.browser_descriptor import HostDescriptor

logger = logging.getLogger(__name__)

_REQUEST_TIMEOUT_S = 10.0
_BACKOFF_START_S = 0.5
_BACKOFF_MAX_S = 15.0
_MAX_EVENT_BYTES = 256 * 1024
_MAX_FRAME_BYTES = 4 * 1024 * 1024
# The shapes the Electron bridge uses (bridge.ts VIEW_PATH and PAGE_PATH).
_VIEW_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
_PAGE_TOKEN = re.compile(r"[A-Za-z0-9_-]{16,128}")

_state_path: Path | None = None
_host: DesktopBrowserHost | None = None
_lifecycle_tasks: set[asyncio.Task[Any]] = set()


class BrowserHostError(RuntimeError):
    """The host is gone, refused the token, or answered something unusable."""


@dataclass(frozen=True, slots=True)
class ViewHandle:
    view_id: str
    session_key: str
    ws_url: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class _TrackedDaemon:
    session_key: str
    npx_command: str
    package: str
    cwd: str


EventListener = Callable[[dict[str, Any]], None]
CloseDaemon = Callable[[str, str, str, str], Awaitable[None]]


async def _default_close_daemon(
    npx_command: str, package: str, session_key: str, cwd: str,
) -> None:
    """Stop an agent-browser daemon attached to a desktop view that is gone."""
    from kohaku.agent.tools.agent_browser_desktop import desktop_session_name
    from kohaku.agent.tools.process import run_owned_process

    with contextlib.suppress(Exception):
        await run_owned_process(
            [npx_command, "--yes", package, "--session", desktop_session_name(session_key), "close"],
            timeout=15,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
        )


class DesktopBrowserHost:
    """One published host. Replaced as a whole when the descriptor changes."""

    def __init__(
        self,
        descriptor: HostDescriptor,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        close_daemon: CloseDaemon | None = None,
    ) -> None:
        self._descriptor = descriptor
        self._transport = transport
        self._close_daemon = close_daemon if close_daemon is not None else _default_close_daemon
        self._views: dict[str, ViewHandle] = {}
        self._states: dict[str, dict[str, Any]] = {}
        self._active_commands: dict[str, int] = {}
        self._daemons: dict[str, _TrackedDaemon] = {}
        self._daemon_urls: dict[str, str] = {}
        self._closing_daemons: set[asyncio.Task[None]] = set()
        self._listeners: list[EventListener] = []
        self._events_task: asyncio.Task[None] | None = None
        self._opening: dict[str, asyncio.Task[ViewHandle]] = {}
        self._closed = False

    @property
    def descriptor(self) -> HostDescriptor:
        return self._descriptor

    @property
    def alive(self) -> bool:
        from kohaku.desktop.browser_descriptor import pid_alive

        return not self._closed and pid_alive(self._descriptor.pid)

    # ---- views

    async def view_for(self, session_key: str) -> ViewHandle:
        """The session's view, created on first use. Concurrent callers share one request."""
        self.ensure_events()
        cached = self._views.get(session_key)
        state = cached and self._states.get(cached.view_id)
        if cached is not None and not (state and state.get("crashed")):
            return cached
        pending = self._opening.get(session_key)
        if pending is None:
            pending = asyncio.ensure_future(self._open(session_key))
            self._opening[session_key] = pending
            pending.add_done_callback(lambda _task: self._opening.pop(session_key, None))
        return await asyncio.shield(pending)

    async def _open(self, session_key: str) -> ViewHandle:
        body = await self._request("POST", "/views", {"session_key": session_key})
        view_id, ws_url = body.get("view_id"), body.get("ws_url")
        # The address goes to the agent-browser CLI as its debugger: it must be this host's own
        # filtered page socket, never somewhere a stale or foreign listener points.
        page_prefix = self._descriptor.url.replace("http://", "ws://", 1) + "/devtools/page/"
        if (
            not isinstance(view_id, str)
            or not _VIEW_ID.fullmatch(view_id)
            or not isinstance(ws_url, str)
            or not ws_url.startswith(page_prefix)
            or not _PAGE_TOKEN.fullmatch(ws_url[len(page_prefix):])
        ):
            raise BrowserHostError("host_response_invalid")
        handle = ViewHandle(view_id=view_id, session_key=session_key, ws_url=ws_url)
        self._views[session_key] = handle
        return handle

    async def close_view(self, view_id: str) -> None:
        tracked = self._pop_view_daemon(view_id)
        with contextlib.suppress(BrowserHostError):
            await self._request("DELETE", f"/views/{view_id}")
        self._forget(view_id)
        if tracked is not None:
            await self._stop_daemon(tracked)

    async def close_session(self, session_key: str) -> bool:
        """Close the session's browser view and stop its agent-browser daemon.

        Returns False when no live view existed for ``session_key``.
        Treats HTTP 404 (``host_error``) as already closed; propagates
        ``host_unreachable`` / ``host_refused`` after local cleanup.
        """
        view_id = self.view_id_for_session(session_key)
        if view_id is None:
            for tracked in self._pop_session_daemons(session_key):
                await self._stop_daemon(tracked)
            return False
        tracked_items: list[_TrackedDaemon] = []
        view_daemon = self._pop_view_daemon(view_id)
        if view_daemon is not None:
            tracked_items.append(view_daemon)
        tracked_items.extend(self._pop_session_daemons(session_key))
        try:
            await self._request("DELETE", f"/views/{view_id}")
        except BrowserHostError as exc:
            if str(exc) != "host_error":
                self._forget(view_id)
                for item in tracked_items:
                    await self._stop_daemon(item)
                raise
        self._forget(view_id)
        for item in tracked_items:
            await self._stop_daemon(item)
        return True

    async def register_daemon(
        self, view: ViewHandle, *, npx_command: str, package: str, cwd: str,
    ) -> None:
        """Track the agent-browser daemon attached to ``view``, stopping any stale one."""
        previous_url = self._daemon_urls.get(view.session_key)
        stale: list[_TrackedDaemon] = []
        for vid, entry in list(self._daemons.items()):
            if entry.session_key == view.session_key and (
                vid != view.view_id or previous_url != view.ws_url
            ):
                stale.append(self._daemons.pop(vid))
        if previous_url is not None and previous_url != view.ws_url and not stale:
            stale.append(_TrackedDaemon(view.session_key, npx_command, package, cwd))
        for item in stale:
            await self._stop_daemon(item)
        self._daemons[view.view_id] = _TrackedDaemon(view.session_key, npx_command, package, cwd)
        self._daemon_urls[view.session_key] = view.ws_url

    @contextlib.contextmanager
    def track_activity(self, session_key: str) -> Generator[None]:
        """Mark a browser command active for ``session_key`` and emit edge transitions."""
        count = self._active_commands.get(session_key, 0) + 1
        self._active_commands[session_key] = count
        if count == 1:
            self._emit({"type": "activity", "session_key": session_key, "active": True})
        try:
            yield
        finally:
            remaining = self._active_commands.get(session_key, 1) - 1
            if remaining <= 0:
                self._active_commands.pop(session_key, None)
                self._emit({"type": "activity", "session_key": session_key, "active": False})
            else:
                self._active_commands[session_key] = remaining

    def is_active(self, session_key: str) -> bool:
        return self._active_commands.get(session_key, 0) > 0

    def view_id_for_session(self, session_key: str) -> str | None:
        for view_id, state in self._states.items():
            if state.get("session_key") == session_key:
                return view_id
        handle = self._views.get(session_key)
        return handle.view_id if handle is not None else None

    async def set_viewport(self, view_id: str, width: int, height: int) -> None:
        await self._request("POST", f"/views/{view_id}/viewport", {"width": width, "height": height})

    async def set_user_control(self, view_id: str, held: bool) -> bool:
        """Takes the view for the user, or hands it back. False when the host has no such view."""
        try:
            await self._request("POST", f"/views/{view_id}/control", {"held": held})
        except BrowserHostError as exc:
            if str(exc) == "host_error":  # the host answers 404 for a view it has closed
                return False
            raise
        return True

    def discard(self, session_key: str) -> None:
        """Forget a cached handle that stopped answering, so the next ``view_for`` asks again."""
        handle = self._views.pop(session_key, None)
        if handle is not None:
            self._states.pop(handle.view_id, None)

    def state_of(self, session_key: str) -> dict[str, Any] | None:
        handle = self._views.get(session_key)
        return self._states.get(handle.view_id) if handle else None

    def user_controlled(self, session_key: str) -> bool:
        state = self.state_of(session_key)
        return bool(state and state.get("user_control"))

    def views(self) -> list[dict[str, Any]]:
        """Copies of every view state the host has reported, for the WebUI."""
        return [dict(state) for state in self._states.values()]

    async def frames(self, view_id: str, *, max_edge: int, fps: float) -> AsyncIterator[bytes]:
        """JPEG pictures of one view, until it closes or the connection drops.

        Raises when the host refuses the stream; the caller decides whether to try again.
        """
        base = self._descriptor.url.replace("http://", "ws://", 1)
        url = f"{base}/views/{view_id}/frames?max_edge={int(max_edge)}&fps={fps:g}"
        headers = {"Authorization": f"Bearer {self._descriptor.token}"}
        async with connect(
            url, additional_headers=headers, max_size=_MAX_FRAME_BYTES, open_timeout=5, proxy=None,
        ) as socket:
            async for message in socket:
                if isinstance(message, bytes):
                    yield message

    async def _stop_daemon(self, tracked: _TrackedDaemon) -> None:
        with contextlib.suppress(Exception):
            await self._close_daemon(
                tracked.npx_command, tracked.package, tracked.session_key, tracked.cwd,
            )

    def _pop_view_daemon(self, view_id: str) -> _TrackedDaemon | None:
        tracked = self._daemons.pop(view_id, None)
        if tracked is not None and not any(
            entry.session_key == tracked.session_key for entry in self._daemons.values()
        ):
            self._daemon_urls.pop(tracked.session_key, None)
        return tracked

    def _pop_session_daemons(self, session_key: str) -> list[_TrackedDaemon]:
        removed: list[_TrackedDaemon] = []
        for view_id, entry in list(self._daemons.items()):
            if entry.session_key == session_key:
                removed.append(self._daemons.pop(view_id))
        self._daemon_urls.pop(session_key, None)
        return removed

    def _forget(self, view_id: str) -> None:
        for key, handle in list(self._views.items()):
            if handle.view_id == view_id:
                del self._views[key]
        self._states.pop(view_id, None)
        tracked = self._pop_view_daemon(view_id)
        if tracked is not None:
            with contextlib.suppress(RuntimeError):
                task = asyncio.get_running_loop().create_task(self._stop_daemon(tracked))
                self._closing_daemons.add(task)
                task.add_done_callback(self._closing_daemons.discard)

    async def _request(
        self, method: str, path: str, body: dict[str, object] | None = None,
    ) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self._descriptor.token}"}
        try:
            async with httpx.AsyncClient(
                base_url=self._descriptor.url,
                timeout=_REQUEST_TIMEOUT_S,
                trust_env=False,
                transport=self._transport,
            ) as client:
                response = await client.request(method, path, headers=headers, json=body)
        except httpx.HTTPError:
            raise BrowserHostError("host_unreachable") from None
        if response.status_code in {401, 403}:
            # The host restarted with a new token, or this is not Kohaku's host.
            self._closed = True
            raise BrowserHostError("host_refused")
        if response.status_code == 409 and path.endswith("/viewport"):
            raise BrowserHostError("viewport_unavailable")
        if response.status_code == 503:
            raise BrowserHostError("view_limit")
        if response.status_code >= 400:
            raise BrowserHostError("host_error")
        if not response.content:
            return {}
        try:
            decoded: object = response.json()
        except ValueError:
            raise BrowserHostError("host_response_invalid") from None
        if not isinstance(decoded, dict):
            raise BrowserHostError("host_response_invalid")
        return cast(dict[str, Any], decoded)

    # ---- events

    def add_listener(self, listener: EventListener) -> Callable[[], None]:
        self._listeners.append(listener)
        return lambda: self._listeners.remove(listener) if listener in self._listeners else None

    def ensure_events(self) -> None:
        if self._events_task is None or self._events_task.done():
            self._events_task = asyncio.ensure_future(self._follow_events())

    async def _follow_events(self) -> None:
        delay = _BACKOFF_START_S
        url = self._descriptor.url.replace("http://", "ws://", 1) + "/events"
        headers = {"Authorization": f"Bearer {self._descriptor.token}"}
        while not self._closed and self.alive:
            try:
                async with connect(
                    url, additional_headers=headers, max_size=_MAX_EVENT_BYTES, open_timeout=5,
                    proxy=None,
                ) as socket:
                    async for message in socket:
                        delay = _BACKOFF_START_S  # only a stream that delivers counts as healthy
                        if isinstance(message, str):
                            self._on_message(message)
            except asyncio.CancelledError:
                raise
            except InvalidStatus as exc:
                if exc.response.status_code in {401, 403}:
                    self._closed = True  # a new token, or not Kohaku's host: as in ``_request``
                    return
                logger.debug("browser host event stream refused", exc_info=False)
            except Exception:
                logger.debug("browser host event stream dropped", exc_info=False)
            await asyncio.sleep(delay)
            delay = min(delay * 2, _BACKOFF_MAX_S)

    def _emit(self, data: dict[str, Any]) -> None:
        for listener in list(self._listeners):
            try:
                listener(data)
            except Exception:
                logger.exception("browser host listener failed")

    def _on_message(self, text: str) -> None:
        try:
            event: object = json.loads(text)
        except ValueError:
            return
        if not isinstance(event, dict):
            return
        data = cast(dict[str, Any], event)
        kind = data.get("type")
        if kind == "snapshot":
            self._apply_snapshot(data)
        elif kind in {"view_opened", "view_state", "user_control", "crashed"}:
            raw_view = data.get("view")
            if isinstance(raw_view, dict):
                view = cast(dict[str, Any], raw_view)
                if isinstance(view.get("view_id"), str):
                    self._states[cast(str, view["view_id"])] = view
        elif kind == "view_closed" and isinstance(data.get("view_id"), str):
            self._forget(cast(str, data["view_id"]))
        else:
            return
        self._emit(data)

    def _apply_snapshot(self, data: dict[str, Any]) -> None:
        views = data.get("views")
        current: dict[str, dict[str, Any]] = {}
        if isinstance(views, list):
            for item in cast(list[object], views):
                if not isinstance(item, dict):
                    continue
                view = cast(dict[str, Any], item)
                if isinstance(view.get("view_id"), str):
                    current[cast(str, view["view_id"])] = view
        # A reconnect may have missed closes: a view the host has reported before and no longer
        # lists is gone. A handle never confirmed by an event is not judged here: the snapshot
        # may simply predate its creation.
        for view_id in set(self._states) - set(current):
            self._notify_closed(view_id)
        self._states = current

    def _notify_closed(self, view_id: str) -> None:
        session_key = next((k for k, v in self._views.items() if v.view_id == view_id), "")
        self._forget(view_id)
        for listener in list(self._listeners):
            try:
                listener({"type": "view_closed", "view_id": view_id, "session_key": session_key})
            except Exception:
                logger.exception("browser host listener failed")

    def stop(self) -> None:
        """Stop following events. The host object is not reusable afterwards."""
        self._closed = True
        if self._events_task is not None:
            self._events_task.cancel()

    async def close(self) -> None:
        self._closed = True
        task = self._events_task
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        pending = list(self._closing_daemons)
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)


def configure_state_path(path: Path | None) -> None:
    """Tell this process which runtime state file is its own. Called once by the gateway."""
    global _state_path, _host
    _state_path = path
    _host = None


def current_host() -> DesktopBrowserHost | None:
    """The published host if there is a live one. Cheap enough to call before every command."""
    global _host
    if _state_path is None:
        return None
    from kohaku.desktop.browser_descriptor import read_descriptor

    descriptor = read_descriptor(_state_path)
    if descriptor is None:
        _drop_host()
        return None
    if _host is not None and (_host.descriptor != descriptor or not _host.alive):
        _drop_host()
    if _host is None:
        _host = DesktopBrowserHost(descriptor)
    return _host


async def close_session_browser(session_key: str) -> bool:
    """Close ``session_key``'s desktop browser view and daemon, if a host is published."""
    host = current_host()
    if host is None:
        return False
    try:
        return await host.close_session(session_key)
    except BrowserHostError:
        return False


def schedule_close_session_browser(session_key: str) -> None:
    """Fire-and-forget wrapper for synchronous deletion paths."""
    if current_host() is None:
        return
    with contextlib.suppress(RuntimeError):
        task = asyncio.get_running_loop().create_task(close_session_browser(session_key))
        _lifecycle_tasks.add(task)
        task.add_done_callback(_lifecycle_tasks.discard)


async def close_browser_host() -> None:
    """Gateway shutdown: drain lifecycle tasks and close the active host client."""
    global _host
    pending = list(_lifecycle_tasks)
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)
    host, _host = _host, None
    if host is not None:
        await host.close()


def _drop_host() -> None:
    global _host
    host, _host = _host, None
    if host is not None:
        host.stop()
