"""Browser tiles for the Live View: Kohaku Desktop's in-app browser as a frame source.

The computer-use Live View (``kohaku.computer_use.live_view``) shows what the agent drives on the
user's screen. The agent's browser lives in Kohaku Desktop, which is another source of the same
tiles, so the WebUI's floating preview shows both with one set of events:

- ``computer_use_state`` with window id ``browser:<view_id>``, ``app`` "Browser" and the page title.
  The state is ``working``, ``paused`` while the user holds control and ``stopped`` for a crashed
  page; a closed view is ``released``.
- ``computer_use_frame`` with the same window id, only while some connection asked for frames.

This source works without ``computer_use``: the two are independent. Pictures come from the
host's ``/views/<id>/frames`` stream, which the gateway opens only while somebody watches and
closes when the last viewer leaves.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from kohaku.agent.browser_host import DesktopBrowserHost, current_host

logger = logging.getLogger(__name__)

STATE_EVENT = "computer_use_state"
FRAME_EVENT = "computer_use_frame"
WINDOW_PREFIX = "browser:"
TILE_MAX_EDGE = 1280
DEFAULT_FPS = 1.5
_REBIND_POLL_S = 2.0
_RETRY_START_S = 1.0
_RETRY_MAX_S = 10.0

Sink = Callable[[str, dict[str, Any]], Awaitable[None]]


def window_id(view_id: str) -> str:
    return f"{WINDOW_PREFIX}{view_id}"


def tile_state(view: dict[str, Any]) -> str:
    if view.get("crashed"):
        return "stopped"
    if view.get("user_control"):
        return "paused"
    return "working"


def state_event(view: dict[str, Any]) -> dict[str, Any]:
    title = view.get("title") or view.get("url") or ""
    return {
        "window_id": window_id(str(view["view_id"])),
        "session": str(view.get("session_key", "")),
        "app": "Browser",
        "title": str(title),
        "state": tile_state(view),
    }


@dataclass
class _Subscriber:
    sink: Sink
    watchers: int = 0  # state-only subscriptions
    viewers: int = 0  # subscriptions that want frames


class BrowserLiveSource:
    def __init__(
        self,
        *,
        host: Callable[[], DesktopBrowserHost | None] = current_host,
        fps: Callable[[], Awaitable[float]] | None = None,
        max_edge: int = TILE_MAX_EDGE,
        poll_seconds: float = _REBIND_POLL_S,
        retry_seconds: float = _RETRY_START_S,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._host = host
        self._fps = fps
        self._max_edge = max_edge
        self._poll_seconds = poll_seconds
        self._retry_seconds = retry_seconds
        self._clock = clock
        self._subs: dict[Any, _Subscriber] = {}
        self._bound: DesktopBrowserHost | None = None
        self._unbind: Callable[[], None] | None = None
        self._poller: asyncio.Task[None] | None = None
        self._tasks: set[asyncio.Task[None]] = set()
        # What each connection has been told, per view: the last state event sent.
        self._told: dict[Any, dict[str, dict[str, Any]]] = {}
        self._pumps: dict[str, asyncio.Task[None]] = {}
        self._frame_fps: float | None = None

    # ---- subscriptions

    def subscriber_count(self, connection: Any) -> tuple[int, int]:
        sub = self._subs.get(connection)
        return (sub.watchers, sub.viewers) if sub else (0, 0)

    @property
    def streaming(self) -> bool:
        return any(not task.done() for task in self._pumps.values())

    async def subscribe(self, connection: Any, sink: Sink, *, frames: bool) -> None:
        sub = self._subs.get(connection)
        if sub is None:
            sub = self._subs[connection] = _Subscriber(sink)
            self._told[connection] = {}
        if frames:
            sub.viewers += 1
        else:
            sub.watchers += 1
        self._rebind()
        self._ensure_poller()
        await self._reconcile()

    async def unsubscribe(self, connection: Any, *, frames: bool) -> None:
        sub = self._subs.get(connection)
        if sub is None:
            return
        if frames:
            sub.viewers = max(0, sub.viewers - 1)
        else:
            sub.watchers = max(0, sub.watchers - 1)
        if sub.viewers == 0 and sub.watchers == 0:
            self._drop(connection)
        await self._reconcile()

    async def cleanup_connection(self, connection: Any) -> None:
        if connection in self._subs:
            self._drop(connection)
            await self._reconcile()

    def _drop(self, connection: Any) -> None:
        self._subs.pop(connection, None)
        self._told.pop(connection, None)

    async def close(self) -> None:
        self._subs.clear()
        self._told.clear()
        await self._release()

    # ---- host binding

    def _rebind(self) -> bool:
        host = self._host()
        if host is self._bound:
            return False
        if self._unbind is not None:
            self._unbind()
        self._bound, self._unbind = host, None
        if host is not None:
            host.ensure_events()
            self._unbind = host.add_listener(self._on_host_event)
        return True

    def _on_host_event(self, _event: dict[str, Any]) -> None:
        with contextlib.suppress(RuntimeError):
            task = asyncio.get_running_loop().create_task(self._reconcile())
            # The loop holds tasks weakly: keep this one until it is done.
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    def _ensure_poller(self) -> None:
        if self._poller is None or self._poller.done():
            self._poller = asyncio.ensure_future(self._poll())

    async def _poll(self) -> None:
        # Desktop may publish its host after the WebUI subscribed, or restart with a new one.
        while self._subs:
            await asyncio.sleep(self._poll_seconds)
            if self._rebind():
                await self._reconcile()

    async def _release(self) -> None:
        if self._poller is not None:
            self._poller.cancel()
            self._poller = None
        if self._unbind is not None:
            self._unbind()
        self._bound, self._unbind = None, None
        await self._stop_pumps(set())

    # ---- state

    def _views(self) -> dict[str, dict[str, Any]]:
        if self._bound is None:
            return {}
        return {
            str(view["view_id"]): view
            for view in self._bound.views()
            if isinstance(view.get("view_id"), str)
        }

    async def _reconcile(self) -> None:
        """Bring every connection and the frame streams in line with the host's views."""
        if not self._subs:
            await self._release()
            return
        views = self._views()
        for connection, sub in list(self._subs.items()):
            told = self._told.setdefault(connection, {})
            for view_id, view in views.items():
                event = state_event(view)
                if told.get(view_id) != event:
                    told[view_id] = event
                    await self._send(connection, sub, STATE_EVENT, event)
            for view_id in [known for known in told if known not in views]:
                previous = told.pop(view_id)
                released = {**previous, "state": "released"}
                await self._send(connection, sub, STATE_EVENT, released)
        for view_id in [view_id for view_id, task in self._pumps.items() if task.done()]:
            del self._pumps[view_id]  # ended on its own; started again below if still wanted
        wanted: set[str] = set()
        if any(sub.viewers > 0 for sub in self._subs.values()):
            wanted = {view_id for view_id, view in views.items() if not view.get("crashed")}
        await self._stop_pumps(wanted)
        for view_id in wanted - self._pumps.keys():
            self._pumps[view_id] = asyncio.create_task(
                self._pump(view_id), name=f"browser-live-view-{view_id}")

    async def _send(self, connection: Any, sub: _Subscriber, event: str, payload: dict[str, Any]) -> None:
        try:
            await sub.sink(event, dict(payload))
        except Exception as exc:  # a broken connection must not stop the others
            logger.debug("browser live view: send to %r failed: %s", connection, exc)

    # ---- frames

    async def _stop_pumps(self, keep: set[str]) -> None:
        stale = [view_id for view_id in self._pumps if view_id not in keep]
        tasks = [self._pumps.pop(view_id) for view_id in stale]
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    async def _fps_value(self) -> float:
        if self._frame_fps is None:
            try:
                self._frame_fps = await self._fps() if self._fps is not None else DEFAULT_FPS
            except Exception as exc:  # an unreadable config is not worth losing the preview for
                logger.debug("browser live view: fps unavailable: %s", exc)
                self._frame_fps = DEFAULT_FPS
        return self._frame_fps

    async def _pump(self, view_id: str) -> None:
        delay = self._retry_seconds
        while True:
            host = self._bound
            if host is None:
                return
            try:
                fps = await self._fps_value()
                async for jpeg in host.frames(view_id, max_edge=self._max_edge, fps=fps):
                    delay = self._retry_seconds
                    await self._broadcast_frame(view_id, jpeg)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # No detail beyond the type: a URL here would carry a token.
                logger.debug("browser live view: frames for %s ended (%s)", view_id, type(exc).__name__)
            await asyncio.sleep(delay)
            delay = min(delay * 2, _RETRY_MAX_S)
            if view_id not in self._views():
                return

    async def _broadcast_frame(self, view_id: str, jpeg: bytes) -> None:
        view = self._views().get(view_id)
        if view is None:
            return
        payload: dict[str, Any] = {
            "window_id": window_id(view_id),
            "session": str(view.get("session_key", "")),
            "jpeg_b64": base64.b64encode(jpeg).decode("ascii"),
            "ts": self._clock(),
        }
        for connection, sub in list(self._subs.items()):
            if sub.viewers > 0:
                await self._send(connection, sub, FRAME_EVENT, payload)
