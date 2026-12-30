"""WebUI browser-view envelopes: state, session-scoped frames, control, and close.

Client envelopes (snake_case like every other WebUI type):

- ``browser_view_subscribe`` / ``browser_view_unsubscribe``, counted per connection and cleaned
  up on disconnect.
- ``browser_view_frames_subscribe {session}`` / ``browser_view_frames_unsubscribe {session}``:
  counted per ``(connection, session)``. The gateway opens ``/views/<id>/frames`` only for views
  whose session has at least one active frame subscriber and is not crashed, and delivers
  ``browser_view_frame {view_id, session, jpeg_b64, ts}`` only to connections watching that
  session.
- ``browser_take_control {session, held}``: take the session's page for the user (``held``
  true, the agent pauses) or hand it back. Desktop does this through its own bridge; this is
  the way for a client that is not in the Desktop app, such as Mobile.
- ``browser_close {session}``: close the session's browser view and stop its agent-browser daemon.

The server state event is ``browser_view_state {available, views}``. It always carries the full
list, so a client never reconciles deltas: it is sent on subscribe and after every change the host
reports. ``available`` is false when no Desktop host is published. Only authenticated WebUI
connections may use these; the page's CDP URL and every token stay in the gateway.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any, Literal

from kohaku.agent.browser_host import DesktopBrowserHost, current_host

logger = logging.getLogger(__name__)

BROWSER_VIEW_TYPES = frozenset({
    "browser_view_subscribe",
    "browser_view_unsubscribe",
    "browser_view_frames_subscribe",
    "browser_view_frames_unsubscribe",
    "browser_take_control",
    "browser_close",
})
_MAX_SESSION_LENGTH = 256
_PUBLIC_FIELDS = (
    "view_id", "session_key", "url", "title", "loading",
    "can_go_back", "can_go_forward", "user_control", "crashed",
    "last_used_at",
)
TILE_MAX_EDGE = 1280
DEFAULT_FPS = 1.5
_REBIND_POLL_S = 2.0
_RETRY_START_S = 1.0
_RETRY_MAX_S = 10.0

BrowserLifecycleState = Literal["working", "idle", "paused", "crashed"]
SendEvent = Callable[[Any, str, dict[str, Any]], Awaitable[None]]


def _valid_session(value: object) -> str | None:
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > _MAX_SESSION_LENGTH
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in value)
    ):
        return None
    return value


def parse_browser_view_envelope(envelope: dict[str, Any]) -> str | None:
    """``subscribe`` or ``unsubscribe``; None when the envelope is malformed."""
    kind = envelope.get("type")
    if set(envelope) - {"type"}:
        return None
    if kind == "browser_view_subscribe":
        return "subscribe"
    if kind == "browser_view_unsubscribe":
        return "unsubscribe"
    return None


def parse_browser_frames_envelope(
    envelope: dict[str, Any],
) -> tuple[Literal["subscribe", "unsubscribe"], str] | None:
    """``(action, session)`` for frame subscribe/unsubscribe; None when malformed."""
    kind = envelope.get("type")
    if set(envelope) - {"type", "session"}:
        return None
    session = _valid_session(envelope.get("session"))
    if session is None:
        return None
    if kind == "browser_view_frames_subscribe":
        return "subscribe", session
    if kind == "browser_view_frames_unsubscribe":
        return "unsubscribe", session
    return None


def parse_take_control(envelope: dict[str, Any]) -> tuple[str, bool] | None:
    """``(session, held)`` for a well-formed ``browser_take_control``; None otherwise."""
    held = envelope.get("held")
    session = _valid_session(envelope.get("session"))
    if (
        envelope.get("type") != "browser_take_control"
        or set(envelope) - {"type", "session", "held"}
        or session is None
        or not isinstance(held, bool)
    ):
        return None
    return session, held


def parse_browser_close(envelope: dict[str, Any]) -> str | None:
    """``session`` for a well-formed ``browser_close``; None otherwise."""
    if envelope.get("type") != "browser_close" or set(envelope) - {"type", "session"}:
        return None
    return _valid_session(envelope.get("session"))


def view_lifecycle_state(view: Mapping[str, Any], *, active: bool) -> BrowserLifecycleState:
    if view.get("crashed"):
        return "crashed"
    if view.get("user_control"):
        return "paused"
    if view.get("loading") or active:
        return "working"
    return "idle"


def public_views(host: DesktopBrowserHost | None) -> list[dict[str, Any]]:
    if host is None:
        return []
    result: list[dict[str, Any]] = []
    for view in host.views():
        public = {name: view[name] for name in _PUBLIC_FIELDS if name in view}
        session_key = str(view.get("session_key", ""))
        public["state"] = view_lifecycle_state(view, active=host.is_active(session_key))
        result.append(public)
    return result


async def _configured_fps(config_path: Path | None) -> float:
    from kohaku.config.loader import load_config

    config = await asyncio.to_thread(load_config, config_path)
    return float(config.tools.computer_use.live_view_fps)


class BrowserViewWire:
    def __init__(
        self,
        send_event: SendEvent,
        *,
        trusted: Callable[[Any], bool],
        host: Callable[[], DesktopBrowserHost | None] = current_host,
        poll_seconds: float = _REBIND_POLL_S,
        fps: Callable[[], Awaitable[float]] | None = None,
        max_edge: int = TILE_MAX_EDGE,
        frame_interval: Callable[[Any], float] = lambda _connection: 0.0,
        retry_seconds: float = _RETRY_START_S,
        clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._send = send_event
        self._trusted = trusted
        self._host = host
        self._poll_seconds = poll_seconds
        self._fps = fps
        self._max_edge = max_edge
        self._frame_interval = frame_interval
        self._retry_seconds = retry_seconds
        self._clock = clock
        self._monotonic = monotonic
        self._subs: dict[Any, int] = {}
        self._frame_subs: dict[Any, dict[str, int]] = {}
        self._last_frame: dict[Any, dict[str, float]] = {}
        self._pumps: dict[str, asyncio.Task[None]] = {}
        self._frame_fps: float | None = None
        self._bound: DesktopBrowserHost | None = None
        self._unbind: Callable[[], None] | None = None
        self._poller: asyncio.Task[None] | None = None
        self._tasks: set[asyncio.Task[None]] = set()

    @classmethod
    def for_config_path(
        cls,
        send_event: SendEvent,
        *,
        trusted: Callable[[Any], bool],
        config_path: Callable[[], Path | None],
        frame_interval: Callable[[Any], float] = lambda _connection: 0.0,
    ) -> BrowserViewWire:
        return cls(
            send_event,
            trusted=trusted,
            fps=lambda: _configured_fps(config_path()),
            frame_interval=frame_interval,
        )

    def subscriber_count(self, connection: Any) -> int:
        return self._subs.get(connection, 0)

    def frame_subscriber_count(self, connection: Any, session: str) -> int:
        return self._frame_subs.get(connection, {}).get(session, 0)

    @property
    def streaming(self) -> bool:
        return any(not task.done() for task in self._pumps.values())

    async def handle(self, connection: Any, envelope: dict[str, Any]) -> None:
        if not self._trusted(connection):
            await self._send(connection, "error", {"detail": "access_denied"})
            return
        kind = envelope.get("type")
        if kind == "browser_take_control":
            await self._take_control(connection, envelope)
            return
        if kind == "browser_close":
            await self._close_view(connection, envelope)
            return
        if kind in ("browser_view_frames_subscribe", "browser_view_frames_unsubscribe"):
            await self._handle_frames(connection, envelope)
            return
        action = parse_browser_view_envelope(envelope)
        if action is None:
            await self._send(connection, "error", {"detail": "invalid_browser_view_payload"})
            return
        if action == "subscribe":
            self._subs[connection] = self._subs.get(connection, 0) + 1
            self._rebind()
            self._ensure_poller()
            await self._push(connection)
            return
        count = self._subs.get(connection, 0) - 1
        if count > 0:
            self._subs[connection] = count
        else:
            self._subs.pop(connection, None)
            self._release_if_idle()

    async def _handle_frames(self, connection: Any, envelope: dict[str, Any]) -> None:
        parsed = parse_browser_frames_envelope(envelope)
        if parsed is None:
            await self._send(connection, "error", {"detail": "invalid_browser_view_payload"})
            return
        action, session = parsed
        if action == "subscribe":
            counts = self._frame_subs.setdefault(connection, {})
            counts[session] = counts.get(session, 0) + 1
            self._rebind()
            self._ensure_poller()
            await self._reconcile_pumps()
            return
        counts = self._frame_subs.get(connection)
        if counts is None or session not in counts:
            return
        remaining = counts[session] - 1
        if remaining > 0:
            counts[session] = remaining
        else:
            counts.pop(session, None)
            if not counts:
                self._frame_subs.pop(connection, None)
                self._last_frame.pop(connection, None)
        await self._reconcile_pumps()
        self._release_if_idle()

    async def _take_control(self, connection: Any, envelope: dict[str, Any]) -> None:
        parsed = parse_take_control(envelope)
        if parsed is None:
            await self._send(connection, "error", {"detail": "invalid_browser_view_payload"})
            return
        session, held = parsed
        host = self._host()
        view_id = host.view_id_for_session(session) if host is not None else None
        if host is None or not isinstance(view_id, str):
            await self._send(connection, "error", {"detail": "browser_view_unavailable"})
            return
        try:
            done = await host.set_user_control(view_id, held)
        except Exception:  # the host went away; the state event follows from its own channel
            done = False
        if not done:
            await self._send(connection, "error", {"detail": "browser_view_unavailable"})

    async def _close_view(self, connection: Any, envelope: dict[str, Any]) -> None:
        session = parse_browser_close(envelope)
        if session is None:
            await self._send(connection, "error", {"detail": "invalid_browser_view_payload"})
            return
        host = self._host()
        if host is None:
            await self._send(connection, "error", {"detail": "browser_view_unavailable"})
            return
        try:
            await host.close_session(session)
        except Exception:
            await self._send(connection, "error", {"detail": "browser_view_unavailable"})
            return
        self._rebind()
        await self._reconcile_pumps()
        if self._subs:
            await self._push_all()

    async def cleanup_connection(self, connection: Any) -> None:
        self._subs.pop(connection, None)
        self._frame_subs.pop(connection, None)
        self._last_frame.pop(connection, None)
        await self._reconcile_pumps()
        self._release_if_idle()

    async def close(self) -> None:
        self._subs.clear()
        self._frame_subs.clear()
        self._last_frame.clear()
        await self._stop_pumps(set())
        self._release_if_idle()

    # ---- host binding

    def _has_subscribers(self) -> bool:
        return bool(self._subs or self._frame_subs)

    def _rebind(self) -> bool:
        """Follow the host that is published now. True when the host changed."""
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
            task = asyncio.get_running_loop().create_task(self._on_change())
            # The loop holds tasks weakly: keep this one until it is done.
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def _on_change(self) -> None:
        if self._subs:
            await self._push_all()
        await self._reconcile_pumps()
        self._release_if_idle()

    def _ensure_poller(self) -> None:
        if self._poller is None or self._poller.done():
            self._poller = asyncio.ensure_future(self._poll())

    async def _poll(self) -> None:
        # Desktop may publish its host after the WebUI subscribed, or restart with a new one.
        while self._has_subscribers():
            await asyncio.sleep(self._poll_seconds)
            if self._rebind():
                if self._subs:
                    await self._push_all()
                await self._reconcile_pumps()

    def _release_if_idle(self) -> None:
        if self._has_subscribers():
            return
        if self._poller is not None:
            self._poller.cancel()
            self._poller = None
        if self._unbind is not None:
            self._unbind()
        self._bound, self._unbind = None, None

    # ---- events

    def _payload(self) -> dict[str, Any]:
        return {"available": self._bound is not None, "views": public_views(self._bound)}

    async def _push(self, connection: Any) -> None:
        await self._send(connection, "browser_view_state", self._payload())

    async def _push_all(self) -> None:
        payload = self._payload()
        for connection in list(self._subs):
            try:
                await self._send(connection, "browser_view_state", dict(payload))
            except Exception:
                self._subs.pop(connection, None)
        self._release_if_idle()

    # ---- session-scoped frame streaming

    def _views_by_id(self) -> dict[str, dict[str, Any]]:
        if self._bound is None:
            return {}
        return {
            str(view["view_id"]): view
            for view in self._bound.views()
            if isinstance(view.get("view_id"), str)
        }

    def _wanted_view_ids(self) -> set[str]:
        wanted_sessions = {
            session
            for counts in self._frame_subs.values()
            for session, count in counts.items()
            if count > 0
        }
        if not wanted_sessions:
            return set()
        return {
            view_id
            for view_id, view in self._views_by_id().items()
            if not view.get("crashed") and view.get("session_key") in wanted_sessions
        }

    async def _reconcile_pumps(self) -> None:
        for view_id in [view_id for view_id, task in self._pumps.items() if task.done()]:
            del self._pumps[view_id]
        wanted = self._wanted_view_ids()
        await self._stop_pumps(wanted)
        for view_id in wanted - self._pumps.keys():
            self._pumps[view_id] = asyncio.create_task(
                self._pump(view_id), name=f"browser-view-frames-{view_id}",
            )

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
                logger.debug("browser view: fps unavailable: %s", exc)
                self._frame_fps = DEFAULT_FPS
        return self._frame_fps

    async def _pump(self, view_id: str) -> None:
        delay = self._retry_seconds
        while True:
            host = self._bound
            if host is None or view_id not in self._wanted_view_ids():
                return
            try:
                fps = await self._fps_value()
                async for jpeg in host.frames(view_id, max_edge=self._max_edge, fps=fps):
                    delay = self._retry_seconds
                    await self._broadcast_frame(view_id, jpeg)
                    if view_id not in self._wanted_view_ids():
                        return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # No detail beyond the type: a URL here would carry a token.
                logger.debug("browser view: frames for %s ended (%s)", view_id, type(exc).__name__)
            await asyncio.sleep(delay)
            delay = min(delay * 2, _RETRY_MAX_S)
            if view_id not in self._wanted_view_ids():
                return

    async def _broadcast_frame(self, view_id: str, jpeg: bytes) -> None:
        view = self._views_by_id().get(view_id)
        if view is None:
            return
        session = str(view.get("session_key", ""))
        payload: dict[str, Any] = {
            "view_id": view_id,
            "session": session,
            "jpeg_b64": base64.b64encode(jpeg).decode("ascii"),
            "ts": self._clock(),
        }
        for connection, counts in list(self._frame_subs.items()):
            if counts.get(session, 0) <= 0:
                continue
            interval = self._frame_interval(connection)
            if interval > 0:
                now = self._monotonic()
                last = self._last_frame.setdefault(connection, {})
                if now - last.get(view_id, -interval) < interval:
                    continue
                last[view_id] = now
            try:
                await self._send(connection, "browser_view_frame", dict(payload))
            except Exception as exc:  # a broken connection must not stop the others
                logger.debug("browser view: frame send to %r failed: %s", connection, exc)
                self._frame_subs.pop(connection, None)
                self._last_frame.pop(connection, None)
