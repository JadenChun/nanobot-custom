"""WebUI computer-use envelopes: Live View subscriptions and Stop.

The WebSocket channel owns transport; this module owns the four client actions
(snake_case like every other WebUI envelope type):

- ``computer_use_subscribe {frames?: bool}`` / ``computer_use_unsubscribe {frames?: bool}``:
  counted per connection. ``frames: false`` is a state-only watch (no capture) so the
  UI can show the panel entry only when there is activity; ``frames`` (default true)
  also asks for tile frames. Cleaned up on disconnect.
- ``computer_use_stop {session}`` / ``computer_use_stop_all``: the panel's Stop buttons.

Server events are ``computer_use_state`` and ``computer_use_frame`` (see
``kohaku.computer_use.live_view``). Only authenticated WebUI connections may use these.
When ``computer_use`` is disabled or its extra is missing, there are no windows to show; the
subscription still serves Kohaku Desktop's browser tiles (``kohaku.webui.browser_live``), which
use the same events with window ids ``browser:<view_id>``.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypedDict

from loguru import logger

from kohaku.webui.browser_live import BrowserLiveSource

if TYPE_CHECKING:
    from kohaku.computer_use.live_view import FrameEvent, LiveView, StateEvent
    from kohaku.computer_use.service import ComputerUseService

COMPUTER_USE_TYPES = frozenset({
    "computer_use_subscribe", "computer_use_unsubscribe",
    "computer_use_stop", "computer_use_stop_all",
})
_MAX_SESSION_LENGTH = 256
# A phone watches over a private network link: at most one picture a second per window.
MOBILE_FRAME_INTERVAL_S = 1.0
_INVALID = "invalid_computer_use_payload"


class ComputerUseCommand(TypedDict):
    action: Literal["subscribe", "unsubscribe", "stop", "stop_all"]
    frames: bool
    session: str | None


def parse_computer_use_envelope(envelope: dict[str, Any]) -> ComputerUseCommand | None:
    """Validate one inbound envelope at the edge; None when it is malformed."""
    kind = envelope.get("type")
    if getattr(envelope, "duplicate_keys", None):
        return None
    keys = set(envelope)
    if kind in ("computer_use_subscribe", "computer_use_unsubscribe"):
        frames = envelope.get("frames", True)
        if keys - {"type", "frames"} or not isinstance(frames, bool):
            return None
        action: Literal["subscribe", "unsubscribe"] = (
            "subscribe" if kind == "computer_use_subscribe" else "unsubscribe")
        return {"action": action, "frames": frames, "session": None}
    if kind == "computer_use_stop":
        session = envelope.get("session")
        if keys - {"type", "session"} or not isinstance(session, str) \
                or not session.strip() or len(session) > _MAX_SESSION_LENGTH:
            return None
        return {"action": "stop", "frames": False, "session": session}
    if kind == "computer_use_stop_all":
        if keys - {"type"}:
            return None
        return {"action": "stop_all", "frames": False, "session": None}
    return None


SendEvent = Callable[[Any, str, dict[str, Any]], Awaitable[None]]


@dataclass
class _Subscription:
    sink: Callable[[str, FrameEvent | StateEvent], Awaitable[None]]
    watchers: int = 0  # state-only subscriptions
    viewers: int = 0  # subscriptions that want frames


async def _configured_fps(config_path: Path | None) -> float:
    from kohaku.config.loader import load_config

    config = await asyncio.to_thread(load_config, config_path)
    return float(config.tools.computer_use.live_view_fps)


async def _default_live_view(config_path: Path | None) -> LiveView | None:
    from kohaku.agent.tools.computer_use import live_view_for
    from kohaku.config.loader import load_config

    config = await asyncio.to_thread(load_config, config_path)
    return live_view_for(config.tools.computer_use)


def _default_service() -> ComputerUseService | None:
    from kohaku.agent.tools.computer_use import shared_computer_use

    return shared_computer_use()


class ComputerUseWire:
    def __init__(
        self,
        send_event: SendEvent,
        *,
        trusted: Callable[[Any], bool],
        live_view: Callable[[], Awaitable[LiveView | None]],
        service: Callable[[], ComputerUseService | None] = _default_service,
        browser: BrowserLiveSource | None = None,
        frame_interval: Callable[[Any], float] = lambda _connection: 0.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._send = send_event
        self._frame_interval = frame_interval
        self._clock = clock
        self._browser = browser if browser is not None else BrowserLiveSource()
        self._trusted = trusted
        self._live_view = live_view
        self._service = service
        self._subs: dict[Any, _Subscription] = {}

    @classmethod
    def for_config_path(
        cls, send_event: SendEvent, *, trusted: Callable[[Any], bool],
        config_path: Callable[[], Path | None],
        frame_interval: Callable[[Any], float] = lambda _connection: 0.0,
    ) -> ComputerUseWire:
        return cls(send_event, trusted=trusted,
                   live_view=lambda: _default_live_view(config_path()),
                   browser=BrowserLiveSource(fps=lambda: _configured_fps(config_path())),
                   frame_interval=frame_interval)

    def subscriber_count(self, connection: Any) -> tuple[int, int]:
        sub = self._subs.get(connection)
        return (sub.watchers, sub.viewers) if sub else (0, 0)

    async def handle(self, connection: Any, envelope: dict[str, Any]) -> None:
        if not self._trusted(connection):
            await self._send(connection, "error", {"detail": "access_denied"})
            return
        command = parse_computer_use_envelope(envelope)
        if command is None:
            await self._send(connection, "error", {"detail": _INVALID})
            return
        action = command["action"]
        if action == "subscribe":
            await self._subscribe(connection, frames=command["frames"])
        elif action == "unsubscribe":
            await self._unsubscribe(connection, frames=command["frames"])
        else:
            service = self._service()
            if service is None:
                return  # nothing running, nothing to stop
            if action == "stop_all":
                await service.stop_all()
            elif command["session"] in service.sessions():
                # Unknown sessions are ignored so a stale tile can't pre-stop a future run.
                await service.stop(command["session"] or "")

    def _sink(self, connection: Any) -> Callable[[str, Mapping[str, Any]], Awaitable[None]]:
        last_frame: dict[str, float] = {}

        async def sink(event: str, payload: Mapping[str, Any]) -> None:
            if event == "computer_use_frame":
                # Frames are whole pictures, so a slow link just sees fewer of them.
                interval = self._frame_interval(connection)
                window = str(payload.get("window_id", ""))
                now = self._clock()
                if interval > 0 and now - last_frame.get(window, -interval) < interval:
                    return
                last_frame[window] = now
            await self._send(connection, event, dict(payload))

        return sink

    async def _subscribe(self, connection: Any, *, frames: bool) -> None:
        await self._browser.subscribe(connection, self._sink(connection), frames=frames)
        try:
            live = await self._live_view()
        except Exception:
            # Unwind, so a failed subscribe does not keep a browser stream counted until disconnect.
            await self._browser.unsubscribe(connection, frames=frames)
            raise
        if live is None:
            return  # computer_use disabled or not installed: only the browser tiles remain
        sub = self._subs.get(connection)
        if sub is None:
            sub = self._subs[connection] = _Subscription(self._sink(connection))
        if frames:
            sub.viewers += 1
        else:
            sub.watchers += 1
        await live.subscribe(sub.sink, frames=sub.viewers > 0)

    async def _unsubscribe(self, connection: Any, *, frames: bool) -> None:
        await self._browser.unsubscribe(connection, frames=frames)
        sub = self._subs.get(connection)
        if sub is None:
            return
        if frames:
            sub.viewers = max(0, sub.viewers - 1)
        else:
            sub.watchers = max(0, sub.watchers - 1)
        live = await self._live_view()
        if sub.viewers == 0 and sub.watchers == 0:
            self._subs.pop(connection, None)
            if live is not None:
                await live.unsubscribe(sub.sink)
        elif live is not None:
            await live.subscribe(sub.sink, frames=sub.viewers > 0)

    async def cleanup_connection(self, connection: Any) -> None:
        try:
            await self._browser.cleanup_connection(connection)
        except Exception as exc:  # disconnect cleanup must not fail the transport
            logger.debug("computer_use: browser cleanup failed: {}", exc)
        sub = self._subs.pop(connection, None)
        if sub is None:
            return
        try:
            live = await self._live_view()
            if live is not None:
                await live.unsubscribe(sub.sink)
        except Exception as exc:  # disconnect cleanup must not fail the transport
            logger.debug("computer_use: cleanup failed: {}", exc)
