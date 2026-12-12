"""Live View (tile frames + lease state for the web UI) and FocusWatcher (focus pause).

Both hang off the one :class:`ComputerUseService` per gateway (DESIGN §7).

- LiveView captures only while some subscriber wants frames, in the service's own
  ``LIVE_VIEW_SESSION`` (never an agent's cua session). State events go to every
  subscriber, including state-only ones, and cost no capture.
- FocusWatcher polls the frontmost window once a second, only while a lease exists.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal, TypedDict

from loguru import logger

from kohaku.computer_use.service import ComputerUseService, LeaseEvent

TILE_MAX_EDGE = 640
FOCUS_POLL_S = 1.0
FOCUS_AWAY_S = 2.0

TileState = Literal["working", "paused", "foreground", "stopped", "released"]


class FrameEvent(TypedDict):
    window_id: str
    session: str
    jpeg_b64: str
    ts: float


class StateEvent(TypedDict):
    window_id: str
    session: str
    app: str
    title: str
    state: TileState


# (event name, payload). Event names follow the websocket's snake_case convention.
Sink = Callable[[str, FrameEvent | StateEvent], Awaitable[None]]
FRAME_EVENT = "computer_use_frame"
STATE_EVENT = "computer_use_state"

_CHANGE_STATE: dict[str, TileState] = {
    "acquired": "working", "resumed": "working", "background": "working",
    "paused": "paused", "foreground": "foreground",
    "stopped": "stopped", "released": "released",
}


@dataclass
class _Subscriber:
    sink: Sink
    frames: bool


class LiveView:
    def __init__(self, service: ComputerUseService, fps: float, *,
                 max_edge: int = TILE_MAX_EDGE, clock: Callable[[], float] = time.time) -> None:
        self._service = service
        self._interval = 1.0 / fps
        self._max_edge = max_edge
        self._clock = clock
        self._subs: list[_Subscriber] = []
        self._pending: list[StateEvent] = []
        self._refresh: set[str] = set()
        self._wake = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._closed = False
        service.observers.append(self._on_change)

    # -- subscribers -------------------------------------------------------

    def _wants_frames(self) -> bool:
        return any(s.frames for s in self._subs)

    async def subscribe(self, sink: Sink, *, frames: bool) -> None:
        """Add or update ``sink``; it gets a full state snapshot right away."""
        if self._closed:
            return
        current = next((s for s in self._subs if s.sink is sink), None)
        if current is None:
            self._subs.append(_Subscriber(sink, frames))
            for item in self._service.lease_snapshot():
                state: StateEvent = {"window_id": item["window_id"], "session": item["session"],
                                     "app": item["app"], "title": item["title"],
                                     "state": item["state"]}
                await self._deliver(sink, STATE_EVENT, state)
        else:
            current.frames = frames
        self._ensure_task()

    async def unsubscribe(self, sink: Sink) -> None:
        self._subs = [s for s in self._subs if s.sink is not sink]
        if not self._subs:
            await self._stop_task()
            self._pending.clear()
            self._refresh.clear()

    async def close(self) -> None:
        self._closed = True
        self._subs.clear()
        with contextlib.suppress(ValueError):
            self._service.observers.remove(self._on_change)
        await self._stop_task()

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    # -- service hook ------------------------------------------------------

    def _on_change(self, event: LeaseEvent) -> None:
        if not self._subs:
            return
        change = event["change"]
        if change == "acted":
            self._refresh.add(event["window_id"])
        else:
            self._pending.append({"window_id": event["window_id"], "session": event["session"],
                                  "app": event["app"], "title": event["title"],
                                  "state": _CHANGE_STATE[change]})
            if change == "acquired":
                self._refresh.add(event["window_id"])
        self._wake.set()

    # -- loop --------------------------------------------------------------

    def _ensure_task(self) -> None:
        if self._subs and not self.running:
            self._task = asyncio.create_task(self._run(), name="computer-use-live-view")

    async def _stop_task(self) -> None:
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def _deliver(self, sink: Sink, event: str, payload: FrameEvent | StateEvent) -> None:
        try:
            await sink(event, payload)
        except Exception as exc:  # a broken connection must not stop the loop
            logger.debug("computer_use live view: send failed: {}", exc)

    async def _broadcast(self, event: str, payload: FrameEvent | StateEvent, *,
                         frames_only: bool) -> None:
        for sub in list(self._subs):
            if not frames_only or sub.frames:
                await self._deliver(sub.sink, event, payload)

    async def _capture(self, key: str) -> None:
        try:
            tile = await self._service.capture_tile(key, self._max_edge)
        except Exception as exc:  # capture failures are skipped, never fatal
            logger.debug("computer_use live view: capture of {} failed: {}", key, exc)
            return
        if tile is None:
            return
        session, jpeg = tile
        frame: FrameEvent = {"window_id": key, "session": session,
                             "jpeg_b64": base64.b64encode(jpeg).decode("ascii"),
                             "ts": self._clock()}
        await self._broadcast(FRAME_EVENT, frame, frames_only=True)

    async def run_once(self, *, periodic: bool) -> None:
        """Flush state events, then capture: every lease on a tick, else just the
        windows that changed (after ``act`` / ``acquire``)."""
        pending, self._pending = self._pending, []
        for state in pending:
            await self._broadcast(STATE_EVENT, state, frames_only=False)
        keys = set(self._service.leased_keys()) if periodic else set(self._refresh)
        self._refresh.clear()
        if not self._wants_frames():
            return
        for key in sorted(keys):
            if key in self._service.leased_keys():
                await self._capture(key)

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        next_tick = loop.time()
        while self._subs:
            timeout = max(0.0, next_tick - loop.time())
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._wake.wait(), timeout)
            self._wake.clear()
            periodic = loop.time() >= next_tick
            if periodic:
                next_tick = loop.time() + self._interval
            try:
                await self.run_once(periodic=periodic)
            except Exception as exc:  # never let the loop die
                logger.debug("computer_use live view: refresh failed: {}", exc)


class FocusWatcher:
    """Pause a lease while the user has its window frontmost (``user_active``).

    Signal: cua 0.68.0 ``list_windows`` has no focused/active flag, so this uses the
    frontmost on-screen layer-0 window by ``z_index`` (cua's documented way to pick the
    frontmost window). Where ``z_index`` is unavailable (null) nothing is paused.
    """

    def __init__(self, service: ComputerUseService, *, poll_s: float = FOCUS_POLL_S,
                 away_s: float = FOCUS_AWAY_S,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._service = service
        self._poll_s = poll_s
        self._away_s = away_s
        self._clock = clock
        self._paused: set[str] = set()  # leases this watcher paused
        self._away_since: dict[str, float] = {}
        self._task: asyncio.Task[None] | None = None
        self._closed = False
        service.observers.append(self._on_change)

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def _on_change(self, event: LeaseEvent) -> None:
        if event["change"] in ("released", "stopped"):
            self._paused.discard(event["window_id"])
            self._away_since.pop(event["window_id"], None)
        if event["change"] == "acquired" and not self._closed and not self.running:
            self._task = asyncio.create_task(self._run(), name="computer-use-focus-watcher")

    async def poll_once(self) -> None:
        try:
            active = await self._service.active_window()
        except Exception as exc:  # signal unavailable this round; try again later
            logger.debug("computer_use focus watcher: list_windows failed: {}", exc)
            return
        now = self._clock()
        ours = self._service.foreground_running()
        for key in self._service.leased_keys():
            if key == active and not ours:
                self._away_since.pop(key, None)
                if not self._service.is_paused(key):
                    self._service.set_user_active(key, True)
                    self._paused.add(key)
            elif key in self._paused:
                since = self._away_since.setdefault(key, now)
                if now - since >= self._away_s:
                    self._service.set_user_active(key, False)
                    self._paused.discard(key)
                    self._away_since.pop(key, None)

    async def _run(self) -> None:
        try:
            while not self._closed and self._service.leased_keys():
                await self.poll_once()
                await asyncio.sleep(self._poll_s)
        finally:
            self._task = None
            self._paused.clear()
            self._away_since.clear()

    async def close(self) -> None:
        self._closed = True
        with contextlib.suppress(ValueError):
            self._service.observers.remove(self._on_change)
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
