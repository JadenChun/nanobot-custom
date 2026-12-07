"""ComputerUseService: leases, refs, Stop, protected targets and audit around one cua worker.

One service per gateway. Every Kohaku session maps to one named cua session.
State is in memory only. See docs/computer-use/DESIGN.md §4–§8.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from kohaku.computer_use.cua_adapter import (
    HOST_BUNDLE_ID,
    ActionOutcome,
    ActKind,
    ActRequest,
    CuaAdapter,
    CuaToolError,
    CuaUnavailableError,
    PermissionStatus,
    WindowInfo,
    WindowState,
)
from kohaku.config.schema import ComputerUseConfig

ErrorCode = Literal[
    "window_busy", "not_leased", "user_active", "stale_ref", "foreground_busy",
    "protected_target", "stopped", "permission_required", "unavailable",
]

# cua codes that mean "this window no longer exists" → the lease is released.
_WINDOW_GONE_CODES = frozenset({"window_id_not_found", "window_not_found", "process_not_found"})
_STALE_CODES = frozenset({"stale_element_token"})
_JPEG_STEPS: tuple[tuple[float, int], ...] = ((1.0, 85), (1.0, 60), (0.75, 50), (0.5, 40))
_WAIT_POLL_S = 0.5
_WAIT_MAX_S = 30.0
_AUDIT_ROTATE_BYTES = 5_000_000
# Live View captures run in their own cua session so tile refreshes never stale an
# agent session's element tokens or reset its pixel space (SPIKE-S2 §6).
LIVE_VIEW_SESSION = "kohaku-liveview"
_LIVE_JPEG_QUALITY = 60
# After our own foreground action, cua restores the previous app; give the window
# manager a moment so FocusWatcher doesn't read our raise as the user's focus.
_FOREGROUND_GRACE_S = 1.0

LeaseChange = Literal["acquired", "released", "stopped", "paused", "resumed",
                      "foreground", "background", "acted"]


class ComputerUseError(Exception):
    """A Kohaku-level refusal. ``code`` is one of the design §4 codes, or a cua code passed through."""

    def __init__(self, code: str, message: str, *, held_by: str | None = None) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.held_by = held_by


class WindowEntry(TypedDict):
    window_id: str
    app: str
    title: str
    pid: int
    on_screen: bool
    held_by: str | None


class ElementRef(TypedDict):
    ref: str | None  # None: read-only row (static text); can't be acted on
    role: str
    label: str | None
    value: str | None


class Observation(TypedDict):
    window_id: str
    snapshot: str
    app: str | None
    title: str | None
    elements: list[ElementRef]
    image: bytes | None
    image_mime: str | None
    image_width: int | None
    image_height: int | None
    note: NotRequired[str]


class StatusReport(TypedDict):
    platform: str | None
    accessibility: bool | None
    screen_recording: bool | None
    permission_owner: str | None
    held_windows: list[str]
    hints: list[str]


_PERMISSION_LABELS = {
    "accessibility": ("Accessibility", "Accessibility"),
    "screen_recording": ("Screen Recording", "Screen & System Audio Recording"),
}


def owner_name(status: PermissionStatus | None) -> str:
    owner = status["owner"] if status is not None else None
    if owner == HOST_BUNDLE_ID:
        return "Kohaku"
    return owner or "the app that started the Kohaku gateway"


def permission_hint(status: PermissionStatus | None, missing: str) -> str:
    """One-line, user-facing fix for a missing macOS grant."""
    label, pane = _PERMISSION_LABELS[missing]
    name = owner_name(status)
    hint = (
        f"{label} is not granted to {name}. Tell the user: System Settings > Privacy & "
        f"Security > {pane}, turn on {name} (if it already looks on, remove it with '-' and "
        f"add it again), then fully quit and reopen {name}."
    )
    if status is not None and status["owner"] and status["owner"] != HOST_BUNDLE_ID:
        hint += (
            f" The gateway is not running under the Kohaku desktop app, so macOS credits "
            f"its permissions to {name}; start Kohaku from the desktop app instead."
        )
    return hint


def missing_permissions(status: PermissionStatus | None) -> list[str]:
    if status is None or status["platform"] != "darwin":
        return []
    return [name for name in ("accessibility", "screen_recording") if status[name] is False]


class ActResult(TypedDict):
    outcome: ActionOutcome
    snapshot: Observation | None


class OpenAppResult(TypedDict):
    pid: int | None
    window_ids: list[str]


class WaitResult(TypedDict):
    status: Literal["met", "timeout"]
    note: str


class Point(TypedDict):
    x: float
    y: float


class LeaseEvent(TypedDict):
    """A lease change, for Live View / FocusWatcher. Never carries typed text."""

    change: LeaseChange
    window_id: str
    session: str
    app: str
    title: str


class LeaseSnapshot(TypedDict):
    window_id: str
    session: str
    app: str
    title: str
    state: Literal["working", "paused", "foreground"]


def window_key(pid: int, window_id: int) -> str:
    return f"{pid}:{window_id}"


def parse_window_key(key: str) -> tuple[int, int]:
    pid_text, sep, wid_text = key.partition(":")
    if not sep or not pid_text.isdigit() or not wid_text.isdigit():
        raise ValueError(f"invalid window_id {key!r}; expected '<pid>:<window id>' from list_windows")
    return int(pid_text), int(wid_text)


def jpeg_size(data: bytes) -> tuple[int, int] | None:
    """Read (width, height) from a JPEG SOF marker without decoding the image."""
    if data[:2] != b"\xff\xd8":
        return None
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            return None
        marker = data[i + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        length = int.from_bytes(data[i + 2:i + 4], "big")
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            height = int.from_bytes(data[i + 5:i + 7], "big")
            width = int.from_bytes(data[i + 7:i + 9], "big")
            return width, height
        i += 2 + length
    return None


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

@dataclass
class Lease:
    session: str
    pid: int
    window_id: int
    app: str
    title: str
    last_used: float
    paused: bool = False


@dataclass
class RefSnapshot:
    """Refs of the latest snapshot of one window for one session.

    Ref numbers keep increasing across snapshots, so any ref from an older
    snapshot is not in ``refs`` and is reported as ``stale_ref``.
    """

    snapshot: str
    refs: dict[str, str] = field(default_factory=dict[str, str])  # "@e12" -> cua element_token
    elements: dict[str, ElementRef] = field(default_factory=dict[str, ElementRef])
    # cua coordinate px per model-image px (x, y).
    scale: tuple[float, float] = (1.0, 1.0)


class AuditLog:
    """Append-only JSONL. Never records typed text, values or key names."""

    def __init__(self, path: Path | None, enabled: bool = True) -> None:
        self._path = path
        self._enabled = enabled

    def _target(self) -> Path:
        if self._path is None:
            from kohaku.config.paths import get_logs_dir

            self._path = get_logs_dir() / "computer_use.jsonl"
        return self._path

    def write(
        self, *, session: str, window: str | None, action: str,
        route: str | None = None, effect: str | None = None, code: str | None = None,
    ) -> None:
        if not self._enabled:
            return
        entry = {"ts": time.time(), "session": session, "window": window, "action": action,
                 "route": route, "effect": effect, "code": code}
        try:
            path = self._target()
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and path.stat().st_size > _AUDIT_ROTATE_BYTES:
                path.replace(path.with_name(path.name + ".1"))
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            pass  # auditing must never break the action itself


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------

class ComputerUseService:
    def __init__(
        self,
        config: ComputerUseConfig,
        adapter: CuaAdapter,
        *,
        audit_path: Path | None = None,
        protected_pids: Iterable[int] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._adapter = adapter
        self._audit = AuditLog(audit_path, config.audit_log)
        self._clock = clock
        self.wait_poll_s = _WAIT_POLL_S
        self._protected_apps = {name.casefold() for name in config.protected_apps}
        self._protected_pids = (
            set(protected_pids) if protected_pids is not None else {os.getpid(), os.getppid()}
        )
        self._started = False
        self._start_lock = asyncio.Lock()
        self._leases: dict[str, Lease] = {}
        self._refs: dict[tuple[str, str], RefSnapshot] = {}
        self._ref_counter: dict[tuple[str, str], int] = {}
        self._cua_sessions: set[str] = set()
        self._stopped: set[str] = set()
        self._in_flight: dict[str, set[asyncio.Task[object]]] = {}
        self._foreground = asyncio.Lock()
        self._foreground_session: str | None = None
        self._foreground_ended = float("-inf")
        self._snapshot_seq = 0
        self._live_session = False
        self._permissions: PermissionStatus | None = None
        self._prompted = False
        # Sync callbacks (Live View, FocusWatcher). They must not raise or block.
        self.observers: list[Callable[[LeaseEvent], None]] = []

    # -- lifecycle ---------------------------------------------------------

    async def _ensure_worker(self) -> None:
        if self._started:
            return
        async with self._start_lock:
            if self._started:
                return
            try:
                await self._adapter.start()
            except CuaUnavailableError as exc:
                raise ComputerUseError("unavailable", str(exc)) from exc
            self._started = True
            await self._request_missing_permissions()

    async def _read_permissions(self, *, prompt: bool) -> PermissionStatus | None:
        """Diagnostics only: a failing check never blocks the tool."""
        try:
            status = await self._adapter.check_permissions(prompt)
        except (CuaToolError, CuaUnavailableError):
            return None
        if not prompt:
            self._permissions = status
        return status

    async def _request_missing_permissions(self) -> None:
        """Once per worker: if a macOS grant is missing, ask the OS to show its dialog.
        cua never prompts on its own in embedded mode; the dialog is credited to the
        responsible app (Kohaku.app when the desktop app started the gateway)."""
        status = await self._read_permissions(prompt=False)
        if self._prompted or not missing_permissions(status):
            return
        self._prompted = True
        await self._read_permissions(prompt=True)

    async def permissions(self) -> PermissionStatus | None:
        """Fresh read: grants can change while the gateway runs."""
        await self._ensure_worker()
        return await self._read_permissions(prompt=False)

    async def status(self, session: str) -> StatusReport:
        status = await self.permissions()
        held = sorted(key for key, lease in self._leases.items() if lease.session == session)
        return {
            "platform": status["platform"] if status is not None else None,
            "accessibility": status["accessibility"] if status is not None else None,
            "screen_recording": status["screen_recording"] if status is not None else None,
            "permission_owner": status["owner"] if status is not None else None,
            "held_windows": held,
            "hints": [permission_hint(status, name) for name in missing_permissions(status)],
        }

    async def _ensure_session(self, session: str) -> None:
        await self._ensure_worker()
        if session in self._cua_sessions:
            return
        try:
            await self._adapter.start_session(session)
        except CuaUnavailableError as exc:
            raise ComputerUseError("unavailable", str(exc)) from exc
        self._cua_sessions.add(session)

    async def close(self) -> None:
        """Gateway shutdown: drop every lease and stop the worker."""
        self._leases.clear()
        self._refs.clear()
        self._cua_sessions.clear()
        self._live_session = False
        if self._started:
            self._started = False
            await self._adapter.close()

    # -- shared guards -----------------------------------------------------

    def _begin(self, session: str) -> None:
        """Common entry check for every model-facing call."""
        if session in self._stopped:
            self._stopped.discard(session)
            raise ComputerUseError("stopped", "the user stopped computer use for this session")
        self.expire_idle()
        task = asyncio.current_task()
        if task is not None:
            self._in_flight.setdefault(session, set()).add(task)

    def _end(self, session: str) -> None:
        task = asyncio.current_task()
        tasks = self._in_flight.get(session)
        if task is not None and tasks is not None:
            tasks.discard(task)

    def _is_protected(self, app: str, pid: int) -> bool:
        return pid in self._protected_pids or app.casefold() in self._protected_apps

    def _held_lease(self, session: str, key: str) -> Lease:
        lease = self._leases.get(key)
        if lease is None or lease.session != session:
            raise ComputerUseError(
                "not_leased", f"window {key} is not acquired by this session; call acquire first",
                held_by=lease.session if lease else None,
            )
        if lease.paused:
            raise ComputerUseError("user_active", "the user is working in this window; retry later")
        lease.last_used = self._clock()
        return lease

    def _notify(self, change: LeaseChange, key: str, lease: Lease) -> None:
        event: LeaseEvent = {"change": change, "window_id": key, "session": lease.session,
                             "app": lease.app, "title": lease.title}
        for observer in list(self.observers):
            observer(event)

    def _release(self, key: str, change: LeaseChange = "released") -> None:
        lease = self._leases.pop(key, None)
        if lease is not None:
            self._refs.pop((lease.session, key), None)
            self._notify(change, key, lease)

    def _window_gone(self, key: str, code: str) -> ComputerUseError:
        self._release(key)
        return ComputerUseError(code, f"window {key} is gone; its lease was released")

    def _tool_error(self, key: str | None, exc: CuaToolError) -> ComputerUseError:
        if key is not None and exc.code in _WINDOW_GONE_CODES:
            return self._window_gone(key, exc.code)
        if "permission" in exc.code:
            missing = "screen_recording" if (
                "screen" in exc.code or "capture" in exc.code
            ) else "accessibility"
            message = exc.message or exc.code
            if self._permissions is not None and self._permissions["platform"] == "darwin":
                message = f"{message}. {permission_hint(self._permissions, missing)}"
            return ComputerUseError("permission_required", message)
        return ComputerUseError(exc.code, exc.message)

    # -- leases ------------------------------------------------------------

    def expire_idle(self) -> list[str]:
        limit = self._config.lease_idle_minutes * 60
        now = self._clock()
        expired = [k for k, lease in self._leases.items() if now - lease.last_used > limit]
        for key in expired:
            self._release(key)
        return expired

    def held_by(self, key: str) -> str | None:
        lease = self._leases.get(key)
        return lease.session if lease else None

    def set_user_active(self, key: str, active: bool) -> None:
        """Pause/resume a lease when the user focuses the window (FocusWatcher, Step 3)."""
        lease = self._leases.get(key)
        if lease is not None and lease.paused != active:
            lease.paused = active
            self._notify("paused" if active else "resumed", key, lease)

    def is_paused(self, key: str) -> bool:
        lease = self._leases.get(key)
        return lease is not None and lease.paused

    def leased_keys(self) -> list[str]:
        return list(self._leases)

    def foreground_running(self) -> bool:
        """True during one of our foreground actions and for a short grace afterwards."""
        return self._foreground.locked() or (
            self._clock() - self._foreground_ended < _FOREGROUND_GRACE_S)

    def sessions(self) -> set[str]:
        """Kohaku sessions with any computer-use state (leases, cua session, calls)."""
        return ({lease.session for lease in self._leases.values()}
                | self._cua_sessions | {s for s, tasks in self._in_flight.items() if tasks})

    def lease_snapshot(self) -> list[LeaseSnapshot]:
        states = self.lease_states()
        return [{"window_id": key, "session": lease.session, "app": lease.app,
                 "title": lease.title, "state": states[key]}
                for key, lease in self._leases.items()]

    async def capture_tile(self, key: str, max_edge: int) -> tuple[str, bytes] | None:
        """One Live View frame for a leased window, captured in LIVE_VIEW_SESSION.

        Returns ``(holding session, jpeg)`` or None. Errors propagate to the caller
        (Live View logs and skips them); a failed capture never touches the lease.
        """
        lease = self._leases.get(key)
        if lease is None or not self._started or self._is_protected(lease.app, lease.pid):
            return None
        if not self._live_session:
            await self._adapter.start_session(LIVE_VIEW_SESSION)
            self._live_session = True
        image = await self._adapter.capture_image(
            LIVE_VIEW_SESSION, lease.pid, lease.window_id,
            max_edge=max_edge, jpeg_quality=_LIVE_JPEG_QUALITY,
        )
        return (lease.session, image) if image is not None else None

    async def active_window(self) -> str | None:
        """Key of the frontmost window (best-effort, see ``frontmost_window``), or None."""
        if not self._started:
            return None
        found = await self._adapter.active_window()
        return window_key(*found) if found is not None else None

    def lease_states(self) -> dict[str, Literal["working", "paused", "foreground"]]:
        states: dict[str, Literal["working", "paused", "foreground"]] = {}
        for key, lease in self._leases.items():
            if lease.paused:
                states[key] = "paused"
            elif self._foreground_session == lease.session and self._foreground.locked():
                states[key] = "foreground"
            else:
                states[key] = "working"
        return states

    def _forget_windows(self, present: set[str]) -> None:
        for key in [k for k in self._leases if k not in present]:
            self._release(key)

    async def list_windows(self, session: str, app: str | None = None) -> list[WindowEntry]:
        self._begin(session)
        try:
            await self._ensure_worker()
            try:
                windows = await self._adapter.list_windows()
            except CuaToolError as exc:
                raise self._tool_error(None, exc) from exc
            except CuaUnavailableError as exc:
                raise ComputerUseError("unavailable", str(exc)) from exc
            self._forget_windows({window_key(w["pid"], w["window_id"]) for w in windows})
            needle = app.casefold() if app else None
            return [
                {"window_id": window_key(w["pid"], w["window_id"]), "app": w["app"],
                 "title": w["title"], "pid": w["pid"], "on_screen": w["on_screen"],
                 "held_by": self.held_by(window_key(w["pid"], w["window_id"]))}
                for w in windows
                if not self._is_protected(w["app"], w["pid"])
                and (needle is None or needle in w["app"].casefold())
            ]
        finally:
            self._end(session)

    async def _find_window(self, key: str) -> WindowInfo | None:
        pid, wid = parse_window_key(key)
        try:
            windows = await self._adapter.list_windows()
        except CuaToolError as exc:
            raise self._tool_error(None, exc) from exc
        except CuaUnavailableError as exc:
            raise ComputerUseError("unavailable", str(exc)) from exc
        self._forget_windows({window_key(w["pid"], w["window_id"]) for w in windows})
        return next((w for w in windows if w["pid"] == pid and w["window_id"] == wid), None)

    async def acquire(self, session: str, key: str) -> None:
        self._begin(session)
        try:
            current = self._leases.get(key)
            if current is not None and current.session != session:
                raise ComputerUseError("window_busy", f"window {key} is held by another session",
                                       held_by=current.session)
            await self._ensure_session(session)
            window = await self._find_window(key)
            if window is None:
                raise ComputerUseError("window_id_not_found", f"window {key} does not exist")
            if self._is_protected(window["app"], window["pid"]):
                self._audit.write(session=session, window=key, action="acquire",
                                  code="protected_target")
                raise ComputerUseError("protected_target",
                                       f"{window['app']} is protected; tell the user")
            if current is None:
                lease = Lease(session, window["pid"], window["window_id"],
                              window["app"], window["title"], self._clock())
                self._leases[key] = lease
                self._notify("acquired", key, lease)
            self._audit.write(session=session, window=key, action="acquire")
        finally:
            self._end(session)

    async def release(self, session: str, key: str) -> None:
        self._begin(session)
        try:
            lease = self._leases.get(key)
            if lease is None or lease.session != session:
                raise ComputerUseError("not_leased", f"window {key} is not held by this session")
            self._release(key)
            self._audit.write(session=session, window=key, action="release")
        finally:
            self._end(session)

    async def open_app(self, session: str, app: str, args: list[str] | None = None) -> OpenAppResult:
        self._begin(session)
        try:
            if app.casefold() in self._protected_apps:
                raise ComputerUseError("protected_target", f"{app} is protected; tell the user")
            await self._ensure_session(session)
            try:
                launched = await self._adapter.launch_app(session, app, args or [])
            except CuaToolError as exc:
                raise self._tool_error(None, exc) from exc
            except CuaUnavailableError as exc:
                raise ComputerUseError("unavailable", str(exc)) from exc
            self._audit.write(session=session, window=None, action="open_app")
            return {"pid": launched["pid"],
                    "window_ids": [window_key(w["pid"], w["window_id"]) for w in launched["windows"]]}
        finally:
            self._end(session)

    # -- observe -----------------------------------------------------------

    async def _capture(self, session: str, lease: Lease, include_image: bool) -> WindowState:
        key = window_key(lease.pid, lease.window_id)
        edge = self._config.snapshot_max_edge
        steps = _JPEG_STEPS if include_image else _JPEG_STEPS[:1]
        state: WindowState | None = None
        for factor, quality in steps:
            try:
                state = await self._adapter.get_window_state(
                    session, lease.pid, lease.window_id, include_image=include_image,
                    max_edge=max(64, int(edge * factor)), jpeg_quality=quality,
                )
            except CuaToolError as exc:
                raise self._tool_error(key, exc) from exc
            except CuaUnavailableError as exc:
                raise ComputerUseError("unavailable", str(exc)) from exc
            image = state["image"]
            if image is None or len(image) <= self._config.snapshot_max_bytes:
                return state
        assert state is not None
        state["image"] = None  # still over budget after the smallest step
        state["image_mime"] = None
        state["image_error"] = "over_budget"
        return state

    async def _image_note(self, error: str | None) -> str:
        if error == "over_budget":
            return "image omitted: over the size budget even at the smallest step; use the elements"
        status = await self._read_permissions(prompt=False)
        if status is not None and "screen_recording" in missing_permissions(status):
            return (
                "no screenshot: " + permission_hint(status, "screen_recording")
                + " Element refs still work meanwhile."
            )
        return f"no screenshot ({error or 'capture_unavailable'}); act on the elements instead"

    def _remember(self, session: str, key: str, state: WindowState) -> Observation:
        """Record a new snapshot: every earlier ref of this window becomes stale."""
        self._snapshot_seq += 1
        snapshot = state["snapshot_id"] or f"k{self._snapshot_seq}"
        counter = self._ref_counter.get((session, key), 0)
        snap = RefSnapshot(snapshot=snapshot)
        elements: list[ElementRef] = []
        for el in state["elements"]:
            token = el["token"]
            ref: str | None = None
            if token is not None:
                counter += 1
                ref = f"@e{counter}"
                snap.refs[ref] = token
            item: ElementRef = {"ref": ref, "role": el["role"], "label": el["label"],
                                "value": el["value"]}
            if ref is not None:
                snap.elements[ref] = item
            elements.append(item)
        self._ref_counter[(session, key)] = counter
        width, height = state["image_width"], state["image_height"]
        image = state["image"]
        if image is not None and width and height:
            real = jpeg_size(image)
            if real is not None and real[0] > 0 and real[1] > 0:
                snap.scale = (width / real[0], height / real[1])
                width, height = real
        self._refs[(session, key)] = snap
        return {"window_id": key, "snapshot": snapshot, "app": state["app"],
                "title": state["title"], "elements": elements, "image": image,
                "image_mime": state["image_mime"], "image_width": width, "image_height": height}

    async def observe(self, session: str, key: str, include_image: bool = True) -> Observation:
        self._begin(session)
        try:
            lease = self._held_lease(session, key)
            if self._is_protected(lease.app, lease.pid):
                raise ComputerUseError("protected_target", f"{lease.app} is protected")
            state = await self._capture(session, lease, include_image)
            obs = self._remember(session, key, state)
            if include_image and obs["image"] is None:
                obs["note"] = await self._image_note(state.get("image_error"))
            self._audit.write(session=session, window=key, action="observe")
            return obs
        finally:
            self._end(session)

    # -- act ---------------------------------------------------------------

    def _resolve_ref(self, session: str, key: str, ref: str) -> str:
        snap = self._refs.get((session, key))
        token = snap.refs.get(ref) if snap else None
        if token is None:
            raise ComputerUseError("stale_ref", f"{ref} is not in the latest snapshot; observe again")
        return token

    def to_cua_point(self, session: str, key: str, point: Point) -> tuple[float, float]:
        """Model-image pixels → cua window coordinates for the latest snapshot."""
        snap = self._refs.get((session, key))
        sx, sy = snap.scale if snap else (1.0, 1.0)
        return point["x"] * sx, point["y"] * sy

    async def act(
        self,
        session: str,
        key: str,
        kind: ActKind,
        *,
        target: str | Point | None = None,
        to: Point | None = None,
        value: str | None = None,
        keys: list[str] | None = None,
        direction: str | None = None,
        amount: int | None = None,
        path: list[str] | None = None,
        foreground: bool = False,
        observe_after: bool = False,
    ) -> ActResult:
        self._begin(session)
        try:
            lease = self._held_lease(session, key)
            if self._is_protected(lease.app, lease.pid):
                raise ComputerUseError("protected_target", f"{lease.app} is protected")
            request: ActRequest = {"kind": kind, "pid": lease.pid, "window_id": lease.window_id,
                                   "foreground": foreground}
            if isinstance(target, str):
                request["element_token"] = self._resolve_ref(session, key, target)
            elif target is not None:
                request["x"], request["y"] = self.to_cua_point(session, key, target)
            if to is not None:
                request["to_x"], request["to_y"] = self.to_cua_point(session, key, to)
            if value is not None:
                request["text"] = value
            if keys is not None:
                request["keys"] = keys
            if direction is not None:
                request["direction"] = direction
            if amount is not None:
                request["amount"] = amount
            if path is not None:
                request["path"] = path

            if foreground:
                if self._foreground.locked():
                    raise ComputerUseError("foreground_busy",
                                           "another session is using the screen; retry")
                async with self._foreground:
                    self._foreground_session = session
                    self._notify("foreground", key, lease)
                    try:
                        outcome = await self._send(session, key, request)
                    finally:
                        self._foreground_session = None
                        self._foreground_ended = self._clock()
                        if self._leases.get(key) is lease:
                            self._notify("background", key, lease)
            else:
                outcome = await self._send(session, key, request)
            self._notify("acted", key, lease)

            snapshot: Observation | None = None
            if observe_after and outcome["effect"] != "refused":
                snapshot = self._remember(session, key, await self._capture(session, lease, True))
            return {"outcome": outcome, "snapshot": snapshot}
        finally:
            self._end(session)

    async def _send(self, session: str, key: str, request: ActRequest) -> ActionOutcome:
        """Send exactly once. Never retried, whatever the verdict."""
        try:
            outcome = await self._adapter.act(session, request)
        except CuaUnavailableError as exc:
            raise ComputerUseError("unavailable", str(exc)) from exc
        self._audit.write(session=session, window=key, action=request["kind"],
                          route=outcome["route"], effect=outcome["effect"], code=outcome["code"])
        code = outcome["code"]
        if code in _STALE_CODES:
            self._refs.pop((session, key), None)
            raise ComputerUseError("stale_ref", "the element changed since the snapshot; observe again")
        if code in _WINDOW_GONE_CODES:
            raise self._window_gone(key, code)
        return outcome

    # -- wait_for ----------------------------------------------------------

    async def wait_for(
        self, session: str, key: str, *, text: str | None = None, ref_gone: str | None = None,
        changed: bool = False, timeout_s: float = 10.0,
    ) -> WaitResult:
        self._begin(session)
        try:
            lease = self._held_lease(session, key)
            if text is None and ref_gone is None and not changed:
                raise ValueError("wait_for needs text, ref_gone or changed")
            before = self._refs.get((session, key))
            gone_el = before.elements.get(ref_gone) if before and ref_gone else None
            if ref_gone is not None and gone_el is None:
                raise ComputerUseError("stale_ref", f"{ref_gone} is not in the latest snapshot")
            before_sig = _signature(before.elements.values()) if before else None
            deadline = self._clock() + min(max(timeout_s, 0.0), _WAIT_MAX_S)
            note = "refs were renumbered; observe before acting"
            while True:
                state = await self._capture(session, lease, include_image=False)
                obs = self._remember(session, key, state)
                current = obs["elements"]
                met = False
                if text is not None:
                    needle = text.casefold()
                    met = any(needle in (e["label"] or "").casefold()
                              or needle in (e["value"] or "").casefold() for e in current) \
                        or needle in (obs["title"] or "").casefold()
                elif gone_el is not None:
                    met = not any(e["role"] == gone_el["role"] and e["label"] == gone_el["label"]
                                  for e in current)
                elif changed:
                    met = before_sig is None or _signature(current) != before_sig
                if met:
                    return {"status": "met", "note": note}
                if self._clock() >= deadline:
                    return {"status": "timeout", "note": note}
                await asyncio.sleep(self.wait_poll_s)
        finally:
            self._end(session)

    # -- Stop / session end -----------------------------------------------

    async def _drop_session(self, session: str, *, cancel: bool,
                            change: LeaseChange = "released") -> None:
        if cancel:
            current = asyncio.current_task()
            for task in list(self._in_flight.pop(session, set())):
                if task is not current:
                    task.cancel()
        for key in [k for k, lease in self._leases.items() if lease.session == session]:
            self._release(key, change)
        for ref_key in [k for k in self._refs if k[0] == session]:
            self._refs.pop(ref_key, None)
        if session in self._cua_sessions:
            self._cua_sessions.discard(session)
            try:
                await self._adapter.end_session(session)
            except (CuaUnavailableError, CuaToolError):
                pass

    async def stop(self, session: str) -> None:
        """User pressed Stop: cancel, end the cua session, release leases, next call → stopped."""
        self._stopped.add(session)
        self._audit.write(session=session, window=None, action="stop")
        await self._drop_session(session, cancel=True, change="stopped")

    async def stop_all(self) -> None:
        for session in self.sessions() | set(self._in_flight):
            await self.stop(session)

    async def end_session(self, session: str) -> None:
        """The Kohaku session ended normally."""
        self._stopped.discard(session)
        await self._drop_session(session, cancel=False)


def _signature(elements: Iterable[ElementRef]) -> list[tuple[str, str | None, str | None]]:
    return [(e["role"], e["label"], e["value"]) for e in elements]
