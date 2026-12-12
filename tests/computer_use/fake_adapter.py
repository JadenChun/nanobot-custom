"""In-memory CuaAdapter used by the computer_use unit tests. No cua, no desktop."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from kohaku.computer_use.cua_adapter import (
    ActionOutcome,
    ActRequest,
    CuaToolError,
    CuaUnavailableError,
    Effect,
    Element,
    Escalation,
    LaunchResult,
    PermissionStatus,
    WindowInfo,
    WindowState,
)


def fake_jpeg(width: int, height: int, pad: int = 0) -> bytes:
    """Smallest byte string with a JPEG SOI + SOF0 header carrying width/height."""
    sof = b"\xff\xc0" + (17).to_bytes(2, "big") + b"\x08" + height.to_bytes(2, "big") \
        + width.to_bytes(2, "big") + b"\x03" + b"\x00" * 9
    return b"\xff\xd8" + sof + b"\x00" * pad + b"\xff\xd9"


def outcome(effect: Effect = "confirmed", *, code: str | None = None,
            route: str | None = "accessibility",
            escalation: Escalation | None = None) -> ActionOutcome:
    return {"effect": effect, "route": route, "code": code,
            "escalation": escalation, "summary": None, "hint": None}


@dataclass
class FakeWindow:
    pid: int
    window_id: int
    app: str
    title: str = "Untitled"
    labels: list[str] = field(default_factory=lambda: ["OK", "Cancel"])
    # Size cua reports for the delivered screenshot vs. the real JPEG size.
    cua_size: tuple[int, int] = (1280, 800)
    jpeg_size: tuple[int, int] = (1280, 800)
    jpeg_pad: int = 0


class FakeCuaAdapter:
    def __init__(self, windows: list[FakeWindow] | None = None, *, available: bool = True) -> None:
        self.windows = windows or []
        self.available = available
        self.started = 0
        self.closed = 0
        self.sessions_started: list[str] = []
        self.sessions_ended: list[str] = []
        self.acts: list[tuple[str, ActRequest]] = []
        self.captures: list[dict[str, object]] = []
        self.next_outcomes: list[ActionOutcome] = []
        self.act_gate: asyncio.Event | None = None  # when set, act() waits on it
        self.act_entered = asyncio.Event()
        self.observe_error: str | None = None
        self.launch_pid = 4242
        self.tile_captures: list[dict[str, object]] = []
        self.capture_error: str | None = None
        self.active: tuple[int, int] | None = None  # frontmost window for FocusWatcher
        self.active_calls = 0
        self.permission_status: PermissionStatus = {
            "platform": "darwin", "accessibility": True, "screen_recording": True,
            "owner": "org.kohaku.desktop", "owner_path": None,
        }
        self.permission_calls: list[bool] = []  # prompt flag of each check_permissions
        self.permission_error: str | None = None
        self.screenshot_error: str | None = None  # observe returns no image, like cua
        self._snap = 0
        # Like cua: a full read replaces *this session's* snapshot of the window and
        # stales its tokens; other sessions' reads leave them alone.
        self.latest_snapshot: dict[tuple[str, int, int], str] = {}

    # lifecycle
    async def start(self) -> None:
        if not self.available:
            raise CuaUnavailableError("computer-use extra not installed")
        self.started += 1

    async def close(self) -> None:
        self.closed += 1

    async def start_session(self, session: str) -> None:
        self.sessions_started.append(session)

    async def end_session(self, session: str) -> None:
        self.sessions_ended.append(session)

    # windows
    async def list_windows(self) -> list[WindowInfo]:
        return [{"pid": w.pid, "window_id": w.window_id, "app": w.app, "title": w.title,
                 "on_screen": True, "z_index": i} for i, w in enumerate(self.windows)]

    def close_window(self, pid: int, window_id: int) -> None:
        self.windows = [w for w in self.windows if (w.pid, w.window_id) != (pid, window_id)]

    async def launch_app(self, session: str, app: str, args: list[str]) -> LaunchResult:
        window = FakeWindow(self.launch_pid, 1, app)
        self.windows.append(window)
        return {"pid": self.launch_pid, "windows": [
            {"pid": window.pid, "window_id": 1, "app": app, "title": window.title,
             "on_screen": True, "z_index": 0}]}

    def _window(self, pid: int, window_id: int) -> FakeWindow:
        for w in self.windows:
            if (w.pid, w.window_id) == (pid, window_id):
                return w
        raise CuaToolError("window_id_not_found", "no such window")

    async def get_window_state(
        self, session: str, pid: int, window_id: int, *,
        include_image: bool, max_edge: int, jpeg_quality: int,
    ) -> WindowState:
        self.captures.append({"session": session, "include_image": include_image,
                              "max_edge": max_edge, "quality": jpeg_quality})
        if self.observe_error:
            raise CuaToolError(self.observe_error, "refused")
        w = self._window(pid, window_id)
        self._snap += 1
        sid = f"s{self._snap:04d}"
        self.latest_snapshot[(session, pid, window_id)] = sid
        elements: list[Element] = [
            {"token": f"{sid}:{i}", "role": "AXButton", "label": label, "value": None}
            for i, label in enumerate(w.labels)
        ]
        # Pretend JPEG quality drives size: lower quality → fewer padding bytes.
        pad = w.jpeg_pad * jpeg_quality // 85 * max_edge // 1280
        image = fake_jpeg(*w.jpeg_size, pad=pad) if include_image else None
        if self.screenshot_error:
            image = None
        state: WindowState = {
            "pid": pid, "window_id": window_id, "snapshot_id": sid, "app": w.app,
            "title": w.title, "elements": elements, "image": image,
            "image_mime": "image/jpeg" if image else None,
            "image_width": w.cua_size[0], "image_height": w.cua_size[1]}
        if include_image and self.screenshot_error:
            state["image_error"] = self.screenshot_error
        return state

    async def check_permissions(self, prompt: bool) -> PermissionStatus:
        self.permission_calls.append(prompt)
        if self.permission_error:
            raise CuaToolError(self.permission_error, "check failed")
        return self.permission_status.copy()

    async def capture_image(
        self, session: str, pid: int, window_id: int, *, max_edge: int, jpeg_quality: int,
    ) -> bytes | None:
        self.tile_captures.append({"session": session, "window": (pid, window_id),
                                   "max_edge": max_edge})
        if self.capture_error:
            raise CuaToolError(self.capture_error, "capture refused")
        w = self._window(pid, window_id)
        return fake_jpeg(min(max_edge, w.jpeg_size[0]), min(max_edge, w.jpeg_size[1]))

    async def active_window(self) -> tuple[int, int] | None:
        self.active_calls += 1
        return self.active

    async def act(self, session: str, request: ActRequest) -> ActionOutcome:
        self.acts.append((session, request))
        token = request.get("element_token")
        if token is not None:
            latest = self.latest_snapshot.get((session, request["pid"], request["window_id"]))
            if latest is None or not token.startswith(latest + ":"):
                return outcome("refused", code="stale_element_token", route=None)
        self.act_entered.set()
        if self.act_gate is not None:
            await self.act_gate.wait()
        if self.next_outcomes:
            return self.next_outcomes.pop(0)
        return outcome()
