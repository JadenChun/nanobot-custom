"""Live View and FocusWatcher (design §7), driven by FakeCuaAdapter. No real desktop."""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path
from typing import Any

import pytest

from kohaku.computer_use.live_view import FRAME_EVENT, STATE_EVENT, FocusWatcher, LiveView
from kohaku.computer_use.service import LIVE_VIEW_SESSION, ComputerUseError, ComputerUseService
from kohaku.config.schema import ComputerUseConfig
from tests.computer_use.fake_adapter import FakeCuaAdapter, FakeWindow

SAFARI = "100:1"
TEXTEDIT = "200:7"


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Recorder:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def __call__(self, event: str, payload: Any) -> None:
        self.events.append((event, dict(payload)))

    def states(self) -> list[tuple[str, str]]:
        return [(p["window_id"], p["state"]) for e, p in self.events if e == STATE_EVENT]

    def frames(self) -> list[dict[str, Any]]:
        return [p for e, p in self.events if e == FRAME_EVENT]


def make(tmp_path: Path) -> tuple[ComputerUseService, FakeCuaAdapter, Clock]:
    adapter = FakeCuaAdapter([FakeWindow(100, 1, "Safari", "Docs"),
                              FakeWindow(200, 7, "TextEdit")])
    clock = Clock()
    service = ComputerUseService(ComputerUseConfig(), adapter,
                                 audit_path=tmp_path / "audit.jsonl",
                                 protected_pids=[999], clock=clock)
    return service, adapter, clock


# -- Live View --------------------------------------------------------------

async def test_no_capture_without_subscribers(tmp_path: Path) -> None:
    service, adapter, _ = make(tmp_path)
    live = LiveView(service, fps=1.5)
    await service.acquire("a", SAFARI)
    await service.act("a", SAFARI, "click", target={"x": 1, "y": 1})
    assert not live.running
    await live.run_once(periodic=True)
    assert adapter.tile_captures == []


async def test_state_only_subscriber_gets_states_but_no_capture(tmp_path: Path) -> None:
    service, adapter, _ = make(tmp_path)
    live = LiveView(service, fps=1.5)
    rec = Recorder()
    await live.subscribe(rec, frames=False)
    await service.acquire("a", SAFARI)
    await live.run_once(periodic=True)
    assert rec.states() == [(SAFARI, "working")]
    assert adapter.tile_captures == []
    await live.close()


async def test_tiles_capture_in_live_view_session_and_keep_agent_refs_valid(tmp_path: Path) -> None:
    service, adapter, _ = make(tmp_path)
    live = LiveView(service, fps=1.5)
    rec = Recorder()
    await live.subscribe(rec, frames=True)
    await service.acquire("a", SAFARI)
    obs = await service.observe("a", SAFARI)
    ref = obs["elements"][0]["ref"]

    for _ in range(3):  # several tile refreshes between observe and act
        await live.run_once(periodic=True)

    assert {c["session"] for c in adapter.tile_captures} == {LIVE_VIEW_SESSION}
    assert all(c["max_edge"] <= 640 for c in adapter.tile_captures)
    assert LIVE_VIEW_SESSION in adapter.sessions_started
    assert LIVE_VIEW_SESSION not in service.sessions()
    # The agent's ref still resolves and cua (fake) accepts its token.
    result = await service.act("a", SAFARI, "click", target=ref)
    assert result["outcome"]["effect"] == "confirmed"
    frames = rec.frames()
    assert frames and frames[0]["window_id"] == SAFARI and frames[0]["session"] == "a"
    assert base64.b64decode(frames[0]["jpeg_b64"])[:2] == b"\xff\xd8"
    await live.close()


async def test_refresh_right_after_act(tmp_path: Path) -> None:
    service, adapter, _ = make(tmp_path)
    live = LiveView(service, fps=1.5)
    rec = Recorder()
    await live.subscribe(rec, frames=True)
    await service.acquire("a", SAFARI)
    await service.acquire("b", TEXTEDIT)
    await live.run_once(periodic=False)  # the acquires' refreshes
    adapter.tile_captures.clear()
    await service.act("a", SAFARI, "click", target={"x": 1, "y": 1})
    await live.run_once(periodic=False)
    assert [c["window"] for c in adapter.tile_captures] == [(100, 1)]
    await live.close()


async def test_loop_runs_only_with_subscribers_and_refreshes_on_act(tmp_path: Path) -> None:
    service, adapter, _ = make(tmp_path)
    live = LiveView(service, fps=0.1)  # periodic tick every 10 s: only event refreshes here
    rec = Recorder()
    await service.acquire("a", SAFARI)
    await live.subscribe(rec, frames=True)
    assert live.running
    await asyncio.sleep(0.05)  # first periodic tick
    adapter.tile_captures.clear()
    await service.act("a", SAFARI, "click", target={"x": 1, "y": 1})
    for _ in range(50):
        if adapter.tile_captures:
            break
        await asyncio.sleep(0.01)
    assert [c["window"] for c in adapter.tile_captures] == [(100, 1)]
    await live.unsubscribe(rec)
    assert not live.running


async def test_state_events_acquire_pause_resume_release_stop(tmp_path: Path) -> None:
    service, _, _ = make(tmp_path)
    live = LiveView(service, fps=1.5)
    rec = Recorder()
    await live.subscribe(rec, frames=False)
    await service.acquire("a", SAFARI)
    service.set_user_active(SAFARI, True)
    service.set_user_active(SAFARI, False)
    await service.release("a", SAFARI)
    await service.acquire("b", TEXTEDIT)
    await service.stop("b")
    await live.run_once(periodic=False)
    assert rec.states() == [
        (SAFARI, "working"), (SAFARI, "paused"), (SAFARI, "working"), (SAFARI, "released"),
        (TEXTEDIT, "working"), (TEXTEDIT, "stopped"),
    ]
    await live.close()


async def test_foreground_state_events(tmp_path: Path) -> None:
    service, _, _ = make(tmp_path)
    live = LiveView(service, fps=1.5)
    rec = Recorder()
    await live.subscribe(rec, frames=False)
    await service.acquire("a", SAFARI)
    await service.act("a", SAFARI, "click", target={"x": 1, "y": 1}, foreground=True)
    await live.run_once(periodic=False)
    assert rec.states() == [(SAFARI, "working"), (SAFARI, "foreground"), (SAFARI, "working")]
    await live.close()


async def test_snapshot_when_subscriber_joins(tmp_path: Path) -> None:
    service, _, _ = make(tmp_path)
    live = LiveView(service, fps=1.5)
    await service.acquire("a", SAFARI)
    await service.acquire("b", TEXTEDIT)
    service.set_user_active(TEXTEDIT, True)
    rec = Recorder()
    await live.subscribe(rec, frames=False)
    assert sorted(rec.states()) == [(SAFARI, "working"), (TEXTEDIT, "paused")]
    await live.close()


async def test_capture_failure_is_skipped_and_lease_kept(tmp_path: Path) -> None:
    service, adapter, _ = make(tmp_path)
    live = LiveView(service, fps=1.5)
    rec = Recorder()
    await live.subscribe(rec, frames=True)
    await service.acquire("a", SAFARI)
    await service.acquire("b", TEXTEDIT)
    adapter.capture_error = "window_id_not_found"
    await live.run_once(periodic=True)
    assert rec.frames() == []
    assert service.held_by(SAFARI) == "a" and service.held_by(TEXTEDIT) == "b"
    adapter.capture_error = None
    await live.run_once(periodic=True)
    assert {f["window_id"] for f in rec.frames()} == {SAFARI, TEXTEDIT}
    await live.close()


async def test_broken_sink_does_not_stop_others(tmp_path: Path) -> None:
    service, _, _ = make(tmp_path)
    live = LiveView(service, fps=1.5)

    async def broken(event: str, payload: Any) -> None:
        raise ConnectionError("gone")

    rec = Recorder()
    await live.subscribe(broken, frames=True)
    await live.subscribe(rec, frames=True)
    await service.acquire("a", SAFARI)
    await live.run_once(periodic=True)
    assert rec.frames()
    await live.close()


async def test_close_computer_use_stops_live_view(monkeypatch: pytest.MonkeyPatch) -> None:
    import kohaku.agent.tools.computer_use as tool_module

    adapter = FakeCuaAdapter([FakeWindow(100, 1, "Safari", "Docs")])
    monkeypatch.setattr(tool_module, "_extra_installed", lambda: True)
    monkeypatch.setattr(tool_module, "CuaDriverAdapter", lambda _path: adapter)
    monkeypatch.setattr(tool_module, "_shared", None)
    config = ComputerUseConfig(enabled=True, audit_log=False)
    live = tool_module.live_view_for(config)
    assert live is not None
    await live.subscribe(Recorder(), frames=True)
    assert live.running
    await tool_module.close_computer_use()
    assert not live.running
    assert tool_module.shared_computer_use() is None
    assert tool_module.live_view_for(ComputerUseConfig(enabled=False)) is None


# -- FocusWatcher -------------------------------------------------------------

async def test_focus_pauses_and_resumes_after_two_seconds_away(tmp_path: Path) -> None:
    service, adapter, clock = make(tmp_path)
    focus = FocusWatcher(service, clock=clock)
    await service.acquire("a", SAFARI)
    await focus.close()  # drive polls by hand
    adapter.active = (100, 1)
    await focus.poll_once()
    assert service.is_paused(SAFARI)
    with pytest.raises(ComputerUseError) as exc:
        await service.observe("a", SAFARI)
    assert exc.value.code == "user_active"

    adapter.active = (200, 7)
    await focus.poll_once()  # away starts
    clock.now += 1.5
    await focus.poll_once()
    assert service.is_paused(SAFARI)
    clock.now += 0.6
    await focus.poll_once()
    assert not service.is_paused(SAFARI)


async def test_focus_back_resets_the_away_timer(tmp_path: Path) -> None:
    service, adapter, clock = make(tmp_path)
    focus = FocusWatcher(service, clock=clock)
    await service.acquire("a", SAFARI)
    await focus.close()
    adapter.active = (100, 1)
    await focus.poll_once()
    adapter.active = None
    await focus.poll_once()
    clock.now += 1.5
    adapter.active = (100, 1)
    await focus.poll_once()
    adapter.active = None
    clock.now += 1.5
    await focus.poll_once()
    assert service.is_paused(SAFARI)


async def test_focus_ignored_during_our_foreground_action(tmp_path: Path) -> None:
    service, adapter, clock = make(tmp_path)
    focus = FocusWatcher(service, clock=clock)
    await service.acquire("a", SAFARI)
    await focus.close()
    adapter.active = (100, 1)  # cua raised our window
    adapter.act_gate = asyncio.Event()
    act = asyncio.create_task(
        service.act("a", SAFARI, "click", target={"x": 1, "y": 1}, foreground=True))
    await adapter.act_entered.wait()
    await focus.poll_once()
    assert not service.is_paused(SAFARI)
    adapter.act_gate.set()
    await act
    await focus.poll_once()  # still inside the short grace after our action
    assert not service.is_paused(SAFARI)
    clock.now += 2.0
    await focus.poll_once()  # the user really has it now
    assert service.is_paused(SAFARI)


async def test_focus_watcher_idle_without_leases(tmp_path: Path) -> None:
    service, adapter, _ = make(tmp_path)
    focus = FocusWatcher(service, poll_s=0.01)
    await asyncio.sleep(0.03)
    assert not focus.running and adapter.active_calls == 0
    await service.acquire("a", SAFARI)
    assert focus.running
    await asyncio.sleep(0.03)
    assert adapter.active_calls >= 1
    await service.release("a", SAFARI)
    for _ in range(50):
        if not focus.running:
            break
        await asyncio.sleep(0.01)
    assert not focus.running
    calls = adapter.active_calls
    await asyncio.sleep(0.03)
    assert adapter.active_calls == calls
    await focus.close()


async def test_focus_watcher_survives_list_windows_errors(tmp_path: Path) -> None:
    service, adapter, _ = make(tmp_path)
    focus = FocusWatcher(service)
    await service.acquire("a", SAFARI)
    await focus.close()

    async def boom() -> tuple[int, int] | None:
        raise RuntimeError("worker hiccup")

    adapter.active_window = boom  # type: ignore[method-assign]
    await focus.poll_once()
    assert not service.is_paused(SAFARI)


def test_frontmost_window_uses_max_layer0_z_index() -> None:
    from kohaku.computer_use.cua_adapter import frontmost_window

    assert frontmost_window([(1, 1, 0, 3, True), (2, 2, 0, 9, True), (3, 3, 25, 99, True),
                             (4, 4, 0, 50, False)]) == (2, 2)
    assert frontmost_window([(1, 1, 0, None, True)]) is None
    assert frontmost_window([]) is None
