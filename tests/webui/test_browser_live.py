"""Browser tiles for the Live View: state events, frame streams, rebinding, wire integration."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest

from kohaku.webui.browser_live import (
    BrowserLiveSource,
    state_event,
    tile_state,
    window_id,
)
from kohaku.webui.computer_use_ws import MOBILE_FRAME_INTERVAL_S, ComputerUseWire

VIEW = {
    "view_id": "v1", "session_key": "websocket:a", "url": "https://example.com/",
    "title": "Example", "loading": False, "can_go_back": False, "can_go_forward": False,
    "user_control": False, "crashed": False,
}
TILE = {
    "window_id": "browser:v1", "session": "websocket:a", "app": "Browser",
    "title": "Example", "state": "working",
}


class FakeHost:
    def __init__(self, views: list[dict[str, Any]] | None = None) -> None:
        self._views = views if views is not None else [dict(VIEW)]
        self.listeners: list[Callable[[dict[str, Any]], None]] = []
        self.opened: list[tuple[str, int, float]] = []
        self.queues: dict[str, asyncio.Queue[bytes | None]] = {}
        self.fail_opens = 0
        self.open_count = 0
        self.closed_streams = 0

    def views(self) -> list[dict[str, Any]]:
        return [dict(v) for v in self._views]

    def ensure_events(self) -> None:
        pass

    def add_listener(self, listener: Callable[[dict[str, Any]], None]):
        self.listeners.append(listener)
        return lambda: self.listeners.remove(listener) if listener in self.listeners else None

    def change(self, views: list[dict[str, Any]]) -> None:
        self._views = views
        for listener in list(self.listeners):
            listener({"type": "view_state"})

    async def frames(self, view_id: str, *, max_edge: int, fps: float) -> AsyncIterator[bytes]:
        self.open_count += 1
        if self.fail_opens > 0:
            self.fail_opens -= 1
            raise ConnectionError("refused")
        self.opened.append((view_id, max_edge, fps))
        queue = self.queues.setdefault(view_id, asyncio.Queue())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    return
                yield item
        finally:
            self.closed_streams += 1


class Sent:
    def __init__(self) -> None:
        self.items: list[tuple[Any, str, dict[str, Any]]] = []

    async def __call__(self, connection: Any, event: str, fields: dict[str, Any]) -> None:
        self.items.append((connection, event, fields))

    def of(self, connection: Any, event: str) -> list[dict[str, Any]]:
        return [f for c, e, f in self.items if c is connection and e == event]


def sink_for(sent: Sent, connection: Any):
    async def sink(event: str, payload: dict[str, Any]) -> None:
        await sent(connection, event, dict(payload))

    return sink


async def until(check: Callable[[], bool], what: str = "condition") -> None:
    for _ in range(300):
        if check():
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"timed out waiting for {what}")


def make_source(host: FakeHost | None, **kwargs: Any) -> BrowserLiveSource:
    box = {"host": host}

    async def fps() -> float:
        return 2.5

    source = BrowserLiveSource(
        host=lambda: box["host"],  # type: ignore[arg-type,return-value]
        fps=fps, poll_seconds=0.02, retry_seconds=0.02, clock=lambda: 123.0, **kwargs)
    source.box = box  # type: ignore[attr-defined]
    return source


# ---- pure helpers

def test_tile_state_and_event_shape() -> None:
    assert tile_state(VIEW) == "working"
    assert tile_state({**VIEW, "user_control": True}) == "paused"
    assert tile_state({**VIEW, "crashed": True, "user_control": True}) == "stopped"
    assert state_event(VIEW) == TILE
    assert state_event({**VIEW, "title": ""})["title"] == "https://example.com/"
    assert window_id("v9") == "browser:v9"


# ---- the source

@pytest.mark.asyncio
async def test_state_only_watch_sends_state_and_opens_no_stream() -> None:
    host, sent = FakeHost(), Sent()
    source = make_source(host)
    await source.subscribe("c", sink_for(sent, "c"), frames=False)
    assert sent.of("c", "computer_use_state") == [TILE]
    await asyncio.sleep(0.05)
    assert host.opened == [] and not source.streaming
    await source.close()


@pytest.mark.asyncio
async def test_state_changes_are_sent_once_and_closing_releases() -> None:
    host, sent = FakeHost(), Sent()
    source = make_source(host)
    await source.subscribe("c", sink_for(sent, "c"), frames=False)
    host.change([{**VIEW, "user_control": True}])
    await until(lambda: len(sent.of("c", "computer_use_state")) == 2, "paused state")
    assert sent.of("c", "computer_use_state")[-1]["state"] == "paused"
    host.change([{**VIEW, "user_control": True}])  # nothing changed
    host.change([{**VIEW, "title": "Next", "user_control": True}])
    await until(lambda: len(sent.of("c", "computer_use_state")) == 3, "title change")
    host.change([{**VIEW, "crashed": True}])
    await until(lambda: sent.of("c", "computer_use_state")[-1]["state"] == "stopped", "crashed")
    host.change([])
    await until(lambda: sent.of("c", "computer_use_state")[-1]["state"] == "released", "released")
    assert len(sent.of("c", "computer_use_state")) == 5
    await source.close()


@pytest.mark.asyncio
async def test_frames_flow_only_to_viewers_and_only_while_someone_views() -> None:
    host, sent = FakeHost(), Sent()
    source = make_source(host)
    await source.subscribe("watcher", sink_for(sent, "watcher"), frames=False)
    await source.subscribe("viewer", sink_for(sent, "viewer"), frames=True)
    await until(lambda: host.opened == [("v1", 1280, 2.5)], "stream open")
    host.queues["v1"].put_nowait(b"\xff\xd8jpeg")
    await until(lambda: len(sent.of("viewer", "computer_use_frame")) == 1, "frame")
    assert sent.of("viewer", "computer_use_frame") == [{
        "window_id": "browser:v1", "session": "websocket:a",
        "jpeg_b64": base64.b64encode(b"\xff\xd8jpeg").decode(), "ts": 123.0,
    }]
    assert sent.of("watcher", "computer_use_frame") == []
    assert source.subscriber_count("watcher") == (1, 0)
    assert source.subscriber_count("viewer") == (0, 1)

    await source.unsubscribe("viewer", frames=True)
    await until(lambda: host.closed_streams == 1, "stream closed")
    assert not source.streaming
    await source.close()


@pytest.mark.asyncio
async def test_two_viewers_share_one_stream_until_both_leave() -> None:
    host, sent = FakeHost(), Sent()
    source = make_source(host)
    await source.subscribe("a", sink_for(sent, "a"), frames=True)
    await source.subscribe("b", sink_for(sent, "b"), frames=True)
    await until(lambda: host.opened, "stream open")
    await asyncio.sleep(0.05)
    assert host.open_count == 1
    host.queues["v1"].put_nowait(b"x")
    await until(lambda: sent.of("a", "computer_use_frame") and sent.of("b", "computer_use_frame"), "both frames")
    await source.cleanup_connection("a")
    assert source.streaming
    await source.cleanup_connection("b")
    await until(lambda: host.closed_streams == 1, "stream closed")
    assert host.listeners == []
    await source.cleanup_connection("b")  # idempotent
    await source.close()


@pytest.mark.asyncio
async def test_a_crashed_view_gets_no_stream_and_a_stream_ends_when_it_crashes() -> None:
    host, sent = FakeHost([{**VIEW, "crashed": True}]), Sent()
    source = make_source(host)
    await source.subscribe("c", sink_for(sent, "c"), frames=True)
    await asyncio.sleep(0.05)
    assert host.open_count == 0
    host.change([dict(VIEW)])
    await until(lambda: host.opened, "stream open")
    host.change([{**VIEW, "crashed": True}])
    await until(lambda: host.closed_streams == 1, "stream closed")
    await source.close()


@pytest.mark.asyncio
async def test_a_dropped_stream_is_reopened_with_backoff_while_the_view_lives() -> None:
    host, sent = FakeHost(), Sent()
    host.fail_opens = 2
    source = make_source(host)
    await source.subscribe("c", sink_for(sent, "c"), frames=True)
    await until(lambda: host.opened, "stream open after failures")
    assert host.open_count == 3
    host.queues["v1"].put_nowait(None)  # the host ended the stream
    await until(lambda: len(host.opened) == 2, "reopened")
    await source.close()


@pytest.mark.asyncio
async def test_a_view_that_goes_away_ends_its_pump() -> None:
    host, sent = FakeHost(), Sent()
    source = make_source(host)
    await source.subscribe("c", sink_for(sent, "c"), frames=True)
    await until(lambda: host.opened, "stream open")
    host.change([])
    await until(lambda: not source.streaming, "pump ended")
    host.change([dict(VIEW)])
    await until(lambda: len(host.opened) == 2, "stream for the returned view")
    await source.close()


@pytest.mark.asyncio
async def test_a_host_published_later_is_picked_up_and_a_lost_one_releases_tiles() -> None:
    sent = Sent()
    source = make_source(None)
    await source.subscribe("c", sink_for(sent, "c"), frames=False)
    assert sent.items == []
    host = FakeHost()
    source.box["host"] = host  # type: ignore[attr-defined]
    await until(lambda: sent.of("c", "computer_use_state") == [TILE], "tile from the new host")
    source.box["host"] = None  # type: ignore[attr-defined]
    await until(
        lambda: sent.of("c", "computer_use_state")[-1]["state"] == "released", "tile released")
    assert host.listeners == []
    await source.close()


@pytest.mark.asyncio
async def test_a_broken_connection_does_not_stop_the_others() -> None:
    host, sent = FakeHost(), Sent()
    source = make_source(host)

    async def broken(event: str, payload: dict[str, Any]) -> None:
        raise RuntimeError("socket closed")

    await source.subscribe("bad", broken, frames=True)
    await source.subscribe("good", sink_for(sent, "good"), frames=True)
    await until(lambda: host.opened, "stream open")
    host.queues["v1"].put_nowait(b"x")
    await until(lambda: sent.of("good", "computer_use_frame"), "frame for the good connection")
    await source.close()


# ---- through the computer-use wire

@pytest.mark.asyncio
async def test_wire_serves_browser_tiles_when_computer_use_is_off() -> None:
    host, sent = FakeHost(), Sent()
    source = make_source(host)

    async def no_live_view() -> None:
        return None

    wire = ComputerUseWire(
        sent, trusted=lambda c: True, live_view=no_live_view, service=lambda: None, browser=source)
    await wire.handle("c", {"type": "computer_use_subscribe"})
    assert sent.of("c", "computer_use_state") == [TILE]
    await until(lambda: host.opened, "stream open")
    host.queues["v1"].put_nowait(b"x")
    await until(lambda: sent.of("c", "computer_use_frame"), "frame")
    # Computer-use bookkeeping is unchanged: nothing is counted without a live view.
    assert wire.subscriber_count("c") == (0, 0)
    await wire.handle("c", {"type": "computer_use_unsubscribe"})
    await until(lambda: host.closed_streams == 1, "stream closed")
    await wire.cleanup_connection("c")


@pytest.mark.asyncio
async def test_wire_caps_the_frame_rate_of_a_slow_link_per_window() -> None:
    sent = Sent()
    now = [100.0]

    async def no_live_view() -> None:
        return None

    wire = ComputerUseWire(
        sent, trusted=lambda c: True, live_view=no_live_view, service=lambda: None,
        browser=make_source(None),
        frame_interval=lambda c: MOBILE_FRAME_INTERVAL_S if c == "phone" else 0.0,
        clock=lambda: now[0],
    )
    sinks = {name: wire._sink(name) for name in ("phone", "desk")}  # noqa: SLF001
    frame = {"window_id": "browser:v1", "jpeg_b64": "AAAA"}
    other = {"window_id": "browser:v2", "jpeg_b64": "BBBB"}
    state = {"window_id": "browser:v1", "state": "working"}
    for name, sink in sinks.items():
        await sink("computer_use_frame", frame)
        await sink("computer_use_state", state)  # only pictures are thinned out
        now[0] += MOBILE_FRAME_INTERVAL_S / 4
        await sink("computer_use_frame", frame)
        await sink("computer_use_frame", other)  # another window has its own clock
        now[0] += MOBILE_FRAME_INTERVAL_S
        await sink("computer_use_frame", frame)
        now[0] = 100.0
    assert len(sent.of("phone", "computer_use_frame")) == 3  # v1, v2, then v1 a second later
    assert len(sent.of("desk", "computer_use_frame")) == 4  # not capped
    assert len(sent.of("phone", "computer_use_state")) == 1


@pytest.mark.asyncio
async def test_wire_state_only_watch_costs_no_stream_and_disconnect_cleans_up() -> None:
    host, sent = FakeHost(), Sent()
    source = make_source(host)

    async def no_live_view() -> None:
        return None

    wire = ComputerUseWire(
        sent, trusted=lambda c: True, live_view=no_live_view, service=lambda: None, browser=source)
    await wire.handle("c", {"type": "computer_use_subscribe", "frames": False})
    await asyncio.sleep(0.05)
    assert host.opened == []
    await wire.cleanup_connection("c")
    assert host.listeners == []
    assert source.subscriber_count("c") == (0, 0)


@pytest.mark.asyncio
async def test_wire_releases_the_browser_stream_when_the_live_view_fails() -> None:
    host, sent = FakeHost(), Sent()
    source = make_source(host)

    async def broken_live_view() -> None:
        raise RuntimeError("live view failed")

    wire = ComputerUseWire(
        sent, trusted=lambda c: True, live_view=broken_live_view, service=lambda: None,
        browser=source)
    with pytest.raises(RuntimeError):
        await wire._subscribe("c", frames=True)  # noqa: SLF001
    assert source.subscriber_count("c") == (0, 0)
    await wire.cleanup_connection("c")


@pytest.mark.asyncio
async def test_wire_refuses_untrusted_connections_before_the_browser_source() -> None:
    host, sent = FakeHost(), Sent()
    source = make_source(host)

    async def no_live_view() -> None:
        return None

    wire = ComputerUseWire(
        sent, trusted=lambda c: False, live_view=no_live_view, service=lambda: None, browser=source)
    await wire.handle("c", {"type": "computer_use_subscribe"})
    assert sent.items == [("c", "error", {"detail": "access_denied"})]
    assert host.listeners == []
