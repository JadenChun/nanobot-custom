"""WebUI browser-view envelopes: state, session-scoped frames, control, close, and rebinding."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest

from kohaku.webui.browser_view_ws import (
    BrowserViewWire,
    parse_browser_close,
    parse_browser_frames_envelope,
    parse_browser_view_envelope,
    parse_take_control,
    public_views,
    view_lifecycle_state,
)
from kohaku.webui.computer_use_ws import MOBILE_FRAME_INTERVAL_S

VIEW = {
    "view_id": "v1", "session_key": "websocket:a", "url": "https://example.com/",
    "title": "Example", "loading": False, "can_go_back": False, "can_go_forward": False,
    "user_control": False, "crashed": False, "last_used_at": 1000,
}
VIEW_B = {
    "view_id": "v2", "session_key": "websocket:b", "url": "https://example.org/",
    "title": "Other", "loading": False, "can_go_back": False, "can_go_forward": False,
    "user_control": False, "crashed": False, "last_used_at": 2000,
}
PUBLIC_VIEW = {**VIEW, "state": "idle"}


class FakeHost:
    def __init__(self, views: list[dict[str, Any]] | None = None) -> None:
        self._views = list(views) if views is not None else []
        self.active: set[str] = set()
        self.listeners: list[Callable[[dict[str, Any]], None]] = []
        self.events_started = 0
        self.control_calls: list[tuple[str, bool]] = []
        self.control_result: bool | Exception = True
        self.close_calls: list[str] = []
        self.close_result: bool | Exception = True
        self.opened: list[tuple[str, int, float]] = []
        self.queues: dict[str, asyncio.Queue[bytes | None]] = {}
        self.fail_opens = 0
        self.open_count = 0
        self.closed_streams = 0

    def views(self) -> list[dict[str, Any]]:
        return [dict(v) for v in self._views]

    def is_active(self, session_key: str) -> bool:
        return session_key in self.active

    def view_id_for_session(self, session_key: str) -> str | None:
        return next(
            (str(v["view_id"]) for v in self._views if v.get("session_key") == session_key),
            None,
        )

    async def set_user_control(self, view_id: str, held: bool) -> bool:
        self.control_calls.append((view_id, held))
        if isinstance(self.control_result, Exception):
            raise self.control_result
        return self.control_result

    async def close_session(self, session_key: str) -> bool:
        self.close_calls.append(session_key)
        if isinstance(self.close_result, Exception):
            raise self.close_result
        before = len(self._views)
        self._views = [v for v in self._views if v.get("session_key") != session_key]
        return len(self._views) != before if self.close_result else False

    def ensure_events(self) -> None:
        self.events_started += 1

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

    def states(self, connection: Any) -> list[dict[str, Any]]:
        return [f for c, e, f in self.items if c is connection and e == "browser_view_state"]

    def frames(self, connection: Any) -> list[dict[str, Any]]:
        return [f for c, e, f in self.items if c is connection and e == "browser_view_frame"]


async def until(check: Callable[[], bool], what: str = "condition") -> None:
    for _ in range(300):
        if check():
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"timed out waiting for {what}")


def _wire(host: FakeHost | None, sent: Sent, trusted: bool = True, **kwargs: Any) -> BrowserViewWire:
    async def default_fps() -> float:
        return 2.5

    return BrowserViewWire(
        sent,
        trusted=lambda c: trusted,
        host=lambda: host,  # type: ignore[arg-type,return-value]
        fps=default_fps,
        retry_seconds=0.02,
        clock=lambda: 123.0,
        **kwargs,
    )


@pytest.mark.parametrize("envelope", [
    {"type": "browser_view_subscribe", "frames": True},
    {"type": "browser_view_other"},
    {"type": "browser_view_unsubscribe", "x": 1},
])
def test_invalid_envelopes(envelope: dict[str, Any]) -> None:
    assert parse_browser_view_envelope(envelope) is None


@pytest.mark.parametrize("envelope", [
    {"type": "browser_view_frames_subscribe"},
    {"type": "browser_view_frames_subscribe", "session": ""},
    {"type": "browser_view_frames_subscribe", "session": "a\nb"},
    {"type": "browser_view_frames_subscribe", "session": "x" * 257},
    {"type": "browser_view_frames_subscribe", "session": "websocket:a", "extra": 1},
    {"type": "browser_view_frames_unsubscribe", "session": " "},
    {"type": "browser_view_subscribe", "session": "websocket:a"},
])
def test_invalid_frame_envelopes(envelope: dict[str, Any]) -> None:
    assert parse_browser_frames_envelope(envelope) is None


def test_valid_frame_envelopes() -> None:
    assert parse_browser_frames_envelope(
        {"type": "browser_view_frames_subscribe", "session": "websocket:a"},
    ) == ("subscribe", "websocket:a")
    assert parse_browser_frames_envelope(
        {"type": "browser_view_frames_unsubscribe", "session": "websocket:a"},
    ) == ("unsubscribe", "websocket:a")


@pytest.mark.parametrize("envelope", [
    {"type": "browser_close"},
    {"type": "browser_close", "session": ""},
    {"type": "browser_close", "session": "a\x00b"},
    {"type": "browser_close", "session": "x" * 257},
    {"type": "browser_close", "session": "websocket:a", "force": True},
])
def test_invalid_close_envelopes(envelope: dict[str, Any]) -> None:
    assert parse_browser_close(envelope) is None


def test_valid_close_envelope() -> None:
    assert parse_browser_close({"type": "browser_close", "session": "websocket:a"}) == "websocket:a"


def test_public_views_drop_unknown_fields_and_compute_lifecycle_state() -> None:
    assert view_lifecycle_state(VIEW, active=False) == "idle"
    assert view_lifecycle_state(VIEW, active=True) == "working"
    assert view_lifecycle_state({**VIEW, "loading": True}, active=False) == "working"
    assert view_lifecycle_state({**VIEW, "user_control": True, "loading": True}, active=True) == "paused"
    assert view_lifecycle_state({**VIEW, "crashed": True, "user_control": True}, active=True) == "crashed"

    host = FakeHost([{**VIEW, "ws_url": "ws://secret", "token": "t"}])
    assert public_views(host) == [PUBLIC_VIEW]  # type: ignore[arg-type]
    host.active.add("websocket:a")
    assert public_views(host) == [{**VIEW, "state": "working"}]  # type: ignore[arg-type]
    assert public_views(None) == []


@pytest.mark.asyncio
async def test_untrusted_connection_is_refused() -> None:
    sent = Sent()
    wire = _wire(FakeHost([VIEW]), sent, trusted=False)
    for envelope in (
        {"type": "browser_view_subscribe"},
        {"type": "browser_view_frames_subscribe", "session": "websocket:a"},
        {"type": "browser_take_control", "session": "websocket:a", "held": True},
        {"type": "browser_close", "session": "websocket:a"},
    ):
        await wire.handle("c", envelope)
    assert sent.items == [("c", "error", {"detail": "access_denied"})] * 4
    assert wire.subscriber_count("c") == 0
    assert wire.frame_subscriber_count("c", "websocket:a") == 0


@pytest.mark.asyncio
async def test_subscribe_pushes_state_and_follows_host_events() -> None:
    sent, host = Sent(), FakeHost([VIEW])
    wire = _wire(host, sent)
    await wire.handle("c", {"type": "browser_view_subscribe"})
    assert sent.states("c") == [{"available": True, "views": [PUBLIC_VIEW]}]
    assert host.events_started == 1 and len(host.listeners) == 1

    host._views = [{**VIEW, "user_control": True}]
    host.listeners[0]({"type": "user_control"})
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert sent.states("c")[-1]["views"][0]["user_control"] is True
    assert sent.states("c")[-1]["views"][0]["state"] == "paused"

    await wire.handle("c", {"type": "browser_view_unsubscribe"})
    assert host.listeners == []
    assert wire.subscriber_count("c") == 0


@pytest.mark.asyncio
async def test_no_host_reports_unavailable_then_rebinds() -> None:
    sent = Sent()
    current: list[FakeHost | None] = [None]
    wire = BrowserViewWire(
        sent, trusted=lambda c: True, host=lambda: current[0],  # type: ignore[arg-type,return-value]
        poll_seconds=0.01,
    )
    await wire.handle("c", {"type": "browser_view_subscribe"})
    assert sent.states("c") == [{"available": False, "views": []}]

    current[0] = FakeHost([VIEW])
    await asyncio.sleep(0.05)
    assert sent.states("c")[-1] == {"available": True, "views": [PUBLIC_VIEW]}
    await wire.cleanup_connection("c")
    assert current[0].listeners == []


@pytest.mark.asyncio
async def test_disconnect_cleans_up_and_stops_polling() -> None:
    sent, host = Sent(), FakeHost([VIEW])
    wire = _wire(host, sent)
    await wire.handle("a", {"type": "browser_view_subscribe"})
    await wire.handle("b", {"type": "browser_view_subscribe"})
    await wire.cleanup_connection("a")
    assert len(host.listeners) == 1
    await wire.cleanup_connection("b")
    assert host.listeners == []


@pytest.mark.asyncio
async def test_frames_are_strictly_session_scoped_and_only_pump_watched_views() -> None:
    sent, host = Sent(), FakeHost([VIEW, VIEW_B])
    wire = _wire(host, sent)
    await wire.handle("a", {"type": "browser_view_frames_subscribe", "session": "websocket:a"})
    await until(lambda: host.opened == [("v1", 1280, 2.5)], "v1 pump opened")
    await asyncio.sleep(0.05)
    assert host.opened == [("v1", 1280, 2.5)]  # v2 is NEVER pumped

    await wire.handle("b", {"type": "browser_view_frames_subscribe", "session": "websocket:b"})
    await until(lambda: ("v2", 1280, 2.5) in host.opened, "v2 pump opened")

    host.queues["v1"].put_nowait(b"\xff\xd8aaa")
    host.queues["v2"].put_nowait(b"\xff\xd8bbb")
    await until(lambda: sent.frames("a") and sent.frames("b"), "both frames delivered")
    assert sent.frames("a") == [{
        "view_id": "v1",
        "session": "websocket:a",
        "jpeg_b64": base64.b64encode(b"\xff\xd8aaa").decode("ascii"),
        "ts": 123.0,
    }]
    assert sent.frames("b") == [{
        "view_id": "v2",
        "session": "websocket:b",
        "jpeg_b64": base64.b64encode(b"\xff\xd8bbb").decode("ascii"),
        "ts": 123.0,
    }]

    await wire.handle("a", {"type": "browser_view_frames_unsubscribe", "session": "websocket:a"})
    await until(lambda: host.closed_streams == 1, "v1 pump closed")
    assert wire.streaming  # v2 still active
    await wire.cleanup_connection("b")
    await until(lambda: host.closed_streams == 2, "v2 pump closed")
    assert not wire.streaming
    assert host.listeners == []
    await wire.close()


@pytest.mark.asyncio
async def test_two_viewers_on_same_session_share_one_pump() -> None:
    sent, host = Sent(), FakeHost([VIEW])
    wire = _wire(host, sent)
    await wire.handle("a", {"type": "browser_view_frames_subscribe", "session": "websocket:a"})
    await wire.handle("b", {"type": "browser_view_frames_subscribe", "session": "websocket:a"})
    await until(lambda: host.opened, "pump opened")
    await asyncio.sleep(0.05)
    assert host.open_count == 1
    host.queues["v1"].put_nowait(b"x")
    await until(lambda: sent.frames("a") and sent.frames("b"), "both viewers got frame")
    await wire.cleanup_connection("a")
    assert wire.streaming
    await wire.cleanup_connection("b")
    await until(lambda: host.closed_streams == 1, "pump closed")
    await wire.close()


@pytest.mark.asyncio
async def test_mobile_frame_interval_caps_rate_per_view() -> None:
    sent, host = Sent(), FakeHost([VIEW, VIEW_B])
    now = [100.0]
    wire = _wire(
        host,
        sent,
        frame_interval=lambda c: MOBILE_FRAME_INTERVAL_S if c == "phone" else 0.0,
        monotonic=lambda: now[0],
    )
    await wire.handle("phone", {"type": "browser_view_frames_subscribe", "session": "websocket:a"})
    await wire.handle("desk", {"type": "browser_view_frames_subscribe", "session": "websocket:a"})
    await wire.handle("phone", {"type": "browser_view_frames_subscribe", "session": "websocket:b"})
    await until(lambda: len(host.opened) == 2, "both pumps")

    await wire._broadcast_frame("v1", b"1")  # noqa: SLF001
    now[0] += MOBILE_FRAME_INTERVAL_S / 4
    await wire._broadcast_frame("v1", b"2")  # noqa: SLF001
    await wire._broadcast_frame("v2", b"3")  # noqa: SLF001
    now[0] += MOBILE_FRAME_INTERVAL_S
    await wire._broadcast_frame("v1", b"4")  # noqa: SLF001

    assert [f["view_id"] for f in sent.frames("phone")] == ["v1", "v2", "v1"]
    assert [f["view_id"] for f in sent.frames("desk")] == ["v1", "v1", "v1"]
    await wire.close()


@pytest.mark.asyncio
async def test_crashed_view_does_not_pump_and_dropped_stream_retries() -> None:
    sent, host = Sent(), FakeHost([{**VIEW, "crashed": True}])
    wire = _wire(host, sent)
    await wire.handle("c", {"type": "browser_view_frames_subscribe", "session": "websocket:a"})
    await asyncio.sleep(0.05)
    assert host.open_count == 0
    host.fail_opens = 1
    host.change([dict(VIEW)])
    await until(lambda: host.opened, "pump reopened after recovery and retry")
    assert host.open_count == 2
    host.change([{**VIEW, "crashed": True}])
    await until(lambda: host.closed_streams == 1, "pump stopped on crash")
    await wire.close()


@pytest.mark.asyncio
async def test_close_view_closes_session_and_is_idempotent() -> None:
    sent, host = Sent(), FakeHost([VIEW])
    wire = _wire(host, sent)
    await wire.handle("c", {"type": "browser_view_subscribe"})
    await wire.handle("c", {"type": "browser_view_frames_subscribe", "session": "websocket:a"})
    await until(lambda: host.opened, "pump open")

    await wire.handle("c", {"type": "browser_close", "session": "websocket:a"})
    assert host.close_calls == ["websocket:a"]
    await until(lambda: host.closed_streams == 1, "pump stopped")
    assert sent.states("c")[-1] == {"available": True, "views": []}

    # Calling close again for an already-closed session is a harmless no-op.
    await wire.handle("c", {"type": "browser_close", "session": "websocket:a"})
    assert host.close_calls == ["websocket:a", "websocket:a"]
    assert [i for i in sent.items if i[1] == "error"] == []
    await wire.close()


@pytest.mark.asyncio
async def test_close_view_reports_unavailable_when_host_missing_or_fails() -> None:
    sent = Sent()
    await _wire(None, sent).handle("c", {"type": "browser_close", "session": "websocket:a"})
    host = FakeHost([VIEW])
    host.close_result = RuntimeError("host_unreachable")
    await _wire(host, sent).handle("c", {"type": "browser_close", "session": "websocket:a"})
    assert sent.items == [
        ("c", "error", {"detail": "browser_view_unavailable"}),
        ("c", "error", {"detail": "browser_view_unavailable"}),
    ]


@pytest.mark.parametrize("envelope", [
    {"type": "browser_take_control", "session": "websocket:a"},
    {"type": "browser_take_control", "held": True},
    {"type": "browser_take_control", "session": "", "held": True},
    {"type": "browser_take_control", "session": " ", "held": True},
    {"type": "browser_take_control", "session": "x" * 257, "held": True},
    {"type": "browser_take_control", "session": "websocket:a", "held": "yes"},
    {"type": "browser_take_control", "session": "websocket:a", "held": 1},
    {"type": "browser_take_control", "session": "websocket:a", "held": True, "view_id": "v1"},
    {"type": "browser_view_subscribe", "session": "websocket:a", "held": True},
])
def test_invalid_take_control(envelope: dict[str, Any]) -> None:
    assert parse_take_control(envelope) is None


def test_valid_take_control() -> None:
    envelope = {"type": "browser_take_control", "session": "websocket:a", "held": False}
    assert parse_take_control(envelope) == ("websocket:a", False)


@pytest.mark.asyncio
async def test_take_control_holds_and_releases_the_sessions_view() -> None:
    sent, host = Sent(), FakeHost([VIEW, VIEW_B])
    wire = _wire(host, sent)
    await wire.handle("c", {"type": "browser_take_control", "session": "websocket:b", "held": True})
    await wire.handle("c", {"type": "browser_take_control", "session": "websocket:b", "held": False})
    assert host.control_calls == [("v2", True), ("v2", False)]
    assert sent.items == []


@pytest.mark.asyncio
async def test_take_control_without_a_view_or_host_reports_it() -> None:
    unavailable = ("c", "error", {"detail": "browser_view_unavailable"})
    for host in (FakeHost([VIEW]), None):
        sent = Sent()
        await _wire(host, sent).handle(
            "c", {"type": "browser_take_control", "session": "websocket:zzz", "held": True})
        assert sent.items == [unavailable]
        if host is not None:
            assert host.control_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("result", [False, RuntimeError("host_unreachable")])
async def test_take_control_failure_is_reported(result: bool | Exception) -> None:
    sent, host = Sent(), FakeHost([VIEW])
    host.control_result = result
    await _wire(host, sent).handle(
        "c", {"type": "browser_take_control", "session": "websocket:a", "held": True})
    assert sent.items == [("c", "error", {"detail": "browser_view_unavailable"})]


@pytest.mark.asyncio
async def test_take_control_checks_shape() -> None:
    sent, host = Sent(), FakeHost([VIEW])
    await _wire(host, sent).handle("c", {"type": "browser_take_control", "session": "websocket:a"})
    await _wire(host, sent).handle("c", {"type": "browser_close"})
    await _wire(host, sent).handle("c", {"type": "browser_view_frames_subscribe"})
    assert [i[2]["detail"] for i in sent.items] == [
        "invalid_browser_view_payload",
        "invalid_browser_view_payload",
        "invalid_browser_view_payload",
    ]
    assert host.control_calls == [] and host.close_calls == []
