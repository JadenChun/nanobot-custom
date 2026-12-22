"""WebUI browser-view envelopes: auth, validation, full-state pushes, host rebinding."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from kohaku.webui.browser_view_ws import (
    BrowserViewWire,
    parse_browser_view_envelope,
    parse_take_control,
    public_views,
)

VIEW = {
    "view_id": "v1", "session_key": "websocket:a", "url": "https://example.com/",
    "title": "Example", "loading": False, "can_go_back": False, "can_go_forward": False,
    "user_control": False, "crashed": False,
}


class FakeHost:
    def __init__(self, views: list[dict[str, Any]] | None = None) -> None:
        self._views = views or []
        self.listeners: list[Any] = []
        self.events_started = 0
        self.control_calls: list[tuple[str, bool]] = []
        self.control_result: bool | Exception = True

    def views(self) -> list[dict[str, Any]]:
        return [dict(v) for v in self._views]

    async def set_user_control(self, view_id: str, held: bool) -> bool:
        self.control_calls.append((view_id, held))
        if isinstance(self.control_result, Exception):
            raise self.control_result
        return self.control_result

    def ensure_events(self) -> None:
        self.events_started += 1

    def add_listener(self, listener: Any):
        self.listeners.append(listener)
        return lambda: self.listeners.remove(listener) if listener in self.listeners else None


class Sent:
    def __init__(self) -> None:
        self.items: list[tuple[Any, str, dict[str, Any]]] = []

    async def __call__(self, connection: Any, event: str, fields: dict[str, Any]) -> None:
        self.items.append((connection, event, fields))

    def states(self, connection: Any) -> list[dict[str, Any]]:
        return [f for c, e, f in self.items if c is connection and e == "browser_view_state"]


@pytest.mark.parametrize("envelope", [
    {"type": "browser_view_subscribe", "frames": True},
    {"type": "browser_view_other"},
    {"type": "browser_view_unsubscribe", "x": 1},
])
def test_invalid_envelopes(envelope: dict[str, Any]) -> None:
    assert parse_browser_view_envelope(envelope) is None


def test_public_views_drop_unknown_fields() -> None:
    host = FakeHost([{**VIEW, "ws_url": "ws://secret", "token": "t"}])
    assert public_views(host) == [VIEW]  # type: ignore[arg-type]
    assert public_views(None) == []


@pytest.mark.asyncio
async def test_untrusted_connection_is_refused() -> None:
    sent = Sent()
    wire = BrowserViewWire(sent, trusted=lambda c: False, host=lambda: FakeHost())  # type: ignore[arg-type,return-value]
    await wire.handle("c", {"type": "browser_view_subscribe"})
    assert sent.items == [("c", "error", {"detail": "access_denied"})]
    assert wire.subscriber_count("c") == 0


@pytest.mark.asyncio
async def test_subscribe_pushes_state_and_follows_host_events() -> None:
    sent, host = Sent(), FakeHost([VIEW])
    wire = BrowserViewWire(sent, trusted=lambda c: True, host=lambda: host)  # type: ignore[arg-type,return-value]
    await wire.handle("c", {"type": "browser_view_subscribe"})
    assert sent.states("c") == [{"available": True, "views": [VIEW]}]
    assert host.events_started == 1 and len(host.listeners) == 1

    host._views = [{**VIEW, "user_control": True}]
    host.listeners[0]({"type": "user_control"})
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert sent.states("c")[-1]["views"][0]["user_control"] is True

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
    assert sent.states("c")[-1] == {"available": True, "views": [VIEW]}
    await wire.cleanup_connection("c")
    assert current[0].listeners == []


@pytest.mark.asyncio
async def test_disconnect_cleans_up_and_stops_polling() -> None:
    sent, host = Sent(), FakeHost([VIEW])
    wire = BrowserViewWire(sent, trusted=lambda c: True, host=lambda: host)  # type: ignore[arg-type,return-value]
    await wire.handle("a", {"type": "browser_view_subscribe"})
    await wire.handle("b", {"type": "browser_view_subscribe"})
    await wire.cleanup_connection("a")
    assert len(host.listeners) == 1
    await wire.cleanup_connection("b")
    assert host.listeners == []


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


def _wire(host: FakeHost | None, sent: Sent, trusted: bool = True) -> BrowserViewWire:
    return BrowserViewWire(sent, trusted=lambda c: trusted, host=lambda: host)  # type: ignore[arg-type,return-value]


@pytest.mark.asyncio
async def test_take_control_holds_and_releases_the_sessions_view() -> None:
    sent, host = Sent(), FakeHost([VIEW, {**VIEW, "view_id": "v2", "session_key": "websocket:b"}])
    wire = _wire(host, sent)
    await wire.handle("c", {"type": "browser_take_control", "session": "websocket:b", "held": True})
    await wire.handle("c", {"type": "browser_take_control", "session": "websocket:b", "held": False})
    assert host.control_calls == [("v2", True), ("v2", False)]
    assert sent.items == []  # the new state arrives through the host's own events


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
async def test_take_control_checks_trust_and_shape() -> None:
    sent, host = Sent(), FakeHost([VIEW])
    await _wire(host, sent, trusted=False).handle(
        "c", {"type": "browser_take_control", "session": "websocket:a", "held": True})
    await _wire(host, sent).handle("c", {"type": "browser_take_control", "session": "websocket:a"})
    assert [i[2]["detail"] for i in sent.items] == ["access_denied", "invalid_browser_view_payload"]
    assert host.control_calls == []
