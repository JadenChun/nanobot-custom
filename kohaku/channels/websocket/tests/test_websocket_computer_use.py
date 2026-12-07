"""WebUI computer-use envelopes: subscribe counting, Stop routing, validation, no-op when off."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from kohaku.computer_use.live_view import STATE_EVENT, LiveView
from kohaku.computer_use.service import ComputerUseService
from kohaku.config.schema import ComputerUseConfig
from kohaku.webui.computer_use_ws import ComputerUseWire, parse_computer_use_envelope
from tests.computer_use.fake_adapter import FakeCuaAdapter, FakeWindow

SAFARI = "100:1"


class Sent:
    def __init__(self) -> None:
        self.items: list[tuple[Any, str, dict[str, Any]]] = []

    async def __call__(self, connection: Any, event: str, fields: dict[str, Any]) -> None:
        self.items.append((connection, event, fields))

    def for_(self, connection: Any, event: str) -> list[dict[str, Any]]:
        return [f for c, e, f in self.items if c is connection and e == event]


def make_wire(tmp_path: Path, *, enabled: bool = True, trusted: set[Any] | None = None):
    adapter = FakeCuaAdapter([FakeWindow(100, 1, "Safari", "Docs")])
    service = ComputerUseService(ComputerUseConfig(), adapter,
                                 audit_path=tmp_path / "audit.jsonl", protected_pids=[999])
    live = LiveView(service, fps=1.5)
    sent = Sent()

    async def live_view() -> LiveView | None:
        return live if enabled else None

    wire = ComputerUseWire(
        sent,
        trusted=(lambda c: c in trusted) if trusted is not None else (lambda c: True),
        live_view=live_view,
        service=lambda: service if enabled else None,
    )
    return wire, service, live, sent


@pytest.mark.parametrize("envelope", [
    {"type": "computer_use_subscribe", "frames": "yes"},
    {"type": "computer_use_subscribe", "extra": 1},
    {"type": "computer_use_stop"},
    {"type": "computer_use_stop", "session": ""},
    {"type": "computer_use_stop", "session": 5},
    {"type": "computer_use_stop", "session": "x" * 300},
    {"type": "computer_use_stop_all", "session": "a"},
    {"type": "computer_use_other"},
])
def test_invalid_payloads_are_rejected(envelope: dict[str, Any]) -> None:
    assert parse_computer_use_envelope(envelope) is None


def test_valid_payloads() -> None:
    assert parse_computer_use_envelope({"type": "computer_use_subscribe"}) == {
        "action": "subscribe", "frames": True, "session": None}
    assert parse_computer_use_envelope({"type": "computer_use_unsubscribe", "frames": False}) \
        == {"action": "unsubscribe", "frames": False, "session": None}
    assert parse_computer_use_envelope({"type": "computer_use_stop", "session": "websocket:c"}) \
        == {"action": "stop", "frames": False, "session": "websocket:c"}


async def test_invalid_payload_gets_error_event(tmp_path: Path) -> None:
    wire, _, _, sent = make_wire(tmp_path)
    conn = object()
    await wire.handle(conn, {"type": "computer_use_stop", "session": 3})
    assert sent.for_(conn, "error") == [{"detail": "invalid_computer_use_payload"}]


async def test_untrusted_connection_is_denied(tmp_path: Path) -> None:
    wire, _, live, sent = make_wire(tmp_path, trusted=set())
    conn = object()
    await wire.handle(conn, {"type": "computer_use_subscribe"})
    assert sent.for_(conn, "error") == [{"detail": "access_denied"}]
    assert not live.running


async def test_subscribe_counting_and_unsubscribe(tmp_path: Path) -> None:
    wire, service, live, sent = make_wire(tmp_path)
    conn = object()
    await service.acquire("a", SAFARI)
    await wire.handle(conn, {"type": "computer_use_subscribe", "frames": False})
    assert sent.for_(conn, STATE_EVENT) == [
        {"window_id": SAFARI, "session": "a", "app": "Safari", "title": "Docs",
         "state": "working"}]
    await wire.handle(conn, {"type": "computer_use_subscribe"})
    await wire.handle(conn, {"type": "computer_use_subscribe"})
    assert wire.subscriber_count(conn) == (1, 2)
    assert len(sent.for_(conn, STATE_EVENT)) == 1  # snapshot only once per connection
    assert live.running
    await wire.handle(conn, {"type": "computer_use_unsubscribe"})
    await wire.handle(conn, {"type": "computer_use_unsubscribe"})
    assert wire.subscriber_count(conn) == (1, 0)
    assert live.running  # state-only watch keeps the loop (no captures)
    await wire.handle(conn, {"type": "computer_use_unsubscribe", "frames": False})
    assert wire.subscriber_count(conn) == (0, 0)
    assert not live.running
    await live.close()


async def test_disconnect_cleans_up(tmp_path: Path) -> None:
    wire, _, live, _ = make_wire(tmp_path)
    one, two = object(), object()
    await wire.handle(one, {"type": "computer_use_subscribe"})
    await wire.handle(two, {"type": "computer_use_subscribe"})
    await wire.cleanup_connection(one)
    assert wire.subscriber_count(one) == (0, 0)
    assert live.running
    await wire.cleanup_connection(two)
    assert not live.running
    await wire.cleanup_connection(two)  # idempotent


async def test_stopped_session_next_call_returns_stopped(tmp_path: Path) -> None:
    from kohaku.computer_use.service import ComputerUseError

    wire, service, _, _ = make_wire(tmp_path)
    conn = object()
    await service.acquire("a", SAFARI)
    await wire.handle(conn, {"type": "computer_use_stop", "session": "a"})
    with pytest.raises(ComputerUseError) as exc:
        await service.observe("a", SAFARI)
    assert exc.value.code == "stopped"

    await service.acquire("b", SAFARI)
    await wire.handle(conn, {"type": "computer_use_stop_all"})
    assert service.held_by(SAFARI) is None
    with pytest.raises(ComputerUseError) as exc:
        await service.observe("b", SAFARI)
    assert exc.value.code == "stopped"


async def test_stop_of_unknown_session_is_ignored(tmp_path: Path) -> None:
    wire, service, _, _ = make_wire(tmp_path)
    await wire.handle(object(), {"type": "computer_use_stop", "session": "never-ran"})
    await service.acquire("never-ran", SAFARI)  # not pre-stopped
    assert service.held_by(SAFARI) == "never-ran"


async def test_disabled_is_a_harmless_noop(tmp_path: Path) -> None:
    wire, _, live, sent = make_wire(tmp_path, enabled=False)
    conn = object()
    for envelope in ({"type": "computer_use_subscribe"}, {"type": "computer_use_unsubscribe"},
                     {"type": "computer_use_stop", "session": "a"},
                     {"type": "computer_use_stop_all"}):
        await wire.handle(conn, envelope)
    await wire.cleanup_connection(conn)
    assert sent.items == []
    assert not live.running


# -- through the real WebSocket channel router -------------------------------

@pytest.fixture
def bus() -> MagicMock:
    b = MagicMock()
    b.publish_inbound = AsyncMock()
    return b


async def test_channel_routes_computer_use_envelopes(bus: MagicMock, tmp_path: Path) -> None:
    from kohaku.channels.websocket.runtime import WebSocketChannel
    from kohaku.channels.websocket.tests.test_websocket_channel import _basic_handler

    channel = WebSocketChannel({"enabled": True, "allowFrom": ["*"]}, bus,
                               gateway=_basic_handler(bus, workspace_path=tmp_path))
    wire = channel._commands.computer_use
    handled: list[dict[str, Any]] = []
    cleaned: list[Any] = []

    async def handle(connection: Any, envelope: dict[str, Any]) -> None:
        handled.append(envelope)

    async def cleanup(connection: Any) -> None:
        cleaned.append(connection)

    wire.handle = handle  # type: ignore[method-assign]
    wire.cleanup_connection = cleanup  # type: ignore[method-assign]
    connection = AsyncMock()
    channel._webui_connections.add(connection)
    await channel._dispatch_envelope(connection, "c", {"type": "computer_use_subscribe"})
    await channel._dispatch_envelope(connection, "c", {"type": "computer_use_stop_all"})
    await channel._cleanup_connection(connection)
    assert [e["type"] for e in handled] == ["computer_use_subscribe", "computer_use_stop_all"]
    assert cleaned == [connection]


async def test_channel_subscribe_is_noop_when_computer_use_disabled(
    bus: MagicMock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import kohaku.agent.tools.computer_use as tool_module
    from kohaku.channels.websocket.runtime import WebSocketChannel
    from kohaku.channels.websocket.tests.test_websocket_channel import _basic_handler

    monkeypatch.setattr(tool_module, "_shared", None)
    channel = WebSocketChannel({"enabled": True, "allowFrom": ["*"]}, bus,
                               gateway=_basic_handler(bus, workspace_path=tmp_path))
    connection = AsyncMock()
    channel._webui_connections.add(connection)
    await channel._dispatch_envelope(connection, "c", {"type": "computer_use_subscribe"})
    assert channel._commands.computer_use.subscriber_count(connection) == (0, 0)
    assert tool_module.shared_computer_use() is None
    await channel._cleanup_connection(connection)
