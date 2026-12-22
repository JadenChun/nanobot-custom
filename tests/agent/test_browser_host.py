import asyncio
import json
import os
import subprocess
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from websockets.asyncio.server import ServerConnection, serve
from websockets.datastructures import Headers
from websockets.http11 import Request, Response

from kohaku.agent import browser_host
from kohaku.agent.browser_host import BrowserHostError, DesktopBrowserHost
from kohaku.desktop.browser_descriptor import (
    HostDescriptor,
    descriptor_path,
    read_descriptor,
    write_descriptor,
)
from kohaku.gateway.runtime import GatewayRuntimePaths

TOKEN = "t" * 64


class FakeHost:
    """The slice of the Electron bridge the gateway talks to."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, str | None]] = []
        self.bodies: list[Any] = []
        self.refuse = False
        self.snapshot: list[dict[str, Any]] = []
        self.event_sockets: list[ServerConnection] = []
        self.counter = 0
        self.port = 0
        self.reply: dict[str, Any] | None = None

    def handle(self, request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("Authorization")
        self.requests.append((request.method, request.url.path, auth))
        if self.refuse or auth != f"Bearer {TOKEN}":
            return httpx.Response(401)
        if request.content:
            self.bodies.append(json.loads(request.content))
        if request.url.path == "/views/gone/control":
            return httpx.Response(404, json={"error": "not_found"})
        if request.method == "POST" and request.url.path == "/views":
            self.counter += 1
            if self.reply is not None:
                return httpx.Response(200, json=self.reply)
            return httpx.Response(200, json={
                "view_id": f"v{self.counter}",
                "ws_url": f"ws://127.0.0.1:{self.port}/devtools/page/{'p' * 24}",
            })
        return httpx.Response(204)

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def process_request(self, connection: ServerConnection, request: Request) -> Response | None:
        if request.headers.get("Authorization") == f"Bearer {TOKEN}":
            return None
        return Response(401, "Unauthorized", Headers(), b"")

    async def events(self, socket: ServerConnection) -> None:
        await socket.send(json.dumps({"type": "snapshot", "views": self.snapshot}))
        self.event_sockets.append(socket)
        async for _ in socket:
            pass


@pytest.fixture
async def fake() -> AsyncIterator[tuple[FakeHost, HostDescriptor]]:
    host = FakeHost()
    async with serve(
        host.events, "127.0.0.1", 0, process_request=host.process_request,
    ) as server:
        host.port = server.sockets[0].getsockname()[1]
        yield host, HostDescriptor(url=f"http://127.0.0.1:{host.port}", token=TOKEN, pid=os.getpid())


async def until(predicate: Any, timeout: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not reached")
        await asyncio.sleep(0.01)


# ---- descriptor reading


def _write(tmp_path: Path, **overrides: Any) -> Path:
    state = tmp_path / "run" / "gateway.json"
    write_descriptor(
        state,
        url=overrides.get("url", "http://127.0.0.1:4000"),
        token=overrides.get("token", TOKEN),
        pid=overrides.get("pid", os.getpid()),
    )
    return state


def test_a_valid_descriptor_is_read(tmp_path: Path) -> None:
    state = _write(tmp_path)

    descriptor = read_descriptor(state)

    assert descriptor == HostDescriptor(url="http://127.0.0.1:4000", token=TOKEN, pid=os.getpid())
    assert TOKEN not in repr(descriptor)


def test_a_missing_descriptor_is_absent(tmp_path: Path) -> None:
    assert read_descriptor(tmp_path / "run" / "gateway.json") is None


def test_a_stale_pid_counts_as_absent(tmp_path: Path) -> None:
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    state = _write(tmp_path, pid=child.pid)

    assert read_descriptor(state) is None


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        "[]",
        json.dumps({"url": "http://127.0.0.1:4000", "token": TOKEN, "pid": 1}),
        json.dumps({"url": "http://127.0.0.1:4000", "token": TOKEN, "pid": 1, "written_at": 0, "x": 1}),
        json.dumps({"url": "http://example.com:4000", "token": TOKEN, "pid": 1, "written_at": 0}),
        json.dumps({"url": "http://127.0.0.1:4000", "token": "short", "pid": 1, "written_at": 0}),
        json.dumps({"url": "http://127.0.0.1:4000", "token": TOKEN, "pid": "1", "written_at": 0}),
        "{" + " " * 5000 + "}",
    ],
)
def test_a_malformed_descriptor_is_absent(tmp_path: Path, content: str) -> None:
    state = _write(tmp_path)
    descriptor_path(state).write_text(content, encoding="utf-8")

    assert read_descriptor(state) is None


def test_a_symlinked_descriptor_is_absent(tmp_path: Path) -> None:
    state = _write(tmp_path)
    real = descriptor_path(state)
    moved = tmp_path / "elsewhere.json"
    real.rename(moved)
    real.symlink_to(moved)

    assert read_descriptor(state) is None


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_a_descriptor_others_can_read_is_absent(tmp_path: Path) -> None:
    state = _write(tmp_path)
    descriptor_path(state).chmod(0o644)

    assert read_descriptor(state) is None


@pytest.mark.parametrize(
    ("workspace", "config_path", "stem"),
    [
        (None, None, "gateway"),
        ("/work/a", None, None),
        (None, "/cfg/other.json", None),
    ],
)
def test_descriptor_sits_beside_each_kind_of_gateway_state_file(
    tmp_path: Path, workspace: str | None, config_path: str | None, stem: str | None,
) -> None:
    paths = GatewayRuntimePaths.for_instance(
        data_dir=tmp_path, workspace=workspace, config_path=config_path,
    )
    write_descriptor(paths.state_path, url="http://127.0.0.1:4000", token=TOKEN, pid=os.getpid())

    path = descriptor_path(paths.state_path)
    assert path.parent == paths.state_path.parent
    assert path.name == paths.state_path.name.replace(".json", ".browser.json")
    if stem is not None:
        assert path.name == f"{stem}.browser.json"
    assert read_descriptor(paths.state_path) is not None


# ---- views


async def test_view_for_creates_once_and_authenticates(fake: tuple[FakeHost, HostDescriptor]) -> None:
    host, descriptor = fake
    client = DesktopBrowserHost(descriptor, transport=host.transport)
    try:
        first, second = await asyncio.gather(client.view_for("s1"), client.view_for("s1"))
        third = await client.view_for("s1")
    finally:
        client.stop()

    assert first == second == third
    assert first.view_id == "v1"
    assert [(r[0], r[1]) for r in host.requests] == [("POST", "/views")]
    assert host.requests[0][2] == f"Bearer {TOKEN}"
    assert TOKEN not in repr(first)
    assert "devtools" not in repr(first)


async def test_user_control_is_posted_to_the_view(fake: tuple[FakeHost, HostDescriptor]) -> None:
    host, descriptor = fake
    client = DesktopBrowserHost(descriptor, transport=host.transport)
    try:
        assert await client.set_user_control("v1", True) is True
        assert await client.set_user_control("v1", False) is True
        assert await client.set_user_control("gone", True) is False
    finally:
        client.stop()

    assert [(r[0], r[1]) for r in host.requests] == [
        ("POST", "/views/v1/control"), ("POST", "/views/v1/control"), ("POST", "/views/gone/control"),
    ]
    assert host.bodies == [{"held": True}, {"held": False}, {"held": True}]
    assert host.requests[0][2] == f"Bearer {TOKEN}"


async def test_user_control_on_an_unreachable_or_refusing_host_raises(
    fake: tuple[FakeHost, HostDescriptor],
) -> None:
    host, descriptor = fake
    host.refuse = True
    client = DesktopBrowserHost(descriptor, transport=host.transport)
    try:
        with pytest.raises(BrowserHostError, match="host_refused"):
            await client.set_user_control("v1", True)
    finally:
        client.stop()


async def test_a_refused_token_marks_the_host_unusable(fake: tuple[FakeHost, HostDescriptor]) -> None:
    host, descriptor = fake
    host.refuse = True
    client = DesktopBrowserHost(descriptor, transport=host.transport)
    try:
        with pytest.raises(BrowserHostError, match="host_refused"):
            await client.view_for("s1")
        assert client.alive is False
    finally:
        client.stop()


@pytest.mark.parametrize(
    "reply",
    [
        {"view_id": "v1", "ws_url": "ws://evil.example:80/devtools/page/" + "p" * 24},
        {"view_id": "v1", "ws_url": "ws://127.0.0.1:1/devtools/page/" + "p" * 24},
        {"view_id": "v1", "ws_url": "PORT/devtools/page/short"},
        {"view_id": "../v1", "ws_url": "PORT/devtools/page/" + "p" * 24},
        {"view_id": "v1"},
    ],
)
async def test_a_reply_outside_the_bridge_shape_is_refused(
    fake: tuple[FakeHost, HostDescriptor], reply: dict[str, Any],
) -> None:
    host, descriptor = fake
    host.reply = {
        key: value.replace("PORT", f"ws://127.0.0.1:{host.port}") for key, value in reply.items()
    }
    client = DesktopBrowserHost(descriptor, transport=host.transport)
    try:
        with pytest.raises(BrowserHostError, match="host_response_invalid"):
            await client.view_for("s1")
    finally:
        client.stop()


async def test_a_refused_event_stream_stops_following(fake: tuple[FakeHost, HostDescriptor]) -> None:
    _host, descriptor = fake
    client = DesktopBrowserHost(
        HostDescriptor(url=descriptor.url, token="x" * 64, pid=descriptor.pid),
    )
    try:
        client.ensure_events()
        task = client._events_task
        assert task is not None
        await asyncio.wait_for(task, 3)
        assert client.alive is False
    finally:
        client.stop()


async def test_an_unreachable_host_is_an_error_not_a_crash(tmp_path: Path) -> None:
    client = DesktopBrowserHost(HostDescriptor(url="http://127.0.0.1:9", token=TOKEN, pid=os.getpid()))
    try:
        with pytest.raises(BrowserHostError, match="host_unreachable"):
            await client.view_for("s1")
    finally:
        client.stop()


# ---- events


async def test_events_track_state_control_and_close(fake: tuple[FakeHost, HostDescriptor]) -> None:
    host, descriptor = fake
    host.snapshot = []
    client = DesktopBrowserHost(descriptor, transport=host.transport)
    seen: list[dict[str, Any]] = []
    client.add_listener(seen.append)
    try:
        handle = await client.view_for("s1")
        await until(lambda: host.event_sockets)
        state = {"view_id": handle.view_id, "session_key": "s1", "url": "about:blank", "user_control": False}
        await host.event_sockets[0].send(json.dumps({"type": "view_opened", "view": state}))
        await until(lambda: client.state_of("s1") is not None)
        assert client.user_controlled("s1") is False

        await host.event_sockets[0].send(
            json.dumps({"type": "user_control", "view": {**state, "user_control": True}}),
        )
        await until(lambda: client.user_controlled("s1"))

        await host.event_sockets[0].send(
            json.dumps({"type": "view_closed", "view_id": handle.view_id, "session_key": "s1"}),
        )
        await until(lambda: client.state_of("s1") is None)
        assert "s1" not in {h.session_key for h in client._views.values()}  # noqa: SLF001
        assert [e["type"] for e in seen] == ["snapshot", "view_opened", "user_control", "view_closed"]
        reopened = await client.view_for("s1")
        assert reopened.view_id == "v2"
    finally:
        client.stop()


async def test_reconnect_snapshot_reports_views_that_closed_meanwhile(
    fake: tuple[FakeHost, HostDescriptor],
) -> None:
    host, descriptor = fake
    client = DesktopBrowserHost(descriptor, transport=host.transport)
    closed: list[dict[str, Any]] = []
    client.add_listener(lambda e: closed.append(e) if e["type"] == "view_closed" else None)
    try:
        handle = await client.view_for("s1")
        await until(lambda: host.event_sockets)
        state = {"view_id": handle.view_id, "session_key": "s1"}
        await host.event_sockets[0].send(json.dumps({"type": "view_opened", "view": state}))
        await until(lambda: client.state_of("s1") is not None)
        # The stream drops; the host no longer has the view when it comes back.
        host.snapshot = []
        await host.event_sockets[0].close()
        await until(lambda: len(host.event_sockets) == 2)
        await until(lambda: closed)
        assert closed[0] == {"type": "view_closed", "view_id": handle.view_id, "session_key": "s1"}
    finally:
        client.stop()


async def test_a_snapshot_older_than_a_new_view_does_not_close_it(
    fake: tuple[FakeHost, HostDescriptor],
) -> None:
    host, descriptor = fake
    client = DesktopBrowserHost(descriptor, transport=host.transport)
    closed: list[dict[str, Any]] = []
    client.add_listener(lambda e: closed.append(e) if e["type"] == "view_closed" else None)
    try:
        handle = await client.view_for("s1")
        await until(lambda: host.event_sockets)  # The empty snapshot arrived after creation.
        assert (await client.view_for("s1")) == handle
        assert closed == []
    finally:
        client.stop()


async def test_a_crashed_view_is_reopened(fake: tuple[FakeHost, HostDescriptor]) -> None:
    host, descriptor = fake
    client = DesktopBrowserHost(descriptor, transport=host.transport)
    try:
        handle = await client.view_for("s1")
        await until(lambda: host.event_sockets)
        await host.event_sockets[0].send(json.dumps({
            "type": "crashed",
            "view": {"view_id": handle.view_id, "session_key": "s1", "crashed": True},
        }))
        await until(lambda: (client.state_of("s1") or {}).get("crashed") is True)

        assert (await client.view_for("s1")).view_id == "v2"
    finally:
        client.stop()


# ---- discovery


async def test_current_host_follows_the_descriptor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state = tmp_path / "run" / "gateway.json"
    monkeypatch.setattr(browser_host, "_state_path", None)
    monkeypatch.setattr(browser_host, "_host", None)
    assert browser_host.current_host() is None

    browser_host.configure_state_path(state)
    try:
        assert browser_host.current_host() is None

        write_descriptor(state, url="http://127.0.0.1:4000", token=TOKEN, pid=os.getpid())
        first = browser_host.current_host()
        assert first is not None
        assert browser_host.current_host() is first

        write_descriptor(state, url="http://127.0.0.1:4001", token="u" * 64, pid=os.getpid())
        second = browser_host.current_host()
        assert second is not None and second is not first

        descriptor_path(state).unlink()
        assert browser_host.current_host() is None
    finally:
        browser_host.configure_state_path(None)
