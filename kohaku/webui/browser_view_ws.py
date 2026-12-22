"""WebUI browser-view envelopes: state for Kohaku Desktop's in-app browser.

Client envelopes (snake_case like every other WebUI type):

- ``browser_view_subscribe`` / ``browser_view_unsubscribe``, counted per connection and cleaned
  up on disconnect.
- ``browser_take_control {session, held}``: take the session's page for the user (``held``
  true, the agent pauses) or hand it back. Desktop does this through its own bridge; this is
  the way for a client that is not in the Desktop app, such as Mobile.

The server event is ``browser_view_state {available, views}``. It always carries the full
list, so a client never reconciles deltas: it is sent on subscribe and after every change the
host reports. ``available`` is false when no Desktop host is published. Only authenticated
WebUI connections may subscribe; the page's CDP URL and every token stay in the gateway.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from typing import Any

from kohaku.agent.browser_host import DesktopBrowserHost, current_host

BROWSER_VIEW_TYPES = frozenset({
    "browser_view_subscribe", "browser_view_unsubscribe", "browser_take_control",
})
_MAX_SESSION_LENGTH = 256
_PUBLIC_FIELDS = (
    "view_id", "session_key", "url", "title", "loading",
    "can_go_back", "can_go_forward", "user_control", "crashed",
)
_REBIND_POLL_S = 2.0

SendEvent = Callable[[Any, str, dict[str, Any]], Awaitable[None]]


def parse_browser_view_envelope(envelope: dict[str, Any]) -> str | None:
    """``subscribe`` or ``unsubscribe``; None when the envelope is malformed."""
    kind = envelope.get("type")
    if set(envelope) - {"type"}:
        return None
    if kind == "browser_view_subscribe":
        return "subscribe"
    if kind == "browser_view_unsubscribe":
        return "unsubscribe"
    return None


def parse_take_control(envelope: dict[str, Any]) -> tuple[str, bool] | None:
    """``(session, held)`` for a well-formed ``browser_take_control``; None otherwise."""
    session, held = envelope.get("session"), envelope.get("held")
    if (
        envelope.get("type") != "browser_take_control"
        or set(envelope) - {"type", "session", "held"}
        or not isinstance(session, str)
        or not session.strip()
        or len(session) > _MAX_SESSION_LENGTH
        or not isinstance(held, bool)
    ):
        return None
    return session, held


def public_views(host: DesktopBrowserHost | None) -> list[dict[str, Any]]:
    if host is None:
        return []
    return [
        {name: view[name] for name in _PUBLIC_FIELDS if name in view}
        for view in host.views()
    ]


class BrowserViewWire:
    def __init__(
        self,
        send_event: SendEvent,
        *,
        trusted: Callable[[Any], bool],
        host: Callable[[], DesktopBrowserHost | None] = current_host,
        poll_seconds: float = _REBIND_POLL_S,
    ) -> None:
        self._send = send_event
        self._trusted = trusted
        self._host = host
        self._poll_seconds = poll_seconds
        self._subs: dict[Any, int] = {}
        self._bound: DesktopBrowserHost | None = None
        self._unbind: Callable[[], None] | None = None
        self._poller: asyncio.Task[None] | None = None
        self._tasks: set[asyncio.Task[None]] = set()

    def subscriber_count(self, connection: Any) -> int:
        return self._subs.get(connection, 0)

    async def handle(self, connection: Any, envelope: dict[str, Any]) -> None:
        if not self._trusted(connection):
            await self._send(connection, "error", {"detail": "access_denied"})
            return
        if envelope.get("type") == "browser_take_control":
            await self._take_control(connection, envelope)
            return
        action = parse_browser_view_envelope(envelope)
        if action is None:
            await self._send(connection, "error", {"detail": "invalid_browser_view_payload"})
            return
        if action == "subscribe":
            self._subs[connection] = self._subs.get(connection, 0) + 1
            self._rebind()
            self._ensure_poller()
            await self._push(connection)
            return
        count = self._subs.get(connection, 0) - 1
        if count > 0:
            self._subs[connection] = count
        else:
            self._subs.pop(connection, None)
            self._release_if_idle()

    async def _take_control(self, connection: Any, envelope: dict[str, Any]) -> None:
        parsed = parse_take_control(envelope)
        if parsed is None:
            await self._send(connection, "error", {"detail": "invalid_browser_view_payload"})
            return
        session, held = parsed
        host = self._host()
        view_id = next(
            (view["view_id"] for view in host.views() if view.get("session_key") == session),
            None,
        ) if host is not None else None
        if host is None or not isinstance(view_id, str):
            await self._send(connection, "error", {"detail": "browser_view_unavailable"})
            return
        try:
            done = await host.set_user_control(view_id, held)
        except Exception:  # the host went away; the state event follows from its own channel
            done = False
        if not done:
            await self._send(connection, "error", {"detail": "browser_view_unavailable"})

    async def cleanup_connection(self, connection: Any) -> None:
        self._subs.pop(connection, None)
        self._release_if_idle()

    # ---- host binding

    def _rebind(self) -> bool:
        """Follow the host that is published now. True when the host changed."""
        host = self._host()
        if host is self._bound:
            return False
        if self._unbind is not None:
            self._unbind()
        self._bound, self._unbind = host, None
        if host is not None:
            host.ensure_events()
            self._unbind = host.add_listener(self._on_host_event)
        return True

    def _on_host_event(self, _event: dict[str, Any]) -> None:
        with contextlib.suppress(RuntimeError):
            task = asyncio.get_running_loop().create_task(self._push_all())
            # The loop holds tasks weakly: keep this one until it is done.
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    def _ensure_poller(self) -> None:
        if self._poller is None or self._poller.done():
            self._poller = asyncio.ensure_future(self._poll())

    async def _poll(self) -> None:
        # Desktop may publish its host after the WebUI subscribed, or restart with a new one.
        while self._subs:
            await asyncio.sleep(self._poll_seconds)
            if self._rebind():
                await self._push_all()

    def _release_if_idle(self) -> None:
        if self._subs:
            return
        if self._poller is not None:
            self._poller.cancel()
            self._poller = None
        if self._unbind is not None:
            self._unbind()
        self._bound, self._unbind = None, None

    # ---- events

    def _payload(self) -> dict[str, Any]:
        return {"available": self._bound is not None, "views": public_views(self._bound)}

    async def _push(self, connection: Any) -> None:
        await self._send(connection, "browser_view_state", self._payload())

    async def _push_all(self) -> None:
        payload = self._payload()
        for connection in list(self._subs):
            try:
                await self._send(connection, "browser_view_state", dict(payload))
            except Exception:
                self._subs.pop(connection, None)
        self._release_if_idle()
