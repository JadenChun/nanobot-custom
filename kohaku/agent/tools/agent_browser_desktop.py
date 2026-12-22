"""Rules for driving Kohaku Desktop's in-app browser through the agent-browser CLI.

The desktop target hands agent-browser a CDP socket that the host filters, but the CLI has
commands whose purpose is to reach beyond one page: other tabs, saved state, cookies, proxies,
recording. The host would refuse most of them; refusing here as well gives the model a clear
message instead of an opaque protocol error, and keeps the allowlist reviewable in one place.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

# Commands the model may run against the user-visible browser. Anything not listed is refused,
# so a CLI release that adds a command never widens the surface by itself.
DESKTOP_ACTIONS = frozenset({
    "open", "navigate", "goto", "back", "forward", "reload", "snapshot",
    "click", "dblclick", "fill", "type", "press", "hover", "focus",
    "check", "uncheck", "select", "scroll", "scrollintoview", "wait",
    "get", "is", "find", "eval", "screenshot", "dialog", "console", "errors",
    "network", "url", "title", "close",
})

# Options that choose a browser, a profile, stored state or an extension. They contradict the
# fixed target, so they are refused even where the CLI would accept them.
DESKTOP_REFUSED_OPTIONS = frozenset({
    "--auto-connect", "--profile", "--state", "--provider", "--executable-path",
    "--args", "--extension",
})

_WS_URL = re.compile(r"wss?://[^\s\"'<>]*/devtools/page/[A-Za-z0-9_-]+")


def desktop_session_name(session_key: str) -> str:
    """The agent-browser daemon name for one Kohaku session. Never reused across sessions."""
    digest = hashlib.sha256(session_key.encode("utf-8")).hexdigest()[:16]
    return f"kohaku-desktop-{digest}"


def desktop_refusal(args: Sequence[str]) -> str | None:
    """Why ``args`` may not run against the desktop browser, or None when they may."""
    lowered = [arg.strip().lower() for arg in args]
    for arg in lowered:
        option = arg.split("=", 1)[0]
        if option in DESKTOP_REFUSED_OPTIONS:
            return f"{option} is not available in Kohaku's browser"
    positional = [arg for arg in lowered if arg and not arg.startswith("-")]
    action = positional[0] if positional else ""
    if action not in DESKTOP_ACTIONS:
        shown = action or "(none)"
        return (
            f"'{shown}' is not available in Kohaku's browser. It has one page per session; "
            "navigate that page instead of opening tabs or changing browser state"
        )
    second = positional[1] if len(positional) > 1 else ""
    if action == "get" and second == "cdp-url":
        return "'get cdp-url' is not available in Kohaku's browser"
    if action == "network" and second != "requests":
        return "only 'network requests' is available in Kohaku's browser"
    if action == "close" and "--all" in lowered:
        return "'close --all' is not available in Kohaku's browser"
    return None


def redact_cdp(text: str, ws_url: str, view_id: str) -> str:
    """Replace the view's CDP URL, and any other page socket URL, with ``desktop:<view_id>``."""
    label = f"desktop:{view_id}"
    redacted = text.replace(ws_url, label) if ws_url else text
    return _WS_URL.sub(label, redacted)


__all__ = [
    "DESKTOP_ACTIONS",
    "DESKTOP_REFUSED_OPTIONS",
    "desktop_refusal",
    "desktop_session_name",
    "redact_cdp",
]
