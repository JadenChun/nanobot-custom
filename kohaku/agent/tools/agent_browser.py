"""Tool wrapper for the agent-browser CLI."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import re
import shlex
import shutil
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import httpx

from kohaku.agent.browser_host import BrowserHostError, DesktopBrowserHost, ViewHandle, current_host
from kohaku.agent.tools.agent_browser_desktop import (
    desktop_refusal,
    desktop_session_name,
    redact_cdp,
)
from kohaku.agent.tools.base import Tool
from kohaku.agent.tools.context import calling_session_key
from kohaku.agent.tools.process import run_owned_process
from kohaku.agent.turn import ToolOutcome

if TYPE_CHECKING:
    from kohaku.context_repo.policy import ResourceAccessPolicy

READ_NAVIGATION_ACTIONS = frozenset({
    "back",
    "console",
    "errors",
    "forward",
    "inspect",
    "navigate",
    "network",
    "open",
    "reload",
    "scroll",
    "snapshot",
    "url",
    "wait",
})
_FILE_OUTPUT_OPTIONS = frozenset({
    "--file",
    "--filename",
    "--output",
    "--out",
    "--path",
    "--save",
    "-o",
})
_CONFIG_OWNED_OPTIONS = frozenset({
    "--cdp",
    "--session",
    "--pin-tab",
    "--no-pin-tab",
    "--executable-path",
})
# Screenshot options that only shape the image. Without a path or
# ``--screenshot-dir``, agent-browser writes the image to a temporary directory.
_TEMP_SCREENSHOT_FLAGS = frozenset({"--full", "-f", "--annotate", "--json"})
_LEADING_TEMP_SCREENSHOT_FLAGS = _TEMP_SCREENSHOT_FLAGS | frozenset({"--headed"})
_TEMP_SCREENSHOT_VALUE_OPTIONS = frozenset({"--screenshot-format", "--screenshot-quality"})
# Local or script URLs read host files or run code; they are not read-navigation.
_NON_NAVIGATION_URL_SCHEMES = ("file:", "javascript:", "data:", "view-source:")
_IMAGE_PATH_KEYS = ("path", "file", "screenshot", "output")
_IMAGE_PATH_PATTERN = re.compile(
    r"""(["']?)([^\s"'<>|*?\r\n]+\.(?:png|jpe?g))\1""",
    re.IGNORECASE,
)
_DEFAULT_MAX_INLINE_SCREENSHOT_BYTES = 900 * 1024
try:
    _max_inline_screenshot_bytes = int(
        os.environ.get(
            "KOHAKU_AGENT_BROWSER_MAX_INLINE_BYTES",
            _DEFAULT_MAX_INLINE_SCREENSHOT_BYTES,
        )
    )
except (TypeError, ValueError):
    _max_inline_screenshot_bytes = _DEFAULT_MAX_INLINE_SCREENSHOT_BYTES
_MAX_INLINE_SCREENSHOT_BYTES = max(1, _max_inline_screenshot_bytes)


def _is_temp_screenshot(args: Sequence[str]) -> bool:
    """Return whether args are ``[global shaping flags] screenshot [@ref] [shaping options]``.

    Any other positional argument could be an output path, so it is not
    accepted here.
    """
    if not args:
        return False
    seen_screenshot = False
    refs = 0
    index = 0
    while index < len(args):
        arg = args[index]
        option, has_value, _ = arg.partition("=")
        if not seen_screenshot:
            if arg == "screenshot":
                seen_screenshot = True
                index += 1
                continue
            if option in _LEADING_TEMP_SCREENSHOT_FLAGS and not has_value:
                index += 1
                continue
            if option in _TEMP_SCREENSHOT_VALUE_OPTIONS:
                if not has_value and index + 1 >= len(args):
                    return False
                index += 1 if has_value else 2
                continue
            return False
        if option in _TEMP_SCREENSHOT_FLAGS and not has_value:
            index += 1
            continue
        if option in _TEMP_SCREENSHOT_VALUE_OPTIONS:
            if not has_value and index + 1 >= len(args):
                return False
            index += 1 if has_value else 2
            continue
        if arg.startswith("@") and refs == 0:
            refs += 1
            index += 1
            continue
        return False
    return seen_screenshot and index == len(args)


def _screenshot_output_path(args: object) -> str | None:
    """Return the target path if *args* is a pure ``screenshot`` call with one output path.

    Accepts ``[global shaping flags] screenshot [@ref] <path> [shaping options]``
    (in either ``@ref <path>`` or ``<path> @ref`` order) while preserving path case.
    Returns ``None`` for path-less screenshots, unknown flags, multiple targets,
    dangerous URL schemes, or any non-screenshot command.
    """
    if not isinstance(args, Sequence) or isinstance(args, (str, bytes)):
        return None
    raw_items = list(cast(Sequence[object], args))
    if not raw_items or any(not isinstance(item, str) for item in raw_items):
        return None
    str_args = [cast(str, item).strip() for item in raw_items]
    if any(arg.lower().startswith(_NON_NAVIGATION_URL_SCHEMES) for arg in str_args):
        return None

    seen_screenshot = False
    refs = 0
    output_path: str | None = None
    index = 0
    while index < len(str_args):
        raw = str_args[index]
        lowered = raw.lower()
        option, has_value, _ = lowered.partition("=")
        if not seen_screenshot:
            if lowered == "screenshot":
                seen_screenshot = True
                index += 1
                continue
            if option in _LEADING_TEMP_SCREENSHOT_FLAGS and not has_value:
                index += 1
                continue
            if option in _TEMP_SCREENSHOT_VALUE_OPTIONS:
                if not has_value and index + 1 >= len(str_args):
                    return None
                index += 1 if has_value else 2
                continue
            return None
        if option in _TEMP_SCREENSHOT_FLAGS and not has_value:
            index += 1
            continue
        if option in _TEMP_SCREENSHOT_VALUE_OPTIONS:
            if not has_value and index + 1 >= len(str_args):
                return None
            index += 1 if has_value else 2
            continue
        if raw.startswith("-"):
            return None
        if raw.startswith("@"):
            if refs > 0:
                return None
            refs += 1
            index += 1
            continue
        if not raw or output_path is not None:
            return None
        output_path = raw
        index += 1
    return output_path if seen_screenshot else None


def is_workspace_screenshot(
    args: object,
    workspace: Path,
    *,
    working_dir: object = None,
) -> bool:
    """Return True when *args* is a pure screenshot saved strictly inside *workspace*."""
    raw_path = _screenshot_output_path(args)
    if raw_path is None:
        return False
    workspace_root = workspace.resolve(strict=False)
    base = workspace_root
    if isinstance(working_dir, str) and working_dir.strip():
        wd_path = Path(working_dir.strip()).expanduser()
        base = wd_path if wd_path.is_absolute() else (workspace_root / wd_path)
    candidate = Path(raw_path).expanduser()
    resolved = (
        candidate.resolve(strict=False)
        if candidate.is_absolute()
        else (base / candidate).resolve(strict=False)
    )
    if resolved == workspace_root or not resolved.is_relative_to(workspace_root):
        return False
    if resolved.name.lower() == "config.json":
        return False
    return True


def _is_local_filesystem_path(arg: str) -> bool:
    """Return True if *arg* looks like a bare local filesystem path."""
    if arg.startswith(("http://", "https://")):
        return False
    if arg in {"~", ".", ".."} or arg.startswith(("/", "~/", "./", "../", "\\")):
        return True
    if len(arg) >= 3 and arg[0].isalpha() and arg[1] == ":" and arg[2] in ("/", "\\"):
        return True
    return False


def _is_screenshot_invocation(args: Sequence[str]) -> bool:
    normalized = [arg.strip().lower() for arg in args]
    return "screenshot" in normalized or any(
        arg == "--screenshot" or arg.startswith("--screenshot=") for arg in normalized
    )


def _find_image_path_in_json(obj: object) -> str | None:
    if isinstance(obj, dict):
        mapping = cast(dict[str, Any], obj)
        for key in _IMAGE_PATH_KEYS:
            value = mapping.get(key)
            if isinstance(value, str) and value.strip().lower().endswith((".png", ".jpg", ".jpeg")):
                return value.strip()
        for value in mapping.values():
            found = _find_image_path_in_json(value)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for item in cast(list[Any], obj):
            found = _find_image_path_in_json(item)
            if found is not None:
                return found
    return None


def _extract_screenshot_path(stdout_text: str, cwd: str) -> Path | None:
    stripped = stdout_text.strip()
    if not stripped:
        return None
    candidate: str | None = None
    if stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            parsed = None
        if parsed is not None:
            candidate = _find_image_path_in_json(parsed)
    if candidate is None:
        for line in stdout_text.splitlines():
            lower_line = line.lower()
            marker = "saved to "
            idx = lower_line.find(marker)
            if idx != -1:
                after = line[idx + len(marker) :].strip().strip("\"'")
                if after.lower().endswith((".png", ".jpg", ".jpeg")):
                    candidate = after
                    break
    if candidate is None:
        match = _IMAGE_PATH_PATTERN.search(stdout_text)
        if match is not None:
            candidate = match.group(2)
    if not candidate:
        return None
    path = Path(candidate).expanduser()
    if not path.is_absolute():
        path = Path(cwd) / path
    return path


def _inline_screenshot_image(path: Path) -> dict[str, Any] | None:
    try:
        if not path.is_file():
            return None
        size = path.stat().st_size
    except OSError:
        return None
    if size <= 0 or size > _MAX_INLINE_SCREENSHOT_BYTES:
        return None
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif data.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    else:
        return None
    encoded = base64.b64encode(data).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime};base64,{encoded}"},
    }


def _config_owned_option(args: Sequence[str]) -> str | None:
    for arg in args:
        option = arg.split("=", 1)[0].strip().lower()
        if option in _CONFIG_OWNED_OPTIONS:
            return option
    return None


def _reports_stale_pinned_tab(stdout: str, stderr: str) -> bool:
    # agent-browser emits tab_gone in both human-readable stderr and --json
    # stdout error objects. Checking the serialized text handles either shape.
    return "tab_gone" in stdout.lower() or "tab_gone" in stderr.lower()


_UNKNOWN_FLAG_PATTERN = re.compile(
    r"unknown (?:command|flag|option|argument)s?[:\s]+['\"`]?(--?[A-Za-z][\w-]*)",
    re.IGNORECASE,
)


def _outdated_cli_hint(stdout: str, stderr: str) -> str | None:
    """Explain an unknown-flag failure, which usually means a stale CLI install."""

    match = _UNKNOWN_FLAG_PATTERN.search(stderr) or _UNKNOWN_FLAG_PATTERN.search(stdout)
    if match is None:
        return None
    return (
        f"The installed agent-browser CLI rejected '{match.group(1)}'. If that flag is "
        "listed in ['--help'], the CLI is likely outdated (npx reuses a stale global "
        "install): ask the user to run `npm i -g agent-browser@latest`, or fall back to "
        "another browser tool (for example human_input, if available) instead of giving up."
    )


def classify_browser_action(args: object) -> str:
    """Classify agent-browser args for a later policy layer.

    Navigation and inspection primitives are read-navigation operations.  A
    missing/unknown command is conservatively state-changing, as are generic
    click/type/submit/evaluate commands.
    """

    if not isinstance(args, Sequence) or isinstance(args, (str, bytes)):
        return "state_changing"
    if any(not isinstance(arg, str) for arg in cast(Sequence[object], args)):
        return "state_changing"
    normalized_args = [arg.strip().lower() for arg in cast(Sequence[object], args) if isinstance(arg, str)]
    option_names = [arg.split("=", 1)[0] for arg in normalized_args]
    if any(arg.startswith(_NON_NAVIGATION_URL_SCHEMES) for arg in normalized_args):
        return "state_changing"
    if _is_temp_screenshot(normalized_args):
        # Viewing the page: the image goes to agent-browser's temporary directory.
        return "read_navigation"
    # Screenshots are potentially file-producing even when no output path is
    # present in the invocation. Every other screenshot form, including
    # option-based forms such as ``open --screenshot=page.png``, is a write.
    if "screenshot" in normalized_args or any(
        arg.startswith("--screenshot") for arg in normalized_args
    ):
        return "state_changing"
    if any(
        option in _FILE_OUTPUT_OPTIONS
        or option.startswith(("--output", "--out", "--path", "--file", "--save"))
        for option in option_names
    ):
        return "state_changing"
    if any(arg in {"--help", "-h", "--version"} for arg in normalized_args):
        # Help/version are safe only when they are the command itself. A
        # state-changing command mixed into the same invocation is unknown.
        command_tokens = [arg for arg in normalized_args if not arg.startswith("-")]
        if len(command_tokens) > 1:
            return "state_changing"
        return "read_navigation"
    action = next((arg for arg in normalized_args if arg and not arg.startswith("-")), "")
    if action not in READ_NAVIGATION_ACTIONS:
        return "state_changing"
    trailing_args = normalized_args[normalized_args.index(action) + 1 :]
    if action in {"open", "goto", "navigate"} and any(
        not arg.startswith("-") and _is_local_filesystem_path(arg)
        for arg in trailing_args
    ):
        return "state_changing"
    # A second CLI action indicates a mixed/ambiguous request. Safe action
    # arguments (URLs, selectors, offsets) are not action names and remain
    # valid for the first command.
    action_names = READ_NAVIGATION_ACTIONS | frozenset({
        "click", "type", "fill", "submit", "evaluate", "input", "press", "app",
        "settings", "close", "record", "upload", "download",
    })
    if any(arg in action_names for arg in trailing_args):
        return "state_changing"
    return "read_navigation"


def browser_action_metadata(args: Sequence[str]) -> dict[str, Any]:
    """Return machine-readable browser action classification metadata."""

    action_class = classify_browser_action(args)
    return {
        "action_class": action_class,
        "read_navigation": action_class == "read_navigation",
        "state_changing": action_class == "state_changing",
    }


# Explicit alias for policy consumers that use a tool-prefixed name.
classify_agent_browser_action = classify_browser_action


_DISCONNECTED_PATTERN = re.compile(
    r"econnrefused|econnreset|socket hang up|unexpected server response|target closed|"
    r"not connected|connection (?:closed|refused|reset)|websocket.*(?:closed|error)",
    re.IGNORECASE,
)
_USER_CONTROL_MESSAGE = (
    "Error: the user is controlling the browser right now. Wait, or ask them to hand it back; "
    "the browser action was not run."
)
_VALID_TARGETS = frozenset({"auto", "desktop", "external", "isolated"})


def _resolve_npx() -> str | None:
    """Resolve the runnable npx command, including Windows .cmd launchers."""

    return shutil.which("npx") or shutil.which("npx.cmd")


class AgentBrowserTool(Tool):
    exposure = "deferred"
    namespace = "ui"
    search_keywords = ("browser", "screenshot", "web app", "click", "navigate")
    """Execute browser automation tasks via agent-browser."""

    def __init__(
        self,
        package: str = "agent-browser",
        timeout: int = 180,
        max_output_chars: int = 12000,
        working_dir: str | None = None,
        read_only: bool = False,
        cdp_url: str = "",
        pin_tab: bool = True,
        session: str = "default",
        launch_command: str = "",
        launch_wait_seconds: int = 20,
        executable_path: str = "",
        *,
        resource_policy: ResourceAccessPolicy | None = None,
        target: str = "auto",
        root_session: Callable[[str], str] | None = None,
    ):
        self.package = package
        self.timeout = timeout
        self.max_output_chars = max_output_chars
        self.working_dir = working_dir
        self._resource_policy = resource_policy
        self._read_only_mode = read_only
        self.cdp_url = cdp_url.strip()
        self.pin_tab = pin_tab
        self.session = session.strip()
        self.launch_command = launch_command.strip()
        self.launch_wait_seconds = max(1, int(launch_wait_seconds))
        self.executable_path = executable_path.strip()
        self._last_launch_attempt = 0.0
        self.target = target if target in _VALID_TARGETS else "auto"
        self._root_session = root_session
        # The CDP URL each Kohaku session's agent-browser daemon was last started against.
        self._desktop_urls: dict[str, str] = {}
        # view_id -> (session key, cwd) of the daemon attached to that view, so the daemon
        # stops when the host closes the view (idle sweep, gateway switch, crash).
        self._desktop_views: dict[str, tuple[str, str]] = {}
        self._watched_host: DesktopBrowserHost | None = None
        self._unwatch_host: Callable[[], None] | None = None
        self._closing: set[asyncio.Task[None]] = set()

    @property
    def read_only(self) -> bool:
        return self._read_only_mode

    @property
    def exclusive(self) -> bool:
        return True

    @property
    def launches_host_process(self) -> bool:
        return True

    @property
    def supports_parallel_calls(self) -> bool:
        """Browser sessions are shared state and must be serialized."""
        return False

    async def _cdp_ready(self) -> bool:
        if not self.cdp_url:
            return False
        try:
            async with httpx.AsyncClient(timeout=0.6) as client:
                response = await client.get(f"{self.cdp_url.rstrip('/')}/json/version")
            return response.status_code == 200
        except Exception:
            return False

    async def _launch_shared_browser(self) -> bool:
        """Start the shared browser and wait for its CDP endpoint."""
        if not self.launch_command:
            return False
        try:
            argv = shlex.split(self.launch_command)
        except ValueError:
            return False
        if not argv:
            return False
        try:
            subprocess.Popen(  # noqa: S603 - operator-configured launch command
                argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError:
            return False
        deadline = time.monotonic() + self.launch_wait_seconds
        while time.monotonic() < deadline:
            await asyncio.sleep(0.5)
            if await self._cdp_ready():
                return True
        return False

    async def _ensure_browser_session(self) -> bool:
        if not self.cdp_url:
            return False
        if await self._cdp_ready():
            return True
        # Do not pay the launch wait on every call when the browser cannot start
        # (for example, it is already running on the profile without the port).
        if not self.launch_command or time.monotonic() - self._last_launch_attempt < 60:
            return False
        self._last_launch_attempt = time.monotonic()
        return await self._launch_shared_browser()

    # Read-only CLI documentation commands that never touch a browser session.
    _DOC_COMMANDS = frozenset({
        "skills",
    })
    _META_COMMANDS = frozenset({
        "dashboard",
        "doctor",
        "install",
        "mcp",
        "plugin",
        "session",
        "upgrade",
    }) | _DOC_COMMANDS

    def _needs_browser_session(self, args: Sequence[str]) -> bool:
        if any(arg in {"--help", "-h", "--version", "-V"} for arg in args):
            return False
        first_positional = next(
            (arg.strip().lower() for arg in args if arg.strip() and not arg.strip().startswith("-")),
            "",
        )
        return first_positional not in self._META_COMMANDS

    async def _reset_pinned_tab(self, npx_command: str, cwd: str) -> bool:
        command = [
            npx_command,
            "--yes",
            self.package,
            *self._browser_flags(True),
            "tab",
            "new",
            "about:blank",
        ]
        try:
            result = await run_owned_process(
                command,
                timeout=min(self.timeout, 60),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=cwd,
            )
        except Exception:
            return False
        return result.returncode == 0 and not result.timed_out

    def _browser_flags(self, attached: bool) -> list[str]:
        if attached:
            flags = ["--cdp", self.cdp_url]
            session = self.session
        else:
            flags = ["--executable-path", self.executable_path] if self.executable_path else []
            session = f"nanobot-isolated-{self.session}" if self.session else "nanobot-isolated"
        if session:
            flags.extend(["--session", session])
        if attached:
            # Tab pinning is a CDP-only option; an isolated session owns its
            # browser, and older CLIs reject the flag outright.
            flags.append("--pin-tab" if self.pin_tab else "--no-pin-tab")
        return flags

    @property
    def name(self) -> str:
        return "agent_browser"

    @property
    def description(self) -> str:
        desktop_active = self.target == "desktop" or (
            self.target == "auto" and current_host() is not None
        )
        session_hint = (
            " A shared Chrome session is attached automatically: it runs on the user's real "
            "Chrome profile, so their cookies, sign-ins, and open tabs are available. Use `tab` "
            "to switch tabs and prefer inspecting the existing page before navigating."
            if self.cdp_url and not desktop_active
            else ""
        )
        desktop_hint = (
            " When Kohaku Desktop is running, the browser is one page per chat that the user "
            "watches live and can click in. It keeps Kohaku's own sign-ins, not the user's Chrome "
            "profile. Use ['set', 'viewport', '1440', '900'] to size the preview. "
            "Tabs, cookies, saved state, device emulation, traces, dashboard, "
            "and recording are unavailable (use single-page open, click, fill, snapshot, "
            "screenshot, console, errors, and network requests). If the user has "
            "taken control, wait or ask them to hand it back."
            if self.target in {"auto", "desktop"}
            else ""
        )
        lead = (
            "Run agent-browser CLI against Kohaku Desktop's single-page browser for web-app "
            "testing, visual QA, and screenshots (recording, tabs, and device emulation are "
            "unavailable). Pass CLI args as a string array (for example ['--help'], "
            "['open', 'https://example.com'], ['snapshot'], ['screenshot'], or "
            "['screenshot', '--annotate']). "
            if desktop_active
            else (
                "Run agent-browser CLI for browser/electron automation, web-app testing, visual QA, "
                "screenshots, and session recording. Pass CLI args as a string array (for example "
                "['--help'], ['--headed', 'open', 'https://example.com'], ['snapshot'], "
                "['screenshot'], ['screenshot', '--annotate'], or ['record', 'start', 'session.webm']). "
            )
        )
        return (
            lead
            + "For viewing the page, prefer path-less ['screenshot'] (or ['screenshot', '--full'] / "
            "['screenshot', '--annotate']): it returns the image inline without writing a file or "
            "needing read_file; only pass an output path when the user wants a saved file."
            + session_hint
            + desktop_hint
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "args": {
                    "type": "array",
                    "description": "CLI arguments passed to agent-browser.",
                    "items": {"type": "string"},
                },
                "timeout": {
                    "type": "integer",
                    "description": "Execution timeout in seconds (5-900).",
                    "minimum": 5,
                    "maximum": 900,
                },
                "working_dir": {
                    "type": "string",
                    "description": "Optional working directory for the command.",
                },
            },
            "required": ["args"],
        }

    def _root_of(self, session_key: str) -> str:
        """The root chat session: delegated children share their parent's browser view."""
        if self._root_session is None:
            return session_key
        try:
            return self._root_session(session_key) or session_key
        except Exception:
            return session_key

    def _desktop_target(self) -> tuple[DesktopBrowserHost | None, str | None]:
        """The Desktop host to use, or a message when ``target`` demands one that is not there."""
        if self.target in {"external", "isolated"}:
            return None, None
        host = current_host()
        if host is None and self.target == "desktop":
            return None, (
                "Error: Kohaku Desktop's browser is not available. Open the Kohaku Desktop app, "
                "or change the browser target in Settings."
            )
        return host, None

    async def _close_daemon(self, npx_command: str, name: str, cwd: str) -> None:
        """Stop an agent-browser daemon that still holds a CDP socket to a view that is gone."""
        with contextlib.suppress(Exception):
            await run_owned_process(
                [npx_command, "--yes", self.package, "--session", name, "close"],
                timeout=15,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=cwd,
            )

    def _track_daemon(
        self,
        host: DesktopBrowserHost,
        npx_command: str,
        session_key: str,
        view: ViewHandle,
        cwd: str,
    ) -> None:
        """Remember which view a session's daemon is attached to, and watch the host for closes."""
        if self._watched_host is not host:
            if self._unwatch_host is not None:
                self._unwatch_host()
            self._desktop_views.clear()
            self._watched_host = host
            self._unwatch_host = host.add_listener(
                lambda event: self._on_host_event(event, npx_command),
            )
        for view_id, (key, _cwd) in list(self._desktop_views.items()):
            if key == session_key:
                del self._desktop_views[view_id]
        self._desktop_views[view.view_id] = (session_key, cwd)
        self._desktop_urls[session_key] = view.ws_url

    def _on_host_event(self, event: dict[str, Any], npx_command: str) -> None:
        if event.get("type") != "view_closed":
            return
        tracked = self._desktop_views.pop(str(event.get("view_id")), None)
        if tracked is None:
            return
        session_key, cwd = tracked
        self._desktop_urls.pop(session_key, None)
        task = asyncio.ensure_future(
            self._close_daemon(npx_command, desktop_session_name(session_key), cwd),
        )
        self._closing.add(task)
        task.add_done_callback(self._closing.discard)

    async def execute(
        self,
        args: list[str],
        timeout: int | None = None,
        working_dir: str | None = None,
        context: object = None,
        **kwargs: Any,
    ) -> str | list[dict[str, Any]] | ToolOutcome:
        # ``context`` is injected by ``Tool.execute_with_context``; it is how a delegated child's
        # own session key reaches us.
        return await self._execute(
            args, timeout, working_dir, session_key=self._root_of(calling_session_key(context)),
        )

    async def _execute(
        self,
        args: list[str],
        timeout: int | None,
        working_dir: str | None,
        *,
        session_key: str,
    ) -> str | list[dict[str, Any]] | ToolOutcome:
        if not args:
            return "Error: args must include at least one CLI argument"
        if len(args) > 80:
            return "Error: too many CLI arguments (max 80)"
        if any(len(arg) > 2000 for arg in args):
            return "Error: one or more CLI arguments exceed max length (2000 chars)"
        if option := _config_owned_option(args):
            return ToolOutcome(
                content=f"Error: {option} is controlled by browser configuration",
                stop_reason="policy_blocked",
                policy_metadata={
                    "policy": "browser_configuration",
                    "reason": "caller-supplied configuration override",
                    "option": option,
                    "requires_approval": False,
                },
            )
        if self.read_only and working_dir is not None:
            return ToolOutcome(
                content="Error: caller-supplied working_dir is blocked for delegated read-only browser actions",
                stop_reason="policy_blocked",
                policy_metadata={
                    "policy": "delegated_read_only",
                    "reason": "caller working_dir override",
                    "requires_approval": False,
                },
            )
        if self.read_only and classify_browser_action(args) != "read_navigation":
            return ToolOutcome(
                content="Error: state-changing or unknown browser action is blocked",
                stop_reason="policy_blocked",
                policy_metadata={
                    "policy": "delegated_read_only",
                    "action_class": "state_changing",
                    "requires_approval": False,
                },
            )

        run_timeout = timeout if timeout is not None else self.timeout
        cwd = working_dir or self.working_dir or os.getcwd()
        if self._resource_policy is not None:
            confined = self._resource_policy.automation_working_dir(working_dir, self.working_dir)
            if confined is None:
                return ToolOutcome(
                    content="Error: working_dir is outside the workspace for this chat",
                    stop_reason="policy_blocked",
                    policy_metadata={"policy": "workspace_access", "requires_approval": False},
                )
            cwd = str(confined)

        npx_command = _resolve_npx()
        if not npx_command:
            return (
                "Error: 'npx' was not found in PATH. "
                "Install Node.js/npm first, then retry."
            )

        needs_session = self._needs_browser_session(args)
        host, unavailable = self._desktop_target()
        if unavailable is not None:
            return unavailable
        desktop: ViewHandle | None = None
        daemon = ""
        if host is not None:
            # Resize only this chat's parked page. Never forward arbitrary 'set' commands to CDP.
            if needs_session and args[:2] == ["set", "viewport"]:
                if len(args) != 4 or not all(
                    n.isascii() and n.isdecimal() and 1 <= int(n) <= 4096 for n in args[2:]
                ):
                    return "Error: Use integer viewport dimensions from 1 to 4096 pixels."
                if host.user_controlled(session_key):
                    return _USER_CONTROL_MESSAGE
                width, height = int(args[2]), int(args[3])
                try:
                    desktop = await host.view_for(session_key)
                    await host.set_viewport(desktop.view_id, width, height)
                except BrowserHostError as exc:
                    if str(exc) == "viewport_unavailable":
                        return "Error: The user must return to Preview and hand back control first."
                    return self._desktop_error(str(exc), desktop)
                return json.dumps({"exitCode": 0, "viewport": {"width": width, "height": height}})
            first = next(
                (arg.strip().lower() for arg in args if arg.strip() and not arg.strip().startswith("-")),
                "",
            )
            refusal = (
                desktop_refusal(args)
                if needs_session
                else (f"'{first}' is not available in Kohaku's browser"
                      if first in self._META_COMMANDS and first not in self._DOC_COMMANDS
                      else None)
            )
            if refusal is not None:
                # Leave policy_metadata empty so AgentRunner treats this desktop capability
                # refusal as a recoverable tool_error under fail_on_tool_error=True instead
                # of aborting the turn.
                return ToolOutcome(
                    content=f"Error: {refusal}",
                    stop_reason="tool_error",
                )
            if needs_session:
                if host.user_controlled(session_key):
                    return _USER_CONTROL_MESSAGE
                try:
                    desktop = await host.view_for(session_key)
                except BrowserHostError as exc:
                    return self._desktop_error(str(exc), None)
                daemon = desktop_session_name(session_key)
                previous = self._desktop_urls.get(session_key)
                if previous is not None and previous != desktop.ws_url:
                    await self._close_daemon(npx_command, daemon, cwd)
                self._track_daemon(host, npx_command, session_key, desktop, cwd)

        attached = False
        if desktop is not None:
            attached = True
        elif needs_session and self.cdp_url:
            attached = await self._ensure_browser_session()
            if not attached:
                return json.dumps(
                    {
                        "error": "Configured shared browser is unavailable; browser action was not run",
                        "browser_session": {
                            "attached": False,
                            "cdp_url": self.cdp_url,
                        },
                    },
                    ensure_ascii=False,
                )

        def command_for(view: ViewHandle | None) -> list[str]:
            if view is not None:
                flags = ["--cdp", view.ws_url, "--session", daemon]
            else:
                flags = self._browser_flags(attached) if needs_session else []
            return [npx_command, "--yes", self.package, *flags, *args]

        def session_meta() -> dict[str, Any]:
            if desktop is not None:
                return {
                    "attached": True,
                    "target": "desktop",
                    "view_id": desktop.view_id,
                    "cdp_url": f"desktop:{desktop.view_id}",
                }
            return {"attached": attached, "cdp_url": self.cdp_url or None}

        def redacted(text: str) -> str:
            if desktop is None:
                return text
            return redact_cdp(text, desktop.ws_url, desktop.view_id)

        command = command_for(desktop)

        async def run() -> Any:
            return await run_owned_process(
                command,
                timeout=run_timeout,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=cwd,
            )

        try:
            result = await run()
        except Exception as e:
            return redacted(f"Error: failed to start agent-browser: {e}")

        stdout_text = result.stdout.decode("utf-8", errors="replace")
        stderr_text = result.stderr.decode("utf-8", errors="replace")

        # The view can vanish while the event stream was down, or its page can crash.
        # Reading and navigating again is harmless; anything that changes the page is not
        # repeated, because the first attempt may have partly happened.
        if (
            desktop is not None
            and host is not None
            and result.returncode != 0
            and not result.timed_out
            and classify_browser_action(args) == "read_navigation"
            and (
                _DISCONNECTED_PATTERN.search(stdout_text + stderr_text) is not None
                or bool((host.state_of(session_key) or {}).get("crashed"))
            )
        ):
            host.discard(session_key)
            try:
                desktop = await host.view_for(session_key)
            except BrowserHostError as exc:
                return self._desktop_error(str(exc), None)
            await self._close_daemon(npx_command, daemon, cwd)
            self._track_daemon(host, npx_command, session_key, desktop, cwd)
            command = command_for(desktop)
            try:
                result = await run()
            except Exception as e:
                return redacted(f"Error: failed to start agent-browser: {e}")
            stdout_text = result.stdout.decode("utf-8", errors="replace")
            stderr_text = result.stderr.decode("utf-8", errors="replace")

        # A pinned tab can disappear (the user closed it). Recreate a bound tab
        # once and retry so the session does not stay wedged.
        stale_pinned_tab = (
            attached
            and desktop is None
            and self.pin_tab
            and result.returncode != 0
            and not result.timed_out
            and _reports_stale_pinned_tab(stdout_text, stderr_text)
        )
        if stale_pinned_tab and self.read_only:
            return "Error: pinned browser tab is stale; delegated read-only action cannot reset a tab"
        if stale_pinned_tab and await self._reset_pinned_tab(npx_command, cwd):
            try:
                result = await run()
            except Exception as e:
                return f"Error: failed to start agent-browser: {e}"
            stdout_text = result.stdout.decode("utf-8", errors="replace")
            stderr_text = result.stderr.decode("utf-8", errors="replace")

        if result.timed_out:
            return redacted(json.dumps(
                {
                    "error": f"agent-browser timed out after {run_timeout} seconds",
                    "command": command,
                    "cwd": cwd,
                    "action_class": classify_browser_action(args),
                    "browser_session": session_meta(),
                },
                ensure_ascii=False,
            ))

        stdout_truncated = len(stdout_text) > self.max_output_chars
        stderr_truncated = len(stderr_text) > self.max_output_chars
        if stdout_truncated:
            stdout_text = stdout_text[: self.max_output_chars]
        if stderr_truncated:
            stderr_text = stderr_text[: self.max_output_chars]

        payload: dict[str, Any] = {
            "command": command,
            "cwd": cwd,
            "exitCode": result.returncode,
            "stdout": stdout_text,
            "stderr": stderr_text,
            "stdoutTruncated": stdout_truncated,
            "stderrTruncated": stderr_truncated,
            "action_class": classify_browser_action(args),
            "browser_session": session_meta(),
        }
        if result.returncode != 0:
            hint = _outdated_cli_hint(stdout_text, stderr_text)
            if hint is not None:
                payload["hint"] = hint
        payload_text = redacted(json.dumps(payload, ensure_ascii=False))
        if result.returncode == 0 and _is_screenshot_invocation(args):
            screenshot_path = _extract_screenshot_path(stdout_text, cwd)
            grants = (
                self._resource_policy.folder_grants
                if self._resource_policy is not None
                else None
            )
            is_private = (
                screenshot_path is not None
                and grants is not None
                and grants.is_private_path(screenshot_path)
            )
            image_block = (
                _inline_screenshot_image(screenshot_path)
                if screenshot_path is not None and not is_private
                else None
            )
            if image_block is not None:
                return [{"type": "text", "text": payload_text}, image_block]
        return payload_text

    @staticmethod
    def _desktop_error(code: str, view: ViewHandle | None) -> str:
        messages = {
            "host_unreachable": "Kohaku Desktop's browser did not answer",
            "host_refused": "Kohaku Desktop's browser refused the connection; restart the app",
            "view_limit": "Too many browser views are open; close one first",
        }
        reason = messages.get(code, "Kohaku Desktop's browser failed")
        return json.dumps(
            {
                "error": f"{reason}; browser action was not run",
                "browser_session": {
                    "attached": False,
                    "target": "desktop",
                    "view_id": view.view_id if view else None,
                },
            },
            ensure_ascii=False,
        )


__all__ = [
    "AgentBrowserTool",
    "READ_NAVIGATION_ACTIONS",
    "browser_action_metadata",
    "classify_agent_browser_action",
    "classify_browser_action",
]
