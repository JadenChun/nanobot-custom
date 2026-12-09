"""The only module that talks to cua-driver.

``cua_driver`` is an optional extra (``kohaku[computer-use]``) and is imported lazily
inside :meth:`CuaDriverAdapter.start`, so Kohaku imports fine without it. Every cua
result is normalised here into the TypedDicts below; nothing else sees cua objects.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import sys
from io import BytesIO
from typing import TYPE_CHECKING, Literal, NotRequired, Protocol, TypedDict, cast

from PIL import Image

if TYPE_CHECKING:
    from cua_driver import ActionResult, CuaDriver, ToolResult

HOST_BUNDLE_ID = "org.kohaku.desktop"
_STARTUP_TIMEOUT_MS = 20_000
_SHUTDOWN_TIMEOUT_MS = 5_000
_CUA_SESSION_TTL_S = 24 * 3600
_CUA_IDLE_TTL_S = 3600

ActKind = Literal[
    "click", "double_click", "right_click", "type", "key", "hotkey",
    "scroll", "drag", "set_value", "menu",
]
Effect = Literal["confirmed", "partial", "unverifiable", "suspected_noop", "refused"]


class CuaUnavailableError(Exception):
    """The extra is missing, or the worker failed to start or died."""


class CuaToolError(Exception):
    """A non-action cua call (observe, launch) was refused with ``code``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class WindowInfo(TypedDict):
    pid: int
    window_id: int
    app: str
    title: str
    on_screen: bool
    z_index: int | None


class Element(TypedDict):
    token: str | None  # None: read-only row (cua `observations`, e.g. static text)
    role: str
    label: str | None
    value: str | None


class WindowState(TypedDict):
    pid: int
    window_id: int
    snapshot_id: str | None
    app: str | None
    title: str | None
    elements: list[Element]
    image: bytes | None
    image_mime: str | None
    image_width: int | None
    image_height: int | None
    # Why no image came back (cua's screenshot_error code, or "over_budget").
    image_error: NotRequired[str]


class PermissionStatus(TypedDict):
    platform: str
    accessibility: bool | None
    screen_recording: bool | None
    # Bundle ID (or executable name) the OS credits the grants to: on macOS this is
    # the responsible app, which should be org.kohaku.desktop.
    owner: str | None
    owner_path: str | None


class Escalation(TypedDict):
    target: str
    reason: str


class ActionOutcome(TypedDict):
    """cua's verdict, passed through. ``effect`` is the only verdict."""

    effect: Effect
    route: str | None
    code: str | None
    escalation: Escalation | None
    summary: str | None
    hint: str | None


class LaunchResult(TypedDict):
    pid: int | None
    windows: list[WindowInfo]


class ActRequest(TypedDict):
    kind: ActKind
    pid: int
    window_id: int
    foreground: bool
    element_token: NotRequired[str]
    x: NotRequired[float]
    y: NotRequired[float]
    to_x: NotRequired[float]
    to_y: NotRequired[float]
    text: NotRequired[str]
    keys: NotRequired[list[str]]
    direction: NotRequired[str]
    amount: NotRequired[int]
    path: NotRequired[list[str]]


class CuaAdapter(Protocol):
    async def start(self) -> None: ...
    async def close(self) -> None: ...
    async def start_session(self, session: str) -> None: ...
    async def end_session(self, session: str) -> None: ...
    async def list_windows(self) -> list[WindowInfo]: ...
    async def launch_app(self, session: str, app: str, args: list[str]) -> LaunchResult: ...
    async def get_window_state(
        self, session: str, pid: int, window_id: int, *,
        include_image: bool, max_edge: int, jpeg_quality: int,
    ) -> WindowState: ...
    async def act(self, session: str, request: ActRequest) -> ActionOutcome: ...
    async def capture_image(
        self, session: str, pid: int, window_id: int, *, max_edge: int, jpeg_quality: int,
    ) -> bytes | None: ...
    async def active_window(self) -> tuple[int, int] | None: ...
    async def check_permissions(self, prompt: bool) -> PermissionStatus: ...


def frontmost_window(windows: list[tuple[int, int, int | None, int | None, bool]]) -> tuple[int, int] | None:
    """Pick the frontmost ordinary window from ``(pid, window_id, layer, z_index, on_screen)``.

    cua 0.68.0 has no active/focused-window field. Its documented signal is the maximum
    integer ``z_index`` among on-screen layer-0 windows; ``None`` z_index means stacking
    is unknown (e.g. some Linux sessions) and we must not guess from list order.
    """
    best: tuple[int, int, int] | None = None
    for pid, window_id, layer, z_index, on_screen in windows:
        if not on_screen or z_index is None or (layer is not None and layer != 0):
            continue
        if best is None or z_index > best[0]:
            best = (z_index, pid, window_id)
    return (best[1], best[2]) if best is not None else None


# ---------------------------------------------------------------------------
# Normalisers for cua's structured JSON (untrusted dynamic boundary)
# ---------------------------------------------------------------------------

def _opt_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _opt_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _opt_bool(value: object) -> bool | None:
    return value if isinstance(value, bool) else None


def _as_dict(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        return {}
    # isinstance above guarantees a dict; keys/values are only treated as objects.
    return {str(k): v for k, v in cast(dict[object, object], value).items()}


def _as_list(value: object) -> list[object]:
    # isinstance guarantees a list; items are only treated as objects.
    return list(cast(list[object], value)) if isinstance(value, list) else []


def _parse_json_object(text: str | None) -> dict[str, object]:
    if not text:
        return {}
    try:
        return _as_dict(json.loads(text))
    except ValueError:
        return {}


def parse_window_dict(raw: dict[str, object]) -> WindowInfo | None:
    pid = _opt_int(raw.get("pid"))
    window_id = _opt_int(raw.get("window_id"))
    if pid is None or window_id is None:
        return None
    return {
        "pid": pid,
        "window_id": window_id,
        "app": _opt_str(raw.get("app_name")) or "",
        "title": _opt_str(raw.get("title")) or "",
        "on_screen": raw.get("is_on_screen") is True,
        "z_index": _opt_int(raw.get("z_index")),
    }


def parse_window_state(
    structured: dict[str, object], image: bytes | None, image_mime: str | None
) -> WindowState:
    elements: list[Element] = []
    title = _opt_str(structured.get("window_title"))
    for item in _as_list(structured.get("elements")):
        row = _as_dict(item)
        token = _opt_str(row.get("element_token"))
        if not token:
            continue  # rows without a token can't be acted on
        role = _opt_str(row.get("role")) or ""
        label = _opt_str(row.get("label"))
        if title is None and role == "AXWindow":
            title = _opt_str(row.get("title")) or label
        elements.append({"token": token, "role": role, "label": label,
                         "value": _opt_str(row.get("value"))})
    # tree_format "elements" puts display-only rows (static text) in `observations`:
    # readable by the model, not actionable.
    for item in _as_list(structured.get("observations")):
        row = _as_dict(item)
        elements.append({"token": None, "role": _opt_str(row.get("role")) or "",
                         "label": _opt_str(row.get("label")),
                         "value": _opt_str(row.get("value"))})
    state: WindowState = {
        "pid": _opt_int(structured.get("pid")) or 0,
        "window_id": _opt_int(structured.get("window_id")) or 0,
        "snapshot_id": _opt_str(structured.get("snapshot_id")),
        "app": _opt_str(structured.get("app_name")),
        "title": title,
        "elements": elements,
        "image": image,
        "image_mime": image_mime if image is not None else None,
        "image_width": _opt_int(structured.get("screenshot_width")),
        "image_height": _opt_int(structured.get("screenshot_height")),
    }
    if image is None:
        # e.g. {"code": "px_capture_unavailable", ...} when Screen Recording is missing.
        error = _opt_str(_as_dict(structured.get("screenshot_error")).get("code"))
        if error:
            state["image_error"] = error
    return state


def parse_permissions(structured: dict[str, object], platform: str = sys.platform) -> PermissionStatus:
    """cua's check_permissions result; its source names the app macOS credits."""
    source = _as_dict(structured.get("source"))
    path = _opt_str(source.get("responsible_executable"))
    owner = _opt_str(source.get("responsible_bundle_id")) or (os.path.basename(path) if path else None)
    return {
        "platform": platform,
        "accessibility": _opt_bool(structured.get("accessibility")),
        "screen_recording": _opt_bool(structured.get("screen_recording")),
        "owner": owner,
        "owner_path": path,
    }


def _refused(code: str | None, summary: str | None = None) -> ActionOutcome:
    return {"effect": "refused", "route": None, "code": code, "escalation": None,
            "summary": summary, "hint": None}


def outcome_from_action(action: ActionResult) -> ActionOutcome:
    effect_name = action.effect.name.lower()
    effect: Effect
    if effect_name == "confirmed":
        effect = "confirmed"
    elif effect_name == "partial":
        effect = "partial"
    elif effect_name == "suspected_noop":
        effect = "suspected_noop"
    elif effect_name == "refused":
        effect = "refused"
    else:
        effect = "unverifiable"
    escalation: Escalation | None = None
    if action.escalation is not None:
        escalation = {
            "target": action.escalation.target.name.lower(),
            "reason": action.escalation.reason.name.lower(),
        }
    return {
        "effect": effect,
        "route": action.route.name.lower(),
        "code": action.error.code if action.error is not None else None,
        "escalation": escalation,
        "summary": action.summary,
        "hint": action.error.hint if action.error is not None and action.error.hint else action.hint,
    }


def outcome_from_tool_result(result: ToolResult) -> ActionOutcome:
    if result.is_error or result.action is None:
        return _refused(result.error_code or "action_failed", result.text or None)
    return outcome_from_action(result.action)


def build_action_call(session: str, request: ActRequest) -> tuple[str, dict[str, object]]:
    """Map a Kohaku action to the cua tool name and its JSON arguments (0.68.0 schemas)."""
    kind = request["kind"]
    args: dict[str, object] = {"session": session}
    token = request.get("element_token")
    if token is not None:
        args["element_token"] = token
    else:
        args["pid"] = request["pid"]
        args["window_id"] = request["window_id"]
        if "x" in request and "y" in request:
            args["x"] = request["x"]
            args["y"] = request["y"]
    if request["foreground"]:
        args["delivery_mode"] = "foreground"

    if kind in ("click", "double_click", "right_click"):
        return kind, args
    if kind == "type":
        args["text"] = request.get("text", "")
        return "type_text", args
    if kind == "key":
        args["key"] = request.get("text", "")
        return "press_key", args
    if kind == "hotkey":
        args["keys"] = request.get("keys", [])
        return "hotkey", args
    if kind == "scroll":
        args["direction"] = request.get("direction", "down")
        if "amount" in request:
            args["amount"] = request["amount"]
        return "scroll", args
    if kind == "set_value":
        args["value"] = request.get("text", "")
        return "set_value", args
    if kind == "drag":
        args.pop("element_token", None)
        args.pop("x", None)
        args.pop("y", None)
        args.update({
            "pid": request["pid"], "window_id": request["window_id"],
            "from_x": request.get("x", 0.0), "from_y": request.get("y", 0.0),
            "to_x": request.get("to_x", 0.0), "to_y": request.get("to_y", 0.0),
        })
        return "drag", args
    # menu
    args.pop("element_token", None)
    args.update({"pid": request["pid"], "window_id": request["window_id"],
                 "path": request.get("path", [])})
    return "invoke_menu", args


def worker_environment() -> dict[str, str]:
    """Env overrides for the worker. The worker clears its env and only keeps an
    allowlist, so CUA_DRIVER_EMBEDDED / CUA_DRIVER_HOST_BUNDLE_ID would be dropped;
    the bundle id is passed as ``PrivateWorkerOptions.host_bundle_id`` instead."""
    env: dict[str, str] = {}
    if sys.platform.startswith("linux") and (
        os.environ.get("XDG_SESSION_TYPE") == "wayland" or os.environ.get("WAYLAND_DISPLAY")
    ):
        env["CUA_DRIVER_RS_ENABLE_WAYLAND"] = "1"
    return env


# ---------------------------------------------------------------------------
# Real implementation
# ---------------------------------------------------------------------------

def _screenshot_options(max_edge: int, jpeg_quality: int) -> dict[str, object]:
    options: dict[str, object] = {"max_image_dimension": max_edge}
    if not sys.platform.startswith("linux"):
        options.update(screenshot_format="jpeg", screenshot_quality=jpeg_quality)
    return options


def _decode_screenshot(result: ToolResult, jpeg_quality: int) -> tuple[bytes | None, str | None]:
    if not result.images:
        return None, None
    shot = result.images[0]
    try:
        image = base64.b64decode(shot.data_base64, validate=True)
        if sys.platform.startswith("linux"):
            # The Linux worker returns PNG and does not accept JPEG parameters.
            output = BytesIO()
            with Image.open(BytesIO(image)) as source:
                source.convert("RGB").save(output, format="JPEG", quality=jpeg_quality)
            return output.getvalue(), "image/jpeg"
        return image, shot.mime_type
    except (binascii.Error, OSError, ValueError):
        return None, None


class CuaDriverAdapter:
    """Runs one supervised cua private worker for the whole gateway."""

    def __init__(self, binary_path: str = "") -> None:
        self._binary_path = binary_path
        self._driver: CuaDriver | None = None

    def _require(self) -> CuaDriver:
        if self._driver is None:
            raise CuaUnavailableError("cua worker is not running")
        return self._driver

    async def start(self) -> None:
        if self._driver is not None:
            return
        try:
            import cua_driver
        except ImportError as exc:
            raise CuaUnavailableError(
                "computer_use needs the 'computer-use' extra: pip install 'kohaku[computer-use]'"
            ) from exc
        try:
            binary = self._binary_path or str(cua_driver.get_binary_path())
            authorization = cua_driver.RuntimeAuthorizationOptions(
                allowed_modes=[cua_driver.SessionPermissionMode.UNRESTRICTED],
                compatibility_mode=cua_driver.SessionPermissionMode.UNRESTRICTED,
                compatibility_bounded_manifest_path=None,
                unrestricted_acknowledged=True,
                # cua requires non-zero TTLs with idle <= session. Kohaku's own
                # lease expiry is shorter; these are only cua's outer ceiling.
                max_session_ttl_seconds=_CUA_SESSION_TTL_S,
                max_idle_ttl_seconds=_CUA_IDLE_TTL_S,
            )
            options = cua_driver.PrivateWorkerOptions(
                binary_path=binary,
                host_bundle_id=HOST_BUNDLE_ID,
                startup_timeout_ms=_STARTUP_TIMEOUT_MS,
                shutdown_timeout_ms=_SHUTDOWN_TIMEOUT_MS,
                configured_driver=cua_driver.ConfiguredDriverOptions(
                    claude_code_compatibility=False, authorization=authorization,
                ),
                environment=[
                    cua_driver.EmbeddedEnvironmentVariable(name=k, value=v)
                    for k, v in worker_environment().items()
                ],
                inherit_stderr=False,
            )
            self._driver = cua_driver.CuaDriver.create_private_worker(options)
        except (cua_driver.DriverError, OSError) as exc:
            raise CuaUnavailableError(f"cua worker failed to start: {exc}") from exc

    async def close(self) -> None:
        driver, self._driver = self._driver, None
        if driver is not None:
            try:
                await driver.shutdown()
            except Exception:  # shutdown is best effort; the worker is reaped on drop
                pass

    async def start_session(self, session: str) -> None:
        import cua_driver

        driver = self._require()
        await driver.start_session(cua_driver.StartSessionInput(
            session=session, capture_scope=None,
            cursor_theme=None, cursor_motion=None, cursor_badge=None,
        ))
        # Keep cua's agent-cursor overlay off (design §8). Per-session in 0.68.0.
        await driver.set_agent_cursor_enabled(
            cua_driver.SetAgentCursorEnabledInput(session=session, enabled=False)
        )

    async def end_session(self, session: str) -> None:
        import cua_driver

        await self._require().end_session(cua_driver.EndSessionInput(session=session))

    async def list_windows(self) -> list[WindowInfo]:
        import cua_driver

        try:
            output = await self._require().list_windows(
                cua_driver.ListWindowsInput(pid=None, on_screen_only=None)
            )
        except cua_driver.DriverError.Tool as exc:
            raise CuaToolError(exc.error_code, exc.message) from exc
        windows: list[WindowInfo] = []
        for w in output.windows:
            if w.pid is None:
                continue
            windows.append({
                "pid": w.pid, "window_id": w.window_id, "app": w.app_name,
                "title": w.title, "on_screen": w.is_on_screen, "z_index": w.z_index,
            })
        return windows

    async def _call(self, name: str, args: dict[str, object]) -> ToolResult:
        import cua_driver

        try:
            return await self._require().call_tool(name, json.dumps(args))
        except cua_driver.DriverError.Tool as exc:
            raise CuaToolError(exc.error_code, exc.message) from exc
        except cua_driver.DriverError.InvalidArguments as exc:
            raise CuaToolError("invalid_arguments", exc.reason) from exc

    async def launch_app(self, session: str, app: str, args: list[str]) -> LaunchResult:
        key = "name"
        if not sys.platform.startswith("linux") and "." in app and "/" not in app and " " not in app:
            key = "bundle_id"
        call_args: dict[str, object] = {"session": session, key: app}
        if args:
            call_args["additional_arguments"] = args
        result = await self._call("launch_app", call_args)
        structured = _parse_json_object(result.structured_json)
        if result.is_error:
            raise CuaToolError(result.error_code or "launch_failed", result.text)
        windows: list[WindowInfo] = []
        for raw in _as_list(structured.get("windows")):
            window = parse_window_dict(_as_dict(raw))
            if window is not None:
                windows.append(window)
        return {"pid": _opt_int(structured.get("pid")), "windows": windows}

    async def get_window_state(
        self, session: str, pid: int, window_id: int, *,
        include_image: bool, max_edge: int, jpeg_quality: int,
    ) -> WindowState:
        args: dict[str, object] = {
            "session": session, "pid": pid, "window_id": window_id,
            "include_screenshot": include_image,
            # 0.68.0 defaults to a markdown tree; we need structured rows with tokens.
            "tree_format": "elements",
        }
        if include_image:
            args.update(_screenshot_options(max_edge, jpeg_quality))
        result = await self._call("get_window_state", args)
        if result.is_error:
            raise CuaToolError(result.error_code or "observe_failed", result.text)
        image, mime = _decode_screenshot(result, jpeg_quality) if include_image else (None, None)
        return parse_window_state(_parse_json_object(result.structured_json), image, mime)

    async def capture_image(
        self, session: str, pid: int, window_id: int, *, max_edge: int, jpeg_quality: int,
    ) -> bytes | None:
        """Screenshot only, for Live View tiles. ``include_accessibility_tree:false`` keeps
        the session's tokens valid and ``display_only:true`` leaves its pixel frame alone
        (both present in 0.68.0); callers still use a dedicated session (SPIKE-S2 §6)."""
        result = await self._call("get_window_state", {
            "session": session, "pid": pid, "window_id": window_id,
            "include_accessibility_tree": False, "include_screenshot": True,
            "display_only": True,
            **_screenshot_options(max_edge, jpeg_quality),
        })
        if result.is_error:
            raise CuaToolError(result.error_code or "capture_failed", result.text)
        image, _ = _decode_screenshot(result, jpeg_quality)
        return image

    async def active_window(self) -> tuple[int, int] | None:
        import cua_driver

        try:
            output = await self._require().list_windows(
                cua_driver.ListWindowsInput(pid=None, on_screen_only=True)
            )
        except cua_driver.DriverError.Tool as exc:
            raise CuaToolError(exc.error_code, exc.message) from exc
        return frontmost_window([
            (w.pid, w.window_id, w.layer, w.z_index, w.is_on_screen)
            for w in output.windows if w.pid is not None
        ])

    async def check_permissions(self, prompt: bool) -> PermissionStatus:
        """Grant status as the OS sees it for this worker. With prompt=True the OS shows
        its permission dialogs for missing grants (credited to the responsible app)."""
        result = await self._call("check_permissions", {"prompt": prompt})
        if result.is_error:
            raise CuaToolError(result.error_code or "check_permissions_failed", result.text)
        return parse_permissions(_parse_json_object(result.structured_json))

    async def act(self, session: str, request: ActRequest) -> ActionOutcome:
        import cua_driver

        name, args = build_action_call(session, request)
        try:
            result = await self._require().call_tool(name, json.dumps(args))
        except cua_driver.DriverError.Tool as exc:
            return _refused(exc.error_code, exc.message)
        except cua_driver.DriverError.InvalidArguments as exc:
            return _refused("invalid_arguments", exc.reason)
        except cua_driver.DriverError.ActionInterrupted as exc:
            # Never retry: if the input may have landed, the verdict is unverifiable.
            if exc.completion == cua_driver.ActionCompletion.NOT_STARTED:
                return _refused("action_interrupted", exc.reason)
            outcome = _refused("action_interrupted", exc.reason)
            outcome["effect"] = "unverifiable"
            return outcome
        except cua_driver.DriverError as exc:
            raise CuaUnavailableError(f"cua worker error: {exc}") from exc
        return outcome_from_tool_result(result)
