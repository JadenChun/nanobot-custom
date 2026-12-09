"""General-purpose ``computer_use`` tool: background, window-scoped, element refs.

Thin model-facing layer over :class:`kohaku.computer_use.service.ComputerUseService`.
One service per process, created lazily and shared by every session's tool instance.
The standard computer-use tool. Separate from ``human_input`` (foreground input for
cron routines); the two share no code or state.
See docs/computer-use/DESIGN.md §4–§8.
"""

from __future__ import annotations

import base64
import importlib.util
import json
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

from kohaku.agent.tools.base import Tool, ToolResult
from kohaku.agent.tools.context import current_request_context
from kohaku.computer_use.cua_adapter import ActKind, CuaDriverAdapter
from kohaku.computer_use.live_view import FocusWatcher, LiveView
from kohaku.computer_use.service import (
    ComputerUseError,
    ComputerUseService,
    Observation,
    Point,
)

if TYPE_CHECKING:
    from kohaku.agent.tools.context import ToolContext
    from kohaku.config.schema import ComputerUseConfig

_ACTIONS = ("status", "list_windows", "open_app", "acquire", "release", "observe", "act", "wait_for")
_KINDS: tuple[ActKind, ...] = (
    "click", "double_click", "right_click", "type", "key", "hotkey",
    "scroll", "drag", "set_value", "menu",
)
_INSTALL_HINT = (
    "computer_use needs the 'computer-use' extra: pip install 'kohaku[computer-use]'; "
    "tell the user"
)
_UNVERIFIABLE_NOTE = "unverifiable: observe and check the result; never repeat the action blindly"

# One service per process (DESIGN §2), shared by every session's tool instance,
# with its Live View and FocusWatcher.
_shared: ComputerUseService | None = None
_live_view: LiveView | None = None
_focus: FocusWatcher | None = None


def _extra_installed() -> bool:
    return importlib.util.find_spec("cua_driver") is not None


def shared_service(config: ComputerUseConfig) -> ComputerUseService:
    """Return the process-wide service, creating it (not starting cua) on first use."""
    global _shared, _live_view, _focus
    if _shared is None:
        _shared = ComputerUseService(config, CuaDriverAdapter(config.binary_path))
        _live_view = LiveView(_shared, config.live_view_fps)
        _focus = FocusWatcher(_shared)
    return _shared


def live_view_for(config: ComputerUseConfig) -> LiveView | None:
    """The shared Live View, or None when computer_use is disabled or not installed.

    Creating it does not start cua; frames only flow once a window is leased.
    """
    if not config.enabled or not _extra_installed():
        return None
    shared_service(config)
    return _live_view


def shared_computer_use() -> ComputerUseService | None:
    """The process-wide service if it exists (Stop from the web UI). Never creates it."""
    return _shared


async def end_computer_use_session(session: str) -> None:
    """Kohaku stopped or ended ``session``: release its windows. No-op if unused."""
    if _shared is not None:
        await _shared.end_session(session)


async def close_computer_use() -> None:
    """Gateway shutdown: drop every lease and stop the cua worker. No-op if unused."""
    global _shared, _live_view, _focus
    service, _shared = _shared, None
    live, _live_view = _live_view, None
    focus, _focus = _focus, None
    if live is not None:
        await live.close()
    if focus is not None:
        await focus.close()
    if service is not None:
        await service.close()


def _session_from(context: object) -> str:
    """The calling Kohaku session. Delegated children carry their own key."""
    key = getattr(context, "session_key", None)
    if isinstance(key, str) and key:
        return key
    request = current_request_context()
    if request is not None:
        if request.session_key:
            return request.session_key
        if request.channel and request.chat_id:
            return f"{request.channel}:{request.chat_id}"
    return "kohaku-default"


def _dumps(payload: object) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _error(code: str, message: str, held_by: str | None = None) -> ToolResult:
    payload: dict[str, object] = {"error": code, "message": message}
    if held_by is not None:
        payload["held_by"] = held_by
    return ToolResult.error(_dumps(payload))


def _observation(obs: Observation) -> tuple[dict[str, object], dict[str, Any] | None]:
    elements = [{k: v for k, v in el.items() if v is not None} for el in obs["elements"]]
    payload: dict[str, object] = {
        "window_id": obs["window_id"], "snapshot": obs["snapshot"],
        "app": obs["app"], "title": obs["title"], "elements": elements,
    }
    block: dict[str, Any] | None = None
    image = obs["image"]
    if image is not None:
        payload["image"] = {"width": obs["image_width"], "height": obs["image_height"]}
        mime = obs["image_mime"] or "image/jpeg"
        encoded = base64.b64encode(image).decode("ascii")
        block = {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}
    if "note" in obs:
        payload["note"] = obs["note"]
    return payload, block


def _with_image(payload: dict[str, object], block: dict[str, Any] | None) -> str | list[dict[str, Any]]:
    text = _dumps(payload)
    return [{"type": "text", "text": text}, block] if block is not None else text


def _point(x: object, y: object) -> Point | None:
    if isinstance(x, (int, float)) and isinstance(y, (int, float)):
        return {"x": float(x), "y": float(y)}
    return None


def _strings(value: object) -> list[str] | None:
    if not isinstance(value, list):
        return None
    return [str(item) for item in cast(list[object], value)]


class ComputerUseTool(Tool):
    """Window leases, `@eN` refs and cua's honest outcomes, background first."""

    exposure = "deferred"
    namespace = "ui"
    search_keywords = ("computer", "desktop", "window", "app", "gui", "click", "screen")

    def __init__(
        self,
        config: ComputerUseConfig,
        *,
        service: Callable[[], ComputerUseService] | None = None,
    ) -> None:
        self._config = config
        # Tests inject a service; production uses the shared process-wide one.
        self._service_factory = service

    @classmethod
    def enabled(cls, ctx: ToolContext) -> bool:
        return ctx.config.computer_use.enabled

    @classmethod
    def create(cls, ctx: ToolContext) -> Tool:
        return cls(ctx.config.computer_use)

    @property
    def name(self) -> str:
        return "computer_use"

    @property
    def launches_host_process(self) -> bool:
        return True

    @property
    def description(self) -> str:
        return (
            "General computer use: drive app windows in the background without moving the "
            "user's cursor or focus. Loop: `list_windows` -> `acquire` a window -> `observe` "
            "(image + elements with `@eN` refs) -> `act` on a ref -> check `effect` -> "
            "`release` when done. Any new `observe` or `wait_for` makes older refs stale. "
            "`unverifiable` means observe and check; never repeat an action blindly. Use "
            "`delivery:\"foreground\"` only after a real signal (`escalation.target == "
            "\"foreground\"` or `background_unavailable`). `status` reports the OS "
            "permissions and which app they are credited to: use it when a screenshot is "
            "missing or a call returns `permission_required`. See the computer-use skill."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": list(_ACTIONS)},
                "app": {
                    "type": "string",
                    "description": "list_windows filter, or the app to open (bundle ID, "
                                   "desktop ID or name) for open_app.",
                },
                "args": {"type": "array", "items": {"type": "string"},
                         "description": "open_app launch arguments."},
                "window_id": {"type": "string",
                              "description": "Opaque id from list_windows / open_app."},
                "include_image": {"type": "boolean", "description": "observe: default true."},
                "kind": {
                    "type": "string", "enum": list(_KINDS),
                    "description": "act: what to do. Prefer set_value on a ref over type/key.",
                },
                "target": {"type": "string",
                           "description": "act: element ref like `@e12` from the latest observe."},
                "x": {"type": "number", "description": "act: x in the observed image's pixels "
                                                       "(instead of target; drag start)."},
                "y": {"type": "number", "description": "act: y in the observed image's pixels."},
                "to_x": {"type": "number", "description": "drag end x."},
                "to_y": {"type": "number", "description": "drag end y."},
                "value": {"type": "string",
                          "description": "type: text; key: key name; set_value: new value."},
                "keys": {"type": "array", "items": {"type": "string"},
                         "description": "hotkey: keys pressed together, e.g. [\"cmd\", \"s\"]."},
                "direction": {"type": "string", "enum": ["up", "down", "left", "right"]},
                "amount": {"type": "integer", "minimum": 1, "maximum": 50},
                "path": {"type": "array", "items": {"type": "string"},
                         "description": "menu: item titles, e.g. [\"File\", \"Save\"]."},
                "delivery": {"type": "string", "enum": ["background", "foreground"],
                             "description": "act: default background."},
                "observe_after": {"type": "boolean",
                                  "description": "act: return a new snapshot afterwards."},
                "text": {"type": "string", "description": "wait_for: text to appear."},
                "ref_gone": {"type": "string", "description": "wait_for: ref to disappear."},
                "changed": {"type": "boolean", "description": "wait_for: any element change."},
                "timeout_s": {"type": "number", "minimum": 0, "maximum": 30},
            },
            "required": ["action"],
        }

    def _service(self) -> ComputerUseService | None:
        if self._service_factory is not None:
            return self._service_factory()
        if not _extra_installed():
            return None
        return shared_service(self._config)

    async def execute_with_context(self, context: object, /, **kwargs: Any) -> Any:
        return await self._run(_session_from(context), kwargs)

    async def execute(self, action: str = "", **kwargs: Any) -> Any:
        return await self._run(_session_from(None), {"action": action, **kwargs})

    async def _run(self, session: str, args: dict[str, Any]) -> Any:
        service = self._service()
        if service is None:
            return _error("unavailable", _INSTALL_HINT)
        action = args.get("action")
        window = args.get("window_id")
        try:
            if action == "status":
                return _dumps(dict(await service.status(session)))
            if action == "list_windows":
                app = args.get("app")
                return _dumps({"windows": await service.list_windows(
                    session, app if isinstance(app, str) and app else None)})
            if action == "open_app":
                app = args.get("app")
                if not isinstance(app, str) or not app:
                    return _error("invalid_arguments", "open_app needs `app`")
                return _dumps(dict(await service.open_app(session, app, _strings(args.get("args")))))
            if not isinstance(window, str) or not window:
                return _error("invalid_arguments", f"{action} needs `window_id`")
            if action == "acquire":
                await service.acquire(session, window)
                return _dumps({"ok": True, "window_id": window})
            if action == "release":
                await service.release(session, window)
                return _dumps({"ok": True})
            if action == "observe":
                obs = await service.observe(session, window, args.get("include_image") is not False)
                return _with_image(*_observation(obs))
            if action == "act":
                return await self._act(service, session, window, args)
            if action == "wait_for":
                text, ref_gone = args.get("text"), args.get("ref_gone")
                timeout = args.get("timeout_s")
                result = await service.wait_for(
                    session, window,
                    text=text if isinstance(text, str) and text else None,
                    ref_gone=ref_gone if isinstance(ref_gone, str) and ref_gone else None,
                    changed=args.get("changed") is True,
                    timeout_s=float(timeout) if isinstance(timeout, (int, float)) else 10.0,
                )
                return _dumps(dict(result))
            return _error("invalid_arguments", f"unknown action: {action}")
        except ComputerUseError as exc:
            return _error(exc.code, exc.message, exc.held_by)
        except ValueError as exc:
            return _error("invalid_arguments", str(exc))

    async def _act(
        self, service: ComputerUseService, session: str, window: str, args: dict[str, Any],
    ) -> Any:
        kind = args.get("kind")
        if kind not in _KINDS:
            return _error("invalid_arguments", f"act needs `kind`, one of {list(_KINDS)}")
        target_ref = args.get("target")
        point = _point(args.get("x"), args.get("y"))
        target: str | Point | None = (
            target_ref if isinstance(target_ref, str) and target_ref else point
        )
        value, direction, amount = args.get("value"), args.get("direction"), args.get("amount")
        result = await service.act(
            session, window, kind,
            target=target,
            to=_point(args.get("to_x"), args.get("to_y")),
            value=value if isinstance(value, str) else None,
            keys=_strings(args.get("keys")),
            direction=direction if isinstance(direction, str) else None,
            amount=amount if isinstance(amount, int) and not isinstance(amount, bool) else None,
            path=_strings(args.get("path")),
            foreground=args.get("delivery") == "foreground",
            observe_after=args.get("observe_after") is True,
        )
        payload: dict[str, object] = dict(result["outcome"])  # cua's verdict, unchanged
        if result["outcome"]["effect"] == "unverifiable":
            payload["note"] = _UNVERIFIABLE_NOTE
        block: dict[str, Any] | None = None
        if result["snapshot"] is not None:
            payload["snapshot"], block = _observation(result["snapshot"])
        return _with_image(payload, block)
