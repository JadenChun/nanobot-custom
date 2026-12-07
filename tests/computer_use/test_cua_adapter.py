"""cua_adapter boundary tests. They never import cua_driver or start a worker."""

from __future__ import annotations

import enum
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from kohaku.computer_use import cua_adapter
from kohaku.computer_use.cua_adapter import (
    ActRequest,
    CuaDriverAdapter,
    CuaUnavailableError,
    build_action_call,
    outcome_from_action,
    outcome_from_tool_result,
    parse_permissions,
    parse_window_state,
)


class Effect(enum.Enum):
    CONFIRMED = 0
    UNVERIFIABLE = 2
    REFUSED = 4


class Route(enum.Enum):
    SYNTHETIC_EVENTS = 1


class Target(enum.Enum):
    FOREGROUND = 1


class Reason(enum.Enum):
    ROUTE_UNAVAILABLE = 0


def action(effect: Effect, *, escalate: bool = False, code: str | None = None) -> Any:
    return SimpleNamespace(
        effect=effect, route=Route.SYNTHETIC_EVENTS,
        escalation=SimpleNamespace(target=Target.FOREGROUND, reason=Reason.ROUTE_UNAVAILABLE)
        if escalate else None,
        summary="did it", error=SimpleNamespace(code=code, hint=None) if code else None, hint=None,
    )


async def test_missing_extra_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "cua_driver", None)  # makes `import cua_driver` fail
    with pytest.raises(CuaUnavailableError, match="computer-use"):
        await CuaDriverAdapter().start()


def test_importing_the_package_does_not_import_cua_driver() -> None:
    code = ("import sys, kohaku.computer_use.service, kohaku.computer_use.cua_adapter; "
            "print('cua_driver' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_outcome_normalised_without_verified() -> None:
    out = outcome_from_action(action(Effect.UNVERIFIABLE, escalate=True))
    assert out == {"effect": "unverifiable", "route": "synthetic_events", "code": None,
                   "escalation": {"target": "foreground", "reason": "route_unavailable"},
                   "summary": "did it", "hint": None}


def test_tool_result_refusal_keeps_cua_code() -> None:
    result: Any = SimpleNamespace(is_error=True, error_code="background_unavailable", action=None,
                                  text="refused")
    out = outcome_from_tool_result(result)
    assert out["effect"] == "refused" and out["code"] == "background_unavailable"
    ok: Any = SimpleNamespace(is_error=False, error_code=None, action=action(Effect.CONFIRMED), text="")
    assert outcome_from_tool_result(ok)["effect"] == "confirmed"


def test_parse_window_state_keeps_token_rows_only() -> None:
    state = parse_window_state({
        "pid": 5, "window_id": 9, "snapshot_id": "s01", "app_name": "TextEdit",
        "window_title": "Doc", "screenshot_width": 1280, "screenshot_height": 800,
        "elements": [
            {"element_index": 0, "role": "AXButton", "element_token": "s01:0", "label": "OK"},
            {"element_index": 1, "role": "AXGroup"},
            "garbage",
        ],
    }, b"jpeg", "image/jpeg")
    assert state["snapshot_id"] == "s01" and state["image_width"] == 1280
    assert state["elements"] == [{"token": "s01:0", "role": "AXButton", "label": "OK", "value": None}]


def test_build_action_call_element_and_pixel_forms() -> None:
    by_ref: ActRequest = {"kind": "type", "pid": 5, "window_id": 9, "foreground": False,
                          "element_token": "s01:3", "text": "hi"}
    name, args = build_action_call("s1", by_ref)
    assert name == "type_text"
    assert args == {"session": "s1", "element_token": "s01:3", "text": "hi"}

    by_px: ActRequest = {"kind": "right_click", "pid": 5, "window_id": 9, "foreground": True,
                         "x": 10.0, "y": 20.0}
    name, args = build_action_call("s1", by_px)
    assert name == "right_click"
    assert args == {"session": "s1", "pid": 5, "window_id": 9, "x": 10.0, "y": 20.0,
                    "delivery_mode": "foreground"}


@pytest.mark.parametrize(("kind", "tool"), [
    ("click", "click"), ("double_click", "double_click"), ("key", "press_key"),
    ("hotkey", "hotkey"), ("scroll", "scroll"), ("drag", "drag"),
    ("set_value", "set_value"), ("menu", "invoke_menu"),
])
def test_every_kind_maps_to_a_cua_tool(kind: Any, tool: str) -> None:
    request: ActRequest = {"kind": kind, "pid": 1, "window_id": 2, "foreground": False}
    assert build_action_call("s", request)[0] == tool


def test_wayland_env_only_on_linux_wayland(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cua_adapter.sys, "platform", "linux")
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    assert cua_adapter.worker_environment() == {"CUA_DRIVER_RS_ENABLE_WAYLAND": "1"}
    monkeypatch.setattr(cua_adapter.sys, "platform", "darwin")
    assert cua_adapter.worker_environment() == {}


def test_parse_window_state_real_068_elements_shape() -> None:
    # Trimmed from a live cua 0.68.0 get_window_state(tree_format="elements") response.
    structured = {
        "app_name": "KohakuCUFixture", "pid": 52907, "window_id": 11908,
        "snapshot_id": "s00000001", "tree_format": "elements",
        "elements": [
            {"element_token": "s00000001:0", "role": "AXWindow", "label": "Kohaku Fixture A",
             "title": "Kohaku Fixture A"},
            {"element_token": "s00000001:1", "role": "AXTextField", "label": "Input A"},
            {"element_token": "s00000001:2", "role": "AXButton", "label": "Increment A"},
        ],
        "observations": [
            {"role": "AXStaticText", "label": "Count A: 0", "value": "Count A: 0"},
        ],
    }
    state = parse_window_state(structured, None, None)
    assert state["title"] == "Kohaku Fixture A"
    assert [e["token"] for e in state["elements"]] == [
        "s00000001:0", "s00000001:1", "s00000001:2", None]
    assert state["elements"][-1]["value"] == "Count A: 0"


def test_parse_permissions_real_068_shape() -> None:
    # check_permissions(prompt=False) from cua 0.68.0 running under Kohaku.app
    raw = {
        "accessibility": True, "screen_recording": False, "direct_capture_status": "not_checked",
        "source": {"attribution": "host", "host_bundle_id": "org.kohaku.desktop",
                   "responsible_bundle_id": "org.kohaku.desktop",
                   "responsible_executable": "/Applications/Kohaku.app/Contents/MacOS/kohaku-desktop",
                   "responsible_pid": 1},
    }
    status = parse_permissions(raw, "darwin")
    assert status == {"platform": "darwin", "accessibility": True, "screen_recording": False,
                      "owner": "org.kohaku.desktop",
                      "owner_path": "/Applications/Kohaku.app/Contents/MacOS/kohaku-desktop"}


def test_parse_permissions_falls_back_to_executable_and_unknowns() -> None:
    status = parse_permissions({"source": {"responsible_bundle_id": None,
                                           "responsible_executable": "/usr/bin/python3"}}, "darwin")
    assert status["owner"] == "python3"
    assert status["accessibility"] is None and status["screen_recording"] is None


def test_parse_window_state_keeps_screenshot_error_code() -> None:
    state = parse_window_state({
        "pid": 1, "window_id": 2, "elements": [],
        "screenshot_error": {"code": "px_capture_unavailable", "reason": "capture failed"},
    }, None, None)
    assert state["image"] is None and state.get("image_error") == "px_capture_unavailable"
