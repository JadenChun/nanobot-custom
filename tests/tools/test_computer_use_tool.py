"""ComputerUseTool: the model-facing layer over ComputerUseService (FakeCuaAdapter only)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import pytest

from kohaku.agent.tools import computer_use as cu
from kohaku.agent.tools.base import ToolResult, unsupported_json_schema_constraint
from kohaku.agent.tools.computer_use import ComputerUseTool
from kohaku.agent.tools.context import RequestContext, request_context
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.agent.turn import TurnContext
from kohaku.computer_use.service import ComputerUseService
from kohaku.config.schema import ComputerUseConfig
from tests.computer_use.fake_adapter import FakeCuaAdapter, FakeWindow, outcome

TEXTEDIT = "200:7"
SAFARI = "100:1"


def make(tmp_path: Path) -> tuple[ComputerUseTool, ComputerUseService, FakeCuaAdapter]:
    adapter = FakeCuaAdapter([
        FakeWindow(100, 1, "Safari", "Docs"),
        FakeWindow(200, 7, "TextEdit"),
    ])
    config = ComputerUseConfig(enabled=True)
    service = ComputerUseService(config, adapter, audit_path=tmp_path / "a.jsonl",
                                 protected_pids=[999])
    service.wait_poll_s = 0
    return ComputerUseTool(config, service=lambda: service), service, adapter


async def call(tool: ComputerUseTool, session: str, **args: Any) -> Any:
    return await tool.execute_with_context(TurnContext(session_key=session), **args)


def text_of(result: Any) -> dict[str, Any]:
    raw = result[0]["text"] if isinstance(result, list) else result
    return json.loads(raw)


# -- schema / description ---------------------------------------------------

def test_schema_is_enforceable_and_lists_design_actions(tmp_path: Path) -> None:
    tool, _, _ = make(tmp_path)
    assert tool.name == "computer_use"
    assert unsupported_json_schema_constraint(tool.parameters) is None
    props = tool.parameters["properties"]
    assert props["action"]["enum"] == [
        "status", "list_windows", "open_app", "acquire", "release", "observe", "act", "wait_for"]
    assert props["delivery"]["enum"] == ["background", "foreground"]
    assert set(props["kind"]["enum"]) == {
        "click", "double_click", "right_click", "type", "key", "hotkey",
        "scroll", "drag", "set_value", "menu"}
    assert tool.launches_host_process is True


def test_description_teaches_the_loop_and_signals() -> None:
    desc = ComputerUseTool(ComputerUseConfig()).description
    for needle in ("list_windows", "acquire", "observe", "act", "effect", "release",
                   "stale", "unverifiable", "never repeat", "foreground",
                   "background_unavailable"):
        assert needle in desc


# -- dispatch ---------------------------------------------------------------

async def test_full_loop_dispatches_with_session(tmp_path: Path) -> None:
    tool, service, adapter = make(tmp_path)
    windows = text_of(await call(tool, "chat:a", action="list_windows", app="text"))["windows"]
    assert [w["window_id"] for w in windows] == [TEXTEDIT]

    assert text_of(await call(tool, "chat:a", action="acquire", window_id=TEXTEDIT))["ok"] is True
    assert service.held_by(TEXTEDIT) == "chat:a"
    assert adapter.sessions_started == ["chat:a"]

    result = await call(tool, "chat:a", action="observe", window_id=TEXTEDIT)
    assert isinstance(result, list) and result[1]["type"] == "image_url"
    url = result[1]["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    assert base64.b64decode(url.split(",", 1)[1])[:2] == b"\xff\xd8"
    obs = text_of(result)
    assert obs["image"] == {"width": 1280, "height": 800}
    ref = obs["elements"][0]["ref"]

    acted = text_of(await call(tool, "chat:a", action="act", window_id=TEXTEDIT,
                               kind="set_value", target=ref, value="hi"))
    assert acted["effect"] == "confirmed"
    session, request = adapter.acts[-1]
    assert session == "chat:a"
    assert request["kind"] == "set_value" and request["text"] == "hi"
    assert request["foreground"] is False and "element_token" in request

    assert text_of(await call(tool, "chat:a", action="release", window_id=TEXTEDIT)) == {"ok": True}
    assert service.held_by(TEXTEDIT) is None


async def test_observe_without_image_returns_text_only(tmp_path: Path) -> None:
    tool, _, _ = make(tmp_path)
    await call(tool, "s", action="acquire", window_id=TEXTEDIT)
    result = await call(tool, "s", action="observe", window_id=TEXTEDIT, include_image=False)
    assert isinstance(result, str) and "image" not in json.loads(result)


async def test_act_pixel_drag_hotkey_menu_and_foreground(tmp_path: Path) -> None:
    tool, _, adapter = make(tmp_path)
    await call(tool, "s", action="acquire", window_id=TEXTEDIT)
    await call(tool, "s", action="observe", window_id=TEXTEDIT)
    await call(tool, "s", action="act", window_id=TEXTEDIT, kind="drag",
               x=10, y=20, to_x=30, to_y=40)
    await call(tool, "s", action="act", window_id=TEXTEDIT, kind="hotkey", keys=["cmd", "s"])
    await call(tool, "s", action="act", window_id=TEXTEDIT, kind="menu", path=["File", "Save"])
    await call(tool, "s", action="act", window_id=TEXTEDIT, kind="scroll",
               direction="down", amount=3, delivery="foreground")
    drag, hotkey, menu, scroll = (req for _, req in adapter.acts)
    assert (drag["x"], drag["y"], drag["to_x"], drag["to_y"]) == (10, 20, 30, 40)
    assert hotkey["keys"] == ["cmd", "s"]
    assert menu["path"] == ["File", "Save"]
    assert scroll["foreground"] is True and scroll["direction"] == "down" and scroll["amount"] == 3


async def test_outcome_passes_through_unchanged(tmp_path: Path) -> None:
    tool, _, adapter = make(tmp_path)
    await call(tool, "s", action="acquire", window_id=TEXTEDIT)
    await call(tool, "s", action="observe", window_id=TEXTEDIT)
    verdict = outcome("refused", code="background_unavailable", route=None,
                      escalation={"target": "foreground", "reason": "route_unavailable"})
    adapter.next_outcomes.append(verdict)
    result = await call(tool, "s", action="act", window_id=TEXTEDIT, kind="type", value="x")
    assert not isinstance(result, ToolResult) or not result.is_error
    assert text_of(result) == dict(verdict)


async def test_unverifiable_adds_one_line_note_and_is_sent_once(tmp_path: Path) -> None:
    tool, _, adapter = make(tmp_path)
    await call(tool, "s", action="acquire", window_id=TEXTEDIT)
    await call(tool, "s", action="observe", window_id=TEXTEDIT)
    adapter.next_outcomes.append(outcome("unverifiable", route="synthetic_events"))
    payload = text_of(await call(tool, "s", action="act", window_id=TEXTEDIT,
                                 kind="click", x=5, y=5))
    assert payload["effect"] == "unverifiable"
    assert "observe" in payload["note"] and "\n" not in payload["note"]
    assert len(adapter.acts) == 1


async def test_act_observe_after_returns_snapshot_and_image(tmp_path: Path) -> None:
    tool, _, _ = make(tmp_path)
    await call(tool, "s", action="acquire", window_id=TEXTEDIT)
    obs = text_of(await call(tool, "s", action="observe", window_id=TEXTEDIT))
    result = await call(tool, "s", action="act", window_id=TEXTEDIT, kind="click",
                        target=obs["elements"][0]["ref"], observe_after=True)
    assert isinstance(result, list) and result[1]["type"] == "image_url"
    payload = text_of(result)
    assert payload["effect"] == "confirmed"
    assert payload["snapshot"]["elements"][0]["ref"] != obs["elements"][0]["ref"]


async def test_wait_for_and_open_app(tmp_path: Path) -> None:
    tool, _, _ = make(tmp_path)
    opened = text_of(await call(tool, "s", action="open_app", app="com.apple.TextEdit"))
    assert opened["pid"] == 4242
    await call(tool, "s", action="acquire", window_id=TEXTEDIT)
    assert text_of(await call(tool, "s", action="wait_for", window_id=TEXTEDIT,
                              text="ok", timeout_s=1))["status"] == "met"


# -- errors -----------------------------------------------------------------

async def test_errors_map_to_code_and_message(tmp_path: Path) -> None:
    tool, _, _ = make(tmp_path)
    result = await call(tool, "s", action="observe", window_id=TEXTEDIT)
    assert isinstance(result, ToolResult) and result.is_error
    assert text_of(result)["error"] == "not_leased"

    await call(tool, "s", action="acquire", window_id=TEXTEDIT)
    stale = await call(tool, "s", action="act", window_id=TEXTEDIT, kind="click", target="@e99")
    assert text_of(stale)["error"] == "stale_ref"

    for args in ({"action": "act", "window_id": TEXTEDIT},
                 {"action": "observe"},
                 {"action": "acquire", "window_id": "nope"},
                 {"action": "open_app"}):
        bad = await call(tool, "s", **args)
        assert text_of(bad)["error"] == "invalid_arguments"


async def test_two_sessions_get_distinct_ids_and_window_busy(tmp_path: Path) -> None:
    tool, service, adapter = make(tmp_path)
    assert text_of(await call(tool, "websocket:one", action="acquire", window_id=TEXTEDIT))["ok"]
    busy = text_of(await call(tool, "websocket:two", action="acquire", window_id=TEXTEDIT))
    assert busy == {"error": "window_busy", "message": busy["message"], "held_by": "websocket:one"}
    assert text_of(await call(tool, "websocket:two", action="acquire", window_id=SAFARI))["ok"]
    assert service.held_by(SAFARI) == "websocket:two"
    assert adapter.sessions_started == ["websocket:one", "websocket:two"]


async def test_session_falls_back_to_request_context(tmp_path: Path) -> None:
    tool, service, _ = make(tmp_path)
    with request_context(RequestContext(channel="telegram", chat_id="42", session_key="tg:42")):
        await tool.execute(action="acquire", window_id=TEXTEDIT)
    with request_context(RequestContext(channel="cli", chat_id="direct")):
        await tool.execute_with_context(TurnContext(), action="acquire", window_id=SAFARI)
    assert service.held_by(TEXTEDIT) == "tg:42"
    assert service.held_by(SAFARI) == "cli:direct"


async def test_delegated_child_has_its_own_session(tmp_path: Path) -> None:
    tool, service, _ = make(tmp_path)
    with request_context(RequestContext(channel="websocket", chat_id="c", session_key="parent")):
        await call(tool, "parent", action="acquire", window_id=TEXTEDIT)
        child = text_of(await call(tool, "delegated:abc", action="observe", window_id=TEXTEDIT))
    assert child["error"] == "not_leased"
    assert service.held_by(TEXTEDIT) == "parent"


async def test_registry_passes_turn_context(tmp_path: Path) -> None:
    tool, service, _ = make(tmp_path)
    registry = ToolRegistry()
    registry.register(tool)
    await registry.execute("computer_use", {"action": "acquire", "window_id": TEXTEDIT},
                           TurnContext(session_key="via-registry"))
    assert service.held_by(TEXTEDIT) == "via-registry"


# -- availability and the shared service -------------------------------------

async def test_every_action_unavailable_without_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cu, "_extra_installed", lambda: False)
    monkeypatch.setattr(cu, "_shared", None)
    tool = ComputerUseTool(ComputerUseConfig(enabled=True))
    for action in ("list_windows", "open_app", "acquire", "release", "observe", "act", "wait_for"):
        payload = text_of(await call(tool, "s", action=action, window_id=TEXTEDIT))
        assert payload["error"] == "unavailable"
        assert "kohaku[computer-use]" in payload["message"]
    assert cu._shared is None


def test_shared_service_is_one_per_process(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cu, "_shared", None)
    config = ComputerUseConfig(enabled=True)
    first = cu.shared_service(config)
    assert cu.shared_service(ComputerUseConfig(enabled=True)) is first


async def test_end_session_and_close_hooks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(cu, "_shared", None)
    await cu.end_computer_use_session("x")  # no service yet: no-op, nothing created
    await cu.close_computer_use()
    assert cu._shared is None

    tool, service, adapter = make(tmp_path)
    monkeypatch.setattr(cu, "_shared", service)
    await call(tool, "chat:a", action="acquire", window_id=TEXTEDIT)
    await cu.end_computer_use_session("chat:a")
    assert service.held_by(TEXTEDIT) is None
    assert adapter.sessions_ended == ["chat:a"]
    # Ending is not Stop: the next call works normally.
    assert text_of(await call(tool, "chat:a", action="acquire", window_id=TEXTEDIT))["ok"]

    await cu.close_computer_use()
    assert cu._shared is None and adapter.closed == 1


# -- status / permissions ---------------------------------------------------

async def test_status_reports_permission_owner_and_held_windows(tmp_path: Path) -> None:
    tool, _, adapter = make(tmp_path)
    adapter.permission_status["screen_recording"] = False
    await call(tool, "s1", action="acquire", window_id=TEXTEDIT)
    payload = text_of(await call(tool, "s1", action="status"))
    assert payload["accessibility"] is True and payload["screen_recording"] is False
    assert payload["permission_owner"] == "org.kohaku.desktop"
    assert payload["held_windows"] == [TEXTEDIT]
    assert len(payload["hints"]) == 1 and "Screen Recording" in payload["hints"][0]
    assert "Kohaku" in payload["hints"][0]


async def test_observe_without_screen_recording_explains_missing_image(tmp_path: Path) -> None:
    tool, _, adapter = make(tmp_path)
    adapter.permission_status["screen_recording"] = False
    adapter.screenshot_error = "px_capture_unavailable"
    await call(tool, "s1", action="acquire", window_id=TEXTEDIT)
    result = await call(tool, "s1", action="observe", window_id=TEXTEDIT)
    assert isinstance(result, str)  # no image block
    payload = text_of(result)
    assert payload["elements"]
    assert "Screen Recording is not granted to Kohaku" in payload["note"]
    assert "size budget" not in payload["note"]
