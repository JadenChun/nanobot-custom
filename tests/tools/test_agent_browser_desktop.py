"""agent_browser against Kohaku Desktop's in-app browser: target choice, allowlist, redaction."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from kohaku.agent.browser_host import BrowserHostError, ViewHandle
from kohaku.agent.tools.agent_browser import AgentBrowserTool
from kohaku.agent.tools.agent_browser_desktop import (
    desktop_refusal,
    desktop_session_name,
    redact_cdp,
)
from kohaku.config.schema import AgentBrowserConfig

TOKEN = "pagetoken_abcdefghijklmnop"
WS_URL = f"ws://127.0.0.1:41234/devtools/page/{TOKEN}"


class FakeHost:
    def __init__(self, *, user_control: bool = False) -> None:
        self.user_control = user_control
        self.crashed = False
        self.opened: list[str] = []
        self.discarded: list[str] = []
        self.fail: str | None = None
        self.generation = 0
        self.listeners: list[Any] = []

    def add_listener(self, listener: Any) -> Any:
        self.listeners.append(listener)
        return lambda: self.listeners.remove(listener)

    def emit(self, event: dict[str, Any]) -> None:
        for listener in list(self.listeners):
            listener(event)

    async def view_for(self, session_key: str) -> ViewHandle:
        if self.fail:
            raise BrowserHostError(self.fail)
        self.opened.append(session_key)
        url = WS_URL if self.generation == 0 else f"{WS_URL}{self.generation}"
        return ViewHandle(view_id=f"view-{self.generation}", session_key=session_key, ws_url=url)

    def user_controlled(self, _session_key: str) -> bool:
        return self.user_control

    def state_of(self, _session_key: str) -> dict[str, Any] | None:
        return {"crashed": self.crashed}

    def discard(self, session_key: str) -> None:
        self.discarded.append(session_key)
        self.generation += 1


def _result(code: int = 0, out: str = "ok", err: str = "") -> SimpleNamespace:
    return SimpleNamespace(
        timed_out=False, stdout=out.encode(), stderr=err.encode(), returncode=code,
    )


def _setup(monkeypatch: pytest.MonkeyPatch, host: FakeHost | None, *results: SimpleNamespace):
    process = AsyncMock(side_effect=list(results) or [_result()] * 8)
    monkeypatch.setattr("kohaku.agent.tools.agent_browser._resolve_npx", lambda: "npx")
    monkeypatch.setattr("kohaku.agent.tools.agent_browser.run_owned_process", process)
    monkeypatch.setattr("kohaku.agent.tools.agent_browser.current_host", lambda: host)
    return process


@pytest.mark.asyncio
async def test_desktop_target_uses_the_view_and_hides_its_url(monkeypatch):
    host = FakeHost()
    process = _setup(monkeypatch, host, _result(out=f"connected to {WS_URL}", err=WS_URL))
    tool = AgentBrowserTool(cdp_url="http://127.0.0.1:9222")

    raw = await tool.execute_with_context(SimpleNamespace(session_key="websocket:chat1"),
                                          args=["snapshot"])

    command = process.await_args.args[0]
    assert command[3:5] == ["--cdp", WS_URL]
    assert command[5:7] == ["--session", desktop_session_name("websocket:chat1")]
    assert "--pin-tab" not in command and "--no-pin-tab" not in command
    assert TOKEN not in raw
    payload = json.loads(raw)
    assert payload["command"][4] == "desktop:view-0"
    assert payload["stdout"] == "connected to desktop:view-0"
    assert payload["browser_session"] == {
        "attached": True, "target": "desktop", "view_id": "view-0", "cdp_url": "desktop:view-0",
    }
    assert host.opened == ["websocket:chat1"]


@pytest.mark.asyncio
async def test_timeout_and_start_failures_also_hide_the_url(monkeypatch):
    host = FakeHost()
    timed_out = SimpleNamespace(timed_out=True, stdout=b"", stderr=b"", returncode=-9)
    _setup(monkeypatch, host, timed_out)
    raw = await AgentBrowserTool().execute(["snapshot"])
    assert TOKEN not in raw and "desktop:view-0" in raw

    process = _setup(monkeypatch, host)
    process.side_effect = OSError(f"cannot run {WS_URL}")
    raw = await AgentBrowserTool().execute(["snapshot"])
    assert TOKEN not in raw


@pytest.mark.parametrize("args", [
    ["tab", "list"],
    ["state", "save", "x.json"],
    ["cookies"],
    ["storage", "local"],
    ["connect", "9222"],
    ["get", "cdp-url"],
    ["network", "route", "*"],
    ["close", "--all"],
    ["stream", "start"],
    ["record", "start", "a.webm"],
    ["snapshot", "--profile", "Default"],
    ["--auto-connect", "snapshot"],
    ["--state=state.json", "snapshot"],
    ["--provider", "browserbase", "snapshot"],
    ["install"],
    [],
])
def test_refused_on_desktop(args):
    assert desktop_refusal(args) is not None


@pytest.mark.parametrize("args", [
    ["open", "https://example.com"], ["snapshot"], ["click", "@e3"], ["fill", "@e1", "x"],
    ["get", "text", "@e1"], ["network", "requests"], ["close"], ["screenshot", "--annotate"],
    ["eval", "document.title"], ["wait", "--load", "networkidle"],
])
def test_allowed_on_desktop(args):
    assert desktop_refusal(args) is None


@pytest.mark.asyncio
async def test_refusal_stops_before_any_process(monkeypatch):
    host = FakeHost()
    process = _setup(monkeypatch, host)
    outcome = await AgentBrowserTool().execute(["tab", "list"])
    assert outcome.stop_reason == "tool_error"
    assert outcome.policy_metadata == {}
    assert "not available in Kohaku's browser" in outcome.content
    process.assert_not_awaited()
    assert host.opened == []


@pytest.mark.asyncio
async def test_skills_docs_command_runs_on_desktop_without_opening_view(monkeypatch):
    host = FakeHost()
    process = _setup(monkeypatch, host, _result(out="# agent-browser core guide\n"))
    raw = await AgentBrowserTool().execute(["skills", "get", "core"])
    payload = json.loads(raw)
    assert payload["exitCode"] == 0
    assert payload["command"] == ["npx", "--yes", "agent-browser", "skills", "get", "core"]
    assert payload["browser_session"]["attached"] is False
    assert host.opened == []

    # Mutating/external meta commands are still refused as recoverable tool errors.
    process.reset_mock()
    outcome = await AgentBrowserTool().execute(["dashboard", "start"])
    assert outcome.stop_reason == "tool_error"
    assert "'dashboard' is not available in Kohaku's browser" in outcome.content
    process.assert_not_awaited()
    assert host.opened == []


@pytest.mark.asyncio
async def test_desktop_refusal_is_recoverable_in_tool_execution(monkeypatch):
    from kohaku.agent.hook import AgentHook, AgentHookContext
    from kohaku.agent.tools.execution import execute_tool_calls
    from kohaku.agent.tools.registry import ToolRegistry
    from kohaku.agent.turn import ToolOutcome
    from kohaku.providers.base import ToolCallRequest

    host = FakeHost()
    process = _setup(monkeypatch, host)
    registry = ToolRegistry()
    registry.register(AgentBrowserTool())
    results, events = await execute_tool_calls(
        registry,
        [ToolCallRequest(id="call_1", name="agent_browser", arguments={"args": ["record", "start", "a.webm"]})],
        concurrent=False,
        external_lookup_counts={},
        workspace_violation_counts={},
        hook=AgentHook(),
        context=AgentHookContext(iteration=0, messages=[]),
        fail_on_tool_error=False,
    )
    assert not isinstance(results[0], ToolOutcome)
    assert "'record' is not available in Kohaku's browser" in str(results[0])
    assert events[0]["status"] == "error"
    process.assert_not_awaited()
    assert host.opened == []


@pytest.mark.asyncio
async def test_desktop_refusal_recovers_in_agent_runner_with_fail_on_tool_error(monkeypatch):
    from unittest.mock import MagicMock

    from kohaku.agent.runner import AgentRunner
    from kohaku.agent.tools.registry import ToolRegistry
    from kohaku.providers.base import LLMProvider, LLMResponse, ToolCallRequest
    from tests.agent.runner_helpers import make_run_spec

    host = FakeHost()
    process = _setup(monkeypatch, host, _result(out="snapshot ok"))
    registry = ToolRegistry()
    registry.register(AgentBrowserTool())

    provider = MagicMock(spec=LLMProvider)
    provider.chat_with_retry = AsyncMock(side_effect=[
        LLMResponse(
            content="",
            tool_calls=[
                ToolCallRequest(
                    id="call_1",
                    name="agent_browser",
                    arguments={"args": ["record", "start", "a.webm"]},
                ),
            ],
        ),
        LLMResponse(
            content="",
            tool_calls=[
                ToolCallRequest(
                    id="call_2",
                    name="agent_browser",
                    arguments={"args": ["snapshot"]},
                ),
            ],
        ),
        LLMResponse(content="recovered with snapshot", tool_calls=[]),
    ])

    result = await AgentRunner().run(make_run_spec(
        provider,
        initial_messages=[],
        tools=registry,
        model="test-model",
        max_iterations=3,
        max_tool_result_chars=12000,
        fail_on_tool_error=True,
    ))

    assert result.stop_reason == "completed"
    assert result.final_content == "recovered with snapshot"
    assert provider.chat_with_retry.await_count == 3
    assert result.tool_events[0]["status"] == "error"
    assert result.tool_events[1]["status"] == "ok"
    assert process.await_count == 1
    first_tool_message = next(msg for msg in result.messages if msg.get("role") == "tool")
    assert "'record' is not available in Kohaku's browser" in str(first_tool_message["content"])


@pytest.mark.asyncio
async def test_user_control_blocks_every_action(monkeypatch):
    process = _setup(monkeypatch, FakeHost(user_control=True))
    text = await AgentBrowserTool().execute(["click", "@e1"])
    assert "user is controlling the browser" in text
    process.assert_not_awaited()


@pytest.mark.asyncio
async def test_host_failure_is_reported_without_running(monkeypatch):
    host = FakeHost()
    host.fail = "view_limit"
    process = _setup(monkeypatch, host)
    payload = json.loads(await AgentBrowserTool().execute(["snapshot"]))
    assert "Too many browser views" in payload["error"]
    assert payload["browser_session"]["attached"] is False
    process.assert_not_awaited()


@pytest.mark.asyncio
async def test_target_selection(monkeypatch):
    host = FakeHost()

    process = _setup(monkeypatch, host)
    await AgentBrowserTool(target="isolated").execute(["snapshot"])
    assert "--cdp" not in process.await_args.args[0]

    process = _setup(monkeypatch, host)
    await AgentBrowserTool(target="external").execute(["snapshot"])
    assert "--cdp" not in process.await_args.args[0]

    process = _setup(monkeypatch, None)
    await AgentBrowserTool(target="auto").execute(["snapshot"])
    assert "--cdp" not in process.await_args.args[0]
    assert "--executable-path" not in process.await_args.args[0]

    process = _setup(monkeypatch, None)
    text = await AgentBrowserTool(target="desktop").execute(["snapshot"])
    assert "not available" in text
    process.assert_not_awaited()


@pytest.mark.asyncio
async def test_unknown_target_falls_back_to_auto():
    assert AgentBrowserTool(target="elsewhere").target == "auto"


@pytest.mark.asyncio
async def test_delegated_child_uses_the_root_view(monkeypatch):
    host = FakeHost()
    _setup(monkeypatch, host)
    tool = AgentBrowserTool(
        read_only=True,
        root_session=lambda key: "websocket:root" if key == "child:1" else key,
    )
    await tool.execute_with_context(SimpleNamespace(session_key="child:1"), args=["snapshot"])
    assert host.opened == ["websocket:root"]


@pytest.mark.asyncio
async def test_read_navigation_reopens_once_after_disconnect(monkeypatch):
    host = FakeHost()
    process = _setup(
        monkeypatch, host,
        _result(code=1, err="ECONNREFUSED"),   # first attempt
        _result(),                              # daemon close
        _result(out="page"),                    # retry
    )
    payload = json.loads(await AgentBrowserTool().execute(["snapshot"]))
    assert payload["exitCode"] == 0 and payload["stdout"] == "page"
    assert payload["browser_session"]["view_id"] == "view-1"
    assert host.discarded == ["kohaku-default"]
    assert process.await_count == 3
    assert TOKEN not in json.dumps(payload)


@pytest.mark.asyncio
async def test_state_changing_action_is_not_retried(monkeypatch):
    host = FakeHost()
    process = _setup(monkeypatch, host, _result(code=1, err="ECONNREFUSED"))
    payload = json.loads(await AgentBrowserTool().execute(["click", "@e1"]))
    assert payload["exitCode"] == 1
    assert process.await_count == 1
    assert host.discarded == []


@pytest.mark.asyncio
async def test_new_view_stops_the_old_daemon(monkeypatch):
    host = FakeHost()
    process = _setup(monkeypatch, host)
    tool = AgentBrowserTool()
    await tool.execute(["snapshot"])
    host.generation = 1  # the host reopened the view with a new socket
    await tool.execute(["snapshot"])
    calls = [call.args[0] for call in process.await_args_list]
    assert calls[1][-1] == "close" and calls[1][3] == "--session"
    assert "--cdp" in calls[2]


@pytest.mark.asyncio
async def test_closed_view_stops_its_daemon(monkeypatch):
    host = FakeHost()
    process = _setup(monkeypatch, host)
    tool = AgentBrowserTool()
    await tool.execute_with_context(SimpleNamespace(session_key="websocket:a"), args=["snapshot"])
    assert len(host.listeners) == 1

    host.emit({"type": "view_closed", "view_id": "other", "session_key": ""})
    host.emit({"type": "view_closed", "view_id": "view-0", "session_key": "websocket:a"})
    await asyncio.gather(*tool._closing)

    calls = [call.args[0] for call in process.await_args_list]
    assert len(calls) == 2
    assert calls[1][-3:] == ["--session", desktop_session_name("websocket:a"), "close"]
    assert tool._desktop_urls == {} and tool._desktop_views == {}
    # A later command starts a fresh daemon without closing it first; one listener remains.
    await tool.execute_with_context(SimpleNamespace(session_key="websocket:a"), args=["snapshot"])
    assert "--cdp" in process.await_args_list[2].args[0]
    assert len(host.listeners) == 1


def test_redact_cdp_covers_other_page_sockets():
    other = "wss://localhost:9/devtools/page/AbC_-123"
    out = redact_cdp(f"{WS_URL} and {other}", WS_URL, "v1")
    assert out == "desktop:v1 and desktop:v1"


def test_session_names_differ_per_session_and_are_stable():
    assert desktop_session_name("a") == desktop_session_name("a")
    assert desktop_session_name("a") != desktop_session_name("b")
    assert desktop_session_name("a").startswith("kohaku-desktop-")


def test_description_mentions_the_visible_browser_only_when_desktop_is_possible():
    assert "user watches live" in AgentBrowserTool().description
    assert "user watches live" not in AgentBrowserTool(target="isolated").description


def test_description_omits_recording_and_tab_hints_when_desktop_host_is_active(monkeypatch):
    monkeypatch.setattr("kohaku.agent.tools.agent_browser.current_host", lambda: FakeHost())
    active = AgentBrowserTool(cdp_url="http://127.0.0.1:9222").description
    assert "['record', 'start', 'session.webm']" not in active
    assert "Use `tab`" not in active
    assert "unavailable" in active.split(".", 1)[0]

    monkeypatch.setattr("kohaku.agent.tools.agent_browser.current_host", lambda: None)
    inactive = AgentBrowserTool().description
    assert "['record', 'start', 'session.webm']" in inactive


def test_config_target_is_validated():
    assert AgentBrowserConfig().target == "auto"
    assert AgentBrowserConfig(target="desktop").target == "desktop"
    with pytest.raises(ValueError):
        AgentBrowserConfig(target="remote")  # type: ignore[arg-type]
