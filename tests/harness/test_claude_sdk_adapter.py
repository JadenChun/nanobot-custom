"""Qualify the optional SDK boundary with a scripted Claude client."""

import asyncio
import json
from dataclasses import dataclass, replace
from types import ModuleType, SimpleNamespace

import pytest

from kohaku.harness import claude_sdk
from kohaku.harness.backend import (
    ExternalBridgedTool,
    ExternalReasoning,
    ExternalSessionStarted,
    ExternalText,
    ExternalToolCall,
    ExternalToolPolicy,
    ExternalToolResult,
    ExternalTurnFinished,
    ExternalTurnRequest,
    HarnessCapabilityError,
    SessionHarnessBinding,
)
from kohaku.harness.claude_sdk import (
    KOHAKU_MCP_SERVER_NAME,
    KOHAKU_MCP_TOOL_PREFIX,
    ClaudeSDKBackend,
)
from kohaku.harness.direct import _collect_bridged_tools, _to_mcp_tool_result
from kohaku.harness.runner import normalize_tool_call


@dataclass
class Bridge:
    base_url: str = "http://127.0.0.1:58463"
    auth_token: str = "fake-bridge-token"
    closed: bool = False

    async def close(self):
        self.closed = True


class FakeSDKClient:
    def __init__(self, options, *, transport):
        self.options = options
        self.transport = transport
        self.connect_task = None
        self.query_tasks = []
        self.disconnect_task = None
        sdk.clients.append(self)

    async def connect(self):
        self.connect_task = asyncio.current_task()

    async def disconnect(self):
        self.disconnect_task = asyncio.current_task()

    async def query(self, prompt):
        self.query_tasks.append(asyncio.current_task())
        self.prompt = prompt

    async def receive_response(self):
        async for message in sdk.script(self.options):
            yield message


@pytest.fixture
def sdk_boundary(monkeypatch, tmp_path):
    sdk.clients = []
    sdk.script = None
    real_which = claude_sdk.shutil.which
    monkeypatch.setattr(claude_sdk, "import_module", lambda name: sdk)
    monkeypatch.setattr(claude_sdk, "managed_bwrap_available", lambda: True)
    monkeypatch.setattr(
        claude_sdk.shutil,
        "which",
        lambda name, *args, **kwargs: "/usr/bin/socat" if name == "socat" else real_which(name, *args, **kwargs),
    )
    monkeypatch.setattr(claude_sdk.sys, "platform", "linux")
    bridge = Bridge()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ambient-anthropic-key")
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-openai-key")
    monkeypatch.setenv("UPSTREAM_PROVIDER_KEY", "ambient-other-key")

    async def bridge_factory(runtime, source):
        return bridge

    return ClaudeSDKBackend(bridge_factory, state_dir=tmp_path / "state"), bridge


def request_for(tmp_path, policy=ExternalToolPolicy()):
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    return ExternalTurnRequest(
        session_key="test:claude", run_id="run",
        binding=SessionHarnessBinding("external", "claude_sdk", None, None, 1),
        workspace=workspace, prompt="Continue.", runtime=SimpleNamespace(model="test-model"),
        hook=None, writer=None, is_authorized=lambda: True, policy=policy,
    )


async def test_missing_sdk_fails_only_at_launch(tmp_path, monkeypatch):
    def missing(name):
        raise ModuleNotFoundError(name)
    monkeypatch.setattr(claude_sdk, "import_module", missing)

    async def should_not_start(*args):
        pytest.fail("The model bridge should not start without the SDK")

    backend = ClaudeSDKBackend(should_not_start, state_dir=tmp_path / "state")
    with pytest.raises(HarnessCapabilityError, match="Claude Agent SDK"):
        await backend.start(request_for(tmp_path), resume=None, fork_session=False)


async def test_connect_cancellation_survives_transport_cleanup_failure(
    tmp_path, monkeypatch, sdk_boundary,
):
    backend, bridge = sdk_boundary

    class CancellingClient(FakeSDKClient):
        async def connect(self):
            async def fail_cleanup():
                raise RuntimeError("transport cleanup failed")

            self.transport.close = fail_cleanup
            raise asyncio.CancelledError

    monkeypatch.setattr(sdk, "ClaudeSDKClient", CancellingClient)
    with pytest.raises(asyncio.CancelledError):
        await backend.start(request_for(tmp_path), resume=None, fork_session=False)
    assert bridge.closed


async def test_disconnect_failure_still_closes_transport_and_bridge(
    tmp_path, sdk_boundary,
):
    backend, bridge = sdk_boundary
    process = await backend.start(request_for(tmp_path), resume=None, fork_session=False)
    transport_closed = asyncio.Event()

    async def fail_disconnect():
        raise RuntimeError("SDK disconnect failed")

    async def track_transport_close():
        transport_closed.set()

    sdk.clients[0].disconnect = fail_disconnect
    process._transport.close = track_transport_close
    await process.close()
    assert transport_closed.is_set()
    assert bridge.closed


async def test_retained_process_uses_one_sdk_owner_and_current_turn_authority(
    tmp_path, sdk_boundary,
):
    backend, bridge = sdk_boundary
    request = request_for(tmp_path)
    denied_request = replace(request, run_id="next", is_authorized=lambda: False)
    process = await backend.start(request, resume=None, fork_session=False)
    client = sdk.clients[0]
    decisions = []
    runs = 0

    async def script(options):
        nonlocal runs
        runs += 1
        result = await options.can_use_tool(
            "Read", {"file_path": str(request.workspace / "file.txt")},
            SimpleNamespace(tool_use_id=f"read-{runs}"),
        )
        decisions.append(isinstance(result, sdk.PermissionResultAllow))
        yield sdk.ResultMessage(
            session_id=f"session-{runs}", is_error=False, terminal_reason=None, result=None,
        )

    async def approve(*args):
        pytest.fail("A read-only tool cannot require approval")

    sdk.script = script
    try:
        first = [event async for event in process.run(request, approve)]
        second = [event async for event in process.run(denied_request, approve)]
        assert first[0] == ExternalSessionStarted("session-1")
        assert second[0] == ExternalSessionStarted("session-2")
        assert decisions == [True, False]
    finally:
        await process.close()

    assert client.connect_task is client.disconnect_task
    assert client.query_tasks == [client.connect_task, client.connect_task]
    assert client.connect_task is not asyncio.current_task()
    assert bridge.closed


@pytest.mark.parametrize(
    ("fields", "exhausted", "error"),
    [
        (
            {"subtype": "error_max_turns", "is_error": True, "num_turns": 31},
            True, "Claude Code reached its turn budget after 31 turns (error_max_turns).",
        ),
        (
            {"subtype": "error_during_execution", "is_error": True, "errors": ["boom"]},
            False, "Claude Code reported a turn error (error_during_execution): boom.",
        ),
        ({"subtype": "success", "is_error": False}, False, None),
    ],
)
async def test_result_subtype_separates_budget_exhaustion_from_failure(
    tmp_path, sdk_boundary, fields, exhausted, error,
):
    backend, _ = sdk_boundary
    request = request_for(tmp_path)
    process = await backend.start(request, resume=None, fork_session=False)

    async def script(options):
        yield sdk.ResultMessage(session_id="s", terminal_reason=None, result=None, **fields)

    async def approve(*args):
        pytest.fail("No tool needs approval")

    sdk.script = script
    try:
        events = [event async for event in process.run(request, approve)]
    finally:
        await process.close()
    finished = events[-1]
    assert isinstance(finished, ExternalTurnFinished)
    assert (finished.exhausted, finished.error) == (exhausted, error)


@pytest.mark.parametrize("dependency", ["bwrap", "socat"])
async def test_linux_sandbox_refuses_to_start_without_dependencies(
    tmp_path, monkeypatch, sdk_boundary, dependency,
):
    backend, _ = sdk_boundary
    if dependency == "bwrap":
        monkeypatch.setattr(claude_sdk, "managed_bwrap_available", lambda: False)
    else:
        real_which = claude_sdk.shutil.which
        monkeypatch.setattr(
            claude_sdk.shutil,
            "which",
            lambda name, *args, **kwargs: None if name == "socat" else real_which(name, *args, **kwargs),
        )
    with pytest.raises(HarnessCapabilityError, match="bubblewrap and socat"):
        await backend.start(request_for(tmp_path), resume=None, fork_session=False)
    assert not sdk.clients


async def check_tool(options, name, arguments, call_id="tool-1"):
    [matcher] = options.hooks["PreToolUse"]
    [callback] = matcher.hooks
    result = await callback(
        {"tool_name": name, "tool_input": arguments, "tool_use_id": call_id}, call_id, {},
    )
    return result["hookSpecificOutput"]


async def test_narrow_scope_keeps_bash_sandboxed_and_denies_file_path_escapes(
    tmp_path, sdk_boundary,
):
    backend, bridge = sdk_boundary
    policy = ExternalToolPolicy(
        mode="sandbox",
        write_scope=(tmp_path / "workspace" / "src",),
        sandbox_allowed_domains=("github.com", "api.github.com"),
    )
    request = request_for(tmp_path, policy)
    src = request.workspace / "src"
    src.mkdir()
    private = tmp_path / ".ssh"
    private.mkdir()
    (src / "linked").symlink_to(private, target_is_directory=True)
    process = await backend.start(request, resume="prior-id", fork_session=True)

    async def script(options):
        assert options.resume == "prior-id" and options.fork_session
        assert options.setting_sources == []
        assert options.strict_mcp_config and options.include_partial_messages
        assert options.hooks["PreToolUse"][0].on_failure == "block"
        env = options.env
        assert env["ANTHROPIC_BASE_URL"] == bridge.base_url
        assert env["ANTHROPIC_API_KEY"] == env["ANTHROPIC_AUTH_TOKEN"] == bridge.auth_token
        assert env["ANTHROPIC_MODEL"] == env["ANTHROPIC_SMALL_FAST_MODEL"] == "test-model"
        assert env["DISABLE_TELEMETRY"] == env["DISABLE_ERROR_REPORTING"] == "1"
        assert env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
        assert not {"OPENAI_API_KEY", "UPSTREAM_PROVIDER_KEY"} & env.keys()
        sandbox = json.loads(options.settings)["sandbox"]
        assert sandbox["enabled"] and sandbox["autoAllowBashIfSandboxed"]
        assert not sandbox["allowUnsandboxedCommands"]
        assert sandbox["network"]["allowedDomains"] == ["github.com", "api.github.com"]

        async def decision(name, **arguments):
            return (await check_tool(options, name, arguments))["permissionDecision"]

        assert await decision("Read", file_path=str(tmp_path / "outside.txt")) == "deny"
        assert await decision("Read", file_path=str(private / "private.txt")) == "deny"
        assert await decision("Read", file_path="src/linked/private.txt") == "deny"
        assert await decision("Write", file_path="outside-scope.txt") == "deny"
        assert await decision("Edit", file_path="src/linked/private.txt") == "deny"
        assert await decision("NotebookEdit", notebook_path="outside.ipynb") == "deny"
        assert await decision("Read", file_path="outside-scope.txt") == "allow"
        assert await decision("Write", file_path="src/inside.txt") == "allow"
        assert await decision("Bash", command="pytest -q") == "allow"
        assert await decision("Bash", command="pytest -q", dangerouslyDisableSandbox=True) == "deny"
        yield sdk.ResultMessage(session_id="fork-id", is_error=False, terminal_reason=None, result=None)

    async def approve(*args):
        pytest.fail("Safe and prohibited tools do not require approval")

    sdk.script = script
    try:
        events = [event async for event in process.run(request, approve)]
        assert events[0] == ExternalSessionStarted("fork-id")
    finally:
        await process.close()
    assert bridge.closed


async def test_full_access_scoped_worker_disables_sandbox_allows_host_reads_and_keeps_scope_and_private_guards(
    tmp_path, sdk_boundary,
):
    backend, bridge = sdk_boundary
    policy = ExternalToolPolicy(mode="full_access", write_scope=(tmp_path / "workspace" / "src",))
    request = request_for(tmp_path, policy)
    src = request.workspace / "src"
    src.mkdir()
    private = tmp_path / ".ssh"
    private.mkdir()
    (src / "linked").symlink_to(private, target_is_directory=True)
    process = await backend.start(request, resume=None, fork_session=False)

    async def script(options):
        sandbox = json.loads(options.settings)["sandbox"]
        assert not sandbox["enabled"]

        async def decision(name, **arguments):
            return (await check_tool(options, name, arguments))["permissionDecision"]

        assert await decision("Read", file_path=str(tmp_path / "outside.txt")) == "allow"
        assert await decision("Read", file_path=str(private / "private.txt")) == "deny"
        assert await decision("Read", file_path="src/linked/private.txt") == "deny"
        assert await decision("Write", file_path="outside-scope.txt") == "deny"
        assert await decision("Edit", file_path="src/linked/private.txt") == "deny"
        assert await decision("NotebookEdit", notebook_path="outside.ipynb") == "deny"
        assert await decision("Write", file_path="src/inside.txt") == "allow"
        assert await decision("Bash", command="git ls-remote https://github.com/example/repo.git") == "allow"
        yield sdk.ResultMessage(session_id="full-id", is_error=False, terminal_reason=None, result=None)

    async def approve(*args):
        pytest.fail("Allowed and denied tools should not request approval")

    sdk.script = script
    try:
        events = [event async for event in process.run(request, approve)]
        assert events[0] == ExternalSessionStarted("full-id")
    finally:
        await process.close()
    assert bridge.closed


async def test_sandbox_escalation_and_live_saved_exclusion(tmp_path, sdk_boundary):
    backend, _ = sdk_boundary
    request = request_for(tmp_path)
    process = await backend.start(request, resume=None, fork_session=False)
    seen = []

    async def script(options):
        sandbox = json.loads(options.settings)["sandbox"]
        assert sandbox["enabled"] and sandbox["autoAllowBashIfSandboxed"]
        context = SimpleNamespace(tool_use_id="tool-1")
        risky = {"command": "git clean -fd"}
        exception = {"command": "pytest -q", "dangerouslyDisableSandbox": True}
        for arguments in (risky, exception):
            result = await check_tool(options, "Bash", arguments)
            assert result["permissionDecision"] == "ask"
            reply = await options.can_use_tool("Bash", arguments, context)
            assert isinstance(reply, sdk.PermissionResultDeny if arguments is risky else sdk.PermissionResultAllow)
        saved = await check_tool(options, "Bash", exception)
        assert saved["permissionDecision"] == "allow"
        yield sdk.ResultMessage(session_id="id", is_error=False, terminal_reason=None, result=None)

    async def approve(call, reason, save):
        seen.append((call, reason, save))
        return "approve_and_save" if save else "deny"

    sdk.script = script
    try:
        events = [event async for event in process.run(request, approve)]
        assert events[0] == ExternalSessionStarted("id")
        assert [entry[-1] for entry in seen] == [False, True]
    finally:
        await process.close()


async def test_read_only_role_has_no_shell_or_edit_tools(tmp_path, sdk_boundary):
    backend, _ = sdk_boundary
    request = request_for(tmp_path, ExternalToolPolicy(write_scope=()))
    process = await backend.start(request, resume=None, fork_session=False)

    async def script(options):
        assert set(options.tools) == {"Read", "Glob", "Grep"}
        assert (await check_tool(options, "Write", {"file_path": "test.txt"}))["permissionDecision"] == "deny"
        assert (await check_tool(options, "Bash", {"command": "pytest"}))["permissionDecision"] == "deny"
        yield sdk.ResultMessage(session_id="read-only", is_error=False, terminal_reason=None, result=None)

    async def approve(*args):
        pytest.fail("A prohibited tool cannot be approved")

    sdk.script = script
    try:
        assert [event async for event in process.run(request, approve)][0] == ExternalSessionStarted("read-only")
    finally:
        await process.close()


async def test_partial_and_complete_messages_report_only_observed_text_and_file_changes(
    tmp_path, sdk_boundary,
):
    backend, _ = sdk_boundary
    request = request_for(tmp_path)
    process = await backend.start(request, resume=None, fork_session=False)
    file = request.workspace / "scratch.txt"

    async def script(options):
        yield sdk.SystemMessage(subtype="init", data={"session_id": "observed"})
        for kind, chunks, complete in (
            ("thinking", ["thinking"], sdk.ThinkingBlock(thinking="thinking")),
            ("text", ["Do", "ne"], sdk.TextBlock(text="Done")),
        ):
            yield sdk.StreamEvent(event={"type": "content_block_start", "index": 0, "content_block": {"type": kind}})
            for chunk in chunks:
                yield sdk.StreamEvent(event={"type": "content_block_delta", "index": 0, "delta": {kind: chunk}})
            yield sdk.AssistantMessage(content=[complete])
            yield sdk.StreamEvent(event={"type": "content_block_stop", "index": 0})

        for call_id in ("change", "unchanged"):
            arguments = {"file_path": str(file), "content": "scratch"}
            yield sdk.AssistantMessage(content=[sdk.ToolUseBlock(id=call_id, name="Write", input=arguments)])
            assert (await check_tool(options, "Write", arguments, call_id))["permissionDecision"] == "allow"
            file.write_text("scratch")
            [post] = options.hooks["PostToolUse"][0].hooks
            await post({"tool_use_id": call_id}, call_id, {})
            yield sdk.UserMessage(content=[sdk.ToolResultBlock(tool_use_id=call_id, content="ok")])
        yield sdk.ResultMessage(session_id="observed", is_error=False, terminal_reason=None, result=None)

    async def approve(*args):
        pytest.fail("Scoped file writes need no approval")

    sdk.script = script
    try:
        events = [event async for event in process.run(request, approve)]
        assert [event for event in events if isinstance(event, ExternalSessionStarted)] == [ExternalSessionStarted("observed")]
        assert [event.text for event in events if isinstance(event, ExternalText)] == ["Do", "ne"]
        assert [event.text for event in events if isinstance(event, ExternalReasoning)] == ["thinking", None]
        changed, unchanged = [event for event in events if isinstance(event, ExternalToolResult)]
        assert changed.file_edit["path"] == "scratch.txt"
        assert changed.file_edit["added"] == 1
        assert unchanged.file_edit is None
    finally:
        await process.close()


async def test_mid_turn_steer_completes_on_single_result_message(tmp_path, sdk_boundary):
    backend, _ = sdk_boundary
    request = request_for(tmp_path)
    process = await backend.start(request, resume=None, fork_session=False)
    client = sdk.clients[0]
    steered = asyncio.Event()
    prompts: list[str] = []

    orig_query = client.query

    async def record_query(prompt):
        prompts.append(prompt)
        await orig_query(prompt)

    client.query = record_query

    async def script(options):
        yield sdk.SystemMessage(subtype="init", data={"session_id": "steer-session"})
        await steered.wait()
        yield sdk.AssistantMessage(content=[sdk.TextBlock(text="Used browser.")])
        yield sdk.ResultMessage(
            session_id="steer-session", is_error=False, terminal_reason=None, result="Used browser.",
        )

    async def approve(*args):
        pytest.fail("No approval expected")

    sdk.script = script
    try:
        collected = []
        async for event in process.run(request, approve):
            collected.append(event)
            if isinstance(event, ExternalSessionStarted):
                assert await process.send_steer("we have the browser opening tiktok") is True
                steered.set()
        assert prompts == ["Continue.", "we have the browser opening tiktok"]
        assert any(isinstance(e, ExternalTurnFinished) and e.error is None for e in collected)
        assert await process.send_steer("too late") is False
    finally:
        await process.close()


async def test_bridged_kohaku_tools_exposed_via_sdk_mcp_and_enforced_by_policy(
    tmp_path, sdk_boundary, monkeypatch,
):
    backend, _ = sdk_boundary
    executed: list[tuple[str, dict[str, object]]] = []
    authorized = True

    async def execute_bridged(name: str, arguments: dict[str, object]) -> dict[str, object]:
        executed.append((name, arguments))
        return {"content": [{"type": "text", "text": f"ok:{name}"}], "is_error": False}

    bridged = (
        ExternalBridgedTool(
            name="agent_browser",
            description="Control the user's browser.",
            parameters={"type": "object", "properties": {"action": {"type": "string"}}},
        ),
    )
    request = replace(
        request_for(tmp_path),
        is_authorized=lambda: authorized,
        bridged_tools=bridged,
        execute_bridged_tool=execute_bridged,
    )

    monkeypatch.setattr(sdk, "SdkMcpTool", lambda **kwargs: SimpleNamespace(**kwargs), raising=False)
    monkeypatch.setattr(
        sdk,
        "create_sdk_mcp_server",
        lambda name, tools=None: {"type": "sdk", "name": name, "tools": list(tools or [])},
        raising=False,
    )

    process = await backend.start(request, resume=None, fork_session=False)
    mcp_tool_name = f"{KOHAKU_MCP_TOOL_PREFIX}agent_browser"

    async def script(options):
        assert KOHAKU_MCP_SERVER_NAME in options.mcp_servers
        assert "agent_browser" in options.system_prompt["append"]
        pre = await check_tool(options, mcp_tool_name, {"action": "snapshot"}, "call-mcp")
        assert pre["permissionDecision"] == "allow"
        [tool_def] = options.mcp_servers[KOHAKU_MCP_SERVER_NAME]["tools"]
        res = await tool_def.handler({"action": "snapshot"})
        assert res == {"content": [{"type": "text", "text": "ok:agent_browser"}], "is_error": False}
        nonlocal authorized
        authorized = False
        denied_res = await tool_def.handler({"action": "snapshot"})
        assert denied_res["is_error"] is True
        yield sdk.ResultMessage(session_id="mcp-session", is_error=False, terminal_reason=None, result="done")

    async def approve(*args):
        pytest.fail("Bridged Kohaku tools should not trigger shell approval")

    sdk.script = script
    try:
        events = [event async for event in process.run(request, approve)]
        assert executed == [("agent_browser", {"action": "snapshot"})]
        assert any(isinstance(e, ExternalTurnFinished) for e in events)
    finally:
        await process.close()

    # Read-only Home turns (allow_bridged_tools=True) keep bridged Kohaku tools.
    readonly_home_req = replace(
        request,
        is_authorized=lambda: True,
        policy=ExternalToolPolicy(write_scope=(), allow_bridged_tools=True),
    )
    ro_home_process = await backend.start(readonly_home_req, resume=None, fork_session=False)
    try:
        ro_home_options = sdk.clients[-1].options
        assert KOHAKU_MCP_SERVER_NAME in ro_home_options.mcp_servers
        assert "Write" not in ro_home_options.tools
        assert "Bash" not in ro_home_options.tools
    finally:
        await ro_home_process.close()

    # Scoped roles with allow_bridged_tools=False must not receive bridged Kohaku tools.
    readonly_req = replace(
        request,
        is_authorized=lambda: True,
        policy=ExternalToolPolicy(write_scope=(), allow_bridged_tools=False),
    )
    ro_process = await backend.start(readonly_req, resume=None, fork_session=False)
    try:
        ro_options = sdk.clients[-1].options
        assert getattr(ro_options, "mcp_servers", None) is None
        assert "append" not in ro_options.system_prompt
    finally:
        await ro_process.close()


def test_normalize_tool_call_and_mcp_result_conversion():
    from kohaku.agent.tools.base import ToolResult
    from kohaku.agent.tools.registry import ToolRegistry
    from kohaku.agent.turn import ToolOutcome

    normalized = normalize_tool_call(
        ExternalToolCall("c1", f"{KOHAKU_MCP_TOOL_PREFIX}agent_browser", {"action": "snapshot"})
    )
    assert normalized.name == "agent_browser"

    # Multimodal image_url data URI converts to MCP image block
    mcp_res = _to_mcp_tool_result(ToolOutcome(
        content=[
            {"type": "text", "text": "Captured"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ],
        stop_reason=None,
    ))
    assert mcp_res == {
        "content": [
            {"type": "text", "text": "Captured"},
            {"type": "image", "data": "AAAA", "mimeType": "image/png"},
        ],
        "is_error": False,
    }

    err_res = _to_mcp_tool_result(ToolOutcome(
        content=ToolResult.error("boom"),
        stop_reason="tool_error",
    ))
    assert err_res == {"content": [{"type": "text", "text": "boom"}], "is_error": True}

    # Native overlap tools are filtered out while general Kohaku tools are bridged.
    class _DummyTool:
        def __init__(self, name: str):
            self.name = name
            self.description = f"desc:{name}"
            self.parameters = {"type": "object", "properties": {}}

    reg = ToolRegistry()
    reg._tools["read_file"] = _DummyTool("read_file")  # type: ignore[assignment]
    reg._tools["exec"] = _DummyTool("exec")  # type: ignore[assignment]
    reg._tools["agent_browser"] = _DummyTool("agent_browser")  # type: ignore[assignment]
    reg._tools["web_search"] = _DummyTool("web_search")  # type: ignore[assignment]
    bridged = _collect_bridged_tools(reg, disabled_tools=frozenset({"web_search"}))
    assert [t.name for t in bridged] == ["agent_browser"]


sdk = ModuleType("claude_agent_sdk")
for name in (
    "ClaudeAgentOptions", "HookMatcher", "AssistantMessage", "SystemMessage", "StreamEvent",
    "TextBlock", "ThinkingBlock", "ToolUseBlock", "ToolResultBlock", "UserMessage",
    "ResultMessage", "PermissionResultAllow", "PermissionResultDeny",
):
    setattr(sdk, name, type(name, (SimpleNamespace,), {}))
sdk.ClaudeSDKClient = FakeSDKClient
