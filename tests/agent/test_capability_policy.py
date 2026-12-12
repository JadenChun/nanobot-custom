from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from kohaku.agent.capabilities import role_capabilities
from kohaku.agent.delegation import ForegroundAgentManager
from kohaku.agent.policy import DelegatedReadOnlyPolicy, RiskyActionPolicy
from kohaku.agent.tools.agent_browser import AgentBrowserTool
from kohaku.agent.tools.agent_device import AgentDeviceTool
from kohaku.agent.tools.filesystem import SearchFilesTool
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.agent.tools.social_crawl import SocialCrawlTool
from kohaku.agent.turn import RunStatus, ToolOutcome, TurnRequest
from kohaku.context_repo import ResourceAccessPolicy
from kohaku.providers.base import GenerationSettings, LLMResponse, ToolCallRequest
from kohaku.utils.llm_runtime import LLMRuntime


def _provider() -> MagicMock:
    provider = MagicMock()
    provider.get_default_model.return_value = "test-model"
    provider.generation = GenerationSettings()
    provider.chat_with_retry = AsyncMock()
    return provider


def test_role_tool_profiles_are_exact_and_read_only_roles_have_no_shell(tmp_path) -> None:
    from kohaku.agent.tools.shell import ExecToolConfig

    manager = ForegroundAgentManager(provider=_provider(), workspace=tmp_path)

    assert set(manager._tools_for_role("planner").tool_names) == {
        "read_file",
        "list_dir",
        "search_files",
        "web_search",
        "web_fetch",
    }
    assert set(manager._tools_for_role("reviewer").tool_names) == {
        "read_file",
        "list_dir",
        "search_files",
        "web_search",
        "web_fetch",
        "agent_browser",
    }
    assert set(manager._tools_for_role("explorer").tool_names) == {
        "read_file",
        "list_dir",
        "search_files",
        "web_search",
        "web_fetch",
        "agent_browser",
        "agent_device",
    }
    assert set(manager._tools_for_role("crawler").tool_names) == {"social_crawl"}
    assert set(manager._worker_tools("worker", manager._normalize_scopes(tmp_path, ["src/"])).tool_names) == {
        "read_file",
        "list_dir",
        "write_file",
        "edit_file",
        "exec",
        "explore",
    }
    no_exec_manager = ForegroundAgentManager(
        provider=_provider(),
        workspace=tmp_path,
        exec_config=ExecToolConfig(enable=False),
    )
    assert set(
        no_exec_manager._worker_tools("worker", no_exec_manager._normalize_scopes(tmp_path, ["src/"])).tool_names
    ) == {
        "read_file",
        "list_dir",
        "write_file",
        "edit_file",
        "explore",
    }
    assert all("exec" not in manager._tools_for_role(role).tool_names for role in (
        "planner", "reviewer", "explorer", "crawler"
    ))


def test_child_role_tools_stay_narrowed_except_role_owned_tools(tmp_path) -> None:
    manager = ForegroundAgentManager(provider=_provider(), workspace=tmp_path)

    assert role_capabilities("crawler").owned_tools == frozenset({"social_crawl"})
    assert all(
        not role_capabilities(role).owned_tools
        for role in ("planner", "reviewer", "explorer", "worker")
    )

    planner_tools = manager._tools_for_role("planner")
    read_file = planner_tools.get("read_file")
    assert read_file is not None
    parent = ToolRegistry()
    parent.register(read_file)
    scoped, _borrowed = manager._scope_child_tools(
        parent.capture_request_tools(),
        planner_tools,
        allowed_names={"read_file", "web_search"},
        owned_names=role_capabilities("planner").owned_tools,
        read_only_mcp_names=(),
    )
    assert set(scoped.tool_names) == {"read_file"}

    crawler_tools = manager._tools_for_role("crawler")
    scoped, _borrowed = manager._scope_child_tools(
        ToolRegistry().capture_request_tools(),
        crawler_tools,
        allowed_names={"social_crawl"},
        owned_names=role_capabilities("crawler").owned_tools,
        read_only_mcp_names=(),
    )
    assert set(scoped.tool_names) == {"social_crawl"}


@pytest.mark.asyncio
async def test_delegated_read_only_policy_fails_closed_and_is_not_elevatable() -> None:
    policy = DelegatedReadOnlyPolicy(
        allowed_tools={"read_file", "agent_browser", "agent_device", "social_crawl"},
        approval_granted=True,
    )

    safe = await policy.evaluate(
        messages=[],
        tool_calls=[ToolCallRequest(
            id="safe",
            name="agent_browser",
            arguments={"args": ["snapshot"]},
        )],
    )
    unsafe = await policy.evaluate(
        messages=[],
        tool_calls=[ToolCallRequest(
            id="unsafe",
            name="agent_browser",
            arguments={"args": ["click", "@e1"]},
        )],
    )
    mixed = await policy.evaluate(
        messages=[],
        tool_calls=[
            ToolCallRequest(id="read", name="read_file", arguments={"path": "README.md"}),
            ToolCallRequest(id="unknown", name="future_tool", arguments={}),
        ],
    )

    assert safe.action == "allow"
    assert unsafe.action == "respond"
    assert unsafe.stop_reason == RunStatus.POLICY_BLOCKED.value
    assert unsafe.requires_approval is False
    assert unsafe.metadata["requires_approval"] is False
    assert "approval" not in (unsafe.response or "").lower()
    assert mixed.stop_reason == RunStatus.POLICY_BLOCKED.value
    assert mixed.requires_approval is False

    forged_writer = await policy.evaluate(
        messages=[],
        tool_calls=[ToolCallRequest(
            id="writer",
            name="write_file",
            arguments={"path": "out.txt", "content": "x"},
        )],
    )
    assert forged_writer.stop_reason == RunStatus.POLICY_BLOCKED.value


@pytest.mark.asyncio
async def test_delegated_browser_device_screenshot_and_cwd_overrides_are_blocked() -> None:
    policy = DelegatedReadOnlyPolicy(
        allowed_tools={"agent_browser", "agent_device"},
        role="explorer",
    )

    browser_screenshot = await policy.evaluate(
        messages=[],
        tool_calls=[ToolCallRequest(
            id="browser-shot",
            name="agent_browser",
            arguments={"args": ["screenshot", "/tmp/page.png"]},
        )],
    )
    browser_cwd = await policy.evaluate(
        messages=[],
        tool_calls=[ToolCallRequest(
            id="browser-cwd",
            name="agent_browser",
            arguments={"args": ["snapshot"], "working_dir": "/tmp/out"},
        )],
    )
    device_screenshot = await policy.evaluate(
        messages=[],
        tool_calls=[ToolCallRequest(
            id="device-shot",
            name="agent_device",
            arguments={"args": ["screenshot", "screen.png"]},
        )],
    )
    device_cwd = await policy.evaluate(
        messages=[],
        tool_calls=[ToolCallRequest(
            id="device-cwd",
            name="agent_device",
            arguments={"args": ["snapshot"], "working_dir": "/tmp/out"},
        )],
    )

    for decision in (browser_screenshot, browser_cwd, device_screenshot, device_cwd):
        assert decision.stop_reason == RunStatus.POLICY_BLOCKED.value
        assert decision.requires_approval is False


@pytest.mark.asyncio
async def test_main_policy_requires_approval_for_browser_device_screenshots() -> None:
    policy = RiskyActionPolicy(workspace=Path("."))
    cases = [
        ("agent_browser", ["screenshot", "/tmp/screen.png"]),
        ("agent_browser", ["open", "https://example.com", "--output-path", "screen.png"]),
        ("agent_device", ["screenshot", "screen.png"]),
        ("agent_device", ["open", "https://example.com", "--output-path", "screen.png"]),
    ]
    for name, args in cases:
        decision = await policy.evaluate(
            messages=[],
            tool_calls=[ToolCallRequest(
                id=f"{name}-shot",
                name=name,
                arguments={"args": args},
            )],
        )
        assert decision.stop_reason == RunStatus.APPROVAL_REQUIRED.value


@pytest.mark.asyncio
async def test_approval_effect_binding_requires_new_decision_for_different_effect(tmp_path) -> None:
    policy = RiskyActionPolicy(workspace=tmp_path)
    first = ToolCallRequest(id="first", name="exec", arguments={"command": "rm -rf old"})

    decision = await policy.evaluate(messages=[], tool_calls=[first])
    assert decision.stop_reason == "approval_required"
    assert decision.metadata["effect_id"]
    assert decision.metadata["approval_id"]

    from kohaku.agent.turn import ApprovalDecision, TurnContext
    from kohaku.agent.turn_admission import ApprovalAdmission

    admission = ApprovalAdmission()
    pending = await admission.store(
        session_key="cli:approval", channel="cli", chat_id="approval", summary="delete old",
        effect_id=decision.metadata["effect_id"], run_id="blocked",
    )
    context = TurnContext(run_id="resume", session_key="cli:approval")
    snapshot = await admission.snapshot_decision("cli:approval", ApprovalDecision(
        approval_id=pending.approval_id, decision="approve"))
    assert await admission.consume(snapshot, context=context) == "affirmative"
    approved = RiskyActionPolicy(workspace=tmp_path, effect_authority=context.policy.effect_authority)
    same = await approved.evaluate(messages=[], tool_calls=[first])
    assert same.action == "allow"

    second = ToolCallRequest(id="second", name="exec", arguments={"command": "rm -rf other"})
    different = await approved.evaluate(messages=[], tool_calls=[second])
    assert different.stop_reason == "approval_required"
    assert different.metadata["approval_id"] != decision.metadata["approval_id"]


@pytest.mark.asyncio
async def test_delegated_unsafe_browser_call_is_blocked_before_tool_execution() -> None:
    provider = _provider()
    provider.chat_with_retry.return_value = LLMResponse(
        content="I will click it.",
        tool_calls=[ToolCallRequest(
            id="click",
            name="agent_browser",
            arguments={"args": ["click", "@e1"]},
        )],
        usage=None,
    )
    tool = MagicMock(spec=AgentBrowserTool)
    tool.name = "agent_browser"
    tool.supports_parallel_calls = False
    tool.to_schema.return_value = {
        "type": "function",
        "function": {
            "name": "agent_browser",
            "description": "test browser",
            "parameters": {"type": "object", "properties": {}},
        },
    }
    tool.execute = AsyncMock(return_value="executed")
    from kohaku.agent.runner import AgentRunner, AgentRunSpec
    from kohaku.agent.tools.registry import ToolRegistry

    registry = ToolRegistry()
    registry.register(tool)
    result = await AgentRunner().run(AgentRunSpec(
        initial_messages=[],
        tools=registry,
        runtime=LLMRuntime.capture(provider, "test-model", context_window_tokens=128_000),
        max_iterations=2,
        max_tool_result_chars=16_000,
        tool_policy=DelegatedReadOnlyPolicy(
            allowed_tools={"agent_browser"},
            approval_granted=True,
        ),
    ))

    assert result.stop_reason == RunStatus.POLICY_BLOCKED.value
    tool.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_nested_read_only_stop_reaches_outer_turn_without_approval_or_extra_call(
    tmp_path,
) -> None:
    from kohaku.agent.loop import AgentLoop
    from kohaku.bus.queue import MessageBus

    provider = _provider()
    provider.chat_with_retry.return_value = LLMResponse(
        content="I will inspect this first.",
        tool_calls=[ToolCallRequest(
            id="plan-1",
            name="plan_task",
            arguments={"objective": "Inspect the repository"},
        )],
        usage=None,
    )
    with patch("kohaku.migration_guard.require_runtime_ready"):
        loop = AgentLoop(bus=MessageBus(), provider=provider, workspace=tmp_path)
    loop._fork_dependencies.foreground_manager.run_plan = AsyncMock(return_value=ToolOutcome(
        content="Blocked by delegated capability policy.",
        stop_reason=RunStatus.POLICY_BLOCKED.value,
        policy_metadata={"action_class": "state_changing", "requires_approval": False},
    ))

    result = await loop.execute_turn(TurnRequest(content="Inspect the repository"))

    assert provider.chat_with_retry.await_count == 1
    assert result.status is RunStatus.POLICY_BLOCKED
    assert result.stop_reason == RunStatus.POLICY_BLOCKED.value
    assert result.policy_metadata["requires_approval"] is False
    snapshot = await loop.approval_admission.snapshot("cli:direct", "Inspect the repository")
    assert snapshot.pending is None
    assert "approval" not in str(result.content).lower()


def test_main_policy_requires_run_wide_approval_for_device_mutations(tmp_path) -> None:
    policy = RiskyActionPolicy(workspace=tmp_path)
    safe = policy._risky_reason(ToolCallRequest(
        id="safe",
        name="agent_device",
        arguments={"args": ["snapshot"]},
    ))
    unsafe = policy._risky_reason(ToolCallRequest(
        id="unsafe",
        name="agent_device",
        arguments={"args": ["press", "@e1"]},
    ))

    assert safe is None
    assert unsafe is not None


def test_browser_device_are_sequential_and_crawler_schema_has_no_click() -> None:
    assert AgentBrowserTool().supports_parallel_calls is False
    assert AgentDeviceTool().supports_parallel_calls is False
    enum = SocialCrawlTool.parameters["properties"]["action"]["enum"]
    assert "click" not in enum
    assert "expand" not in enum
    assert {"follow_link", "paginate"} <= set(enum)


@pytest.mark.asyncio
async def test_social_crawl_defense_in_depth_blocks_click_without_backend_request(monkeypatch) -> None:
    request = AsyncMock()
    monkeypatch.setattr(
        "kohaku.agent.tools.social_crawl.SocialCrawlClient.request_async",
        request,
    )

    result = await SocialCrawlTool().execute(
        "click",
        selector="button.like",
    )

    assert "blocked" in result.lower()
    request.assert_not_awaited()


@pytest.mark.asyncio
async def test_read_only_browser_and_device_guards_do_not_start_processes(monkeypatch) -> None:
    browser_process = AsyncMock()
    device_process = AsyncMock()
    monkeypatch.setattr("kohaku.agent.tools.agent_browser.run_owned_process", browser_process)
    monkeypatch.setattr("kohaku.agent.tools.agent_device.run_owned_process", device_process)

    browser_result = await AgentBrowserTool(read_only=True).execute(args=["click", "@e1"])
    device_result = await AgentDeviceTool(read_only=True).execute(args=["press", "@e1"])

    assert isinstance(browser_result, ToolOutcome)
    assert isinstance(device_result, ToolOutcome)
    assert browser_result.stop_reason == RunStatus.POLICY_BLOCKED.value
    assert device_result.stop_reason == RunStatus.POLICY_BLOCKED.value
    browser_process.assert_not_awaited()
    device_process.assert_not_awaited()


@pytest.mark.asyncio
async def test_structured_search_honors_workspace_ignore_protected_binary_and_limits(tmp_path) -> None:
    (tmp_path / "visible.txt").write_text("needle visible\nother", encoding="utf-8")
    (tmp_path / "also-visible.txt").write_text("needle second", encoding="utf-8")
    ignored = tmp_path / "node_modules" / "ignored.txt"
    ignored.parent.mkdir()
    ignored.write_text("needle ignored", encoding="utf-8")
    (tmp_path / ".env").write_text("needle secret", encoding="utf-8")
    (tmp_path / "binary.dat").write_bytes(b"needle\x00binary")
    policy = ResourceAccessPolicy(workspace=tmp_path, restrict_to_workspace=True)
    tool = SearchFilesTool(
        workspace=tmp_path,
        allowed_dir=tmp_path,
        resource_policy=policy,
    )

    result = await tool.execute(query="needle", path=".", max_results=1)
    traversal = await tool.execute(query="needle", path="../")

    assert "visible.txt" in result
    assert "node_modules" not in result
    assert ".env" not in result
    assert "binary.dat" not in result
    assert "showing first 1" in result.lower() or "truncated" in result.lower()
    assert isinstance(traversal, ToolOutcome)
    assert traversal.stop_reason == "folder_access_required"
    need = traversal.policy_metadata["folder_access"]
    assert need["reason"] == "folder_not_granted"
    assert need["operation"] == "read"
    assert need["target"]["kind"] == "directory"
    assert need["target"]["path"] == str(tmp_path.parent)
    assert traversal.content == (
        "Folder access is needed to continue this task. "
        "Choose a folder or use an allowed project."
    )
    assert (tmp_path / "visible.txt").read_text(encoding="utf-8") == "needle visible\nother"
