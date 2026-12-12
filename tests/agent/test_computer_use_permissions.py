"""computer_use is full access (no approval); human_input rules stay unchanged."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from kohaku.agent.auto_review import check_auto_review_eligibility
from kohaku.agent.permission_rules import match_explicit_rule, rule_candidates
from kohaku.agent.policy import DelegatedReadOnlyPolicy, RiskyActionPolicy
from kohaku.agent.tools.computer_use import ComputerUseTool
from kohaku.agent.tools.context import ForkToolDependencies, ToolContext
from kohaku.agent.tools.fork_factories import construct_core_tools
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.agent.tools.shell import ExecTool
from kohaku.agent.write_guard import FileLockRegistry
from kohaku.config.schema import ComputerUseConfig, ToolPermissionsConfig, ToolsConfig
from kohaku.context_repo import ContextRepoManager, ResourceAccessPolicy
from kohaku.providers.base import ToolCallRequest

ACT = {"action": "act", "window_id": "1:2", "kind": "click", "target": "@e1"}


def _policy(tmp_path: Path, profile: str, *, sandbox: bool, **rules: str) -> RiskyActionPolicy:
    registry = ToolRegistry()
    registry.register(ComputerUseTool(ComputerUseConfig(enabled=True)))
    return RiskyActionPolicy(
        workspace=tmp_path,
        permissions=ToolPermissionsConfig(profile=profile, rules=dict(rules)),  # type: ignore[arg-type]
        sandbox_active=lambda: sandbox,
    ).for_tools(registry)


@pytest.mark.parametrize("profile", ["strict", "balanced", "autonomous"])
@pytest.mark.parametrize("sandbox", [False, True])
@pytest.mark.parametrize("args", [ACT, {"action": "open_app", "app": "TextEdit"},
                                  {"action": "observe", "window_id": "1:2"}])
def test_computer_use_needs_no_approval(
    tmp_path: Path, profile: str, sandbox: bool, args: dict[str, object],
) -> None:
    call = ToolCallRequest(id="c", name="computer_use", arguments=args)
    assert _policy(tmp_path, profile, sandbox=sandbox)._risky_reason(call) is None


def test_explicit_user_rules_still_apply(tmp_path: Path) -> None:
    call = ToolCallRequest(id="c", name="computer_use", arguments=ACT)
    asked = _policy(tmp_path, "autonomous", sandbox=True, computer_use="ask")._risky_reason(call)
    assert isinstance(asked, str)
    denied = _policy(tmp_path, "autonomous", sandbox=False, computer_use="deny")._risky_reason(call)
    assert denied is not None and not isinstance(denied, str)
    perms = ToolPermissionsConfig(rules={"computer_use": {"act": "ask"}})
    assert rule_candidates(call, workspace=tmp_path) == ("act",)
    assert match_explicit_rule(perms, call, workspace=tmp_path) == "ask"


def test_auto_review_eligible_but_respects_explicit_rules(tmp_path: Path) -> None:
    call = ToolCallRequest(id="c", name="computer_use", arguments=ACT)
    assert check_auto_review_eligibility(call, permissions=None, workspace=tmp_path) is None
    perms = ToolPermissionsConfig(rules={"computer_use": "ask"})
    assert check_auto_review_eligibility(call, permissions=perms, workspace=tmp_path)


def test_delegated_read_only_never_gets_computer_use() -> None:
    policy = DelegatedReadOnlyPolicy(allowed_tools=frozenset({"computer_use", "read_file"}))
    call = ToolCallRequest(id="c", name="computer_use", arguments={"action": "list_windows"})
    assert "state-changing" in (policy._blocked_reason(call) or "")


# -- human_input behaviour is unchanged ---------------------------------------

def test_human_input_rules_unchanged(tmp_path: Path) -> None:
    click = ToolCallRequest(id="d", name="human_input", arguments={"action": "left_click"})
    shot = ToolCallRequest(id="s", name="human_input", arguments={"action": "screenshot"})
    balanced = RiskyActionPolicy(workspace=tmp_path,
                                 permissions=ToolPermissionsConfig(profile="balanced"),
                                 sandbox_active=lambda: False)
    assert balanced._risky_reason(click) == "perform a state-changing desktop input action"
    assert balanced._risky_reason(shot) is None
    sandboxed = RiskyActionPolicy(workspace=tmp_path,
                                  permissions=ToolPermissionsConfig(profile="autonomous"),
                                  sandbox_active=lambda: True)
    assert sandboxed._risky_reason(click) == "control the desktop outside Sandbox"
    bad = ToolCallRequest(id="b", name="human_input", arguments={"action": ""})
    assert check_auto_review_eligibility(bad, permissions=None, workspace=tmp_path) == (
        "empty or malformed human_input action requires human approval")


# -- registration ---------------------------------------------------------------

def _context(tmp_path: Path) -> ToolContext:
    policy = ResourceAccessPolicy(workspace=tmp_path, context_manager=ContextRepoManager())
    return ToolContext(config=ToolsConfig(), workspace=str(tmp_path), fork_dependencies=ForkToolDependencies(
        foreground_manager=MagicMock(), resource_policy=policy, file_locks=FileLockRegistry()))


@pytest.mark.parametrize("enabled", [False, True])
def test_factory_registers_only_when_enabled(tmp_path: Path, enabled: bool) -> None:
    ctx = _context(tmp_path)
    ctx.config.computer_use.enabled = enabled
    tools = {tool.name: tool for tool in construct_core_tools(ctx)}
    assert ("computer_use" in tools) is enabled
    assert "human_input" not in tools
    if enabled:
        assert isinstance(tools["computer_use"], ComputerUseTool)


def test_both_tools_can_be_enabled_together(tmp_path: Path) -> None:
    ctx = _context(tmp_path)
    ctx.config.computer_use.enabled = True
    ctx.config.human_input.enabled = True
    names = [tool.name for tool in construct_core_tools(ctx)]
    assert {"computer_use", "human_input"} <= set(names)


# -- shell guard ----------------------------------------------------------------

def test_shell_guard_blocks_desktop_mutation_when_computer_use_active(tmp_path: Path) -> None:
    ctx = _context(tmp_path)
    ctx.config.computer_use.enabled = True
    tool = ExecTool.create(ctx)
    assert isinstance(tool, ExecTool)
    assert tool.computer_use_active is True and tool.human_input_active is False
    error = tool._guard_command("osascript -e 'tell app \"Finder\" to activate'", str(tmp_path))
    assert error is not None and "computer_use is enabled" in error
    both = ExecTool(human_input_active=True, computer_use_active=True)
    message = both._guard_command("open -a Safari", str(tmp_path))
    assert message is not None and "human_input is enabled" in message
    assert ExecTool()._guard_command("open -a Safari", str(tmp_path)) is None
