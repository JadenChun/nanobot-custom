"""human_input is the renamed desktop_use: old config keys, rules and calls stay safe."""

from __future__ import annotations

from pathlib import Path

import pytest

from kohaku.agent.permission_rules import match_explicit_rule
from kohaku.agent.skills import SkillsLoader
from kohaku.agent.tools.human_input import HumanInputTool
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.config.schema import Config, ToolPermissionsConfig, ToolsConfig
from kohaku.providers.base import ToolCallRequest


@pytest.mark.parametrize("key", ["humanInput", "human_input", "desktopUse", "desktop_use"])
def test_config_reads_current_and_legacy_keys(key: str) -> None:
    tools = ToolsConfig.model_validate({key: {"enabled": True, "humanizeTyping": False}})
    assert tools.human_input.enabled is True
    assert tools.human_input.humanize_typing is False


def test_current_key_wins_over_legacy_key() -> None:
    tools = ToolsConfig.model_validate(
        {"humanInput": {"enabled": True}, "desktopUse": {"enabled": False}},
    )
    assert tools.human_input.enabled is True


def test_config_is_written_back_under_the_new_key() -> None:
    config = Config.model_validate({"tools": {"desktopUse": {"enabled": True}}})
    dumped = config.model_dump(mode="json", by_alias=True)["tools"]
    assert dumped["humanInput"]["enabled"] is True
    assert "desktopUse" not in dumped and "desktop_use" not in dumped


def test_human_input_is_off_by_default_and_has_no_desktop_use_attribute() -> None:
    tools = ToolsConfig()
    assert tools.human_input.enabled is False
    assert not hasattr(tools, "desktop_use")


def test_old_desktop_use_permission_rules_still_apply(tmp_path: Path) -> None:
    permissions = ToolPermissionsConfig(rules={"desktop_use": {"left_click": "deny"}})
    click = ToolCallRequest(id="c", name="human_input", arguments={"action": "left_click"})
    shot = ToolCallRequest(id="s", name="human_input", arguments={"action": "screenshot"})
    assert match_explicit_rule(permissions, click, workspace=tmp_path) == "deny"
    assert match_explicit_rule(permissions, shot, workspace=tmp_path) is None
    renamed = ToolPermissionsConfig(rules={"human_input": "ask"})
    assert match_explicit_rule(renamed, click, workspace=tmp_path) == "ask"


def test_old_tool_name_is_not_callable_but_explains_the_rename() -> None:
    registry = ToolRegistry()
    registry.register(HumanInputTool())
    assert registry.get("desktop_use") is None
    _tool, _params, error = registry.prepare_call("desktop_use", {"action": "screenshot"})
    assert error is not None and "renamed to 'human_input'" in str(error)


def test_human_input_tool_describes_its_role() -> None:
    tool = HumanInputTool()
    assert tool.name == "human_input"
    assert "cron" in tool.description and "computer_use" in tool.description


def test_bundled_human_input_skill_is_gated_on_its_tool(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    loader = SkillsLoader(workspace)

    assert "human-input" not in loader.build_skills_summary(
        available_tools=frozenset({"read_file", "computer_use"}),
    )
    assert "human-input" in loader.build_skills_summary(
        available_tools=frozenset({"read_file", "human_input"}),
    )
    assert loader.load_skill("desktop-use") is None
