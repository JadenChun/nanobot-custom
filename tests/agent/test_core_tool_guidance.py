"""Verify the default guidance and its declared capability groups."""

from importlib.resources import files as pkg_files

from kohaku.agent.context import ContextBuilder
from kohaku.context.budget import TokenMeter
from kohaku.utils.helpers import load_bundled_template


def test_universal_tool_contract_is_bounded():
    content = (pkg_files("kohaku") / "templates" / "agent" / "tool_contract.md").read_text(
        encoding="utf-8",
    )
    assert TokenMeter.count_text(content) <= 800
    assert "narrowest tool" in content
    assert "Never fabricate" in content
    assert "apply_patch" not in content


def test_tool_contract_routes_auth_walls_to_browser_tools():
    content = (pkg_files("kohaku") / "templates" / "agent" / "tool_contract.md").read_text(
        encoding="utf-8",
    )
    assert "sign-in wall" in content
    assert "tool_search" in content
    assert "instruction files" in content


def test_workspace_and_delivery_sections_follow_available_tools(tmp_path):
    builder = ContextBuilder(tmp_path)
    names = frozenset({
        "repository_catalog", "message", "memory_search", "cron", "exec", "delegate_task",
        "web_search",
    })
    compiled = builder.compile_system_prompt(tool_names=names)
    assert "repository_discovery" in compiled.section_tokens
    assert "chat_delivery" in compiled.section_tokens
    assert "memory_recall" in compiled.section_tokens
    assert "scheduling_guidance" in compiled.section_tokens
    assert "`cron`" in compiled.static_text
    assert "reminders or recurring tasks" in compiled.static_text
    assert "scheduled delivery" in compiled.static_text
    assert "`exec` with `yield_time_ms`" in compiled.static_text
    assert "`notify_on_exit`" in compiled.static_text
    assert "process continuations are enabled" in compiled.static_text
    assert "resume this session" in compiled.static_text
    assert "HEARTBEAT.md" not in compiled.static_text
    assert "coding_delegation" in compiled.section_tokens
    assert "web_research" in compiled.section_tokens
    assert "project_selection" not in compiled.section_tokens
    assert "folder_requests" not in compiled.section_tokens


def test_bundled_templates_describe_background_work():
    instructions = load_bundled_template("AGENTS.md")
    heartbeat = load_bundled_template("HEARTBEAT.md")

    assert instructions is not None
    assert "`cron`" in instructions
    assert "reminders and recurring tasks" in instructions
    assert "`exec` with `yield_time_ms`" in instructions
    assert "`notify_on_exit`" in instructions
    assert "external scripts or services" in instructions
    assert "`kohaku trigger <id>`" in instructions
    assert "HEARTBEAT.md" not in instructions
    assert heartbeat is not None
    assert "Periodic Heartbeat is inactive" in heartbeat


def test_identity_guidance_does_not_advertise_grep():
    content = (pkg_files("kohaku") / "templates" / "agent" / "identity.md").read_text(
        encoding="utf-8",
    )
    assert "grep" not in content
