"""Explicit foreground capabilities; importing a tool never enables it."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, cast

from kohaku.agent.tools.agent_browser import AgentBrowserTool
from kohaku.agent.tools.agent_device import AgentDeviceTool
from kohaku.agent.tools.base import Tool
from kohaku.agent.tools.computer_use import ComputerUseTool
from kohaku.agent.tools.context import ToolContext
from kohaku.agent.tools.cron import CronTool
from kohaku.agent.tools.delegation import (
    DelegateTaskTool,
    FollowupChildTool,
    PlanTaskTool,
    ReviewWorkTool,
)
from kohaku.agent.tools.exec_session import ExecSessionTool, ListExecSessionsTool
from kohaku.agent.tools.explore import ExploreTool
from kohaku.agent.tools.filesystem import EditFileTool, ListDirTool, ReadFileTool, WriteFileTool
from kohaku.agent.tools.human_input import HumanInputTool
from kohaku.agent.tools.image_generation import ImageGenerationTool
from kohaku.agent.tools.long_task import CreateGoalTool, UpdateGoalTool
from kohaku.agent.tools.message import MessageTool
from kohaku.agent.tools.plan import UpdatePlanTool
from kohaku.agent.tools.publish_artifact import PublishArtifactTool
from kohaku.agent.tools.repositories import RepositoryCatalogTool, SaveKnowledgeTool
from kohaku.agent.tools.search import FindFilesTool, GrepTool
from kohaku.agent.tools.self import MyTool
from kohaku.agent.tools.session_messages import ListSessionsTool
from kohaku.agent.tools.sessions import ReadSessionTool
from kohaku.agent.tools.shell import ExecTool
from kohaku.agent.tools.web import WebFetchTool, WebSearchTool
from kohaku.context.memory_pipeline import MemorySearchTool
from kohaku.extensions.optional_tools import construct_optional_tools


@dataclass(frozen=True)
class ToolFactory:
    name: str
    enabled: Callable[[], bool]
    create: Callable[[], Tool]


def construct_core_tools(ctx: ToolContext) -> list[Tool]:
    """Construct the complete set before mutating the destination registry."""
    deps = ctx.fork_dependencies
    if deps is None or cast(object, deps.foreground_manager) is None:
        raise ValueError("Foreground tool construction requires foreground_manager dependencies")
    if cast(object, deps.resource_policy) is None or cast(object, deps.file_locks) is None:
        raise ValueError("Foreground tool construction requires resource policy and file locks")
    entries: list[ToolFactory] = []

    def upstream(name: str, cls: type[Tool]) -> None:
        entries.append(ToolFactory(name, lambda: cls.enabled(ctx), lambda: cls.create(ctx)))

    for name, cls in (("read_file", ReadFileTool), ("write_file", WriteFileTool),
                      ("edit_file", EditFileTool), ("list_dir", ListDirTool),
                      ("publish_artifact", PublishArtifactTool),
                      ("find_files", FindFilesTool), ("grep", GrepTool),
                      ("exec", ExecTool), ("exec_session", ExecSessionTool),
                      ("list_exec_sessions", ListExecSessionsTool), ("web_search", WebSearchTool),
                      ("web_fetch", WebFetchTool), ("message", MessageTool),
                      ("list_sessions", ListSessionsTool), ("read_session", ReadSessionTool),
                      ("cron", CronTool), ("generate_image", ImageGenerationTool),
                      ("create_goal", CreateGoalTool), ("update_goal", UpdateGoalTool),
                      ("update_plan", UpdatePlanTool),
                      ("my", MyTool),
                      ("repository_catalog", RepositoryCatalogTool), ("save_knowledge", SaveKnowledgeTool)):
        upstream(name, cls)
    browser = ctx.config.agent_browser
    entries.append(ToolFactory(
        "agent_browser",
        lambda: browser.enabled,
        lambda: AgentBrowserTool(
            package=browser.package,
            timeout=browser.timeout,
            max_output_chars=browser.max_output_chars,
            working_dir=ctx.workspace,
            cdp_url=browser.cdp_url,
            pin_tab=browser.pin_tab,
            session=browser.session,
            launch_command=browser.launch_command,
            launch_wait_seconds=browser.launch_wait_seconds,
            executable_path=browser.executable_path,
            resource_policy=deps.resource_policy,
            target=browser.target,
        ),
    ))
    device = ctx.config.agent_device
    entries.append(ToolFactory(
        "agent_device",
        lambda: device.enabled,
        lambda: AgentDeviceTool(
            package=device.package,
            timeout=device.timeout,
            max_output_chars=device.max_output_chars,
            working_dir=ctx.workspace,
            resource_policy=deps.resource_policy,
        ),
    ))
    desktop = ctx.config.human_input
    entries.append(ToolFactory("human_input", lambda: desktop.enabled, lambda: HumanInputTool(
        screenshot_delay=desktop.screenshot_delay, typing_delay_ms=desktop.typing_delay_ms,
        scaling_enabled=desktop.scaling_enabled, max_output_chars=desktop.max_output_chars,
        working_dir=ctx.workspace, humanize_typing=desktop.humanize_typing)))
    computer = ctx.config.computer_use
    entries.append(ToolFactory("computer_use", lambda: computer.enabled,
                               lambda: ComputerUseTool(computer)))
    for name, cls in (("plan_task", PlanTaskTool), ("delegate_task", DelegateTaskTool),
                      ("review_work", ReviewWorkTool)):
        entries.append(ToolFactory(name, lambda: True,
                                   lambda cls=cls: cls(deps.foreground_manager)))
    entries.append(ToolFactory(
        "followup_child",
        lambda: True,
        lambda: FollowupChildTool(deps.foreground_manager),
    ))
    entries.append(ToolFactory("explore", lambda: True, lambda: ExploreTool(
        deps.foreground_manager, max_iterations=deps.explore_max_iterations)))
    result: list[Tool] = []
    if ctx.sessions is not None:
        result.append(MemorySearchTool(Path(ctx.workspace), ctx.sessions, deps.resource_policy))
    for entry in entries:
        if not entry.enabled():
            continue
        tool = entry.create()
        if tool.name != entry.name:
            raise ValueError(f"Tool factory name mismatch: expected {entry.name}")
        result.append(tool)
    result.extend(construct_optional_tools(ctx))
    return result
