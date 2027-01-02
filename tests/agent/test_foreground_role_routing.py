"""Tests for unified work-type role defaults, foreground delegation routing, and fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from kohaku.agent.delegation import ForegroundAgentManager
from kohaku.agent.foreground import build_foreground_dependencies
from kohaku.agent.loop import AgentLoop
from kohaku.agent.runner import AgentRunResult
from kohaku.agent.tools.delegation import (
    DelegateTaskTool,
    FollowupChildTool,
    PlanTaskTool,
    ReviewWorkTool,
)
from kohaku.agent.tools.explore import ExploreTool
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.config.schema import (
    Config,
    DelegationTreeConfig,
    ModelPresetConfig,
    ProviderConfig,
    ProvidersConfig,
    RoleModelDefaultConfig,
    SuperAgentModelRoutingConfig,
)
from kohaku.projects.model_routing import (
    STANDARD_ROUTING_ROLES,
    resolve_foreground_role_default,
    superagent_model_routing_payload,
)
from kohaku.providers.base import LLMProvider, LLMResponse
from kohaku.utils.llm_runtime import LLMRuntime


class _DummyProvider(LLMProvider):
    def __init__(self, name: str = "dummy", model: str = "dummy-model") -> None:
        super().__init__(provider_name=name)
        self._model = model

    def get_default_model(self) -> str:
        return self._model

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        return LLMResponse(content="ok", finish_reason="stop")


def test_standard_routing_roles_include_explore_review_and_utility(tmp_path: Path) -> None:
    assert STANDARD_ROUTING_ROLES == (
        "planning",
        "coding",
        "explore",
        "review",
        "research",
        "writing",
        "utility",
    )
    cfg = Config(
        agents={"defaults": {"workspace": str(tmp_path), "model": "openai/gpt-4o", "provider": "openai"}},
        providers=ProvidersConfig(openai=ProviderConfig(api_key="sk-test")),
    )
    assert set(STANDARD_ROUTING_ROLES) <= set(cfg.superagent.model_routing.role_defaults.keys())
    payload = superagent_model_routing_payload(cfg)
    assert set(STANDARD_ROUTING_ROLES) <= set(payload["role_defaults"].keys())


def test_resolve_foreground_role_default_mapping_and_fallback() -> None:
    routing = SuperAgentModelRoutingConfig(
        role_defaults={
            "planning": RoleModelDefaultConfig(preset="deep", reasoning_effort="high"),
            "coding": RoleModelDefaultConfig(preset="default", reasoning_effort="medium"),
            "explore": RoleModelDefaultConfig(preset="default", reasoning_effort=None),
            "research": RoleModelDefaultConfig(preset="local_fast", reasoning_effort="low"),
            "review": RoleModelDefaultConfig(preset="auditor", reasoning_effort="high"),
        }
    )

    assert resolve_foreground_role_default(routing, "planner") == ("deep", "high")
    assert resolve_foreground_role_default(routing, "worker") == (None, "medium")
    assert resolve_foreground_role_default(routing, "reviewer") == ("auditor", "high")
    # explore is "default" so explorer falls back to configured research role.
    assert resolve_foreground_role_default(routing, "explorer") == ("local_fast", "low")

    # Once explore is configured, explore takes precedence over research.
    routing.role_defaults["explore"] = RoleModelDefaultConfig(
        preset="local_reader", reasoning_effort="none"
    )
    assert resolve_foreground_role_default(routing, "explorer") == ("local_reader", "none")


def test_delegation_tree_max_parallel_explore_agents_wired_to_manager(tmp_path: Path) -> None:
    cfg = Config(
        agents={
            "defaults": {
                "workspace": str(tmp_path),
                "delegationTree": {"maxParallelExploreAgents": 6},
            }
        }
    )
    assert cfg.agents.defaults.delegation_tree.max_parallel_explore_agents == 6

    with pytest.raises(ValueError):
        DelegationTreeConfig(max_parallel_explore_agents=0)
    with pytest.raises(ValueError):
        DelegationTreeConfig(max_parallel_explore_agents=9)

    provider = _DummyProvider()
    runtime = LLMRuntime.capture(provider, "dummy-model", context_window_tokens=16_000)
    deps = build_foreground_dependencies(
        workspace=tmp_path,
        runtime=runtime,
        tools_config=cfg.tools,
        restrict_to_workspace=False,
        config=cfg,
    )
    assert deps.foreground_manager._explore_gate._value == 6


def test_read_only_foreground_tools_allow_parallel_calls(tmp_path: Path) -> None:
    manager = ForegroundAgentManager(provider=_DummyProvider(), workspace=tmp_path)
    explore = ExploreTool(manager, max_iterations=6)
    review = ReviewWorkTool(manager)
    plan = PlanTaskTool(manager)
    worker = DelegateTaskTool(manager)
    followup = FollowupChildTool(manager)

    assert explore.read_only is True and explore.concurrency_safe is True
    assert review.read_only is True and review.concurrency_safe is True
    assert review.supports_parallel_calls is True
    assert plan.supports_parallel_calls is False
    assert worker.supports_parallel_calls is False
    assert followup.supports_parallel_calls is False


async def test_run_role_uses_role_default_with_override_and_graceful_fallback(
    tmp_path: Path,
) -> None:
    parent_provider = _DummyProvider("parent", "parent-model")
    local_provider = _DummyProvider("local", "local-reader")
    override_provider = _DummyProvider("override", "override-model")
    local_runtime = LLMRuntime.capture(local_provider, "local-reader", context_window_tokens=16_000)
    override_runtime = LLMRuntime.capture(override_provider, "override-model", context_window_tokens=16_000)

    manager = ForegroundAgentManager(provider=parent_provider, workspace=tmp_path)

    def resolve_preset(name: str) -> LLMRuntime:
        if name == "local_reader":
            return local_runtime
        if name == "override_preset":
            return override_runtime
        raise KeyError(name)

    manager.bind_preset_resolver(resolve_preset)

    # 1. Role default resolves local_reader + reasoning_effort="low".
    async def spy_run_role(
        *,
        role: str,
        preset: str | None = None,
        reasoning_effort: str | None = None,
    ) -> AgentRunResult:
        # Call _run_role with no delegation_tree so it stops right after preset resolution
        # OR intercept right before child execution by inspecting what preset was resolved.
        return await manager._run_role(
            role=role,
            prompt="p",
            assignment="a",
            tools=ToolRegistry(),
            max_iterations=2,
            preset=preset,
            reasoning_effort=reasoning_effort,
        )

    # Test explicit unknown preset still refuses immediately.
    manager.bind_role_defaults_resolver(lambda role: ("local_reader", "low"))
    refused = await spy_run_role(role="explorer", preset="does_not_exist")
    assert refused.stop_reason == "policy_blocked"
    assert "Unknown or unavailable model preset" in refused.final_content

    # Test unavailable role-default preset falls back gracefully (reaches canonical child check
    # instead of failing at preset resolution!).
    manager.bind_role_defaults_resolver(lambda role: ("offline_local_preset", "low"))
    fallback = await spy_run_role(role="explorer")
    assert "Unknown or unavailable model preset" not in fallback.final_content
    assert "canonical child execution is unavailable" in fallback.final_content

    # Test valid role default is actually passed to preset resolver and not refused.
    resolved_names: list[str] = []

    def tracking_resolver(name: str) -> LLMRuntime:
        resolved_names.append(name)
        return resolve_preset(name)

    manager.bind_preset_resolver(tracking_resolver)
    manager.bind_role_defaults_resolver(lambda role: ("local_reader", "low"))
    res_default = await spy_run_role(role="explorer")
    assert "canonical child execution is unavailable" in res_default.final_content
    assert resolved_names == ["local_reader"]

    # Test explicit preset overrides role default.
    res_override = await spy_run_role(role="explorer", preset="override_preset")
    assert "canonical child execution is unavailable" in res_override.final_content
    assert resolved_names == ["local_reader", "override_preset"]


def test_agent_loop_binds_and_updates_model_routing_defaults(tmp_path: Path) -> None:
    cfg = Config(
        agents={"defaults": {"workspace": str(tmp_path), "model": "openai/gpt-4o", "provider": "openai"}},
        providers=ProvidersConfig(
            openai=ProviderConfig(api_key="sk-test"),
            lm_studio=ProviderConfig(api_base="http://127.0.0.1:1234/v1"),
        ),
        model_presets={
            "local_reader": ModelPresetConfig(model="qwen2.5-32b", provider="lm_studio"),
            "deep_review": ModelPresetConfig(model="openai/gpt-4o", provider="openai", reasoning_effort="high"),
        },
        superagent={
            "modelRouting": {
                "roleDefaults": {
                    "explore": {"preset": "local_reader", "reasoningEffort": "low"},
                    "review": {"preset": "deep_review", "reasoningEffort": "high"},
                }
            }
        },
    )
    loop = AgentLoop.from_config(cfg, tool_registry=ToolRegistry(), provider=_DummyProvider())
    assert loop._resolve_foreground_role_default("explorer") == ("local_reader", "low")
    assert loop._resolve_foreground_role_default("reviewer") == ("deep_review", "high")

    loop.set_model_routing(
        SuperAgentModelRoutingConfig(
            role_defaults={
                "explore": RoleModelDefaultConfig(preset="default", reasoning_effort=None),
                "research": RoleModelDefaultConfig(preset="local_reader", reasoning_effort="medium"),
            }
        )
    )
    assert loop._resolve_foreground_role_default("explorer") == ("local_reader", "medium")
