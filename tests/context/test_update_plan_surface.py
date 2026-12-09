"""update_plan exposure per tools.plan.mode, and re-injection through the real turn loop."""

from __future__ import annotations

import pytest

from kohaku.agent.loop import AgentLoop
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.agent.turn import TurnRequest
from kohaku.providers.base import LLMResponse, ToolCallRequest
from kohaku.session.goal_state import GOAL_STATE_KEY, PLAN_STATE_KEY
from tests.agent.test_migration_engine import ScriptedProvider, engine_config  # noqa: F401
from tests.agent.test_migration_source_engine import upgrade

_GOAL_TOOLS = ["create_goal", "update_goal", "update_plan"]


def _call(name, arguments, call_id):
    return LLMResponse(content=None, tool_calls=[ToolCallRequest(call_id, name, arguments)])


def _names(definitions):
    return [ToolRegistry.schema_name(tool) for tool in definitions]


def _plan(*rows):
    return {"plan": [{"step": step, "status": status} for step, status in rows]}


def _stop(content):
    # Plain-text replies during an active goal trigger goal continuations; refusal ends the turn.
    return LLMResponse(content=content, finish_reason="refusal")


async def _turn(loop, key, content):
    result = await loop.execute_turn(TurnRequest(content=content, session_key=key))
    assert result.error is None, result.error


def _loop(config, replies, mode):
    config.tools.plan.mode = mode
    provider = ScriptedProvider(replies)
    loop = AgentLoop.from_config(config, tool_registry=ToolRegistry(), provider=provider)
    return loop, provider


async def test_auto_hides_the_tool_until_a_goal_turn(engine_config):  # noqa: F811
    loop, provider = _loop(engine_config, [
        LLMResponse(content="Hi."),
        _call("create_goal", {"objective": "Ship it."}, "goal"),
        _stop("Goal saved."),
        _stop("Working."),
    ], "auto")
    key = "cli:auto"
    upgrade(loop, key)
    try:
        await _turn(loop, key, "hello")
        await _turn(loop, key, "/goal Ship it.")
        await _turn(loop, key, "Keep going.")

        ordinary, explicit, goal_turn = (_names(provider.calls[i][1]) for i in (0, 1, 3))
        assert "update_plan" not in ordinary and "create_goal" not in ordinary
        assert explicit[-3:] == _GOAL_TOOLS and goal_turn[-3:] == _GOAL_TOOLS
        # Direct tools keep their order, so the prompt-cache prefix is untouched.
        assert explicit[:len(ordinary)] == ordinary
        assert loop.tools.get("update_plan").exposure == "deferred"
    finally:
        await loop.aclose()


async def test_on_exposes_the_tool_on_every_persistent_turn(engine_config):  # noqa: F811
    loop, provider = _loop(engine_config, [LLMResponse(content="Hi.")], "on")
    key = "cli:on"
    upgrade(loop, key)
    try:
        await _turn(loop, key, "hello")

        assert _names(provider.calls[0][1])[-1] == "update_plan"
    finally:
        await loop.aclose()


async def test_off_never_registers_or_mentions_the_tool(engine_config):  # noqa: F811
    loop, provider = _loop(engine_config, [
        LLMResponse(content="Hi."),
        _call("create_goal", {"objective": "Ship it."}, "goal"),
        _stop("Goal saved."),
        _stop("Working."),
    ], "off")
    key = "cli:off"
    upgrade(loop, key)
    try:
        assert not loop.tools.has("update_plan")
        await _turn(loop, key, "hello")
        await _turn(loop, key, "/goal Ship it.")
        await _turn(loop, key, "Keep going.")

        assert len(provider.calls) == 4
        for call in provider.calls:
            assert "update_plan" not in str(call[0]) and "update_plan" not in str(call[1])
            assert "update_plan" not in _names(call[1])
        assert {"create_goal", "update_goal"} <= set(_names(provider.calls[3][1]))
    finally:
        await loop.aclose()


async def test_plan_is_reinjected_on_the_next_goal_turn(engine_config):  # noqa: F811
    loop, provider = _loop(engine_config, [
        _call("create_goal", {"objective": "Ship it."}, "goal"),
        _call("update_plan", _plan(
            ("Read the code", "completed"), ("Write the change", "in_progress"),
            ("Run the tests", "pending"),
        ), "plan"),
        _stop("Planned."),
        _stop("Continuing."),
    ], "auto")
    key = "cli:flow"
    upgrade(loop, key)
    try:
        await _turn(loop, key, "/goal Ship it.")
        await _turn(loop, key, "Keep going.")

        prompt = str(provider.calls[3][0])
        assert "Plan (1/3 completed)" in prompt
        assert "- Doing: Write the change" in prompt and "- Next: Run the tests" in prompt
        assert "Current step: Write the change" in prompt
        metadata = loop.sessions.read_session_metadata(key)["metadata"]
        assert metadata[GOAL_STATE_KEY]["current_step"] == "Write the change"
        assert len(metadata[PLAN_STATE_KEY]["items"]) == 3
    finally:
        await loop.aclose()


async def test_on_mode_reinjects_a_goal_less_plan(engine_config):  # noqa: F811
    loop, provider = _loop(engine_config, [
        _call("update_plan", _plan(("Draft", "in_progress"), ("Review", "pending")), "plan"),
        LLMResponse(content="Planned."),
        LLMResponse(content="Next."),
    ], "on")
    key = "cli:on-flow"
    upgrade(loop, key)
    try:
        await _turn(loop, key, "Plan this.")
        await _turn(loop, key, "Continue.")

        prompt = str(provider.calls[2][0])
        assert "Plan (0/2 completed)" in prompt and "- Doing: Draft" in prompt
    finally:
        await loop.aclose()


@pytest.mark.parametrize(("mode", "expected"), [("auto", False), ("on", True), ("off", False)])
async def test_publish_artifact_names_update_plan_only_when_always_exposed(
    engine_config, mode, expected,  # noqa: F811
):
    # publish_artifact is always visible; under auto update_plan stays deferred until a goal
    # turn, so naming it there would point the model at a tool it cannot see.
    loop, _provider = _loop(engine_config, [], mode)
    try:
        assert ("update_plan" in loop.tools.get("publish_artifact").description) is expected
    finally:
        await loop.aclose()
