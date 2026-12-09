"""A plan never starts a goal continuation; it rides along with a live goal."""

from __future__ import annotations

from pathlib import Path

import pytest

from kohaku.agent.runner import AgentRunResult
from kohaku.bus.events import InboundMessage
from kohaku.session.goal_state import GOAL_STATE_KEY, PLAN_STATE_KEY, goal_identity
from tests.agent import p5_preservation_fixtures
from tests.agent.p5_preservation_fixtures import _execute_inbound

_make_full_loop = p5_preservation_fixtures._make_full_loop

_ITEMS = [
    {"step": "Read the code", "status": "completed"},
    {"step": "Write the change", "status": "in_progress"},
    {"step": "Run the tests", "status": "pending"},
]


async def _continuation(loop, chat_id: str, metadata: dict) -> str | None:
    session = loop.sessions.get_or_create(f"websocket:{chat_id}")
    seen: dict[str, str | None] = {}

    async def fake_run(spec):
        session.metadata.update(metadata)
        seen["continue"] = spec.continuation_callback()
        return AgentRunResult(
            final_content="ok", messages=[{"role": "assistant", "content": "ok"}]
        )

    loop.runner.run = fake_run  # type: ignore[method-assign]
    await _execute_inbound(
        loop,
        InboundMessage(channel="websocket", sender_id="user", chat_id=chat_id, content="go"),
        runtime=loop.llm_runtime(),
    )
    return seen["continue"]


@pytest.mark.asyncio
async def test_goal_less_plan_does_not_start_a_continuation(_make_full_loop, tmp_path: Path):
    loop = await _make_full_loop(tmp_path, keys=("websocket:plan-only",))
    loop.tools_config.plan.mode = "on"
    plan = {PLAN_STATE_KEY: {"goal_id": None, "items": _ITEMS, "explanation": None}}

    assert await _continuation(loop, "plan-only", plan) is None


@pytest.mark.asyncio
async def test_active_goal_continuation_carries_the_plan_lines(_make_full_loop, tmp_path: Path):
    loop = await _make_full_loop(tmp_path, keys=("websocket:plan-goal",))
    goal = {"status": "active", "objective": "Ship the feature."}
    metadata = {
        GOAL_STATE_KEY: goal,
        PLAN_STATE_KEY: {"goal_id": goal_identity(goal), "items": _ITEMS, "explanation": None},
    }

    prompt = await _continuation(loop, "plan-goal", metadata) or ""

    assert "Ship the feature." in prompt
    assert "Plan (1/3 completed)" in prompt
    assert "- Doing: Write the change" in prompt and "- Next: Run the tests" in prompt


@pytest.mark.asyncio
async def test_stale_plan_is_left_out_of_the_goal_continuation(_make_full_loop, tmp_path: Path):
    loop = await _make_full_loop(tmp_path, keys=("websocket:plan-stale",))
    metadata = {
        GOAL_STATE_KEY: {"status": "active", "objective": "Second goal."},
        PLAN_STATE_KEY: {"goal_id": "old-goal-id", "items": _ITEMS, "explanation": None},
    }

    prompt = await _continuation(loop, "plan-stale", metadata) or ""

    assert "Second goal." in prompt and "Plan (" not in prompt
