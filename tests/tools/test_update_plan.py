"""Tests for the ``update_plan`` checklist tool and its plan_state storage."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest

from kohaku.agent.goal_permission import goal_mutation_permission
from kohaku.agent.tools.context import RequestContext, request_context
from kohaku.agent.tools.filesystem import ReadFileTool
from kohaku.agent.tools.long_task import CreateGoalTool, UpdateGoalTool
from kohaku.agent.tools.plan import PlanToolConfig, UpdatePlanTool
from kohaku.agent.tools.publish_artifact import PublishArtifactTool
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.bus.outbound_events import GoalStateSyncEvent
from kohaku.bus.queue import MessageBus
from kohaku.config.schema import Config, ToolsConfig
from kohaku.runtime_context import runtime_history_metadata
from kohaku.session.goal_state import (
    GOAL_STATE_KEY,
    PLAN_STATE_KEY,
    active_plan_runtime_lines,
    goal_state_ws_blob,
    plan_state_items,
)
from kohaku.session.manager import SessionManager, SessionWriteConflict
from kohaku.session.webui_turns import WebuiTurnCoordinator

KEY = "websocket:c1"


def _ctx(chat_id: str = "c1", **overrides) -> RequestContext:
    return RequestContext(
        channel="websocket",
        chat_id=chat_id,
        session_key=f"websocket:{chat_id}",
        metadata={"original_command": "/goal", "goal_requested": True},
        **overrides,
    )


async def _run(tool, ctx: RequestContext, **kwargs):
    with request_context(ctx), goal_mutation_permission(True):
        return await tool.execute(**kwargs)


def _plan(*rows: tuple[str, str]) -> list[dict[str, str]]:
    return [{"step": step, "status": status} for step, status in rows]


class _Env:
    def __init__(self, tmp_path, *, bus: MessageBus | None = None, mode="auto") -> None:
        self.sm = SessionManager(tmp_path)
        self.create = CreateGoalTool(sessions=self.sm, bus=bus)
        self.update = UpdateGoalTool(sessions=self.sm, bus=bus)
        self.plan = UpdatePlanTool(sessions=self.sm, bus=bus, mode=mode)
        self.ctx = _ctx()

    @property
    def meta(self) -> dict:
        return self.sm.get_or_create(KEY).metadata

    async def start_goal(self) -> None:
        assert "Goal recorded" in await _run(self.create, self.ctx, objective="Ship it")

    async def set_plan(self, *rows: tuple[str, str], **kwargs):
        return await _run(self.plan, self.ctx, plan=_plan(*rows), **kwargs)

    def reloaded(self) -> dict:
        return SessionManager(self.sm.workspace).get_or_create(KEY).metadata


# --- validation -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("plan", "fragment"),
    [
        (_plan(*[(f"s{i}", "pending") for i in range(21)]), "at most 20"),
        (_plan(("x" * 201, "pending")), "at most 200"),
        (_plan(("   ", "pending")), "non-empty step"),
        (_plan(("a", "done")), "status must be one of"),
        (_plan(("a", "in_progress"), ("b", "in_progress")), "at most one step"),
        ("not a list", "must be a list"),
        (["a"], "must be an object"),
    ],
)
async def test_invalid_plans_return_a_hint_and_change_nothing(tmp_path, plan, fragment):
    env = _Env(tmp_path)
    await env.start_goal()
    before = deepcopy(env.meta)

    out = await _run(env.plan, env.ctx, plan=plan)

    assert str(out).startswith("Error:") and fragment in str(out)
    assert env.meta == before
    assert PLAN_STATE_KEY not in env.reloaded()


async def test_explanation_is_bounded_and_nullable(tmp_path):
    env = _Env(tmp_path)
    await env.start_goal()

    assert "at most 300" in await env.set_plan(("a", "pending"), explanation="x" * 301)
    assert "Plan updated" in await env.set_plan(("a", "pending"), explanation=None)
    assert "Plan updated" in await env.set_plan(("a", "pending"), explanation="  re  plan ")
    assert env.meta[PLAN_STATE_KEY]["explanation"] == "re plan"


async def test_boundaries_are_accepted_and_whitespace_is_collapsed(tmp_path):
    env = _Env(tmp_path)
    await env.start_goal()
    rows = [(f"step {i}", "pending") for i in range(20)]
    rows[0] = ("  spaced \n  out\tstep ", "in_progress")
    rows[1] = ("y" * 200, "completed")

    assert await env.set_plan(*rows) == "Plan updated (1/20 completed)."

    items = env.meta[PLAN_STATE_KEY]["items"]
    assert items[0] == {"step": "spaced out step", "status": "in_progress"}
    assert len(items[1]["step"]) == 200


async def test_schema_enforces_the_status_enum_through_the_registry(tmp_path):
    env = _Env(tmp_path)
    await env.start_goal()
    registry = ToolRegistry()
    registry.register(env.plan)

    with request_context(env.ctx):
        bad = await registry.execute("update_plan", {"plan": _plan(("a", "bogus"))})
        good = await registry.execute("update_plan", {"plan": _plan(("a", "pending"))})

    assert "Error" in str(bad)
    assert "Plan updated (0/1 completed)." == good
    assert env.plan.concurrency_safe is False
    assert env.plan.parameters["required"] == ["plan"]


# --- storage, derivation, replacement -----------------------------------------------------


async def test_plan_replaces_fully_and_acknowledges_briefly(tmp_path):
    env = _Env(tmp_path)
    await env.start_goal()

    first = await env.set_plan(("a", "completed"), ("b", "in_progress"), ("c", "pending"))
    second = await env.set_plan(("z", "pending"))

    assert first == "Plan updated (1/3 completed)."
    assert second == "Plan updated (0/1 completed)."
    state = env.reloaded()[PLAN_STATE_KEY]
    assert state["items"] == _plan(("z", "pending"))
    assert state["goal_id"] and state["updated_at"]


async def test_current_step_follows_the_plan(tmp_path):
    env = _Env(tmp_path)
    await env.start_goal()

    await env.set_plan(("a", "completed"), ("b", "pending"), ("c", "in_progress"))
    assert env.reloaded()[GOAL_STATE_KEY]["current_step"] == "c"

    await env.set_plan(("a", "completed"), ("b", "pending"), ("c", "pending"))
    assert env.reloaded()[GOAL_STATE_KEY]["current_step"] == "b"

    await env.set_plan(("a", "completed"), ("b", "completed"))
    assert "current_step" not in env.reloaded()[GOAL_STATE_KEY]
    assert env.reloaded()[GOAL_STATE_KEY]["objective"] == "Ship it"


async def test_empty_list_clears_plan_and_current_step(tmp_path):
    env = _Env(tmp_path)
    await env.start_goal()
    await env.set_plan(("a", "in_progress"))

    assert await env.set_plan() == "Plan cleared."

    assert PLAN_STATE_KEY not in env.reloaded()
    assert "current_step" not in env.reloaded()[GOAL_STATE_KEY]


async def test_requires_a_persistent_session(tmp_path):
    env = _Env(tmp_path)
    transient = replace(env.ctx, persistent_session=False)

    assert "requires an active chat session" in await _run(
        env.plan, transient, plan=_plan(("a", "pending")),
    )
    assert "requires an active chat session" in await env.plan.execute(plan=[])  # no context
    assert PLAN_STATE_KEY not in env.meta


# --- stale plans and goal lifecycle -------------------------------------------------------


async def test_plan_bound_to_another_goal_is_stale_and_replaced_on_next_write(tmp_path):
    env = _Env(tmp_path)
    await env.start_goal()
    await env.set_plan(("old", "in_progress"))
    env.meta[PLAN_STATE_KEY]["goal_id"] = "some-older-goal"

    assert plan_state_items(env.meta) == []
    assert active_plan_runtime_lines(env.meta) == []
    assert "plan" not in goal_state_ws_blob(env.meta)

    await env.set_plan(("new", "pending"))

    assert plan_state_items(env.meta) == _plan(("new", "pending"))


@pytest.mark.parametrize("action", ["complete", "cancel"])
async def test_closing_a_goal_removes_the_plan_in_the_same_commit(tmp_path, action):
    env = _Env(tmp_path)
    await env.start_goal()
    await env.set_plan(("a", "completed"), ("b", "in_progress"))

    out = await _run(env.update, env.ctx, action=action, recap="done")

    assert "Plan: 1/2 steps completed." in out
    assert PLAN_STATE_KEY not in env.meta
    assert PLAN_STATE_KEY not in env.reloaded()


async def test_replacing_a_goal_removes_the_plan(tmp_path):
    env = _Env(tmp_path)
    await env.start_goal()
    await env.set_plan(("a", "in_progress"))

    assert "Goal replaced" in await _run(
        env.update, env.ctx, action="replace", objective="Different",
    )

    assert PLAN_STATE_KEY not in env.reloaded()
    assert "current_step" not in env.reloaded()[GOAL_STATE_KEY]


async def test_blocking_a_goal_keeps_its_plan_visible_to_the_ui(tmp_path):
    env = _Env(tmp_path)
    await env.start_goal()
    await env.set_plan(("a", "completed"), ("b", "in_progress"))

    await _run(env.update, env.ctx, action="block", recap="waiting")

    blob = goal_state_ws_blob(env.reloaded())
    assert blob["status"] == "blocked"
    assert blob["plan"] == _plan(("a", "completed"), ("b", "in_progress"))
    assert blob["plan_progress"] == {"completed": 1, "total": 2}


async def test_creating_a_new_goal_drops_a_goal_less_plan(tmp_path):
    env = _Env(tmp_path)
    await env.set_plan(("a", "pending"))
    assert env.meta[PLAN_STATE_KEY]["goal_id"] is None

    await env.start_goal()

    assert PLAN_STATE_KEY not in env.reloaded()


async def test_update_plan_after_goal_completion_resurrects_nothing(tmp_path):
    env = _Env(tmp_path)
    await env.start_goal()
    await env.set_plan(("a", "in_progress"))
    await _run(env.update, env.ctx, action="complete", recap="done")
    goal_after_close = deepcopy(env.meta[GOAL_STATE_KEY])

    assert await env.set_plan(("late", "in_progress")) == "Plan updated (0/1 completed)."

    # The write is goal-less and leaves the closed goal untouched.
    assert env.meta[PLAN_STATE_KEY]["goal_id"] is None
    assert env.meta[GOAL_STATE_KEY] == goal_after_close
    # Auto mode shows it nowhere: no ws plan, no goal block, no plan provider.
    assert goal_state_ws_blob(env.meta) == {"active": False}
    ordinary = RequestContext(channel="websocket", chat_id="c1", session_key=KEY, metadata={})
    assert await env.create._provide_runtime_context(ordinary) is None
    assert env.plan.runtime_context_provider() is None


# --- atomic write -------------------------------------------------------------------------


def _source_turn(monkeypatch, key: str = KEY):
    owner = SimpleNamespace(
        key=key,
        validate_dispatch=lambda: None,
        read_snapshot=lambda: SimpleNamespace(state=SimpleNamespace(same_origin=lambda _: True)),
    )
    turn = SimpleNamespace(source_writer=SimpleNamespace(owner=owner))
    monkeypatch.setattr("kohaku.agent.delegation.current_turn_context", lambda: turn)


async def test_source_turn_commits_goal_and_plan_in_one_fsynced_upsert(tmp_path, monkeypatch):
    env = _Env(tmp_path)
    await env.start_goal()
    ctx = replace(env.ctx, source_state=object())
    _source_turn(monkeypatch)
    calls: list[tuple] = []

    def upsert(key, updates, *, removals=(), fsync=False, **_):
        calls.append((key, dict(updates), set(removals), fsync))
        return True

    monkeypatch.setattr(env.sm, "upsert_session_metadata", upsert)

    await _run(env.plan, ctx, plan=_plan(("a", "in_progress")))
    await _run(env.plan, ctx, plan=[])

    assert len(calls) == 2
    key, updates, removals, fsync = calls[0]
    assert key == KEY and fsync is True
    assert set(updates) == {GOAL_STATE_KEY, PLAN_STATE_KEY}
    assert updates[GOAL_STATE_KEY]["current_step"] == "a"
    assert updates[PLAN_STATE_KEY]["items"] == _plan(("a", "in_progress"))
    assert calls[1][1].keys() == {GOAL_STATE_KEY}
    assert PLAN_STATE_KEY in calls[1][2]

    await _run(env.plan, ctx, plan=_plan(("b", "pending")))
    await _run(env.update, ctx, action="complete", recap="ok")
    assert set(calls[3][1]) == {GOAL_STATE_KEY}
    assert PLAN_STATE_KEY in calls[3][2]


async def test_source_turn_conflict_rolls_back_both_keys(tmp_path, monkeypatch):
    env = _Env(tmp_path)
    await env.start_goal()
    await env.set_plan(("keep", "in_progress"))
    before = deepcopy(env.meta)
    ctx = replace(env.ctx, source_state=object())
    _source_turn(monkeypatch)
    monkeypatch.setattr(env.sm, "upsert_session_metadata", lambda *a, **k: False)

    with pytest.raises(SessionWriteConflict):
        await _run(env.plan, ctx, plan=_plan(("new", "in_progress")))
    with pytest.raises(SessionWriteConflict):
        await _run(env.update, ctx, action="complete", recap="x")

    assert env.meta == before


async def test_foreign_turn_owner_is_a_conflict(tmp_path, monkeypatch):
    env = _Env(tmp_path)
    await env.start_goal()
    ctx = replace(env.ctx, source_state=object())
    _source_turn(monkeypatch, key="websocket:other")

    with pytest.raises(SessionWriteConflict):
        await _run(env.plan, ctx, plan=_plan(("a", "pending")))

    assert PLAN_STATE_KEY not in env.meta


async def test_save_failure_rolls_back_plan_and_goal(tmp_path, monkeypatch):
    env = _Env(tmp_path)
    await env.start_goal()
    await env.set_plan(("keep", "in_progress"))
    before = deepcopy(env.meta)

    def fail(_session, **_kwargs):
        raise OSError("disk unavailable")

    monkeypatch.setattr(env.sm, "save", fail)
    with pytest.raises(OSError, match="disk unavailable"):
        await env.set_plan(("new", "in_progress"))

    assert env.meta == before
    assert env.reloaded() == before


# --- events and wire ----------------------------------------------------------------------


async def test_goal_state_event_carries_the_plan(tmp_path):
    bus = MessageBus()
    bus.publish_outbound = AsyncMock()
    env = _Env(tmp_path, bus=bus)
    WebuiTurnCoordinator(
        bus=bus, sessions=env.sm, schedule_background=lambda _coro: None,
    ).subscribe()
    env.ctx = _ctx("chat-7")
    await env.start_goal()
    bus.publish_outbound.reset_mock()

    await env.set_plan(("a", "completed"), ("b", "in_progress"))

    bus.publish_outbound.assert_awaited_once()
    event = bus.publish_outbound.await_args.args[0].event
    assert isinstance(event, GoalStateSyncEvent)
    assert event.goal_state["plan"] == _plan(("a", "completed"), ("b", "in_progress"))
    assert event.goal_state["plan_progress"] == {"completed": 1, "total": 2}


async def test_failed_validation_publishes_nothing(tmp_path):
    bus = MessageBus()
    bus.publish_outbound = AsyncMock()
    env = _Env(tmp_path, bus=bus)
    await env.start_goal()
    bus.publish_outbound.reset_mock()

    await env.set_plan(("a", "in_progress"), ("b", "in_progress"))

    bus.publish_outbound.assert_not_awaited()


# --- config and description ---------------------------------------------------------------


def test_plan_mode_config_defaults_aliases_and_validation():
    assert ToolsConfig().plan == PlanToolConfig(mode="on")
    assert ToolsConfig.model_validate({"plan": {"mode": "on"}}).plan.mode == "on"
    assert Config.model_validate({"tools": {"plan": {"mode": "off"}}}).tools.plan.mode == "off"
    with pytest.raises(ValueError):
        ToolsConfig.model_validate({"plan": {"mode": "sometimes"}})


@pytest.mark.parametrize(("mode", "enabled"), [("auto", True), ("on", True), ("off", False)])
def test_tool_is_registered_unless_mode_is_off(mode, enabled):
    config = ToolsConfig.model_validate({"plan": {"mode": mode}})
    ctx = SimpleNamespace(config=config, sessions=MagicMock(), bus=None)

    assert UpdatePlanTool.enabled(ctx) is enabled
    if enabled:
        tool = UpdatePlanTool.create(ctx)
        assert (tool.name, tool.exposure, tool.namespace) == ("update_plan", "deferred", "goals")
    assert not UpdatePlanTool.enabled(SimpleNamespace(config=config, sessions=None))


def test_description_carries_the_guidance_and_names_publish_artifact():
    description = UpdatePlanTool(sessions=MagicMock()).description

    assert "multi-step work" in description and "Skip it for single-step" in description
    assert 'publish_artifact(kind="plan")' in description


@pytest.mark.parametrize("hint", [True, False])
def test_publish_artifact_only_mentions_update_plan_when_available(hint):
    tool = PublishArtifactTool(MagicMock(), live_plan_hint=hint)

    assert ("update_plan" in tool.description) is hint


def test_publish_artifact_hint_follows_the_config(monkeypatch):
    # Only mode=on exposes update_plan on every turn; under auto it is deferred until a
    # goal turn, so the always-visible publish_artifact description must not name it.
    monkeypatch.setattr(ReadFileTool, "create", classmethod(lambda cls, ctx: MagicMock()))
    for mode, expected in (("auto", False), ("on", True), ("off", False)):
        ctx = SimpleNamespace(config=ToolsConfig.model_validate({"plan": {"mode": mode}}))
        tool = PublishArtifactTool.create(cast(Any, ctx))
        assert ("update_plan" in tool.description) is expected


# --- runtime context ----------------------------------------------------------------------


async def test_goal_block_appends_plan_lines_and_survives_compaction(tmp_path):
    env = _Env(tmp_path)
    await env.start_goal()
    await env.set_plan(("a", "completed"), ("b", "in_progress"), ("c", "pending"))
    ordinary = RequestContext(channel="websocket", chat_id="c1", session_key=KEY, metadata={})

    block = await env.create._provide_runtime_context(ordinary)

    assert block is not None and block.retention == "turn_only"
    lines = block.content.splitlines()
    assert lines.index("Plan (1/3 completed)") > lines.index("Active Goal")
    assert "- Doing: b" in lines and "- Next: c" in lines and "- Done: a" in lines
    assert "Current step: b" in block.content
    # turn_only blocks never enter history, so compaction cannot drop them: the plan is
    # rebuilt from metadata on every turn.
    assert runtime_history_metadata([block]) is None
    env.sm.get_or_create(KEY).messages.clear()
    again = await env.create._provide_runtime_context(ordinary)
    assert again is not None and again.content == block.content


async def test_on_mode_renders_a_goal_less_plan_as_its_own_block(tmp_path):
    env = _Env(tmp_path, mode="on")
    ordinary = RequestContext(channel="websocket", chat_id="c1", session_key=KEY, metadata={})
    provider = env.plan.runtime_context_provider()
    assert provider is not None
    assert await provider(ordinary) is None

    await env.set_plan(("a", "in_progress"))
    block = await provider(ordinary)

    assert block is not None and block.source == "plan" and block.retention == "turn_only"
    assert "Plan (0/1 completed)" in block.content and "- Doing: a" in block.content
    assert await provider(replace(ordinary, persistent_session=False)) is None
    assert await env.create._provide_runtime_context(ordinary) is None


async def test_on_mode_defers_to_the_goal_block_while_a_goal_is_active(tmp_path):
    env = _Env(tmp_path, mode="on")
    await env.start_goal()
    await env.set_plan(("a", "in_progress"))
    provider = env.plan.runtime_context_provider()
    ordinary = RequestContext(channel="websocket", chat_id="c1", session_key=KEY, metadata={})

    assert provider is not None and await provider(ordinary) is None
    goal_block = await env.create._provide_runtime_context(ordinary)
    assert goal_block is not None and "Plan (0/1 completed)" in goal_block.content


def test_ordinary_plan_snapshot_identifies_its_turn():
    items = _plan(("Inspect", "in_progress"))
    blob = goal_state_ws_blob({
        PLAN_STATE_KEY: {"goal_id": None, "turn_id": "t", "items": items},
    })
    assert blob == {
        "active": False, "plan_turn_id": "t", "plan": items,
        "plan_progress": {"completed": 0, "total": 1},
    }


async def test_ordinary_checklist_revision_after_steering(tmp_path):
    env = _Env(tmp_path, mode="on")
    env.ctx = replace(env.ctx, metadata={"webui_turn_id": "t"}, turn_id="t")
    await env.set_plan(("Inspect", "completed"), ("Draft", "in_progress"), ("Publish", "pending"))
    await env.set_plan(("Inspect", "completed"), ("Revise", "in_progress"), ("Review", "pending"))
    snapshot = goal_state_ws_blob(env.reloaded())
    assert snapshot["plan_turn_id"] == "t"
    assert snapshot["plan"] == _plan(
        ("Inspect", "completed"), ("Revise", "in_progress"), ("Review", "pending"),
    )


async def test_completed_ordinary_checklist_stays_out_of_later_context(tmp_path):
    env = _Env(tmp_path, mode="on")
    env.ctx = replace(env.ctx, metadata={}, turn_id="t")
    await env.set_plan(("Inspect", "completed"))
    provider = env.plan.runtime_context_provider()
    assert provider is not None
    assert await provider(replace(env.ctx, turn_id="later")) is None


async def test_steer_reads_target_checklist_without_leaking_to_another_request(tmp_path):
    env = _Env(tmp_path, mode="on")
    env.ctx = replace(env.ctx, metadata={"webui_turn_id": "A"}, turn_id="A")
    await env.set_plan(("Sort words", "in_progress"))
    provider = env.plan.runtime_context_provider()
    assert provider is not None
    steer = replace(env.ctx, turn_id="B", original_user_text="Also include each word’s count.",
                    metadata={"webui_turn_id": "B", "webui_request_intent": "steer",
                              "webui_target_turn_id": "A"})
    block = await provider(steer)
    assert block is not None and "Sort words" in block.content
    unrelated = replace(env.ctx, turn_id="C", metadata={"webui_turn_id": "C"})
    assert await provider(unrelated) is None
