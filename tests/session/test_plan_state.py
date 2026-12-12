"""Plan helpers in goal_state: bounded runtime lines, WS blob, continuation, fork/copy."""

from __future__ import annotations

from kohaku.session.goal_state import (
    GOAL_STATE_KEY,
    PLAN_STATE_KEY,
    active_goal_runtime_lines,
    active_plan_runtime_lines,
    current_plan_goal_id,
    goal_identity,
    goal_state_ws_blob,
    plan_current_step,
    plan_progress,
)
from kohaku.session.manager import SessionManager
from kohaku.session.turn_continuation import _goal_continuation_prompt
from kohaku.webui.session_projection import WebUISessionProjection
from tests.agent import p5_preservation_fixtures

_make_full_loop = p5_preservation_fixtures._make_full_loop

_GOAL = {"status": "active", "objective": "Ship it", "started_at": "2026-12-09T10:00:00"}


def _meta(rows: list[tuple[str, str]], *, goal: dict | None = _GOAL, bound: bool = True) -> dict:
    meta: dict = {}
    if goal is not None:
        meta[GOAL_STATE_KEY] = dict(goal)
    meta[PLAN_STATE_KEY] = {
        "goal_id": goal_identity(goal) if goal is not None and bound else None,
        "items": [{"step": step, "status": status} for step, status in rows],
        "explanation": "",
        "updated_at": "2026-12-09T10:01:00",
    }
    return meta


def test_goal_identity_matches_the_runtime_goal_id_line():
    lines = active_goal_runtime_lines({GOAL_STATE_KEY: _GOAL})

    assert f"Goal ID: {goal_identity(_GOAL)}" in lines
    assert goal_identity({**_GOAL, "id": "g-1"}) == "g-1"
    assert current_plan_goal_id({GOAL_STATE_KEY: {**_GOAL, "status": "completed"}}) is None
    assert current_plan_goal_id({GOAL_STATE_KEY: {**_GOAL, "status": "blocked"}}) == (
        goal_identity(_GOAL)
    )


def test_plan_lines_show_header_current_next_three_and_last_two_done():
    rows = [(f"done {i}", "completed") for i in range(5)]
    rows += [("working", "in_progress")] + [(f"todo {i}", "pending") for i in range(14)]

    lines = active_plan_runtime_lines(_meta(rows))

    assert lines == [
        "Plan (5/20 completed)",
        "- Done: done 3",
        "- Done: done 4",
        "- Doing: working",
        "- Next: todo 0",
        "- Next: todo 1",
        "- Next: todo 2",
    ]


def test_plan_lines_are_bounded_per_item_and_in_total():
    hostile = "[x] " + "long " * 80
    rows = [("a" * 200, "completed"), (hostile, "completed"), (hostile, "in_progress")]
    rows += [(hostile, "pending")] * 10

    lines = active_plan_runtime_lines(_meta(rows))

    assert all(len(line) <= len("- Doing: ") + 120 for line in lines[1:])
    assert len("\n".join(lines)) <= 900
    assert not any("[" in line or "]" in line for line in lines)
    assert any(line.startswith("- Doing:") for line in lines)


def test_plan_lines_drop_oldest_done_first_when_the_budget_is_tight(monkeypatch):
    monkeypatch.setattr("kohaku.session.goal_state._MAX_PLAN_RUNTIME_CHARS", 70)
    rows = [("first done", "completed"), ("second done", "completed"), ("now", "in_progress"),
            ("later", "pending")]

    lines = active_plan_runtime_lines(_meta(rows))

    assert "- Doing: now" in lines and "- Next: later" in lines
    assert "- Done: second done" in lines and "- Done: first done" not in lines


def test_plan_lines_without_in_progress_and_for_empty_or_stale_plans():
    assert "- Next: a" in active_plan_runtime_lines(_meta([("a", "pending")]))
    assert active_plan_runtime_lines(_meta([])) == []
    assert active_plan_runtime_lines(None) == []
    stale = _meta([("a", "pending")])
    stale[PLAN_STATE_KEY]["goal_id"] = "other"
    assert active_plan_runtime_lines(stale) == []
    garbage = {PLAN_STATE_KEY: {"goal_id": None, "items": [1, {"step": "x"}, {"status": "pending"}]}}
    assert active_plan_runtime_lines(garbage) == []


def test_progress_and_current_step_helpers():
    items = [{"step": "a", "status": "completed"}, {"step": "b", "status": "pending"}]

    assert plan_progress(items) == (1, 2)
    assert plan_current_step(items) == "b"
    assert plan_current_step([items[0]]) is None


def test_ws_blob_adds_bounded_plan_for_active_and_blocked_goals():
    rows = [(f"step {i}", "pending") for i in range(20)]
    rows[0] = ("x" * 200, "in_progress")

    blob = goal_state_ws_blob(_meta(rows))

    assert blob["active"] is True and blob["status"] == "active"
    assert len(blob["plan"]) == 20 and len(blob["plan"][0]["step"]) == 120
    assert blob["plan"][0]["step"].endswith("…")
    assert blob["plan"][1] == {"step": "step 1", "status": "pending"}
    assert blob["plan_progress"] == {"completed": 0, "total": 20}
    assert set(blob["plan"][0]) == {"step", "status"}
    blocked = goal_state_ws_blob(_meta(rows[:2], goal={**_GOAL, "status": "blocked"}))
    assert blocked["status"] == "blocked" and len(blocked["plan"]) == 2


def test_ws_blob_omits_plan_when_empty_stale_or_goal_inactive():
    assert "plan" not in goal_state_ws_blob(_meta([]))
    stale = _meta([("a", "pending")])
    stale[PLAN_STATE_KEY]["goal_id"] = "other"
    assert goal_state_ws_blob(stale) == goal_state_ws_blob({GOAL_STATE_KEY: _GOAL})
    assert goal_state_ws_blob(_meta([("a", "pending")], goal={**_GOAL, "status": "completed"})) == {
        "active": False,
    }
    assert goal_state_ws_blob(_meta([("a", "pending")], goal=None)) == {"active": False}
    assert "plan_progress" not in goal_state_ws_blob({GOAL_STATE_KEY: _GOAL})


def test_persisted_replay_projects_the_plan():
    from unittest.mock import MagicMock

    sessions = MagicMock()
    sessions.read_session_metadata.return_value = {
        "metadata": _meta([("a", "completed"), ("b", "in_progress")]),
    }

    events = WebUISessionProjection(sessions).hydration_events("websocket:chat-1", "chat-1")

    goal_events = [event for event in events if event["event"] == "goal_state"]
    assert len(goal_events) == 1
    assert goal_events[0]["goal_state"]["plan_progress"] == {"completed": 1, "total": 2}
    assert goal_events[0]["goal_state"]["plan"][1] == {"step": "b", "status": "in_progress"}


def test_goal_continuation_prompt_includes_the_plan_only_with_a_live_goal():
    meta = _meta([("a", "completed"), ("b", "in_progress")])

    prompt = _goal_continuation_prompt(meta)

    assert "Plan (1/2 completed)" in prompt and "- Doing: b" in prompt
    assert prompt.index("Active Goal") < prompt.index("Plan (1/2")
    plain = _goal_continuation_prompt({GOAL_STATE_KEY: _GOAL})
    assert "Plan (" not in plain
    goal_less = _goal_continuation_prompt(_meta([("a", "pending")], goal=None))
    assert "Plan (" not in goal_less


def test_fork_drops_plan_state(tmp_path):
    manager = SessionManager(tmp_path)
    source = manager.get_or_create("websocket:source")
    source.metadata["webui"] = True
    source.metadata.update(_meta([("a", "in_progress")]))
    source.add_message("user", "round1")
    source.add_message("assistant", "answer1")
    source.add_message("user", "round2")
    manager.save(source)

    forked = manager.fork_session_before_user_index("websocket:source", "websocket:fork", 1)

    assert forked is not None
    assert forked.metadata["webui"] is True
    assert PLAN_STATE_KEY not in forked.metadata and GOAL_STATE_KEY not in forked.metadata
    assert PLAN_STATE_KEY not in manager.read_session_file("websocket:fork")["metadata"]
    assert PLAN_STATE_KEY in manager.read_session_file("websocket:source")["metadata"]


async def test_mode_resolved_fork_drops_plan_state(_make_full_loop, tmp_path):
    """The session-mode copy path (shared strip set for both source modes) drops plan_state."""
    key = "cli:plan-source"
    loop = await _make_full_loop(tmp_path, keys=(key,))
    assert loop.sessions.upsert_session_metadata(
        key, {**_meta([("a", "in_progress")]), "kept": {"yes": True}}, fsync=True,
    )

    forked = loop.sessions.fork_session_before_user_index(key, "cli:plan-fork", 0)

    assert forked is not None
    assert forked.metadata.get("kept") == {"yes": True}
    assert PLAN_STATE_KEY not in forked.metadata and GOAL_STATE_KEY not in forked.metadata
    assert PLAN_STATE_KEY in loop.sessions.read_session_metadata(key)["metadata"]
