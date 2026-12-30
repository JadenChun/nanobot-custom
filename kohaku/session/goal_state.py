"""Session metadata helpers for explicit sustained goals.

Tools set ``metadata[GOAL_STATE_KEY]``. Reads accept the legacy session key ``thread_goal``
for older sessions. Callers use ``goal_state_runtime_lines``, ``goal_state_ws_blob``, and
``runner_wall_llm_timeout_s`` without importing tool implementations.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, MutableMapping, Sequence, cast

from kohaku.runtime_context import runtime_metadata_value
from kohaku.session.manager import SessionManager

GOAL_STATE_KEY = "goal_state"
PLAN_STATE_KEY = "plan_state"
GOAL_COMMAND = "/goal"
MAX_GOAL_OBJECTIVE_CHARS = 4000
MAX_PLAN_ITEMS = 20
MAX_PLAN_STEP_CHARS = 200
MAX_PLAN_EXPLANATION_CHARS = 300
PLAN_STATUSES = ("pending", "in_progress", "completed")
# Older builds stored the same JSON blob under this key.
_LEGACY_GOAL_STATE_SESSION_KEY = "thread_goal"
_MAX_OBJECTIVE_WS = 600
_MAX_PLAN_STEP_WS = 120
_MAX_PLAN_STEP_RUNTIME = 120
_MAX_PLAN_RUNTIME_CHARS = 900
_PLAN_RUNTIME_PENDING = 3
_PLAN_RUNTIME_COMPLETED = 2


def _session_goal_raw(metadata: Mapping[str, Any] | None) -> Any:
    if not metadata:
        return None
    if GOAL_STATE_KEY in metadata:
        return metadata.get(GOAL_STATE_KEY)
    return metadata.get(_LEGACY_GOAL_STATE_SESSION_KEY)


def discard_legacy_goal_state_key(metadata: MutableMapping[str, Any]) -> None:
    """Remove legacy metadata key after migrating writes to :data:`GOAL_STATE_KEY`."""
    metadata.pop(_LEGACY_GOAL_STATE_SESSION_KEY, None)


def goal_state_raw(metadata: Mapping[str, Any] | None) -> Any:
    """Return the session goal blob under :data:`GOAL_STATE_KEY` or the legacy key."""
    return _session_goal_raw(metadata)


def sustained_goal_active(metadata: Mapping[str, Any] | None) -> bool:
    """True when this session has an active sustained objective."""
    goal = parse_goal_state(goal_state_raw(metadata))
    return isinstance(goal, dict) and goal.get("status") == "active"


def explicit_goal_requested(message_metadata: Mapping[str, Any] | None) -> bool:
    """True when this turn was explicitly started by the ``/goal`` command."""
    if not message_metadata:
        return False
    if message_metadata.get("goal_requested") is True:
        return True
    return str(message_metadata.get("original_command") or "").strip() == GOAL_COMMAND


def sustained_goal_turn(
    metadata: Mapping[str, Any] | None,
    *,
    message_metadata: Mapping[str, Any] | None = None,
) -> bool:
    """True when this turn should use sustained-goal runtime limits."""
    return sustained_goal_active(metadata) or explicit_goal_requested(message_metadata)


def parse_goal_state(blob: Any) -> dict[str, Any] | None:
    if blob is None:
        return None
    if isinstance(blob, dict):
        return cast(dict[str, Any], blob)
    if isinstance(blob, str):
        try:
            parsed = json.loads(blob)
        except json.JSONDecodeError:
            return None
        return cast(dict[str, Any], parsed) if isinstance(parsed, dict) else None
    return None


def goal_state_runtime_lines(metadata: Mapping[str, Any] | None) -> list[str]:
    """Lines appended inside the Runtime Context block when a goal is active."""
    if not metadata:
        return []
    goal = parse_goal_state(_session_goal_raw(metadata))
    if not isinstance(goal, dict) or goal.get("status") != "active":
        return []
    objective = str(goal.get("objective") or "").strip()
    if not objective:
        return ["Goal: active (no objective text stored)."]
    if len(objective) > MAX_GOAL_OBJECTIVE_CHARS:
        objective = objective[:MAX_GOAL_OBJECTIVE_CHARS].rstrip() + "\n… (truncated)"
    out = ["Goal (active):", objective]
    hint = str(goal.get("ui_summary") or "").strip()
    if hint:
        out.append(f"Summary: {hint}")
    return out


def active_goal_runtime_lines(metadata: Mapping[str, Any] | None) -> list[str]:
    """Return the bounded pointer carried by an active goal's current turn."""
    goal = parse_goal_state(_session_goal_raw(metadata))
    if goal is None or goal.get("status") != "active":
        return []

    line = _runtime_line
    identity = goal_identity(goal)
    objective = line(goal.get("objective"), 500) or "(unavailable)"
    step = line(goal.get("current_step") or goal.get("ui_summary"), 120)
    return [
        "Active Goal",
        f"Goal ID: {line(identity, 80)}",
        f"Objective: {objective}",
        f"Current step: {step or 'Continue from the saved context.'}",
    ]


def _runtime_line(value: object, limit: int) -> str:
    encoded = runtime_metadata_value(" ".join(str(value or "").split()))
    return encoded if len(encoded) <= limit else encoded[:limit - 1].rstrip() + "…"


def goal_identity(goal: Mapping[str, Any]) -> str:
    """Stable identity of a goal blob; a replaced goal gets a new one."""
    started = str(goal.get("started_at") or goal.get("objective") or "")
    return str(goal.get("id") or hashlib.sha256(started.encode("utf-8")).hexdigest()[:12])


def current_plan_goal_id(metadata: Mapping[str, Any] | None) -> str | None:
    """Goal identity a plan written now binds to; ``None`` when no goal is live."""
    goal = parse_goal_state(_session_goal_raw(metadata)) if metadata else None
    if isinstance(goal, dict) and goal.get("status") in {"active", "blocked"}:
        return goal_identity(goal)
    return None


def normalize_plan_items(raw: object) -> list[dict[str, str]]:
    """Validated ``{step, status}`` items from stored data; malformed rows are skipped."""
    if not isinstance(raw, list):
        return []
    items: list[dict[str, str]] = []
    for row in cast(list[object], raw):
        if not isinstance(row, dict):
            continue
        fields = cast(dict[str, object], row)
        step, status = fields.get("step"), fields.get("status")
        if not isinstance(step, str) or status not in PLAN_STATUSES:
            continue
        step = " ".join(step.split())
        if step:
            items.append({"step": step, "status": cast(str, status)})
        if len(items) >= MAX_PLAN_ITEMS:
            break
    return items


def plan_state_items(metadata: Mapping[str, Any] | None) -> list[dict[str, str]]:
    """Plan items for the live goal; a plan bound to another goal is stale and ignored."""
    if not metadata:
        return []
    state = metadata.get(PLAN_STATE_KEY)
    if not isinstance(state, dict):
        return []
    fields = cast(dict[str, object], state)
    if fields.get("goal_id") != current_plan_goal_id(metadata):
        return []
    return normalize_plan_items(fields.get("items"))


def plan_progress(items: Sequence[Mapping[str, str]]) -> tuple[int, int]:
    """Return ``(completed, total)`` for plan items."""
    return sum(1 for item in items if item["status"] == "completed"), len(items)


def plan_current_step(items: Sequence[Mapping[str, str]]) -> str | None:
    """In-progress step, else the first pending step, else ``None`` (all completed)."""
    for wanted in ("in_progress", "pending"):
        for item in items:
            if item["status"] == wanted:
                return item["step"]
    return None


def active_plan_runtime_lines(
    metadata: Mapping[str, Any] | None, *, steering: bool = False,
) -> list[str]:
    """Bounded plan view: progress header, in-progress step, next 3 pending, last 2 done.

    Steering needs the full checklist for replacement. In the compact view,
    each step is capped at 120 characters and the whole block at 900. When the budget
    runs out, lines are dropped in the order: oldest completed, furthest pending.
    """
    items = plan_state_items(metadata)
    if not items:
        return []
    if steering:
        return [
            "Check the new instruction against the current checklist before continuing.",
            "If the approach changes, revise the full checklist and retain valid results.",
            *(f"- {item['status']}: {_runtime_line(item['step'], MAX_PLAN_STEP_CHARS)}"
              for item in items),
        ]
    done, total = plan_progress(items)
    header = f"Plan ({done}/{total} completed)"
    in_progress = [item for item in items if item["status"] == "in_progress"][:1]
    pending = [item for item in items if item["status"] == "pending"]
    completed = [item for item in items if item["status"] == "completed"]
    # Priority order decides what survives the character budget.
    ranked: list[tuple[str, dict[str, str]]] = [
        *(("Doing", item) for item in in_progress),
        *(("Next", item) for item in pending[:_PLAN_RUNTIME_PENDING]),
        *(("Done", item) for item in reversed(completed[-_PLAN_RUNTIME_COMPLETED:])),
    ]
    budget = _MAX_PLAN_RUNTIME_CHARS - len(header)
    kept: dict[str, list[str]] = {"Done": [], "Doing": [], "Next": []}
    for label, item in ranked:
        text = f"- {label}: {_runtime_line(item['step'], _MAX_PLAN_STEP_RUNTIME)}"
        budget -= len(text) + 1
        if budget < 0:
            break
        kept[label].append(text)
    # Show finished work (oldest first), then current work, then what is next.
    return [header, *reversed(kept["Done"]), *kept["Doing"], *kept["Next"]]


def goal_state_ws_blob(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    """JSON-safe snapshot for WebSocket ``goal_state`` events (one chat_id per frame)."""
    goal = parse_goal_state(_session_goal_raw(metadata)) if metadata else None
    if isinstance(goal, dict) and goal.get("status") in {"active", "blocked"}:
        status = str(goal.get("status"))
        objective = str(goal.get("objective") or "").strip()
        if len(objective) > _MAX_OBJECTIVE_WS:
            objective = objective[:_MAX_OBJECTIVE_WS].rstrip() + "…"
        summary = str(goal.get("ui_summary") or "").strip()[:120]
        blob: dict[str, Any] = {"active": status == "active", "status": status}
        if summary:
            blob["ui_summary"] = summary
        if objective:
            blob["objective"] = objective
        recap = str(goal.get("recap") or "").strip()[:240]
        if recap:
            blob["recap"] = recap
    else:
        blob = {"active": False}
        state = metadata.get(PLAN_STATE_KEY) if metadata else None
        if isinstance(state, dict):
            turn = cast(dict[str, object], state).get("turn_id")
            if isinstance(turn, str) and turn:
                blob["plan_turn_id"] = turn
    revision = metadata.get("plan_revision") if metadata else None
    if type(revision) is int:
        blob["plan_revision"] = revision
    plan = plan_state_items(metadata) if "status" in blob or "plan_turn_id" in blob else []
    if plan:
        done, total = plan_progress(plan)
        blob["plan"] = [
            {"step": _bounded(item["step"], _MAX_PLAN_STEP_WS), "status": item["status"]}
            for item in plan
        ]
        blob["plan_progress"] = {"completed": done, "total": total}
    return blob


def _bounded(value: str, limit: int) -> str:
    return value if len(value) <= limit else value[:limit - 1].rstrip() + "…"


def runner_wall_llm_timeout_s(
    sessions: SessionManager,
    session_key: str | None,
    *,
    metadata: Mapping[str, Any] | None = None,
    message_metadata: Mapping[str, Any] | None = None,
) -> float | None:
    """Wall-clock cap for :class:`~kohaku.agent.runner.AgentRunner` when streaming an LLM.

    Returns ``0.0`` to disable ``asyncio.wait_for`` around the request when this is a
    sustained-goal turn; ``None`` means use ``KOHAKU_LLM_TIMEOUT_S``. Pass in-memory
    ``metadata`` when the caller already holds :attr:`~kohaku.session.manager.Session.metadata`
    for this turn.
    """
    meta: Mapping[str, Any] | None = metadata
    if meta is None and session_key:
        meta = sessions.get_or_create(session_key).metadata
    return 0.0 if sustained_goal_turn(meta, message_metadata=message_metadata) else None
