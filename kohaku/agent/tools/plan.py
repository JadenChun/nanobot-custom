"""Live plan checklist for sustained goals (``update_plan``)."""

# pyright: reportIncompatibleMethodOverride=false

from __future__ import annotations

from typing import Any, Literal, cast

from kohaku.agent.tools.base import Tool, ToolResult, tool_parameters
from kohaku.agent.tools.context import RequestContext, ToolContext
from kohaku.agent.tools.long_task import GoalToolsMixin, iso_now
from kohaku.agent.tools.schema import (
    ArraySchema,
    ObjectSchema,
    StringSchema,
    tool_parameters_schema,
)
from kohaku.bus.queue import MessageBus
from kohaku.config_base import Base
from kohaku.runtime_context import RuntimeContextBlock, wrap_runtime_context_lines
from kohaku.session.goal_state import (
    GOAL_STATE_KEY,
    MAX_PLAN_EXPLANATION_CHARS,
    MAX_PLAN_ITEMS,
    MAX_PLAN_STEP_CHARS,
    PLAN_STATE_KEY,
    PLAN_STATUSES,
    active_plan_runtime_lines,
    current_plan_goal_id,
    explicit_goal_requested,
    goal_state_raw,
    parse_goal_state,
    plan_current_step,
    plan_progress,
    sustained_goal_active,
)
from kohaku.session.manager import SessionManager

PlanMode = Literal["auto", "on", "off"]

_NO_SESSION_ERROR = "Error: update_plan requires an active chat session."


class PlanToolConfig(Base):
    """``tools.plan``: when the ``update_plan`` checklist tool is available.

    - ``auto``: offered while a sustained goal is active or being requested.
    - ``on``: offered on every persistent-session turn.
    - ``off``: not registered, so neither the tool nor its guidance reaches the prompt.
    """

    mode: PlanMode = "auto"


def _validate_plan(plan: object, explanation: object) -> tuple[list[dict[str, str]], str] | str:
    """Return normalized ``(items, explanation)`` or a one-line error. Never repairs input."""
    note = ""
    if explanation is not None:
        if not isinstance(explanation, str):
            return "Error: explanation must be a string."
        note = " ".join(explanation.split())
        if len(note) > MAX_PLAN_EXPLANATION_CHARS:
            return (
                f"Error: explanation is {len(note)} characters; "
                f"shorten it to at most {MAX_PLAN_EXPLANATION_CHARS}."
            )
    if not isinstance(plan, list):
        return "Error: plan must be a list of {step, status} items; send [] to clear it."
    rows = cast(list[object], plan)
    if len(rows) > MAX_PLAN_ITEMS:
        return (
            f"Error: plan has {len(rows)} steps; merge them into at most {MAX_PLAN_ITEMS} "
            "outcome-level steps and resend the full plan."
        )
    items: list[dict[str, str]] = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            return f"Error: plan item {index} must be an object with step and status."
        fields = cast(dict[str, object], row)
        step, status = fields.get("step"), fields.get("status")
        if not isinstance(step, str) or not " ".join(step.split()):
            return f"Error: plan item {index} needs a non-empty step."
        text = " ".join(step.split())
        if len(text) > MAX_PLAN_STEP_CHARS:
            return (
                f"Error: plan item {index} is {len(text)} characters; "
                f"shorten the step to at most {MAX_PLAN_STEP_CHARS}."
            )
        if status not in PLAN_STATUSES:
            return (
                f"Error: plan item {index} status must be one of "
                f"{', '.join(PLAN_STATUSES)}."
            )
        items.append({"step": text, "status": cast(str, status)})
    if sum(1 for item in items if item["status"] == "in_progress") > 1:
        return (
            "Error: at most one step may be in_progress; mark the others pending or "
            "completed and resend the full plan."
        )
    return items, note


@tool_parameters(
    tool_parameters_schema(
        explanation=StringSchema(
            "Optional note on why the plan changed.",
            nullable=True,
        ),
        plan=ArraySchema(
            ObjectSchema(
                step=StringSchema("Outcome-level step."),
                status=StringSchema("Step state.", enum=PLAN_STATUSES),
                required=["step", "status"],
                additional_properties=False,
            ),
            description="The complete plan. It replaces the stored plan; send [] to clear it.",
        ),
        required=["plan"],
    )
)
class UpdatePlanTool(Tool, GoalToolsMixin):
    """Record the live step checklist for the current sustained goal."""

    exposure = "deferred"
    namespace = "goals"
    search_keywords = ("plan", "checklist", "progress", "todo", "steps")

    def __init__(
        self,
        sessions: SessionManager,
        bus: MessageBus | None = None,
        *,
        mode: PlanMode = "auto",
    ) -> None:
        GoalToolsMixin.__init__(self, sessions, bus)
        self._mode: PlanMode = mode

    @classmethod
    def create(cls, ctx: ToolContext) -> Tool:
        sess = ctx.sessions
        if sess is None:
            raise RuntimeError("UpdatePlanTool requires an initialized session manager")
        return cls(sessions=sess, bus=ctx.bus, mode=ctx.config.plan.mode)

    @classmethod
    def enabled(cls, ctx: ToolContext) -> bool:
        return ctx.sessions is not None and ctx.config.plan.mode != "off"

    @property
    def name(self) -> str:
        return "update_plan"

    @property
    def description(self) -> str:
        return (
            "Use for multi-step work that will span many tool calls or may be resumed after "
            "compaction: write 3-8 outcome-level steps, keep exactly one in_progress, and mark "
            "steps completed as soon as they are verified. Skip it for single-step or quick "
            "tasks, and do not update it after every tool call. For a design or plan the user "
            'should review, use publish_artifact(kind="plan") instead.'
        )

    def runtime_context_provider(self):
        # Under auto, the goal's own block already carries the plan lines.
        return self._provide_runtime_context if self._mode == "on" else None

    async def _provide_runtime_context(
        self,
        request: RequestContext,
    ) -> RuntimeContextBlock | None:
        if not request.session_key or not request.persistent_session:
            return None
        metadata = self._sessions.get_or_create(request.session_key).metadata
        if explicit_goal_requested(request.metadata) or sustained_goal_active(metadata):
            return None
        lines = active_plan_runtime_lines(metadata)
        if not lines:
            return None
        return RuntimeContextBlock(
            source="plan", content=wrap_runtime_context_lines(lines), retention="turn_only",
        )

    async def execute(
        self,
        plan: list[dict[str, str]],
        explanation: str | None = None,
        **kwargs: Any,
    ) -> str:
        sess = self._session()
        if sess is None:
            return ToolResult.error(_NO_SESSION_ERROR)
        checked = _validate_plan(plan, explanation)
        if isinstance(checked, str):
            return ToolResult.error(checked)
        items, note = checked

        updates: dict[str, Any] = {}
        drop: tuple[str, ...] = ()
        goal_id = current_plan_goal_id(sess.metadata)
        if items:
            updates[PLAN_STATE_KEY] = {
                "goal_id": goal_id,
                "items": items,
                "explanation": note,
                "updated_at": iso_now(),
            }
        else:
            drop = (PLAN_STATE_KEY,)
        goal = parse_goal_state(goal_state_raw(sess.metadata))
        if isinstance(goal, dict) and goal.get("status") == "active":
            blob = {key: value for key, value in goal.items() if key != "current_step"}
            step = plan_current_step(items)
            if step:
                blob["current_step"] = step
            updates[GOAL_STATE_KEY] = blob
        self._save_metadata(sess, updates, drop=drop)
        await self._publish_goal_state_changed(sess.metadata)
        await self._publish_plan_state_changed(
            items=items,
            goal_id=goal_id if items else None,
            cleared=not items,
        )

        if not items:
            return "Plan cleared."
        done, total = plan_progress(items)
        return f"Plan updated ({done}/{total} completed)."
