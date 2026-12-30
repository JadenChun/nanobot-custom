"""Sustained-goal tools with explicit user opt-in at the execution boundary."""

# pyright: reportIncompatibleMethodOverride=false

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from copy import deepcopy
from datetime import datetime
from time import time_ns
from typing import TYPE_CHECKING, Any

from kohaku.agent.goal_permission import (
    goal_mutation_allowed,
    revoke_goal_mutation_permission,
)
from kohaku.agent.tools.base import Tool, ToolResult, tool_parameters
from kohaku.agent.tools.context import RequestContext, ToolContext, current_request_context
from kohaku.agent.tools.schema import StringSchema, tool_parameters_schema
from kohaku.bus.queue import MessageBus
from kohaku.bus.runtime_events import GoalStateChanged, PlanStateChanged, RuntimeEventContext
from kohaku.runtime_context import RuntimeContextBlock, wrap_runtime_context_lines
from kohaku.session.goal_state import (
    GOAL_STATE_KEY,
    MAX_GOAL_OBJECTIVE_CHARS,
    PLAN_STATE_KEY,
    active_goal_runtime_lines,
    active_plan_runtime_lines,
    discard_legacy_goal_state_key,
    explicit_goal_requested,
    goal_state_raw,
    parse_goal_state,
    plan_progress,
    plan_state_items,
    sustained_goal_active,
)
from kohaku.session.manager import SessionWriteConflict
from kohaku.session.turn_continuation import reset_goal_continuation_rounds
from kohaku.utils.prompt_templates import render_template
from kohaku.webui.metadata import WEBUI_REQUEST_INTENT_METADATA_KEY, WEBUI_TURN_METADATA_KEY

if TYPE_CHECKING:
    from kohaku.session.manager import Session, SessionManager


_GOAL_ACTIONS = ("complete", "cancel", "block", "replace")
_CREATE_UNAVAILABLE_ERROR = (
    "Error: create_goal is unavailable for this turn. Ask the user to submit the complete "
    "objective as `/goal <task>`."
)
_REPLACE_UNAVAILABLE_ERROR = (
    "Error: replacing the goal is unavailable for this turn. Ask the user to submit the "
    "replacement objective as `/goal <task>`."
)


def iso_now() -> str:
    return datetime.now().isoformat()


class GoalToolsMixin:
    """Shared routing context and session lookup."""

    def __init__(
        self,
        sessions: SessionManager,
        bus: MessageBus | None = None,
    ) -> None:
        self._sessions = sessions
        self._bus = bus

    def _session(self):
        request_ctx = current_request_context()
        if request_ctx is None or not request_ctx.persistent_session:
            return None
        key = request_ctx.session_key
        if not key:
            return None
        return self._sessions.get_or_create(key)

    def _goal_mutation_allowed(self) -> bool:
        return current_request_context() is not None and goal_mutation_allowed()

    def _save_goal_state(
        self,
        sess: Session,
        blob: dict[str, Any],
        *,
        reset_continuation: bool = False,
        drop_plan: bool = False,
    ) -> None:
        """Commit ``blob``; ``drop_plan`` removes plan_state in the same commit."""
        self._save_metadata(
            sess,
            {GOAL_STATE_KEY: blob},
            drop=(PLAN_STATE_KEY,) if drop_plan else (),
            reset_continuation=reset_continuation,
        )

    def _save_metadata(
        self,
        sess: Session,
        updates: dict[str, Any],
        *,
        drop: Collection[str] = (),
        reset_continuation: bool = False,
    ) -> None:
        """Apply goal/plan metadata in one commit, restoring the session if it fails."""
        previous_metadata = deepcopy(sess.metadata)
        # Order WebSocket snapshots, including clears, across reconnects.
        request = current_request_context()
        if request and request.channel == "websocket" and (
            request.turn_id or request.metadata.get(WEBUI_TURN_METADATA_KEY)
        ):
            previous = previous_metadata.get("plan_revision")
            updates["plan_revision"] = max(
                time_ns() // 1000, previous + 1 if type(previous) is int else 0,
            )
        sess.metadata.update(updates)
        for name in drop:
            sess.metadata.pop(name, None)
        if GOAL_STATE_KEY in updates:
            discard_legacy_goal_state_key(sess.metadata)
        if reset_continuation:
            reset_goal_continuation_rounds(sess.metadata)
        try:
            if request is not None and request.source_state is not None:
                self._save_source_metadata(sess, previous_metadata, request, tuple(updates))
            else:
                self._sessions.save(sess)
        except BaseException:
            sess.metadata.clear()
            sess.metadata.update(previous_metadata)
            raise

    def _save_source_metadata(
        self,
        session: Session,
        previous_metadata: dict[str, Any],
        request: RequestContext,
        keys: Collection[str],
    ) -> None:
        """Commit only the named goal/plan metadata under the current canonical turn owner."""
        from kohaku.agent.delegation import current_turn_context

        turn = current_turn_context()
        writer = turn.source_writer if turn is not None else None
        expected = request.source_state
        if writer is None or expected is None or writer.owner.key != session.key:
            raise SessionWriteConflict()
        writer.owner.validate_dispatch()
        if not writer.owner.read_snapshot().state.same_origin(expected):
            raise SessionWriteConflict()
        removals = previous_metadata.keys() - session.metadata.keys()
        if not self._sessions.upsert_session_metadata(
            session.key, {name: session.metadata[name] for name in keys},
            removals=removals, fsync=True,
        ):
            raise SessionWriteConflict()

    async def _publish_goal_state_changed(self, metadata: dict[str, Any]) -> None:
        bus = self._bus
        rc = current_request_context()
        if bus is None or rc is None:
            return
        cid = (rc.chat_id or "").strip()
        if not cid:
            return
        await bus.publish(
            GoalStateChanged(
                context=RuntimeEventContext(
                    channel=rc.channel,
                    chat_id=cid,
                    session_key=rc.session_key or f"{rc.channel}:{cid}",
                    metadata=dict(rc.metadata or {}),
                ),
                session_metadata=dict(metadata),
            )
        )

    async def _publish_plan_state_changed(
        self,
        *,
        items: Sequence[Mapping[str, str]],
        goal_id: str | None,
        cleared: bool,
    ) -> None:
        bus = self._bus
        rc = current_request_context()
        if bus is None or rc is None:
            return
        cid = (rc.chat_id or "").strip()
        session_key = rc.session_key or (f"{rc.channel}:{cid}" if cid else "")
        if not session_key:
            return
        from kohaku.agent.delegation import current_turn_context

        turn = current_turn_context()
        source_state = rc.source_state
        if source_state is None and turn is not None:
            owner = getattr(turn, "execution_owner", None)
            if owner is not None:
                try:
                    source_state = owner.read_snapshot().state
                except Exception:
                    source_state = None
        store_identity = getattr(source_state, "store_identity", None)
        incarnation = getattr(source_state, "incarnation", None)
        generation = getattr(source_state, "generation", None)
        raw_turn_id = (rc.metadata or {}).get(WEBUI_TURN_METADATA_KEY)
        turn_id = raw_turn_id if isinstance(raw_turn_id, str) and raw_turn_id else None
        raw_run_id = getattr(turn, "run_id", None) if turn is not None else None
        run_id = raw_run_id if isinstance(raw_run_id, str) and raw_run_id else None
        await bus.publish(
            PlanStateChanged(
                context=RuntimeEventContext(
                    channel=rc.channel,
                    chat_id=cid,
                    session_key=session_key,
                    metadata=dict(rc.metadata or {}),
                ),
                items=tuple(dict(item) for item in items),
                cleared=cleared,
                goal_id=goal_id,
                store_identity=store_identity if isinstance(store_identity, str) else None,
                incarnation=incarnation if isinstance(incarnation, str) else None,
                generation=generation if type(generation) is int else None,
                turn_id=turn_id,
                run_id=run_id,
            )
        )


@tool_parameters(
    tool_parameters_schema(
        objective=StringSchema(
            "The sustained objective for this session. It may consolidate a plan from earlier "
            "discussion, but must be self-contained, bounded, safe under repetition, and "
            "explicit about done-ness.",
            min_length=1,
            max_length=MAX_GOAL_OBJECTIVE_CHARS,
        ),
        ui_summary=StringSchema(
            "Optional one-line display label for session lists and logs. It is not load-bearing.",
            max_length=120,
            nullable=True,
        ),
        required=["objective"],
    )
)
class CreateGoalTool(Tool, GoalToolsMixin):
    exposure = "deferred"
    namespace = "goals"
    search_keywords = ("goal", "sustained task", "long-running objective")
    """Create one explicit sustained objective for the current session."""

    def __init__(
        self,
        sessions: SessionManager,
        bus: MessageBus | None = None,
    ) -> None:
        GoalToolsMixin.__init__(self, sessions, bus)

    @classmethod
    def create(cls, ctx: ToolContext) -> Tool:
        sess = ctx.sessions
        if sess is None:
            raise RuntimeError("CreateGoalTool requires an initialized session manager")
        return cls(
            sessions=sess,
            bus=ctx.bus,
        )

    @classmethod
    def enabled(cls, ctx: ToolContext) -> bool:
        return ctx.sessions is not None

    @property
    def name(self) -> str:
        return "create_goal"

    @property
    def description(self) -> str:
        return (
            "Create one sustained goal for the current session when Goal Runtime Guidance asks "
            "you to record it. Consolidate relevant prior discussion into a durable objective "
            "that is self-contained, bounded, safe under repetition, and explicit about "
            "completion criteria. Do not retry after a successful creation."
        )

    def runtime_context_provider(self):
        return self._provide_runtime_context

    async def _provide_runtime_context(
        self,
        request: RequestContext,
    ) -> RuntimeContextBlock | None:
        if not request.session_key or not request.persistent_session:
            return None
        session = self._sessions.get_or_create(request.session_key)
        goal_start_requested = explicit_goal_requested(request.metadata)
        goal_active = sustained_goal_active(session.metadata)
        if not goal_start_requested and not goal_active:
            return None

        guidance = render_template(
            "agent/goal_runtime.md",
            strip=True,
            goal_start_requested=goal_start_requested,
            goal_active=goal_active,
        ) if goal_start_requested else ""
        state_lines = active_goal_runtime_lines(session.metadata)
        if goal_active:
            steering = request.metadata.get(WEBUI_REQUEST_INTENT_METADATA_KEY) == "steer"
            state_lines.extend(active_plan_runtime_lines(session.metadata, steering=steering))
        state = wrap_runtime_context_lines(state_lines)
        content = "\n\n".join(part for part in (guidance, state) if part)
        return RuntimeContextBlock(
            source="goal", content=content,
            retention="ephemeral_body" if goal_start_requested else "turn_only",
        )

    async def execute(
        self,
        objective: str,
        ui_summary: str | None = None,
        **kwargs: Any,
    ) -> str:
        sess = self._session()
        if sess is None:
            return ToolResult.error(
                "Error: create_goal requires an active chat session (missing routing context)."
            )
        if not self._goal_mutation_allowed():
            return ToolResult.error(_CREATE_UNAVAILABLE_ERROR)
        prior = parse_goal_state(goal_state_raw(sess.metadata))
        if isinstance(prior, dict) and prior.get("status") == "active":
            return ToolResult.error(
                "Error: a sustained goal is already active. Use update_goal with "
                "action='replace' only if the user explicitly changes the objective."
            )

        objective_text = objective.strip()
        if not objective_text:
            return ToolResult.error("Error: objective must not be empty.")
        if len(objective_text) > MAX_GOAL_OBJECTIVE_CHARS:
            return ToolResult.error(
                f"Error: objective must not exceed {MAX_GOAL_OBJECTIVE_CHARS} characters."
            )
        summary = (ui_summary or "").strip()[:120]
        blob = {
            "status": "active",
            "objective": objective_text,
            "ui_summary": summary,
            "started_at": iso_now(),
        }
        self._save_goal_state(sess, blob, reset_continuation=True, drop_plan=True)
        await self._publish_goal_state_changed(sess.metadata)
        await self._publish_plan_state_changed(items=(), goal_id=None, cleared=True)
        extra = f"\nSummary line: {summary}" if summary else ""
        return (
            "Goal recorded. Keep working toward the objective using ordinary tools. "
            "When fully done and verified, call update_goal with action='complete'."
            f"{extra}"
        )


@tool_parameters(
    tool_parameters_schema(
        action=StringSchema(
            "How to update the active goal.",
            enum=_GOAL_ACTIONS,
        ),
        recap=StringSchema(
            "Brief honest recap for the user. Required in practice for complete, cancel, and block.",
            max_length=8000,
            nullable=True,
        ),
        objective=StringSchema(
            "Replacement objective. Required only when action is 'replace'; make it durable, "
            "self-contained, bounded, and explicit about done-ness.",
            max_length=MAX_GOAL_OBJECTIVE_CHARS,
            nullable=True,
        ),
        ui_summary=StringSchema(
            "Optional one-line display label for a replacement goal.",
            max_length=120,
            nullable=True,
        ),
        required=["action"],
    )
)
class UpdateGoalTool(Tool, GoalToolsMixin):
    exposure = "deferred"
    namespace = "goals"
    search_keywords = ("goal", "complete objective", "progress")
    """Complete, cancel, block, or replace the active sustained goal."""

    def __init__(
        self,
        sessions: SessionManager,
        bus: MessageBus | None = None,
    ) -> None:
        GoalToolsMixin.__init__(self, sessions, bus)

    @classmethod
    def create(cls, ctx: ToolContext) -> Tool:
        sess = ctx.sessions
        if sess is None:
            raise RuntimeError("UpdateGoalTool requires an initialized session manager")
        return cls(
            sessions=sess,
            bus=ctx.bus,
        )

    @classmethod
    def enabled(cls, ctx: ToolContext) -> bool:
        return ctx.sessions is not None

    @property
    def name(self) -> str:
        return "update_goal"

    @property
    def description(self) -> str:
        return (
            "Update the active sustained goal. Use action='complete' only after the objective "
            "is actually achieved and verified. Use action='cancel' when the user cancels, "
            "action='block' when progress is genuinely blocked, and action='replace' only when "
            "the requested objective changes."
        )

    async def execute(
        self,
        action: str,
        recap: str | None = None,
        objective: str | None = None,
        ui_summary: str | None = None,
        **kwargs: Any,
    ) -> str:
        sess = self._session()
        if sess is None:
            return ToolResult.error("Error: update_goal requires an active chat session.")
        prior = parse_goal_state(goal_state_raw(sess.metadata))
        if not isinstance(prior, dict) or prior.get("status") != "active":
            return "No active goal to update."

        normalized = (action or "").strip().lower()
        if normalized not in _GOAL_ACTIONS:
            return ToolResult.error(
                "Error: action must be one of complete, cancel, block, or replace."
            )

        if normalized == "replace":
            if not self._goal_mutation_allowed():
                return ToolResult.error(_REPLACE_UNAVAILABLE_ERROR)
            objective_text = (objective or "").strip()
            if not objective_text:
                return ToolResult.error(
                    "Error: update_goal action='replace' requires a replacement objective."
                )
            if len(objective_text) > MAX_GOAL_OBJECTIVE_CHARS:
                return ToolResult.error(
                    f"Error: objective must not exceed {MAX_GOAL_OBJECTIVE_CHARS} characters."
                )
            summary = (ui_summary or "").strip()[:120]
            blob = {
                "status": "active",
                "objective": objective_text,
                "ui_summary": summary,
                "started_at": iso_now(),
                "replaced_at": iso_now(),
                "previous_objective": str(prior.get("objective") or ""),
                "recap": (recap or "").strip(),
            }
            self._save_goal_state(sess, blob, reset_continuation=True, drop_plan=True)
            await self._publish_goal_state_changed(sess.metadata)
            await self._publish_plan_state_changed(items=(), goal_id=None, cleared=True)
            extra = f"\nSummary line: {summary}" if summary else ""
            return "Goal replaced. Continue toward the new objective using ordinary tools." + extra

        ended = iso_now()
        status = {
            "complete": "completed",
            "cancel": "cancelled",
            "block": "blocked",
        }[normalized]
        blob = {
            **prior,
            "status": status,
            "ended_at": ended,
            "recap": (recap or "").strip(),
        }
        if normalized == "complete":
            blob["completed_at"] = ended
        steps = plan_state_items(sess.metadata)
        # A blocked goal keeps its checklist for when work resumes; the others end it.
        drop_plan = normalized != "block"
        self._save_goal_state(sess, blob, drop_plan=drop_plan)
        revoke_goal_mutation_permission()
        await self._publish_goal_state_changed(sess.metadata)
        if drop_plan:
            await self._publish_plan_state_changed(items=(), goal_id=None, cleared=True)

        tail = (recap or "").strip()
        label = {
            "complete": "complete",
            "cancel": "cancelled",
            "block": "blocked",
        }[normalized]
        progress = ""
        if steps:
            done, total = plan_progress(steps)
            progress = f" Plan: {done}/{total} steps completed."
        if tail:
            return f"Goal marked {label} ({ended}).{progress} Recap:\n{tail}"
        return f"Goal marked {label} ({ended}).{progress}"
