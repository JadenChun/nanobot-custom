"""Deferred read-only tools for searching and restoring current-session history."""

# pyright: reportIncompatibleMethodOverride=false

from __future__ import annotations

import asyncio
import json
from typing import Any

from kohaku.agent.tools.base import Tool, ToolResult, tool_parameters
from kohaku.agent.tools.context import ToolContext, current_request_session_key
from kohaku.agent.tools.schema import (
    BooleanSchema,
    IntegerSchema,
    StringSchema,
    tool_parameters_schema,
)
from kohaku.session.history_retrieval import (
    DEFAULT_SEARCH_LIMIT,
    DEFAULT_SPAN_LIMIT,
    MAX_SEARCH_LIMIT,
    MAX_SPAN_LIMIT,
    load_session_history,
    read_history_span,
    search_history,
)
from kohaku.session.manager import SessionManager


class _CurrentSessionHistoryTool(Tool):
    exposure = "deferred"
    namespace = "sessions"

    def __init__(self, sessions: SessionManager) -> None:
        self._sessions = sessions

    @classmethod
    def create(cls, ctx: ToolContext) -> Tool:
        if ctx.sessions is None:
            raise RuntimeError(f"{cls.__name__} requires an initialized session manager")
        return cls(ctx.sessions)

    @classmethod
    def enabled(cls, ctx: ToolContext) -> bool:
        return ctx.sessions is not None

    @property
    def read_only(self) -> bool:
        return True

    @property
    def concurrency_safe(self) -> bool:
        return True


@tool_parameters(
    tool_parameters_schema(
        query=StringSchema(
            "Literal search terms to find in earlier or compacted messages of the current session.",
            min_length=1,
            max_length=500,
        ),
        compacted_only=BooleanSchema(
            description="When true, search only messages already folded by context compaction.",
            default=False,
        ),
        role=StringSchema(
            "Optional role filter.",
            enum=["user", "assistant", "tool"],
        ),
        limit=IntegerSchema(
            description=f"Maximum matches to return (1-{MAX_SEARCH_LIMIT}, default {DEFAULT_SEARCH_LIMIT}).",
            minimum=1,
            maximum=MAX_SEARCH_LIMIT,
        ),
        required=["query"],
    )
)
class SearchSessionHistoryTool(_CurrentSessionHistoryTool):
    """Search persisted canonical history of the current session, including compacted turns."""

    search_keywords = (
        "search history",
        "compacted",
        "compaction",
        "decompress",
        "earlier turn",
        "previous message",
        "recall",
        "session history",
    )

    @property
    def name(self) -> str:
        return "search_session_history"

    @property
    def description(self) -> str:
        return (
            "Search earlier messages in the current conversation—including turns already folded "
            "by context compaction—to recover exact error messages, decisions, file paths, or "
            "tool outputs without guessing. Returns bounded excerpts with index and event_id "
            "handles; call read_history_span to inspect full verbatim turns."
        )

    async def execute(
        self,
        query: str,
        compacted_only: bool = False,
        role: str | None = None,
        limit: int = DEFAULT_SEARCH_LIMIT,
        **kwargs: Any,
    ) -> str:
        session_key = current_request_session_key()
        if not session_key:
            return ToolResult.error("Error: search_session_history requires an active session")
        view = await asyncio.to_thread(load_session_history, self._sessions, session_key)
        if view is None:
            return ToolResult.error("Error: no persisted history is available for the current session")
        try:
            payload = search_history(
                view,
                query=query,
                compacted_only=compacted_only,
                role=role,
                limit=limit,
            )
        except ValueError as exc:
            return ToolResult.error(f"Error: {exc}")
        return json.dumps(payload, ensure_ascii=False)


@tool_parameters(
    tool_parameters_schema(
        start_event_id=StringSchema(
            "Starting event_id handle returned by search_session_history.",
            min_length=1,
            max_length=128,
        ),
        end_event_id=StringSchema(
            "Optional inclusive ending event_id handle.",
            min_length=1,
            max_length=128,
        ),
        start_index=IntegerSchema(
            description="Starting 0-based visible message index (alternative to start_event_id).",
            minimum=0,
        ),
        end_index=IntegerSchema(
            description="Optional inclusive ending 0-based visible message index.",
            minimum=0,
        ),
        limit=IntegerSchema(
            description=f"Maximum messages to return (1-{MAX_SPAN_LIMIT}, default {DEFAULT_SPAN_LIMIT}).",
            minimum=1,
            maximum=MAX_SPAN_LIMIT,
        ),
        required=[],
    )
)
class ReadHistorySpanTool(_CurrentSessionHistoryTool):
    """Restore a bounded verbatim span of messages from the current session's history."""

    search_keywords = (
        "read history",
        "decompress",
        "compacted",
        "compaction",
        "restore context",
        "event span",
        "verbatim history",
    )

    @property
    def name(self) -> str:
        return "read_history_span"

    @property
    def description(self) -> str:
        return (
            "Read a bounded verbatim slice of earlier messages from the current conversation "
            "(including compacted turns) using start_event_id/end_event_id or "
            "start_index/end_index handles from search_session_history."
        )

    async def execute(
        self,
        start_event_id: str | None = None,
        end_event_id: str | None = None,
        start_index: int | None = None,
        end_index: int | None = None,
        limit: int = DEFAULT_SPAN_LIMIT,
        **kwargs: Any,
    ) -> str:
        session_key = current_request_session_key()
        if not session_key:
            return ToolResult.error("Error: read_history_span requires an active session")
        view = await asyncio.to_thread(load_session_history, self._sessions, session_key)
        if view is None:
            return ToolResult.error("Error: no persisted history is available for the current session")
        try:
            payload = read_history_span(
                view,
                start_event_id=start_event_id,
                end_event_id=end_event_id,
                start_index=start_index,
                end_index=end_index,
                limit=limit,
            )
        except ValueError as exc:
            return ToolResult.error(f"Error: {exc}")
        return json.dumps(payload, ensure_ascii=False)
