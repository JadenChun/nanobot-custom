"""Tests for read-only current-session history search and bounded span retrieval."""

from __future__ import annotations

import json
from contextlib import AbstractContextManager
from typing import Any

import pytest

from kohaku.agent.tools.context import RequestContext, request_context
from kohaku.agent.tools.loader import ToolLoader
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.agent.tools.session_history import ReadHistorySpanTool, SearchSessionHistoryTool
from kohaku.context.tool_surface import ToolSurface
from kohaku.session.history_retrieval import (
    UNTRUSTED_HISTORY_NOTICE,
    extract_canonical_history,
    read_history_span,
    search_history,
)
from kohaku.session.history_visibility import HIDDEN_HISTORY_META
from kohaku.session.manager import SessionManager
from kohaku.session.source_store import SourceSnapshot, SourceState
from kohaku.session.summary import SUMMARY_CONTINUATION_TEXT


def _decode(value: str) -> dict[str, Any]:
    return json.loads(str(value))


def _session_ctx(session_key: str = "websocket:active") -> AbstractContextManager[RequestContext]:
    return request_context(
        RequestContext(
            channel="websocket",
            chat_id=session_key.removeprefix("websocket:"),
            session_key=session_key,
        )
    )


def _canonical_snapshot_with_compaction() -> SourceSnapshot:
    events: list[dict[str, Any]] = [
        {
            "_event_id": "evt-001",
            "role": "user",
            "content": "Investigate why cache_hit_rate dropped after commit abc123.",
            "timestamp": "2027-01-01T10:00:00+00:00",
        },
        {
            "_event_id": "evt-002",
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "exec",
                        "arguments": json.dumps({"command": "pytest -k cache_hit_rate"}),
                    },
                }
            ],
            "timestamp": "2027-01-01T10:00:05+00:00",
        },
        {
            "_event_id": "evt-003",
            "role": "tool",
            "tool_call_id": "call-1",
            "name": "exec",
            "content": "FAILED: E_PREFIX_MISMATCH expected=0.97 actual=0.41 in compaction.py",
            "timestamp": "2027-01-01T10:00:08+00:00",
        },
        {
            "_event_id": "evt-child-hidden",
            "_parent_stream_id": "child-1",
            "role": "user",
            "content": "SECRET_CHILD_STREAM E_PREFIX_MISMATCH should never leak to root",
        },
        {
            "_event_id": "evt-cmd-hidden",
            "_command": "/compact",
            "role": "user",
            "content": "SECRET_COMMAND E_PREFIX_MISMATCH should never leak to root",
        },
        {
            "_event_id": "evt-004",
            "role": "assistant",
            "content": "Root cause confirmed: prefix rewrite triggers E_PREFIX_MISMATCH.",
            "timestamp": "2027-01-01T10:00:15+00:00",
        },
        {
            "_event_id": "evt-005",
            "role": "user",
            "content": "Now plan Phase 2 with immutable checkpoint blocks.",
            "timestamp": "2027-01-01T10:05:00+00:00",
        },
        {
            "_event_id": "evt-006",
            "role": "assistant",
            "content": "Phase 2 keeps earlier blocks immutable to protect cache_hit_rate.",
            "timestamp": "2027-01-01T10:05:10+00:00",
        },
    ]
    checkpoint: dict[str, Any] = {
        "checkpoint_id": "cp-1",
        "projection_scope": "root",
        "projection_version": 1,
        "boundary": 6,  # covers evt-001 through evt-004 (plus the 2 hidden events)
        "summary": "Earlier turn investigated cache_hit_rate drop.",
        "artifact_references": [],
    }
    return SourceSnapshot(
        SourceState("store", "websocket:active", "inc-1", 1, 1, None, "fp"),
        {"last_archived": 6, "last_consolidated": 6},
        events,
        checkpoint,
    )


def test_history_tools_discovered_deferred_and_searchable(tmp_path) -> None:
    names = {tool.__name__ for tool in ToolLoader().discover()}
    assert {"SearchSessionHistoryTool", "ReadHistorySpanTool"} <= names

    manager = SessionManager(tmp_path)
    search_tool = SearchSessionHistoryTool(manager)
    read_tool = ReadHistorySpanTool(manager)
    assert search_tool.exposure == "deferred"
    assert read_tool.exposure == "deferred"
    assert search_tool.read_only and search_tool.concurrency_safe
    assert read_tool.read_only and read_tool.concurrency_safe

    registry = ToolRegistry()
    registry.register(search_tool)
    registry.register(read_tool)
    surface = ToolSurface(registry)
    found = {tool.name for tool in surface.search("decompress compacted history")}
    assert {"search_session_history", "read_history_span"} <= found


def test_canonical_history_extracts_compacted_flags_and_hides_internal_events() -> None:
    view = extract_canonical_history(_canonical_snapshot_with_compaction())

    assert view.total_messages == 6
    assert view.compacted_messages == 4
    assert view.has_compaction is True
    assert [entry.event_id for entry in view.entries] == [
        "evt-001",
        "evt-002",
        "evt-003",
        "evt-004",
        "evt-005",
        "evt-006",
    ]
    assert [entry.compacted for entry in view.entries] == [True, True, True, True, False, False]
    assert all("SECRET_" not in entry.text for entry in view.entries)


def test_search_history_filters_ranks_and_finds_tool_calls() -> None:
    view = extract_canonical_history(_canonical_snapshot_with_compaction())

    all_hits = search_history(view, query="cache_hit_rate")
    assert all_hits["notice"] == UNTRUSTED_HISTORY_NOTICE
    assert all_hits["has_compaction"] is True
    assert [m["event_id"] for m in all_hits["matches"]] == ["evt-006", "evt-002", "evt-001"]

    compacted_hits = search_history(view, query="cache_hit_rate", compacted_only=True)
    assert [m["event_id"] for m in compacted_hits["matches"]] == ["evt-002", "evt-001"]
    assert all(m["compacted"] is True for m in compacted_hits["matches"])

    tool_hits = search_history(view, query="E_PREFIX_MISMATCH", role="tool")
    assert len(tool_hits["matches"]) == 1
    assert tool_hits["matches"][0]["event_id"] == "evt-003"
    assert tool_hits["matches"][0]["tool_name"] == "exec"

    multi_term = search_history(view, query="compaction.py actual=0.41")
    assert [m["event_id"] for m in multi_term["matches"]] == ["evt-003"]


def test_read_history_span_by_event_id_and_index_with_bounds() -> None:
    view = extract_canonical_history(_canonical_snapshot_with_compaction())

    by_id = read_history_span(view, start_event_id="evt-002", end_event_id="evt-004")
    assert by_id["start_index"] == 1
    assert by_id["end_index"] == 3
    assert [m["event_id"] for m in by_id["messages"]] == ["evt-002", "evt-003", "evt-004"]
    assert by_id["has_more"] is True
    assert by_id["next_index"] == 4

    bounded = read_history_span(
        view,
        start_index=0,
        end_index=5,
        max_total_chars=80,
        max_message_chars=50,
    )
    assert len(bounded["messages"]) < 6
    assert bounded["has_more"] is True
    assert bounded["messages"][0]["truncated"] is True
    assert len(bounded["messages"][0]["content"]) <= 50


async def test_tools_execute_against_canonical_and_legacy_sessions_and_isolate_current(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = SessionManager(tmp_path)

    # Save a separate session whose text must never leak into the active session.
    other = manager.get_or_create("websocket:other")
    other.messages = [{"role": "user", "content": "OTHER_SESSION_SECRET E_PREFIX_MISMATCH"}]
    manager.save(other)

    # Canonical active session path.
    snapshot = _canonical_snapshot_with_compaction()
    monkeypatch.setattr(
        manager,
        "read_existing_canonical_source",
        lambda key, **_: (object(), snapshot) if key == "websocket:active" else None,
    )
    search_tool = SearchSessionHistoryTool(manager)
    read_tool = ReadHistorySpanTool(manager)

    with _session_ctx("websocket:active"):
        found = _decode(await search_tool.execute(query="E_PREFIX_MISMATCH", compacted_only=True))
        assert [m["event_id"] for m in found["matches"]] == ["evt-004", "evt-003"]
        assert all("OTHER_SESSION_SECRET" not in m["excerpt"] for m in found["matches"])

        span = _decode(
            await read_tool.execute(start_event_id="evt-003", end_event_id="evt-004")
        )
        assert [m["event_id"] for m in span["messages"]] == ["evt-003", "evt-004"]
        assert "E_PREFIX_MISMATCH expected=0.97" in span["messages"][0]["content"]

    # Legacy active session path with last_consolidated and summary checkpoint skipped.
    legacy = manager.get_or_create("websocket:legacy")
    legacy.messages = [
        {"role": "user", "content": "Old error code ERR_LEGACY_42"},
        {"role": "assistant", "content": "Fixed ERR_LEGACY_42 in parser."},
        {"role": "user", "content": SUMMARY_CONTINUATION_TEXT, HIDDEN_HISTORY_META: True},
        {"role": "user", "content": "Follow-up question after compaction."},
    ]
    legacy.last_consolidated = 2
    manager.save(legacy)

    # Fresh manager verifies disk read via read_session_snapshot (uncached path).
    fresh_manager = SessionManager(tmp_path)
    fresh_search = SearchSessionHistoryTool(fresh_manager)
    fresh_read = ReadHistorySpanTool(fresh_manager)

    with _session_ctx("websocket:legacy"):
        found_legacy = _decode(await fresh_search.execute(query="ERR_LEGACY_42", compacted_only=True))
        assert found_legacy["compacted_messages"] == 2
        assert found_legacy["total_messages"] == 3
        assert len(found_legacy["matches"]) == 2
        assert all(m["compacted"] is True for m in found_legacy["matches"])

        span_legacy = _decode(await fresh_read.execute(start_index=0, end_index=1))
        assert len(span_legacy["messages"]) == 2
        assert span_legacy["messages"][0]["content"] == "Old error code ERR_LEGACY_42"


async def test_tools_reject_missing_session_and_invalid_arguments(tmp_path) -> None:
    manager = SessionManager(tmp_path)
    legacy = manager.get_or_create("websocket:errs")
    legacy.messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "World"},
    ]
    manager.save(legacy)

    search_tool = SearchSessionHistoryTool(manager)
    read_tool = ReadHistorySpanTool(manager)

    assert "requires an active session" in await search_tool.execute(query="Hello")
    assert "requires an active session" in await read_tool.execute(start_index=0)

    with _session_ctx("websocket:errs"):
        assert "not supported" in await search_tool.execute(query="*")
        assert "not supported" in await search_tool.execute(query=".*")
        assert "must not be empty" in await search_tool.execute(query="   ")
        assert "specify start_event_id or start_index" in await read_tool.execute()
        assert "not both" in await read_tool.execute(start_event_id="msg:0", start_index=0)
        assert "was not found" in await read_tool.execute(start_event_id="does-not-exist")
        assert "out of range" in await read_tool.execute(start_index=99)
        assert "cannot be before" in await read_tool.execute(start_index=1, end_index=0)
