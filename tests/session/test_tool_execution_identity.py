"""Tests for generic tool execution identity exposure across TurnWriter, RequestContext, and AgentRunner."""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from kohaku.agent.runner import AgentRunner
from kohaku.agent.tools.base import Tool, ToolResult
from kohaku.agent.tools.context import (
    ContextAware,
    RequestContext,
    ToolExecutionIdentity,
    current_request_context,
    request_context,
)
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.agent.turn import TurnContext
from kohaku.providers.base import LLMResponse, ToolCallRequest
from kohaku.session.execution_owner import acquire_execution
from kohaku.session.manager import JsonlSessionStore, Session
from kohaku.session.source import SourceValidationError
from kohaku.session.turn_writer import SourceToolExecutionIdentity, SourceTurnWriter
from tests.agent.runner_helpers import make_run_spec


@pytest.fixture
def source_store(tmp_path: Path) -> JsonlSessionStore:
    backend = JsonlSessionStore(tmp_path)
    session = Session("webui:exec-id")
    backend.save(session)
    backend.source.upgrade_source_session(
        session.key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    return backend


def test_runtime_modules_never_import_kohaku_projects() -> None:
    root = Path(__file__).resolve().parents[2]
    targets = (
        root / "kohaku" / "session" / "turn_writer.py",
        root / "kohaku" / "agent" / "tools" / "context.py",
        root / "kohaku" / "agent" / "runner.py",
    )
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("kohaku.projects"), (
                        f"{path} imports {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("kohaku.projects"), (
                    f"{path} imports from {node.module}"
                )


def test_request_context_defaults_and_tool_execution_identity_validation() -> None:
    ctx = RequestContext(channel="websocket", chat_id="chat-1", session_key="webui:chat-1")
    assert ctx.tool_execution is None
    assert ctx.tool_execution_id is None
    assert ctx.tool_call_id is None
    assert ctx.tool_event_id is None
    assert ctx.tool_ordinal is None
    assert ctx.run_id is None
    assert ctx.stream_id is None

    identity = ToolExecutionIdentity(
        execution_id="exec-1",
        event_id="evt-1",
        ordinal=0,
        run_id="run-1",
        stream_id="stream-1",
        tool_call_id="call-1",
        tool_name="report_work_update",
    )
    bound = RequestContext(
        channel="websocket",
        chat_id="chat-1",
        session_key="webui:chat-1",
        tool_execution=identity,
    )
    assert bound.tool_execution == identity
    assert bound.tool_execution_id == "exec-1"
    assert bound.tool_call_id == "call-1"
    assert bound.tool_event_id == "evt-1"
    assert bound.tool_ordinal == 0
    assert bound.run_id == "run-1"
    assert bound.stream_id == "stream-1"

    with pytest.raises(ValueError):
        ToolExecutionIdentity(
            execution_id="",
            event_id="evt-1",
            ordinal=0,
            run_id="run-1",
            stream_id="stream-1",
            tool_call_id="call-1",
            tool_name="report_work_update",
        )
    with pytest.raises(ValueError):
        ToolExecutionIdentity(
            execution_id="exec-1",
            event_id="evt-1",
            ordinal=-1,
            run_id="run-1",
            stream_id="stream-1",
            tool_call_id="call-1",
            tool_name="report_work_update",
        )
    with pytest.raises(ValueError):
        ToolExecutionIdentity(
            execution_id="exec-1",
            event_id="evt-1",
            ordinal=True,
            run_id="run-1",
            stream_id="stream-1",
            tool_call_id="call-1",
            tool_name="report_work_update",
        )


async def test_turn_writer_exposes_generic_execution_identity_and_preserves_intent_guards(
    source_store: JsonlSessionStore,
) -> None:
    batch_payload: dict[str, object] = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call-report",
                "type": "function",
                "function": {"name": "report_work_update", "arguments": "{}"},
            },
            {
                "id": "call-delegate",
                "type": "function",
                "function": {"name": "delegate_task", "arguments": '{"task":"check"}'},
            },
        ],
    }

    async with acquire_execution(source_store, "webui:exec-id", run_id="run-main") as owner:
        writer = SourceTurnWriter(source_store.source, owner, run_id="run-main")
        event = writer.begin_tool_batch(batch_payload)
        event_id = str(event["_event_id"])
        exec_ids = list(event["_execution_ids"])

        identities = writer.bind_tool_executions(event_id)
        assert identities is not None
        assert len(identities) == 2
        assert identities[0] == SourceToolExecutionIdentity(
            event_id=event_id,
            execution_id=exec_ids[0],
            ordinal=0,
            run_id="run-main",
            stream_id=writer.stream_id,
            tool_name="report_work_update",
            tool_call_id="call-report",
        )
        assert identities[1] == SourceToolExecutionIdentity(
            event_id=event_id,
            execution_id=exec_ids[1],
            ordinal=1,
            run_id="run-main",
            stream_id=writer.stream_id,
            tool_name="delegate_task",
            tool_call_id="call-delegate",
        )

        # SourceToolIntentBinding remains restricted strictly to followup_child/delegate_task on root stream.
        intents = writer.bind_tool_intents(event_id)
        assert intents is not None
        assert intents[0] is None
        assert intents[1] is not None
        assert intents[1].tool_name == "delegate_task"
        assert writer.owns_tool_intent(intents[1])

        # Child stream cannot mint SourceToolIntentBinding, even for delegate_task.
        child_writer = writer.child_stream()
        child_event = child_writer.begin_tool_batch(batch_payload)
        child_event_id = str(child_event["_event_id"])
        assert child_writer.bind_tool_intents(child_event_id) is None
        child_identities = child_writer.bind_tool_executions(child_event_id)
        assert child_identities is not None
        assert child_identities[0] is not None
        assert child_identities[0].stream_id == child_writer.stream_id
        # Cross-writer lookup returns None.
        assert writer.bind_tool_executions(child_event_id) is None

        writer.fail()
        with pytest.raises(SourceValidationError):
            writer.bind_tool_executions(event_id)


async def test_runner_binds_execution_identity_onto_request_context_sequential_and_restores(
    source_store: JsonlSessionStore,
) -> None:
    observed: list[tuple[str, ToolExecutionIdentity | None, RequestContext | None]] = []

    class _ProbeTool(Tool, ContextAware):
        def __init__(self, tool_name: str, *, fail: bool = False) -> None:
            self._name = tool_name
            self._fail = fail
            self._setter_ctx: RequestContext | None = None

        def set_context(self, ctx: RequestContext) -> None:
            self._setter_ctx = ctx

        @property
        def name(self) -> str:
            return self._name

        @property
        def description(self) -> str:
            return "probe"

        @property
        def parameters(self) -> dict[str, Any]:
            return {"type": "object", "properties": {}, "required": []}

        async def execute(self, **kwargs: Any) -> Any:
            ctx = current_request_context()
            observed.append((self._name, ctx.tool_execution if ctx else None, self._setter_ctx))
            if self._fail:
                return ToolResult.error("Error: boom")
            return "ok"

    tools = ToolRegistry()
    tool_a = _ProbeTool("probe_a")
    tool_b = _ProbeTool("probe_b", fail=True)
    tools.register(tool_a)
    tools.register(tool_b)

    provider = MagicMock()
    provider.chat_with_retry = AsyncMock(
        side_effect=[
            LLMResponse(
                content="",
                finish_reason="tool_calls",
                tool_calls=[
                    ToolCallRequest(id="tc-0", name="probe_a", arguments={}),
                    ToolCallRequest(id="tc-1", name="probe_b", arguments={}),
                ],
            ),
            LLMResponse(content="done", finish_reason="stop"),
        ]
    )

    async with acquire_execution(source_store, "webui:exec-id", run_id="run-seq") as owner:
        writer = SourceTurnWriter(source_store.source, owner, run_id="run-seq")
        writer.append_message({"role": "user", "content": "run probes"})
        outer_ctx = RequestContext(
            channel="websocket",
            chat_id="exec-id",
            session_key="webui:exec-id",
            turn_id="turn-seq",
            source_state=owner.read_snapshot().state,
        )
        with request_context(outer_ctx):
            result = await AgentRunner().run(
                make_run_spec(
                    provider,
                    initial_messages=[{"role": "user", "content": "run probes"}],
                    tools=tools,
                    model="fixture",
                    max_iterations=3,
                    max_tool_result_chars=500,
                    concurrent_tools=False,
                    source_writer=writer,
                    turn_context=TurnContext(execution_owner=owner, run_id="run-seq"),
                )
            )
            assert current_request_context() == outer_ctx
            assert current_request_context() is not None
            assert current_request_context().tool_execution is None

        assert result.final_content == "done"
        assert len(observed) == 2
        events = owner.read_snapshot().events
        batch_event = next(e for e in events if e.get("role") == "assistant" and "tool_calls" in e)
        expected_ids = batch_event["_execution_ids"]

        name0, id0, set0 = observed[0]
        assert name0 == "probe_a"
        assert id0 == ToolExecutionIdentity(
            execution_id=expected_ids[0],
            event_id=batch_event["_event_id"],
            ordinal=0,
            run_id="run-seq",
            stream_id=writer.stream_id,
            tool_call_id="tc-0",
            tool_name="probe_a",
        )
        assert set0 is not None and set0.tool_execution == id0

        name1, id1, set1 = observed[1]
        assert name1 == "probe_b"
        assert id1 == ToolExecutionIdentity(
            execution_id=expected_ids[1],
            event_id=batch_event["_event_id"],
            ordinal=1,
            run_id="run-seq",
            stream_id=writer.stream_id,
            tool_call_id="tc-1",
            tool_name="probe_b",
        )
        assert set1 is not None and set1.tool_execution == id1
        assert id0.execution_id != id1.execution_id
        # Outer context restored on ContextAware tools as well.
        assert tool_a._setter_ctx == outer_ctx
        assert tool_b._setter_ctx == outer_ctx


async def test_runner_concurrent_tools_see_isolated_execution_identities(
    source_store: JsonlSessionStore,
) -> None:
    started_second = asyncio.Event()
    finished_second = asyncio.Event()
    observed: dict[str, ToolExecutionIdentity | None] = {}

    class _ConcurrentReadTool(Tool):
        def __init__(self, tool_name: str, *, wait_for_second: bool) -> None:
            self._name = tool_name
            self._wait_for_second = wait_for_second

        @property
        def name(self) -> str:
            return self._name

        @property
        def description(self) -> str:
            return "concurrent read"

        @property
        def parameters(self) -> dict[str, Any]:
            return {"type": "object", "properties": {}, "required": []}

        @property
        def read_only(self) -> bool:
            return True

        async def execute(self, **kwargs: Any) -> str:
            ctx = current_request_context()
            before_yield = ctx.tool_execution if ctx else None
            if self._wait_for_second:
                await asyncio.wait_for(started_second.wait(), timeout=1.0)
                await asyncio.wait_for(finished_second.wait(), timeout=1.0)
            else:
                started_second.set()
                finished_second.set()
            ctx_after = current_request_context()
            after_yield = ctx_after.tool_execution if ctx_after else None
            assert before_yield == after_yield
            observed[self._name] = after_yield
            return self._name

    tools = ToolRegistry()
    tools.register(_ConcurrentReadTool("read_first", wait_for_second=True))
    tools.register(_ConcurrentReadTool("read_second", wait_for_second=False))

    provider = MagicMock()
    provider.chat_with_retry = AsyncMock(
        side_effect=[
            LLMResponse(
                content="",
                finish_reason="tool_calls",
                tool_calls=[
                    ToolCallRequest(id="c-0", name="read_first", arguments={}),
                    ToolCallRequest(id="c-1", name="read_second", arguments={}),
                ],
            ),
            LLMResponse(content="all read", finish_reason="stop"),
        ]
    )

    async with acquire_execution(source_store, "webui:exec-id", run_id="run-conc") as owner:
        writer = SourceTurnWriter(source_store.source, owner, run_id="run-conc")
        writer.append_message({"role": "user", "content": "go"})
        outer_ctx = RequestContext(
            channel="websocket",
            chat_id="exec-id",
            session_key="webui:exec-id",
            turn_id="turn-conc",
            source_state=owner.read_snapshot().state,
        )
        with request_context(outer_ctx):
            result = await AgentRunner().run(
                make_run_spec(
                    provider,
                    initial_messages=[{"role": "user", "content": "go"}],
                    tools=tools,
                    model="fixture",
                    max_iterations=3,
                    max_tool_result_chars=500,
                    concurrent_tools=True,
                    source_writer=writer,
                    turn_context=TurnContext(execution_owner=owner, run_id="run-conc"),
                )
            )
            assert current_request_context() == outer_ctx

        assert result.final_content == "all read"
        events = owner.read_snapshot().events
        batch_event = next(e for e in events if e.get("role") == "assistant" and "tool_calls" in e)
        expected_ids = batch_event["_execution_ids"]
        assert observed["read_first"] is not None
        assert observed["read_second"] is not None
        assert observed["read_first"].execution_id == expected_ids[0]
        assert observed["read_first"].ordinal == 0
        assert observed["read_first"].tool_call_id == "c-0"
        assert observed["read_second"].execution_id == expected_ids[1]
        assert observed["read_second"].ordinal == 1
        assert observed["read_second"].tool_call_id == "c-1"
