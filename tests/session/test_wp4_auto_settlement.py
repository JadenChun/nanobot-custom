"""WP-4B regression tests for false-fence removal, auto-settlement, and stale-lease cleanup."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from kohaku.agent.hook import AgentHook
from kohaku.agent.runner import AgentRunner, AgentRunSpec
from kohaku.agent.tools.base import Tool
from kohaku.agent.tools.execution import KnownToolResult, execute_tool_calls
from kohaku.agent.tools.filesystem_effect import FilesystemEffectAttempt
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.agent.turn import TurnContext
from kohaku.providers.base import (
    GenerationSettings,
    LLMProvider,
    LLMResponse,
    LLMUsage,
    ToolCallRequest,
)
from kohaku.session.execution_owner import (
    ExecutionOwnershipError,
    acquire_execution,
    validate_execution_links,
)
from kohaku.session.manager import JsonlSessionStore, Session
from kohaku.session.source_projection import RuntimeNode, source_nodes
from kohaku.session.source_request import SourceTranscript
from kohaku.session.turn_writer import SourceTurnWriter
from kohaku.utils.llm_runtime import LLMRuntime


def _store(tmp_path: Path) -> tuple[JsonlSessionStore, str]:
    backend = JsonlSessionStore(tmp_path)
    session = Session("telegram:wp4b")
    backend.save(session)
    backend.source.upgrade_source_session(
        session.key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    return backend, session.key


async def test_clean_filesystem_refusal_in_multitool_batch_does_not_raise_recovery_fence(
    tmp_path: Path,
) -> None:
    backend, key = _store(tmp_path)
    async with acquire_execution(backend, key, run_id="run-clean-refusal") as owner:
        writer = SourceTurnWriter(backend.source, owner, run_id="run-clean-refusal")
        writer.begin_tool_batch({
            "role": "assistant",
            "content": "batch",
            "tool_calls": [
                {"id": "c0", "type": "function", "function": {"name": "write_file", "arguments": "{}"}},
                {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
            ],
        })
        # Ordinal 0 fails cleanly before mutating filesystem (_filesystem_effects=[]),
        # while ordinal 1 is still open (validate_execution_links(merged) non-empty).
        await writer.record_tool_result(
            KnownToolResult(
                ordinal=0,
                tool_call_id="c0",
                name="write_file",
                raw_result="denied before write",
                result="denied before write",
                event={"status": "error"},
                dispatched=True,
                filesystem_effects=(),
            )
        )
        snap = backend.source.load_source_snapshot(key)
        assert "execution_recovery_required" not in snap.header["metadata"]
        # Settling ordinal 1 cleanly closes the batch without recovery fence.
        await writer.settle_interrupted_tool_results(outcome_status="cancelled")
        assert not owner.recovery_required

    snap = backend.source.load_source_snapshot(key)
    assert "execution_recovery_required" not in snap.header["metadata"]
    assert validate_execution_links(snap.events) == frozenset()


async def test_reconciliation_required_true_still_raises_recovery_fence(
    tmp_path: Path,
) -> None:
    backend, key = _store(tmp_path)
    target = tmp_path / "f.txt"
    async with acquire_execution(backend, key, run_id="run-dirty-effect") as owner:
        writer = SourceTurnWriter(backend.source, owner, run_id="run-dirty-effect")
        batch = writer.begin_tool_batch({
            "role": "assistant",
            "content": "batch",
            "tool_calls": [
                {"id": "c0", "type": "function", "function": {"name": "write_file", "arguments": "{}"}},
            ],
        })
        fact = FilesystemEffectAttempt.enter("write_file", target, b"hello world!").failed()
        await writer.record_tool_result(
            KnownToolResult(
                ordinal=0,
                tool_call_id="c0",
                name="write_file",
                raw_result="interrupted write",
                result="interrupted write",
                event={"status": "error"},
                dispatched=True,
                filesystem_effects=(fact,),
            )
        )
        assert batch is not None
        assert owner.recovery_required is True

    snap = backend.source.load_source_snapshot(key)
    assert snap.header["metadata"]["execution_recovery_required"] is True


class _ReadOnlyTool(Tool):
    read_only = True

    def __init__(self) -> None:
        self.entered = asyncio.Event()

    @property
    def name(self) -> str:
        return "read_only_probe"

    @property
    def description(self) -> str:
        return "Read-only probe"

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    async def execute(self, **kwargs: Any) -> str:
        self.entered.set()
        await asyncio.sleep(5)
        return "never"


class _MutatingTool(Tool):
    read_only = False

    def __init__(self) -> None:
        self.entered = asyncio.Event()

    @property
    def name(self) -> str:
        return "mutating_probe"

    @property
    def description(self) -> str:
        return "Mutating probe"

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    async def execute(self, **kwargs: Any) -> str:
        self.entered.set()
        await asyncio.sleep(5)
        return "never"


class _FakeProvider(LLMProvider):
    def __init__(self, responses: list[LLMResponse]) -> None:
        super().__init__(api_key="k", provider_name="fixture")
        self._responses = list(responses)

    async def chat(self, *args: Any, **kwargs: Any) -> LLMResponse:
        return self._responses.pop(0)

    def get_default_model(self) -> str:
        return "fixture-model"


async def test_runner_non_stop_cancel_settles_readonly_cleanly_but_fences_dispatched_mutating(
    tmp_path: Path,
) -> None:
    backend, _ = _store(tmp_path)

    for tool_name, tool_cls, expect_fence in [
        ("read_only_probe", _ReadOnlyTool, False),
        ("mutating_probe", _MutatingTool, True),
    ]:
        session_key = f"telegram:wp4b-{tool_name}"
        sess = Session(session_key)
        backend.save(sess)
        backend.source.upgrade_source_session(
            sess.key,
            expected_revision=sess.revision,
            expected_generation=sess.generation,
            expected_incarnation=sess.incarnation,
        )
        registry = ToolRegistry()
        probe_tool = tool_cls()
        registry.register(probe_tool)
        provider = _FakeProvider([
            LLMResponse(
                content=None,
                tool_calls=[ToolCallRequest(id="call-1", name=tool_name, arguments={})],
                finish_reason="tool_calls",
                usage=LLMUsage(input_tokens=10, output_tokens=5, total_tokens=15, reported_tokens=15),
            )
        ])
        runtime = LLMRuntime(
            provider=provider,
            model="fixture-model",
            generation=GenerationSettings(max_tokens=100, temperature=0, reasoning_effort="none"),
            context_window_tokens=16_384,
        )
        async with acquire_execution(backend, session_key, run_id=f"run-{tool_name}") as owner:
            writer = SourceTurnWriter(backend.source, owner, run_id=f"run-{tool_name}")
            writer.append_message({"role": "user", "content": "run probe"})
            nodes = source_nodes(owner.read_snapshot().events)
            transcript = SourceTranscript((RuntimeNode("sys", {"role": "system", "content": "sys"}), *nodes))
            ctx = TurnContext(
                session_key=session_key,
                execution_owner=owner,
                explicit_stop_requested=lambda: False,
            )
            spec = AgentRunSpec(
                initial_messages=None,
                tools=registry,
                runtime=runtime,
                max_iterations=3,
                max_tool_result_chars=16_000,
                source_writer=writer,
                source_transcript=transcript,
                source_initial_eligible_ids=frozenset(),
                turn_context=ctx,
            )
            runner = AgentRunner()
            root_task = asyncio.current_task()
            assert root_task is not None

            async def _canceller() -> None:
                await probe_tool.entered.wait()
                root_task.cancel()

            canceller = asyncio.create_task(_canceller())
            try:
                with pytest.raises(asyncio.CancelledError):
                    await runner.run(spec)
            finally:
                if not canceller.done():
                    canceller.cancel()
                    await asyncio.gather(canceller, return_exceptions=True)

        snap = backend.source.load_source_snapshot(session_key)
        assert ("execution_recovery_required" in snap.header["metadata"]) is expect_fence
        if not expect_fence:
            assert validate_execution_links(snap.events) == frozenset()


async def test_runner_hook_exception_before_execute_settles_undispatched_batch_without_fence(
    tmp_path: Path,
) -> None:
    class _BeforeToolErrorHook(AgentHook):
        async def before_execute_tools(self, context: Any) -> None:
            raise RuntimeError("pre-dispatch hook blew up")

    backend, session_key = _store(tmp_path)
    registry = ToolRegistry()
    registry.register(_MutatingTool())
    provider = _FakeProvider([
        LLMResponse(
            content=None,
            tool_calls=[ToolCallRequest(id="call-pre", name="mutating_probe", arguments={})],
            finish_reason="tool_calls",
            usage=LLMUsage(input_tokens=10, output_tokens=5, total_tokens=15, reported_tokens=15),
        )
    ])
    runtime = LLMRuntime(
        provider=provider,
        model="fixture-model",
        generation=GenerationSettings(max_tokens=100, temperature=0, reasoning_effort="none"),
        context_window_tokens=16_384,
    )
    async with acquire_execution(backend, session_key, run_id="run-pre-err") as owner:
        writer = SourceTurnWriter(backend.source, owner, run_id="run-pre-err")
        writer.append_message({"role": "user", "content": "run probe"})
        nodes = source_nodes(owner.read_snapshot().events)
        transcript = SourceTranscript((RuntimeNode("sys", {"role": "system", "content": "sys"}), *nodes))
        ctx = TurnContext(session_key=session_key, execution_owner=owner)
        spec = AgentRunSpec(
            initial_messages=None,
            tools=registry,
            runtime=runtime,
            max_iterations=3,
            max_tool_result_chars=16_000,
            hook=_BeforeToolErrorHook(),
            source_writer=writer,
            source_transcript=transcript,
            source_initial_eligible_ids=frozenset(),
            turn_context=ctx,
        )
        with pytest.raises(RuntimeError, match="pre-dispatch hook blew up"):
            await AgentRunner().run(spec)
        assert not owner.recovery_required

    snap = backend.source.load_source_snapshot(session_key)
    assert "execution_recovery_required" not in snap.header["metadata"]
    assert validate_execution_links(snap.events) == frozenset()
    assert snap.events[-1]["_outcome_status"] == "error"


async def test_concurrent_batch_flushes_remaining_completed_records_when_hook_raises(
    tmp_path: Path,
) -> None:
    class _FastTool(Tool):
        def __init__(self, tool_name: str, is_read_only: bool) -> None:
            self._name = tool_name
            self._read_only = is_read_only

        @property
        def read_only(self) -> bool:
            return self._read_only

        @property
        def name(self) -> str:
            return self._name

        @property
        def description(self) -> str:
            return self._name

        @property
        def parameters(self) -> dict[str, Any]:
            return {"type": "object", "properties": {}}

        async def execute(self, **kwargs: Any) -> str:
            return f"ok-{self._name}"

    class _ExplodingHook(AgentHook):
        def __init__(self) -> None:
            self.calls = 0

        async def after_execute_tool(
            self,
            context: Any,
            tool_call: Any,
            tool: Any,
            params: Any,
            result: Any,
        ) -> None:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("hook exploded on ordinal 0")

    registry = ToolRegistry()
    registry.register(_FastTool("t_a", True))
    registry.register(_FastTool("t_b", True))
    flushed: list[str] = []

    async def record_cb(rec: KnownToolResult) -> None:
        flushed.append(rec.tool_call_id)

    ctx = TurnContext(session_key="telegram:wp4b")
    with pytest.raises(RuntimeError, match="hook exploded on ordinal 0"):
        await execute_tool_calls(
            tools=registry,
            tool_calls=[
                ToolCallRequest(id="tc-0", name="t_a", arguments={}),
                ToolCallRequest(id="tc-1", name="t_b", arguments={}),
            ],
            concurrent=True,
            external_lookup_counts={},
            workspace_violation_counts={},
            hook=_ExplodingHook(),
            context=ctx,
            turn_context=ctx,
            tool_result_callback=record_cb,
        )
    assert flushed == ["tc-0", "tc-1"]


async def test_settled_session_with_stale_lease_reconciles_under_workspace_full_reference(
    tmp_path: Path,
) -> None:
    backend, key = _store(tmp_path)
    # Plant a stale execution_lease on an otherwise settled (0 open links) session.
    snap = backend.source.load_source_snapshot(key)
    header = dict(snap.header)
    header["metadata"] = dict(header["metadata"])
    header["metadata"]["execution_lease"] = {
        "schema_version": 1,
        "token": "stale-token",
        "run_id": "dead-run",
        "incarnation": snap.state.incarnation,
        "generation": snap.state.generation,
        "acquired_at": "2020-01-01T00:00:00",
        "recovery_required": False,
    }
    header["revision"] += 1
    backend.source._write(header, snap.events)

    # Settled stale lease -> auto-reconciles when reconcile_stale=True.
    async with acquire_execution(
        backend,
        key,
        run_id="fresh-run",
        reconcile_stale=True,
    ) as owner:
        assert not owner.recovery_required

    # When unsettled links exist, stale reconciliation sets recovery_required and blocks dispatch.
    async with acquire_execution(backend, key, run_id="dead2") as owner2:
        w2 = SourceTurnWriter(backend.source, owner2, run_id="dead2")
        w2.begin_tool_batch({
            "role": "assistant",
            "content": "x",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
        })
    snap2 = backend.source.load_source_snapshot(key)
    h2 = dict(snap2.header)
    h2["metadata"] = dict(h2["metadata"])
    h2["metadata"]["execution_lease"] = {
        "schema_version": 1,
        "token": "stale-token-2",
        "run_id": "dead2",
        "incarnation": snap2.state.incarnation,
        "generation": snap2.state.generation,
        "acquired_at": "2020-01-01T00:00:00",
        "recovery_required": False,
    }
    h2["revision"] += 1
    backend.source._write(h2, snap2.events)
    with pytest.raises(ExecutionOwnershipError):
        async with acquire_execution(backend, key, run_id="blocked", reconcile_stale=True) as blocked:
            blocked.validate_dispatch()


async def test_concurrent_batch_hook_cancellation_propagates_and_error_does_not_double_flush(
    tmp_path: Path,
) -> None:
    class _FastReadTool(Tool):
        def __init__(self, tool_name: str) -> None:
            self._name = tool_name

        @property
        def read_only(self) -> bool:
            return True

        @property
        def name(self) -> str:
            return self._name

        @property
        def description(self) -> str:
            return self._name

        @property
        def parameters(self) -> dict[str, Any]:
            return {"type": "object", "properties": {}}

        async def execute(self, **kwargs: Any) -> str:
            return f"ok-{self._name}"

    class _HookRaisesOnFirst(AgentHook):
        def __init__(self, exc: BaseException) -> None:
            self._exc = exc
            self.calls = 0

        async def after_execute_tool(
            self, context: Any, tool_call: Any, tool: Any, params: Any, result: Any,
        ) -> None:
            self.calls += 1
            if self.calls == 1:
                raise self._exc

    registry = ToolRegistry()
    registry.register(_FastReadTool("r0"))
    registry.register(_FastReadTool("r1"))
    registry.register(_FastReadTool("r2"))

    # 1. RuntimeError on ordinal 0 flushes ordinals 1 and 2 exactly once (no double flush).
    flushed: list[str] = []

    async def record_cb(rec: KnownToolResult) -> None:
        flushed.append(rec.tool_call_id)

    ctx = TurnContext(session_key="telegram:no-double-flush")
    with pytest.raises(RuntimeError, match="boom"):
        await execute_tool_calls(
            tools=registry,
            tool_calls=[
                ToolCallRequest(id="c0", name="r0", arguments={}),
                ToolCallRequest(id="c1", name="r1", arguments={}),
                ToolCallRequest(id="c2", name="r2", arguments={}),
            ],
            concurrent=True,
            external_lookup_counts={},
            workspace_violation_counts={},
            hook=_HookRaisesOnFirst(RuntimeError("boom")),
            context=ctx,
            turn_context=ctx,
            tool_result_callback=record_cb,
        )
    assert flushed == ["c0", "c1", "c2"]

    # 2. CancelledError inside hook propagates cleanly instead of being swallowed.
    with pytest.raises(asyncio.CancelledError):
        await execute_tool_calls(
            tools=registry,
            tool_calls=[
                ToolCallRequest(id="c0", name="r0", arguments={}),
                ToolCallRequest(id="c1", name="r1", arguments={}),
            ],
            concurrent=True,
            external_lookup_counts={},
            workspace_violation_counts={},
            hook=_HookRaisesOnFirst(asyncio.CancelledError("stop")),
            context=ctx,
            turn_context=ctx,
            tool_result_callback=record_cb,
        )


async def test_settle_interrupted_tool_results_respects_storage_failure_and_ordinal_symmetry(
    tmp_path: Path,
) -> None:
    backend, key = _store(tmp_path)
    async with acquire_execution(backend, key, run_id="run-sym") as owner:
        writer = SourceTurnWriter(backend.source, owner, run_id="run-sym")
        writer.begin_tool_batch({
            "role": "assistant",
            "content": "running two tools",
            "tool_calls": [
                {"id": "c-mut", "type": "function", "function": {"name": "write_file", "arguments": "{}"}},
                {"id": "c-ro", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
            ],
        })
        writer.mark_tool_dispatched(0, safe_to_settle=False)
        writer.mark_tool_dispatched(1, safe_to_settle=True)
        # Simulate non-storage runner halt: settlement must still settle ordinal 1,
        # raise recovery_required for ordinal 0, AND preserve writer.failed == True.
        writer._writes.failed = True
        await writer.settle_interrupted_tool_results(outcome_status="cancelled")
        snap = owner.read_snapshot()
        settled_tool_ids = [ev.get("tool_call_id") for ev in snap.events if ev.get("role") == "tool"]
        assert settled_tool_ids == ["c-ro"]
        assert owner.recovery_required is True
        assert writer.failed is True


async def test_unauthorized_workspace_full_reference_does_not_clear_recovery_fence(
    tmp_path: Path,
) -> None:
    from unittest.mock import MagicMock

    from kohaku.agent.loop import AgentLoop, WorkspaceScopeError
    from kohaku.agent.turn import TurnRequest, TurnSource
    from kohaku.security.desktop_permissions import WorkspaceFullAccessReference

    backend, key = _store(tmp_path)
    # Plant a stale execution_recovery_required fence on a settled session.
    snap = backend.source.load_source_snapshot(key)
    header = dict(snap.header)
    header["metadata"] = dict(header["metadata"])
    header["metadata"]["execution_recovery_required"] = True
    header["revision"] += 1
    backend.source._write(header, snap.events)

    fake_sessions = MagicMock()
    fake_sessions.has_managed_authority = False
    fake_sessions.source_backend.return_value = backend
    fake_sessions.desktop_permissions.authorizes_full.return_value = False
    loop = AgentLoop.__new__(AgentLoop)
    loop.sessions = fake_sessions
    loop._source_root_binding_scope = lambda _k: _noop_ctx()

    ref = WorkspaceFullAccessReference(
        session_key=key,
        source_binding={
            "store_identity": snap.state.store_identity,
            "incarnation": snap.state.incarnation,
            "generation": snap.state.generation,
        },
        epoch=1,
        _token=object(),
    )
    req = TurnRequest(
        prompt="hello",
        content="hello",
        source=TurnSource.DIRECT,
        session_key=key,
    )
    ctx = TurnContext(session_key=key, run_id="run-unauth", request=req)

    with pytest.raises(WorkspaceScopeError) as exc_info:
        async with loop._source_execution(
            key,
            ctx,
            workspace_access_continuation=None,
            workspace_full_reference=ref,
        ):
            pass
    assert exc_info.value.status == 409
    assert exc_info.value.message == "full_access_unavailable"
    # Disk fence MUST still be present because authorization ran before reconcile_stale.
    after = backend.source.load_source_snapshot(key)
    assert after.header["metadata"].get("execution_recovery_required") is True


async def test_unauthorized_persistent_workspace_full_reference_does_not_clear_recovery_fence(
    tmp_path: Path,
) -> None:
    from unittest.mock import MagicMock

    from kohaku.agent.loop import AgentLoop, WorkspaceScopeError
    from kohaku.agent.turn import TurnRequest, TurnSource
    from kohaku.security.desktop_permissions import WorkspaceFullAccessReference
    from tests.session.test_execution_auto_recovery import add_unresolved_call

    backend, key = _store(tmp_path)
    add_unresolved_call(backend, key, tool="exec")
    snap = backend.source.load_source_snapshot(key)
    header = dict(snap.header)
    header["metadata"] = dict(header["metadata"])
    header["metadata"]["execution_recovery_required"] = True
    header["revision"] += 1
    backend.source._write(header, snap.events)

    fake_sessions = MagicMock()
    fake_sessions.has_managed_authority = False
    fake_sessions.source_backend.return_value = backend
    fake_sessions.desktop_permissions.is_temporary_full_reference.return_value = False
    fake_sessions.desktop_permissions.authorizes_full.return_value = False
    loop = AgentLoop.__new__(AgentLoop)
    loop.sessions = fake_sessions
    loop._source_root_binding_scope = lambda _k: _noop_ctx()

    ref = WorkspaceFullAccessReference(
        session_key=key,
        source_binding={
            "store_identity": snap.state.store_identity,
            "incarnation": snap.state.incarnation,
            "generation": snap.state.generation,
        },
        epoch=1,
        _token=object(),
    )
    req = TurnRequest(
        prompt="hello",
        content="hello",
        source=TurnSource.DIRECT,
        session_key=key,
    )
    ctx = TurnContext(session_key=key, run_id="run-unauth-persistent", request=req)

    with pytest.raises(WorkspaceScopeError) as exc_info:
        async with loop._source_execution(
            key,
            ctx,
            workspace_access_continuation=None,
            workspace_full_reference=ref,
        ):
            pass
    assert exc_info.value.status == 409
    assert exc_info.value.message == "full_access_unavailable"
    after = backend.source.load_source_snapshot(key)
    assert after.header["metadata"].get("execution_recovery_required") is True
    assert not [ev for ev in after.events if ev.get("role") == "tool"]


from contextlib import nullcontext as _noop_ctx  # noqa: E402
