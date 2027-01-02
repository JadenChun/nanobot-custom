"""Exercise the runner using an admitted source writer and scripted backend."""

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import replace

import pytest

from kohaku.agent.hook import AgentHook
from kohaku.agent.turn import ApprovalDecision
from kohaku.harness.backend import (
    ExternalApprovalRegistry,
    ExternalReasoning,
    ExternalSessionStarted,
    ExternalText,
    ExternalToolBatchReady,
    ExternalToolCall,
    ExternalToolIntent,
    ExternalToolPolicy,
    ExternalToolResult,
    ExternalTurnFinished,
    ExternalTurnRequest,
    SessionHarnessBinding,
)
from kohaku.harness.runner import ExternalHarnessRunner
from kohaku.providers.base import GenerationSettings
from kohaku.session.execution_owner import acquire_execution
from kohaku.session.manager import JsonlSessionStore, Session
from kohaku.session.turn_writer import SourceTurnWriter
from kohaku.utils.llm_runtime import LLMRuntime


class CaptureHook(AgentHook):
    def __init__(self):
        super().__init__()
        self.text = []
        self.reasoning = []

    async def on_stream(self, context, delta):
        self.text.append(delta)

    async def emit_reasoning(self, text):
        self.reasoning.append(text)

    async def emit_reasoning_end(self):
        self.reasoning.append(None)


class ScriptedProcess:
    def __init__(self, script, session_id):
        self.script = script
        self.session_id = session_id
        self.closed = asyncio.Event()
        self.close_task = None

    async def run(self, request, approve):
        yield ExternalSessionStarted(self.session_id)
        async for event in self.script(request, approve):
            yield event

    async def close(self):
        self.close_task = asyncio.current_task()
        self.closed.set()


class ScriptedBackend:
    def __init__(self, script):
        self.script = script
        self.starts = []
        self.processes = []

    async def start(self, request, *, resume, fork_session):
        self.starts.append((resume, fork_session, request.policy.mode))
        session_id = resume if resume and not fork_session else f"sdk-{len(self.starts)}"
        process = ScriptedProcess(self.script, session_id)
        self.processes.append(process)
        return process


@pytest.fixture
def store(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return JsonlSessionStore(workspace, sessions_root=tmp_path / "sessions")


@asynccontextmanager
async def request_for(store, run_id, key="test:external", **updates):
    if store.load(key) is None:
        session = Session(key, messages=[{"role": "user", "content": "Investigate."}])
        store.save(session)
        store.source.upgrade_source_session(
            key, expected_revision=session.revision, expected_generation=session.generation,
            expected_incarnation=session.incarnation,
        )
    async with acquire_execution(store, key, run_id=run_id) as owner:
        request = ExternalTurnRequest(
            session_key=key, run_id=run_id,
            binding=SessionHarnessBinding("external", "claude_sdk", None, None, 3),
            workspace=store.workspace, prompt="Continue.",
            runtime=LLMRuntime(None, "test-model", GenerationSettings(), 4096),
            hook=CaptureHook(), writer=SourceTurnWriter(store.source, owner, run_id=run_id),
            is_authorized=lambda: True,
        )
        yield replace(request, **updates)


async def test_streams_reasoning_and_records_normalized_tools_and_observed_edits(store):
    tools = ("Read", "Write", "Edit", "Bash", "Glob", "Grep")
    file_edit = {"path": "new.txt", "call_id": "1", "tool": "write_file"}
    async def script(request, approve):
        yield ExternalReasoning("thinking")
        yield ExternalText("Checking. ")
        for i, tool in enumerate(tools):
            arguments = {"file_path": "new.txt"} if i < 3 else {}
            yield ExternalToolIntent(ExternalToolCall(str(i), tool, arguments))
        for i in range(len(tools)):
            yield ExternalToolResult(str(i), "tool output", file_edit=file_edit if i == 1 else None)
        yield ExternalText("Done.")
        yield ExternalTurnFinished()
    runner = ExternalHarnessRunner(ScriptedBackend(script))
    try:
        async with request_for(store, "first") as request:
            outcome = await runner.run(request)
            events = request.writer.stream_events()
            assert request.hook.text == ["Checking. ", "Done."]
            assert request.hook.reasoning == ["thinking", None]
        assert outcome.content == "Checking. Done."
        assert outcome.status == "completed"
        assert "thinking" not in json.dumps(events)
        intents = [entry for entry in events if entry.get("tool_calls")][0]
        expected = ["read_file", "write_file", "edit_file", "exec", "find_files", "grep"]
        assert [call["function"]["name"] for call in intents["tool_calls"]] == expected
        assert json.loads(intents["tool_calls"][0]["function"]["arguments"]) == {"path": "new.txt"}
        assert [entry["name"] for entry in events if entry["role"] == "tool"] == expected
        assert events[-1]["fileEdits"] == [file_edit]
    finally:
        await runner.shutdown()


def _budget_script(progress_slices: int):
    """Exhaust the turn budget; make tool progress only in the first slices."""
    prompts: list[tuple[str, int | None, frozenset[str] | None]] = []

    async def script(request, approve):
        prompts.append((request.prompt, request.max_turns, request.policy.allowed_tools))
        if request.prompt.startswith("[Internal handoff]"):
            yield ExternalText("Handoff: edited a.py; tests not run yet.")
            yield ExternalTurnFinished()
            return
        slice_index = sum(1 for prompt, _, _ in prompts if not prompt.startswith("[Internal handoff]"))
        if slice_index <= progress_slices:
            call_id = f"read-{slice_index}"
            yield ExternalToolIntent(ExternalToolCall(call_id, "Read", {"file_path": "a.py"}))
            yield ExternalToolResult(call_id, "contents")
        yield ExternalTurnFinished(error="Claude Code reached its turn budget.", exhausted=True)

    return script, prompts


async def test_budget_exhaustion_with_progress_resumes_the_same_session(store):
    calls = 0
    prompts = []

    async def script(request, approve):
        nonlocal calls
        calls += 1
        prompts.append(request.prompt)
        if calls == 1:
            yield ExternalToolIntent(ExternalToolCall("1", "Read", {"file_path": "a.py"}))
            yield ExternalToolResult("1", "contents")
            yield ExternalTurnFinished(error="budget", exhausted=True)
        else:
            yield ExternalText("Finished.")
            yield ExternalTurnFinished()

    backend = ScriptedBackend(script)
    runner = ExternalHarnessRunner(backend)
    try:
        async with request_for(store, "run", max_turns=5, max_continuations=2) as request:
            outcome = await runner.run(request)
        assert outcome.status == "completed"
        assert outcome.continuation_rounds == 1
        assert outcome.content.endswith("Finished.")
        assert backend.starts == [(None, False, "sandbox"), ("sdk-1", False, "sandbox")]
        assert prompts[1].startswith("[Internal continuation 1/2]")
    finally:
        await runner.shutdown()


async def test_budget_exhaustion_without_progress_writes_a_tool_free_handoff(store):
    script, prompts = _budget_script(progress_slices=0)
    backend = ScriptedBackend(script)
    runner = ExternalHarnessRunner(backend)
    try:
        async with request_for(store, "run", max_turns=5, max_continuations=3) as request:
            outcome = await runner.run(request)
        assert outcome.status == "exhausted"
        assert outcome.continuation_rounds == 0
        assert outcome.error == "Claude Code reached its turn budget."
        assert outcome.handoff == "Handoff: edited a.py; tests not run yet."
        assert outcome.binding.external_session_id == "sdk-1"
        assert prompts[-1] == (prompts[-1][0], 1, frozenset())
        assert prompts[-1][0].startswith("[Internal handoff]")
    finally:
        await runner.shutdown()


async def test_budget_continuations_stop_at_their_limit(store):
    script, prompts = _budget_script(progress_slices=10)
    runner = ExternalHarnessRunner(ScriptedBackend(script))
    try:
        async with request_for(store, "run", max_turns=5, max_continuations=2) as request:
            outcome = await runner.run(request)
        assert outcome.status == "exhausted"
        assert outcome.continuation_rounds == 2
        assert [prompt.split("]")[0] for prompt, _, _ in prompts] == [
            "Continue.", "[Internal continuation 1/2", "[Internal continuation 2/2",
            "[Internal handoff",
        ]
        assert outcome.handoff is not None
    finally:
        await runner.shutdown()


async def test_idle_mode_changes_and_fork_resume_the_current_session_id(store):
    async def script(request, approve):
        if request.run_id == "two":
            yield ExternalSessionStarted("current-id")
        yield ExternalText("Done.")
        yield ExternalTurnFinished()
    backend = ScriptedBackend(script)
    runner = ExternalHarnessRunner(backend, idle_timeout=0.05)
    observed = []
    try:
        for run in ("one", "two"):
            async with request_for(store, run, on_session_id=observed.append) as request:
                await runner.run(request)
        assert backend.starts == [(None, False, "sandbox")]
        assert observed == ["sdk-1", "current-id"]
        await asyncio.wait_for(backend.processes[0].closed.wait(), 3)
        async with request_for(store, "three") as request:
            await runner.run(request)
        async with request_for(store, "four", policy=ExternalToolPolicy(mode="full_access")) as request:
            await runner.run(request)
        assert backend.starts[1:] == [
            ("current-id", False, "sandbox"), ("current-id", False, "full_access"),
        ]
        assert backend.processes[1].closed.is_set()
        async with request_for(
            store, "fork", key="test:fork", prior_external_session_id="current-id",
            on_session_id=observed.append,
        ) as request:
            result = await runner.run(request)
        assert backend.starts[-1] == ("current-id", True, "sandbox")
        assert result.binding.external_session_id == observed[-1] != "current-id"
        snapshot = store.source.load_source_snapshot("test:fork")
        assert snapshot.header["metadata"]["harness_binding"]["external_session_id"] == observed[-1]
    finally:
        await runner.shutdown()


@pytest.mark.parametrize(
    ("command", "action", "allowed", "saved"),
    [
        ("pytest -q", "approve", True, []),
        ("pytest -q", "deny", False, []),
        ("pytest -q", "approve_and_save", True, ["pytest"]),
        ("pytest -q && echo done", "approve_and_save", False, []),
    ],
)
async def test_approval_is_bound_single_use_and_saves_only_eligible_commands(
    store, command, action, allowed, saved,
):
    persisted = []
    registry = ExternalApprovalRegistry(persisted.append)
    async def notify(approval):
        decision = ApprovalDecision(
            approval.approval_id, action, approval.session_key,
            run_id=approval.run_id, generation=approval.runtime_generation,
        )
        assert not registry.resolve(replace(decision, generation=0))
        assert not registry.resolve(replace(decision, run_id="other"))
        assert not registry.resolve(replace(decision, session_key="test:other"))
        assert not registry.resolve(decision, save_exclusion_command="other")
        if action == "approve_and_save" and not saved:
            assert approval.save_exclusion_command is None
            assert not registry.resolve(decision)
            decision = replace(decision, decision="deny")
        assert registry.resolve(decision)
        assert not registry.resolve(decision)
    async with request_for(store, "approval", on_approval=notify) as request:
        call = ExternalToolCall("call-1", "exec", {"command": command})
        assert await registry.request(request, call, "Run outside the sandbox?", True) == (action if allowed else "deny")
    assert persisted == saved


async def test_stop_closes_process_and_dismisses_pending_approval(store):
    approval_pending = asyncio.Future()
    async def notify(approval):
        approval_pending.set_result(approval)

    async def script(request, approve):
        await approve(ExternalToolCall("tool-1", "Bash", {"command": "pytest"}), "Allow?", True)
        yield ExternalTurnFinished()

    backend = ScriptedBackend(script)
    runner = ExternalHarnessRunner(backend)

    async def run():
        async with request_for(store, "stop", on_approval=notify) as request:
            return await runner.run(request)

    task = asyncio.create_task(run())
    try:
        pending = await asyncio.wait_for(approval_pending, 3)
        await runner.stop("test:external")
        with pytest.raises(asyncio.CancelledError):
            await task
        assert backend.processes[0].closed.is_set()
        assert not runner.approvals.resolve(ApprovalDecision(
            pending.approval_id, "approve", pending.session_key,
            run_id=pending.run_id, generation=pending.runtime_generation,
        ))
        events = store.source.load_source_snapshot("test:external").events
        assert events[-1]["_external_outcome"] == "cancelled"
    finally:
        await runner.shutdown()


async def test_explicit_stop_preserves_partial_output_and_admits_followup(store):
    entered = asyncio.Event()

    async def script(request, approve):
        if request.run_id == "stop":
            yield ExternalText("partial output")
            entered.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                return
        else:
            yield ExternalText("follow-up")
            yield ExternalTurnFinished()

    backend = ScriptedBackend(script)
    runner = ExternalHarnessRunner(backend)
    requests = []

    async def stopped_turn():
        async with request_for(store, "stop") as request:
            requests.append(request)
            return await runner.run(request)

    task = asyncio.create_task(stopped_turn())
    try:
        await asyncio.wait_for(entered.wait(), 3)
        await runner.stop("test:external")
        outcome = await task
        assert outcome.status == "cancelled"

        events = store.source.load_source_snapshot("test:external").events
        assert events[-1]["_external_outcome"] == "cancelled"
        assert requests[0].hook.text == ["partial output"]
        assert backend.processes[0].closed.is_set()
        assert backend.processes[0].close_task is task

        async with request_for(store, "follow-up") as request:
            outcome = await runner.run(request)
        assert outcome.status == "completed"
        assert outcome.content == "follow-up"
    finally:
        await runner.shutdown()


async def test_explicit_stop_stays_cancelled_when_process_teardown_raises(store):
    entered = asyncio.Event()

    async def script(request, approve):
        yield ExternalText("partial output")
        yield ExternalToolIntent(ExternalToolCall(
            "completed", "Write", {"file_path": "done.txt", "content": "done"},
        ))
        yield ExternalToolBatchReady()
        yield ExternalToolResult("completed", "persisted tool output")
        yield ExternalToolIntent(ExternalToolCall(
            "pending", "Bash", {"command": "make another change"},
        ))
        yield ExternalToolBatchReady()
        entered.set()
        await asyncio.Future()

    backend = ScriptedBackend(script)
    runner = ExternalHarnessRunner(backend)

    async def stopped_turn():
        async with request_for(store, "stop") as request:
            return await runner.run(request)

    task = asyncio.create_task(stopped_turn())
    try:
        await asyncio.wait_for(entered.wait(), 3)
        process = backend.processes[0]

        async def fail_close():
            process.close_task = asyncio.current_task()
            process.closed.set()
            raise RuntimeError("SDK teardown failed")

        process.close = fail_close
        await runner.stop("test:external")
        with pytest.raises(asyncio.CancelledError):
            await task

        events = store.source.load_source_snapshot("test:external").events
        assert [event["_external_outcome"] for event in events if "_external_outcome" in event] == [
            "cancelled",
        ]
        assert any(
            event.get("role") == "tool" and event.get("content") == "persisted tool output"
            for event in events
        )
        assert process.closed.is_set()
    finally:
        await runner.shutdown()


async def test_unclean_harness_crash_keeps_execution_recovery_required(store):
    async def script(request, approve):
        yield ExternalToolIntent(ExternalToolCall(
            "tool-1", "Bash", {"command": "make change"},
        ))
        yield ExternalToolBatchReady()
        raise RuntimeError("The harness disconnected before reporting the result.")

    runner = ExternalHarnessRunner(ScriptedBackend(script))
    try:
        async with request_for(store, "crash") as request:
            with pytest.raises(RuntimeError, match="disconnected"):
                await runner.run(request)

        snapshot = store.source.load_source_snapshot("test:external")
        assert snapshot.header["metadata"].get("execution_recovery_required") is True
    finally:
        await runner.shutdown()


@pytest.mark.parametrize("cancel", ["run", "session"])
async def test_approval_waiter_is_dismissed_by_its_owner(store, cancel):
    registry = ExternalApprovalRegistry()
    async def notify(approval):
        if cancel == "run":
            registry.cancel_for_run(approval.run_id)
        else:
            registry.cancel_for_session(approval.session_key)
    async with request_for(store, "cancel", on_approval=notify) as request:
        assert await registry.request(
            request, ExternalToolCall("tool", "exec", {"command": "pytest"}), "Allow?", True,
        ) == "deny"


async def test_bridged_mcp_call_after_prior_batch_runs_under_real_execution_owner(store):
    import aiohttp

    from kohaku.agent.tools.base import Tool
    from kohaku.agent.tools.context import (
        RequestContext,
        current_request_context,
        request_context,
    )
    from kohaku.agent.tools.registry import ToolRegistry
    from kohaku.agent.turn import TurnContext
    from kohaku.events import EventSink
    from kohaku.harness.direct import run_direct_turn
    from kohaku.harness.mcp_bridge import LoopbackMCPBridge
    from kohaku.security.workspace_access import build_workspace_scope

    key = "test:bridged-real-owner"
    session = Session(key, messages=[{"role": "user", "content": "Check org."}])
    store.save(session)
    store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )

    observed: list[tuple[str, str]] = []
    owner_ref: list[object] = []

    class _ProbeTool(Tool):
        @property
        def name(self):
            return "mcp_probe"

        @property
        def description(self):
            return "Probe bridged MCP tool."

        @property
        def parameters(self):
            return {"type": "object", "properties": {"id": {"type": "string"}}}

        async def execute(self, **kwargs):
            owner_ref[0].validate_dispatch()
            req_ctx = current_request_context()
            assert req_ctx is not None and req_ctx.tool_execution is not None
            observed.append((req_ctx.tool_execution.tool_name, req_ctx.tool_execution.tool_call_id))
            return f"org:{kwargs.get('id')}"

    class _NoopPermissions:
        def is_current_full_reference(self, _ref):
            return False

        def register_native_stdin(self, *_args, **_kwargs):
            return True

        def unregister_native_stdin(self, *_args, **_kwargs):
            return None

    async def script(request, approve):
        del approve
        # First batch settles completely so ordinal 0 is already completed.
        yield ExternalToolIntent(ExternalToolCall("exec-1", "exec", {"command": "git status"}))
        yield ExternalToolBatchReady()
        yield ExternalToolResult("exec-1", "clean")
        # Second batch omits ExternalToolBatchReady (Antigravity ACP behavior).
        yield ExternalToolIntent(ExternalToolCall("mcp-1", "mcp_probe", {"id": "org-1"}))
        bridge = LoopbackMCPBridge(request.bridged_tools, request.execute_bridged_tool)
        await bridge.start()
        try:
            async with aiohttp.ClientSession() as client:
                async with client.post(
                    bridge.url,
                    headers={"Authorization": f"Bearer {bridge.auth_token}"},
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {"name": "mcp_probe", "arguments": {"id": "org-1"}},
                    },
                ) as resp:
                    assert resp.status == 200
                    payload = await resp.json()
                    assert payload["result"]["isError"] is False
                    assert payload["result"]["content"][0]["text"] == "org:org-1"
        finally:
            await bridge.close()
        yield ExternalToolResult("mcp-1", "org:org-1")
        yield ExternalTurnFinished()

    tools = ToolRegistry()
    tools.register(_ProbeTool())
    runner = ExternalHarnessRunner({"antigravity_acp": ScriptedBackend(script)})
    try:
        async with acquire_execution(store, key, run_id="bridged-real") as owner:
            owner_ref.append(owner)
            writer = SourceTurnWriter(store.source, owner, run_id="bridged-real")
            req_ctx = RequestContext(
                channel="websocket",
                chat_id="bridged-real",
                session_key=key,
                source_state=owner.read_snapshot().state,
            )
            with request_context(req_ctx):
                await run_direct_turn(
                    runner,
                    context=TurnContext(
                        run_id="bridged-real",
                        session_key=key,
                        source_writer=writer,
                        execution_owner=owner,
                    ),
                    binding=SessionHarnessBinding("external", "antigravity_acp", None, None, 0),
                    scope=build_workspace_scope(store.workspace, "restricted"),
                    prompt="check org",
                    runtime=LLMRuntime(
                        type("P", (), {"provider_name": "antigravity"})(),
                        "antigravity/gemini-4-neon",
                        GenerationSettings(),
                        4096,
                    ),
                    policy=ExternalToolPolicy(write_scope=(), allow_bridged_tools=True),
                    permissions=_NoopPermissions(),
                    hook=CaptureHook(),
                    events=EventSink(),
                    usage_source="user",
                    private_roots=(),
                    is_closing=lambda: False,
                    workspace_is_authorized=lambda: True,
                    tools=tools,
                    persist_session_binding=False,
                )
        assert observed == [("mcp_probe", "mcp-1")]
        events = store.source.load_source_snapshot(key).events
        tool_events = [e for e in events if e.get("role") == "tool"]
        assert [(e["tool_call_id"], e["name"], e["_outcome_status"]) for e in tool_events] == [
            ("exec-1", "exec", "ok"),
            ("mcp-1", "mcp_probe", "ok"),
        ]
        assert events[-1]["_external_outcome"] == "completed"
    finally:
        await runner.shutdown()


async def test_concurrent_and_fallback_bridged_calls_under_real_execution_owner(store):
    hooks_slot = []
    batch_calls = 0

    async def script(request, approve):
        del request, approve
        hooks = hooks_slot[0]
        # Open batch forces fallback identity minting from unregistered tasks.
        yield ExternalToolIntent(ExternalToolCall("open-1", "exec", {"command": "sleep 1"}))
        yield ExternalToolBatchReady()
        fallback_a, fallback_b = await asyncio.gather(
            asyncio.create_task(hooks.prepare_bridged_call("mcp_a", {"i": 1})),
            asyncio.create_task(hooks.prepare_bridged_call("mcp_b", {"i": 2})),
        )
        assert fallback_a[0] is None and fallback_a[1] is not None
        assert fallback_b[0] is None and fallback_b[1] is not None
        assert fallback_a[1].execution_id != fallback_b[1].execution_id
        yield ExternalToolResult("open-1", "done")

        # Queued intent without ExternalToolBatchReady + two concurrent callers:
        # begin_tool_batch must fire once, one caller claims mcp-c, the other falls back.
        yield ExternalToolIntent(ExternalToolCall("mcp-c", "mcp_c", {"i": 3}))
        res_1, res_2 = await asyncio.gather(
            asyncio.create_task(hooks.prepare_bridged_call("mcp_c", {"i": 3})),
            asyncio.create_task(hooks.prepare_bridged_call("mcp_c", {"i": 3})),
        )
        claimed = [r[0] for r in (res_1, res_2) if r[0] is not None]
        fallbacks = [r[0] for r in (res_1, res_2) if r[0] is None]
        assert claimed == ["mcp-c"]
        assert len(fallbacks) == 1
        assert res_1[1] is not None and res_2[1] is not None
        yield ExternalToolResult("mcp-c", "ok-c")
        yield ExternalTurnFinished()

    runner = ExternalHarnessRunner(ScriptedBackend(script))
    try:
        async with request_for(store, "concurrent-bridged") as request:
            orig_begin = request.writer.begin_tool_batch

            def counting_begin(payload):
                nonlocal batch_calls
                batch_calls += 1
                return orig_begin(payload)

            request.writer.begin_tool_batch = counting_begin
            request = replace(request, on_bridged_hooks_ready=hooks_slot.append)
            outcome = await runner.run(request)
        assert outcome.status == "completed"
        assert batch_calls == 2
        events = store.source.load_source_snapshot("test:external").events
        tool_events = [e for e in events if e.get("role") == "tool"]
        assert [(e["tool_call_id"], e["name"], e["_outcome_status"]) for e in tool_events] == [
            ("open-1", "exec", "ok"),
            ("mcp-c", "mcp_c", "ok"),
        ]
    finally:
        await runner.shutdown()


async def test_write_batch_is_atomic_when_begin_tool_batch_fails(store):
    from kohaku.harness.runner import _Turn

    async with request_for(store, "atomic-batch") as request:
        turn = _Turn(request)

        def fail_begin(_payload):
            raise RuntimeError("boom")

        request.writer.begin_tool_batch = fail_begin
        await turn.tool_intent(ExternalToolCall("c1", "mcp_probe", {"x": 1}))
        with pytest.raises(RuntimeError, match="boom"):
            await turn.write_batch()
        assert turn.active_calls == {}
        assert "c1" in turn.queued_calls


async def test_stop_during_inflight_loopback_mcp_bridged_call_cancels_promptly(store):
    import aiohttp

    from kohaku.agent.tools.base import Tool
    from kohaku.agent.tools.context import RequestContext, request_context
    from kohaku.agent.tools.registry import ToolRegistry
    from kohaku.agent.turn import TurnContext
    from kohaku.events import EventSink
    from kohaku.harness.direct import run_direct_turn
    from kohaku.harness.mcp_bridge import LoopbackMCPBridge
    from kohaku.security.workspace_access import build_workspace_scope

    key = "test:bridged-stop"
    session = Session(key, messages=[{"role": "user", "content": "Wait forever."}])
    store.save(session)
    store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )

    entered = asyncio.Event()
    owner_ref: list[object] = []

    class _BlockingTool(Tool):
        @property
        def name(self):
            return "mcp_block"

        @property
        def description(self):
            return "Block until cancelled."

        @property
        def parameters(self):
            return {"type": "object", "properties": {}}

        async def execute(self, **_kwargs):
            owner_ref[0].validate_dispatch()
            entered.set()
            await asyncio.Future()
            return "never"

    class _NoopPermissions:
        def is_current_full_reference(self, _ref):
            return False

        def register_native_stdin(self, *_args, **_kwargs):
            return True

        def unregister_native_stdin(self, *_args, **_kwargs):
            return None

    async def script(request, approve):
        del approve
        yield ExternalToolIntent(ExternalToolCall("blk-1", "mcp_block", {}))
        bridge = LoopbackMCPBridge(request.bridged_tools, request.execute_bridged_tool)
        await bridge.start()
        try:
            async with aiohttp.ClientSession() as client:
                async with client.post(
                    bridge.url,
                    headers={"Authorization": f"Bearer {bridge.auth_token}"},
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {"name": "mcp_block", "arguments": {}},
                    },
                ) as resp:
                    await resp.text()
        finally:
            await bridge.close()
        yield ExternalToolResult("blk-1", "never")
        yield ExternalTurnFinished()

    tools = ToolRegistry()
    tools.register(_BlockingTool())
    runner = ExternalHarnessRunner({"antigravity_acp": ScriptedBackend(script)})

    async def run_turn():
        async with acquire_execution(store, key, run_id="bridged-stop") as owner:
            owner_ref.append(owner)
            writer = SourceTurnWriter(store.source, owner, run_id="bridged-stop")
            req_ctx = RequestContext(
                channel="websocket",
                chat_id="bridged-stop",
                session_key=key,
                source_state=owner.read_snapshot().state,
            )
            with request_context(req_ctx):
                return await run_direct_turn(
                    runner,
                    context=TurnContext(
                        run_id="bridged-stop",
                        session_key=key,
                        source_writer=writer,
                        execution_owner=owner,
                    ),
                    binding=SessionHarnessBinding("external", "antigravity_acp", None, None, 0),
                    scope=build_workspace_scope(store.workspace, "restricted"),
                    prompt="block",
                    runtime=LLMRuntime(
                        type("P", (), {"provider_name": "antigravity"})(),
                        "antigravity/gemini-4-neon",
                        GenerationSettings(),
                        4096,
                    ),
                    policy=ExternalToolPolicy(write_scope=(), allow_bridged_tools=True),
                    permissions=_NoopPermissions(),
                    hook=CaptureHook(),
                    events=EventSink(),
                    usage_source="user",
                    private_roots=(),
                    is_closing=lambda: False,
                    workspace_is_authorized=lambda: True,
                    tools=tools,
                    persist_session_binding=False,
                )

    task = asyncio.create_task(run_turn())
    try:
        await asyncio.wait_for(entered.wait(), timeout=5.0)
        await asyncio.wait_for(runner.stop(key), timeout=5.0)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5.0)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await runner.shutdown()


@pytest.mark.parametrize("read_only", [False, True])
async def test_acp_native_write_without_permission_callback(store, tmp_path, read_only):
    from kohaku.agent.tools.sandbox import managed_bwrap_available
    from kohaku.harness.antigravity_acp import AntigravityACPBackend

    if not managed_bwrap_available():
        pytest.skip("This test requires bubblewrap.")
    private = store.workspace / "private"
    private.mkdir()
    protected = (store.workspace if read_only else private) / "blocked.txt"
    protected.write_text("original")
    allowed = store.workspace / "allowed.txt"
    executable = tmp_path / "agy"
    executable.write_text('''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

def send(**fields):
    print(json.dumps({"jsonrpc": "2.0", **fields}), flush=True)

for line in sys.stdin:
    msg = json.loads(line)
    result = {"sessionId": "test"}
    if msg["method"] == "session/prompt":
        prompt = msg["params"]["prompt"][-1]["text"]
        if prompt != "continue":
            path = Path(prompt)
            assert os.statvfs(path).f_flag & os.ST_RDONLY
            send(method="session/update", params={"update": {
                "sessionUpdate": "tool_call", "toolCallId": "w", "name": "write_file",
                "args": {"Path": prompt}, "status": "in_progress"}})
            try:
                path.write_text("changed")
            except OSError:
                send(method="session/update", params={"update": {
                    "sessionUpdate": "tool_call_update", "toolCallId": "w", "status": "failed"}})
            if path.parent.name == "private":
                Path("allowed.txt").write_text("changed")
        else:
            send(method="session/update", params={"update": {
                "sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "ready"}}})
        result = {"stopReason": "end_turn"}
    send(id=msg["id"], result=result)
''')
    executable.chmod(0o700)
    runner = ExternalHarnessRunner({"antigravity_acp": AntigravityACPBackend(cli_path=str(executable))})
    settings = {
        "binding": SessionHarnessBinding("external", "antigravity_acp", None, None, 3),
        "private_roots": (private,),
        "policy": ExternalToolPolicy(mode="full_access", write_scope=() if read_only else None),
    }
    try:
        async with request_for(store, "first", prompt=str(protected), **settings) as request:
            await runner.run(request)
            result, = [e for e in request.writer.stream_events() if e["role"] == "tool"]
            assert result["tool_call_id"] == "w" and result["_outcome_status"] == "error"
            assert result["_dispatched"] is True
        assert protected.read_text() == "original"
        if not read_only:
            assert allowed.read_text() == "changed"
        async with request_for(store, "next", prompt="continue", **settings) as request:
            assert (await runner.run(request)).content == "ready"
    finally:
        await runner.shutdown()
