"""Shared conformance suite run across every registered external harness."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from kohaku.agent.hook import AgentHook
from kohaku.agent.loop import _build_cross_backend_delta_handoff
from kohaku.agent.progress_hook import AgentProgressHook
from kohaku.agent.run_control import (
    ActiveRunHandle,
    ExternalTaskRunControlAdapter,
    SessionRunController,
)
from kohaku.agent.tools.base import Tool
from kohaku.agent.tools.context import (
    RequestContext,
    ToolExecutionIdentity,
    current_request_context,
    request_context,
)
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.agent.turn import ToolOutcome, TurnContext
from kohaku.board import Board
from kohaku.board.tools import BoardTool
from kohaku.events import EventSink
from kohaku.harness.backend import (
    ExternalEvent,
    ExternalSessionStarted,
    ExternalText,
    ExternalToolBatchReady,
    ExternalToolCall,
    ExternalToolIntent,
    ExternalToolPolicy,
    ExternalToolResult,
    ExternalTurnFinished,
    ExternalTurnRequest,
    RequestApproval,
    format_runtime_context_blocks,
)
from kohaku.harness.direct import run_direct_turn
from kohaku.harness.policy import ExternalPathPolicy, build_private_roots
from kohaku.harness.registry import (
    all_harness_specs,
    direct_session_harnesses,
    get_harness_spec,
    harness_capabilities,
    resolve_turn_execution,
)
from kohaku.harness.runner import ExternalHarnessRunner
from kohaku.llm_usage import LLMCallRecord
from kohaku.runtime_context import RuntimeContextBlock
from kohaku.security.workspace_access import build_workspace_scope
from kohaku.session.harness_binding import (
    EXTERNAL_ACTIVE_RUN_KEY,
    EXTERNAL_RECOVERY_KEY,
    SessionHarnessBinding,
)
from kohaku.session.manager import SessionManager
from kohaku.session.recovery import RecoveryCoordinator
from kohaku.session.source_projection import SourceNode
from kohaku.session.turn_writer import SourceTurnWriter
from kohaku.webui.metadata import WEBSOCKET_TURN_OWNER_METADATA_KEY

ALL_HARNESSES = tuple(spec.id for spec in all_harness_specs())


class _FakeSourceStore:
    """Minimal durable-like source store for conformance tests."""

    def __init__(self, key: str, state: Any) -> None:
        self.key = key
        self.state = state
        self.metadata: dict[str, Any] = {}
        self.events: list[dict[str, Any]] = []
        self.recovery_required = False
        self.owner = self

    def validate_dispatch(self) -> None:
        return None

    def read_snapshot(self) -> SimpleNamespace:
        return SimpleNamespace(
            state=self.state,
            header={"metadata": dict(self.metadata)},
            events=list(self.events),
        )

    def append_source_events(
        self, _key: str, _state: Any, new_events: list[dict[str, Any]], *, owner: Any = None,
    ) -> SimpleNamespace:
        del owner
        for ev in new_events:
            self.events.append(ev)
        return self.read_snapshot()

    def update_metadata(
        self, _key: str, updates: dict[str, Any], removals: tuple[str, ...] = (),
    ) -> None:
        for rem in removals:
            self.metadata.pop(rem, None)
        self.metadata.update(updates)


class _DummyPermissions:
    def is_current_full_reference(self, _ref: object) -> bool:
        return False

    def register_native_stdin(self, *_args: object, **_kwargs: object) -> bool:
        return True

    def unregister_native_stdin(self, *_args: object, **_kwargs: object) -> None:
        return None


def _make_source_state(session_key: str) -> Any:
    return SimpleNamespace(
        store_identity="store-conf",
        session_key=session_key,
        incarnation="inc-1",
        generation=1,
        revision=1,
        same_origin=lambda other: (
            getattr(other, "store_identity", None) == "store-conf"
            and getattr(other, "session_key", None) == session_key
        ),
    )


def _make_runtime(
    model: str = "custom/model",
    *,
    external_harness: str | None = None,
    model_transport: str | None = None,
) -> Any:
    provider = SimpleNamespace(
        provider_name=external_harness or "custom",
        external_harness=external_harness,
        model_transport=model_transport,
    )
    return SimpleNamespace(
        provider=provider,
        model=model,
        generation=SimpleNamespace(reasoning_effort=None, max_tokens=4096),
    )


class _NoopHook(AgentHook):
    pass


def test_registry_invariants_and_turn_router_matrix():
    assert set(ALL_HARNESSES) == {"claude_sdk", "antigravity_acp"}
    assert direct_session_harnesses() == {"claude_sdk"}
    caps = harness_capabilities()
    assert set(caps) == set(ALL_HARNESSES)

    native_rt = _make_runtime("openai/gpt-5")
    gemini_rt = _make_runtime(
        "antigravity/gemini-4-neon",
        external_harness="antigravity_acp",
        model_transport="provider_coupled",
    )
    claude_sub_rt = _make_runtime(
        "claude_code/claude-sonnet-5-5",
        external_harness="claude_sdk",
        model_transport="harness_native_auth",
    )
    claude_binding = SessionHarnessBinding("external", "claude_sdk", "sid-c", "/repo", 1)

    # Normal Kohaku chat
    assert resolve_turn_execution(None, native_rt) is None
    plan_gem = resolve_turn_execution(None, gemini_rt)
    assert plan_gem is not None
    assert (plan_gem.harness, plan_gem.transport_mode, plan_gem.resume_slot, plan_gem.persist_session_binding) == (
        "antigravity_acp", "provider_coupled", "antigravity_acp", False,
    )
    plan_sub = resolve_turn_execution(None, claude_sub_rt)
    assert plan_sub is not None
    assert (plan_sub.harness, plan_sub.transport_mode, plan_sub.resume_slot, plan_sub.persist_session_binding) == (
        "claude_sdk", "harness_native_auth", "claude_sdk:harness_native_auth", False,
    )

    # Claude-bound chat (D1: allow Gemini & subscription without locking them out)
    plan_cc = resolve_turn_execution(claude_binding, native_rt)
    assert plan_cc is not None
    assert (plan_cc.harness, plan_cc.transport_mode, plan_cc.resume_slot, plan_cc.persist_session_binding) == (
        "claude_sdk", "kohaku_bridge", "claude_sdk:kohaku_bridge", True,
    )
    plan_cc_gem = resolve_turn_execution(claude_binding, gemini_rt)
    assert plan_cc_gem is not None
    assert (plan_cc_gem.harness, plan_cc_gem.transport_mode, plan_cc_gem.persist_session_binding) == (
        "antigravity_acp", "provider_coupled", False,
    )
    plan_cc_sub = resolve_turn_execution(claude_binding, claude_sub_rt)
    assert plan_cc_sub is not None
    assert (
        plan_cc_sub.harness,
        plan_cc_sub.transport_mode,
        plan_cc_sub.resume_slot,
        plan_cc_sub.persist_session_binding,
    ) == ("claude_sdk", "harness_native_auth", "claude_sdk:harness_native_auth", False)


@pytest.mark.parametrize("harness", ALL_HARNESSES)
async def test_conformance_board_read_write_and_artifacts_and_context(
    harness: str, tmp_path: Path,
):
    session_key = f"websocket:conf-{harness}"
    ws = tmp_path / "workspace"
    ws.mkdir()
    board = Board(tmp_path / "board.sqlite", "UTC")
    owner_token = "owner-1"

    async def _grant_ok() -> bool:
        return True

    grants = {owner_token: (f"conf-{harness}", _grant_ok)}
    notes_tool = BoardTool(board, grants, "notes")
    reminders_tool = BoardTool(board, grants, "reminders")

    class _ArtifactTool(Tool):
        @property
        def name(self) -> str:
            return "publish_artifact"

        @property
        def description(self) -> str:
            return "Publish an artifact."

        @property
        def parameters(self) -> dict[str, Any]:
            return {"type": "object", "properties": {"title": {"type": "string"}}}

        async def execute(self, **_kwargs: Any) -> ToolOutcome:
            return ToolOutcome(
                content="published",
                media_artifacts=({"kind": "image", "url": "/api/media/demo.png", "name": "demo.png"},),
                session_artifacts=({"id": "art-1", "title": "Report", "kind": "markdown"},),
            )

    class _IdentityProbeTool(Tool):
        seen_identities: list[ToolExecutionIdentity] = []
        seen_bindings: list[object] = []

        @property
        def name(self) -> str:
            return "delegate_task"

        @property
        def description(self) -> str:
            return "Probe delegation bindings and intent."

        @property
        def parameters(self) -> dict[str, Any]:
            return {"type": "object", "properties": {"contract": {"type": "string"}}}

        async def execute(self, **kwargs: Any) -> str:
            del kwargs
            req_ctx = current_request_context()
            assert req_ctx is not None and req_ctx.tool_execution is not None
            self.seen_identities.append(req_ctx.tool_execution)
            self.seen_bindings.append(turn_ctx.active_tool_bindings)
            assert turn_ctx.active_tool_intent_binding is not None
            return "delegation-ok"

    tools = ToolRegistry()
    tools.register(notes_tool)
    tools.register(reminders_tool)
    tools.register(_ArtifactTool())
    probe = _IdentityProbeTool()
    tools.register(probe)

    observed_tool_events: list[dict[str, Any]] = []

    async def _publish(ev: Any) -> None:
        for item in getattr(ev, "tool_events", ()):
            observed_tool_events.append(dict(item))

    hook = AgentProgressHook(EventSink(_publish), streaming=False, session_key=session_key)
    seen_runtime_context: list[str] = []

    class _ConformanceProcess:
        async def run(
            self, request: ExternalTurnRequest, _approve: RequestApproval,
        ) -> AsyncGenerator[ExternalEvent, None]:
            seen_runtime_context.append(format_runtime_context_blocks(request.runtime_context))
            yield ExternalSessionStarted(f"{harness}-sid-1")
            assert request.execute_bridged_tool is not None

            # Board write via real ToolExecutionIdentity
            note_res = await request.execute_bridged_tool(
                "notes", {"action": "create", "title": "Spec", "body": "Verify parity"},
            )
            assert note_res["is_error"] is False
            rem_res = await request.execute_bridged_tool(
                "reminders", {"action": "create", "text": "Review", "in_seconds": 600},
            )
            assert rem_res["is_error"] is False

            # Artifact tool inside a canonical batch
            yield ExternalToolIntent(ExternalToolCall("call-art", "publish_artifact", {"title": "Report"}))
            yield ExternalToolIntent(ExternalToolCall("call-del", "delegate_task", {"contract": "subtask"}))
            yield ExternalToolBatchReady()
            art_res = await request.execute_bridged_tool("publish_artifact", {"title": "Report"})
            assert art_res["is_error"] is False
            del_res = await request.execute_bridged_tool("delegate_task", {"contract": "subtask"})
            assert del_res["is_error"] is False
            yield ExternalToolResult("call-art", "published", is_error=False)
            yield ExternalToolResult("call-del", "delegation-ok", is_error=False)
            yield ExternalText("all-good")
            yield ExternalTurnFinished()

        async def close(self) -> None:
            return None

    class _ConformanceBackend:
        async def start(
            self, _request: ExternalTurnRequest, *, resume: str | None, fork_session: bool,
        ) -> _ConformanceProcess:
            del resume, fork_session
            return _ConformanceProcess()

    state = _make_source_state(session_key)
    fake_store = _FakeSourceStore(session_key, state)
    writer = SourceTurnWriter(cast(Any, fake_store), cast(Any, fake_store), run_id="run-conf")
    runner = ExternalHarnessRunner({harness: _ConformanceBackend()})
    turn_ctx = TurnContext(
        run_id="run-conf",
        session_key=session_key,
        source_writer=writer,
        execution_owner=cast(Any, fake_store),
    )
    req_ctx = RequestContext(
        channel="websocket",
        chat_id=f"conf-{harness}",
        session_key=session_key,
        source_state=state,
        metadata={WEBSOCKET_TURN_OWNER_METADATA_KEY: owner_token},
    )
    rt_blocks = (
        RuntimeContextBlock("routing", "Current Time: 2026-12-29 18:00 UTC"),
        RuntimeContextBlock("goal", "Active goal: verify conformance"),
    )
    scope = build_workspace_scope(ws, "restricted")
    with request_context(req_ctx):
        result = await run_direct_turn(
            runner,
            context=turn_ctx,
            binding=SessionHarnessBinding("external", harness, None, None, 0),
            scope=scope,
            prompt="Run conformance checks",
            runtime=_make_runtime(external_harness=harness if harness == "antigravity_acp" else None),
            policy=ExternalToolPolicy(write_scope=(), allow_bridged_tools=True),
            permissions=cast(Any, _DummyPermissions()),
            hook=hook,
            events=EventSink(),
            usage_source="user",
            private_roots=(),
            is_closing=lambda: False,
            workspace_is_authorized=lambda: True,
            tools=tools,
            persist_session_binding=(harness == "claude_sdk"),
            runtime_context=rt_blocks,
        )
    assert result.stop_reason == "end_turn" or result.stop_reason == "completed"
    # Verify real SQLite Board mutations succeeded
    assert any(row["title"] == "Spec" for row in board.read("notes"))
    assert any(row["text"] == "Review" for row in board.read("reminders"))
    # Verify runtime context delivered
    assert "Current Time: 2026-12-29 18:00 UTC" in seen_runtime_context[0]
    assert "Active goal: verify conformance" in seen_runtime_context[0]
    # Verify Option A delegation bindings + real SourceToolIntentBinding
    assert probe.seen_identities and probe.seen_identities[0].tool_name == "delegate_task"
    assert probe.seen_bindings and probe.seen_bindings[0] is not None
    # Verify artifacts persisted in canonical source AND emitted on ProgressHook
    art_events = [ev for ev in fake_store.events if ev.get("name") == "publish_artifact"]
    assert art_events and art_events[0].get("media_artifacts")
    assert art_events[0].get("session_artifacts") == [{"id": "art-1", "title": "Report", "kind": "markdown"}]
    emitted_art = [ev for ev in observed_tool_events if ev.get("name") == "publish_artifact" and ev.get("phase") == "end"]
    assert emitted_art and emitted_art[0]["media_artifacts"] and emitted_art[0]["session_artifacts"]


@pytest.mark.parametrize("harness", ALL_HARNESSES)
def test_conformance_shared_path_policy_and_private_roots(harness: str, tmp_path: Path):
    spec = get_harness_spec(harness)
    assert spec is not None
    ws = (tmp_path / "ws").resolve()
    ws.mkdir()
    allowed_file = ws / "allowed.py"
    other_file = ws / "other.py"
    allowed_file.write_text("ok")
    other_file.write_text("no")
    private = build_private_roots(tmp_path / "state", (tmp_path / "secret",))
    edit_tool = spec.canonical_to_native["edit_file"][0]
    read_tool = spec.canonical_to_native["read_file"][0]
    exec_tool = spec.canonical_to_native["exec"][0]
    edit_path_key = spec.path_arg_keys.get(edit_tool, spec.default_path_arg_keys)[0]
    read_path_key = spec.path_arg_keys.get(read_tool, spec.default_path_arg_keys)[0]
    cmd_key = spec.command_arg_keys[0]

    # Read-only Home mode: denies file writes & shell, allows bridged Kohaku tools
    ro_policy = ExternalPathPolicy(
        spec=spec,
        workspace=ws,
        private_roots=private,
        write_scope=(),
        sandboxed=True,
        sandbox_excluded_commands=(),
        exact_write_paths=frozenset(),
        allowed_tools=None,
        bridged_tools=frozenset({"notes", "mcp__kohaku__notes"}),
        allow_bridged_tools=True,
    )
    assert ro_policy.check_tool(edit_tool, {edit_path_key: str(allowed_file)})[0] == "deny"
    assert ro_policy.check_tool(exec_tool, {cmd_key: "ls"})[0] == "deny"
    assert ro_policy.check_tool("notes", {"action": "list"})[0] == "allow"
    assert ro_policy.check_tool("mcp__kohaku__notes", {"action": "list"})[0] == "allow"
    assert ro_policy.check_tool(read_tool, {read_path_key: str(Path.home() / ".ssh" / "id_rsa")})[0] == "deny"
    assert ro_policy.check_tool(read_tool, {read_path_key: str(tmp_path / "secret" / "tok")})[0] == "deny"

    # Bounded write_scope denies writes outside scope
    scoped = ExternalPathPolicy(
        spec=spec,
        workspace=ws,
        private_roots=private,
        write_scope=(allowed_file,),
        sandboxed=True,
        sandbox_excluded_commands=(),
        exact_write_paths=frozenset({allowed_file}),
        allowed_tools=spec.normalize_allowed_tools(frozenset({"read_file", "edit_file"})),
        allow_bridged_tools=False,
    )
    assert scoped.check_tool(edit_tool, {edit_path_key: str(allowed_file)})[0] == "allow"
    assert scoped.check_tool(edit_tool, {edit_path_key: str(other_file)})[0] == "deny"


async def test_conformance_claude_dual_transport_images_and_usage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from types import ModuleType

    from kohaku.harness import claude_sdk

    seen_calls: list[dict[str, Any]] = []
    bridge_starts = 0

    async def _bridge_factory(_runtime: Any, _source: Any) -> Any:
        nonlocal bridge_starts
        bridge_starts += 1
        return SimpleNamespace(base_url="http://127.0.0.1:1234", auth_token="tok", close=lambda: asyncio.sleep(0))

    fake_sdk = ModuleType("claude_agent_sdk")

    class _Opts:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

    class _Client:
        def __init__(self, options: Any, transport: Any) -> None:
            self.options = options
            self.transport = transport
            self.queries: list[Any] = []
            seen_calls.append({"options": options, "queries": self.queries})

        async def connect(self) -> None:
            return None

        async def disconnect(self) -> None:
            return None

        async def query(self, prompt: Any) -> None:
            if isinstance(prompt, str):
                self.queries.append(prompt)
            else:
                self.queries.append([item async for item in prompt])

        async def receive_response(self) -> AsyncGenerator[Any, None]:
            yield fake_sdk.ResultMessage(  # type: ignore[attr-defined]
                session_id="native-sid-1",
                is_error=False,
                terminal_reason=None,
                subtype="success",
                result="ok",
                usage={"input_tokens": 120, "output_tokens": 30, "cache_read_input_tokens": 10},
            )

    class _ResultMessage:
        def __init__(self, **kw: Any) -> None:
            self.__dict__.update(kw)

    fake_sdk.ClaudeAgentOptions = _Opts  # type: ignore[attr-defined]
    fake_sdk.ClaudeSDKClient = _Client  # type: ignore[attr-defined]
    fake_sdk.HookMatcher = lambda **kw: SimpleNamespace(**kw)  # type: ignore[attr-defined]
    fake_sdk.SystemMessage = type("SystemMessage", (), {})  # type: ignore[attr-defined]
    fake_sdk.StreamEvent = type("StreamEvent", (), {})  # type: ignore[attr-defined]
    fake_sdk.AssistantMessage = type("AssistantMessage", (), {})  # type: ignore[attr-defined]
    fake_sdk.UserMessage = type("UserMessage", (), {})  # type: ignore[attr-defined]
    fake_sdk.ResultMessage = _ResultMessage  # type: ignore[attr-defined]

    monkeypatch.setattr(claude_sdk, "import_module", lambda name: fake_sdk if name == "claude_agent_sdk" else __import__(name))
    monkeypatch.setattr(claude_sdk, "managed_bwrap_available", lambda: True)
    monkeypatch.setattr(claude_sdk.shutil, "which", lambda _name: "/usr/bin/socat")
    monkeypatch.setattr(claude_sdk.sys, "platform", "linux")
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/tmp/fake-bus")

    ws = tmp_path / "ws"
    ws.mkdir()
    extra_dir = (tmp_path / "extra").resolve()
    extra_dir.mkdir()
    img = tmp_path / "pixel.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)

    backend = claude_sdk.ClaudeSDKBackend(_bridge_factory, state_dir=tmp_path / ".claude-sdk")
    state = _make_source_state("websocket:dual")
    store = _FakeSourceStore("websocket:dual", state)
    writer = SourceTurnWriter(cast(Any, store), cast(Any, store), run_id="r-dual")
    req = ExternalTurnRequest(
        session_key="websocket:dual",
        run_id="r-dual",
        binding=SessionHarnessBinding("external", "claude_sdk", None, None, 0),
        workspace=ws,
        prompt="Inspect image",
        runtime=_make_runtime("claude_code/claude-sonnet-5-5", external_harness="claude_sdk", model_transport="harness_native_auth"),
        hook=_NoopHook(),
        writer=writer,
        is_authorized=lambda: True,
        policy=ExternalToolPolicy(sandbox_command_dirs=(extra_dir,)),
        image_paths=(str(img),),
        model_transport="harness_native_auth",
        runtime_context=(RuntimeContextBlock("tz", "Timezone: UTC"),),
        usage_source="user",
    )
    recorded_calls: list[LLMCallRecord] = []
    monkeypatch.setattr(claude_sdk, "record_llm_call", recorded_calls.append)
    proc = await backend.start(req, resume=None, fork_session=False)
    try:
        async def _approve(*_args: object) -> Any:
            return "deny"

        events = [ev async for ev in proc.run(req, _approve)]
    finally:
        await proc.close()

    assert bridge_starts == 0
    assert any(isinstance(ev, ExternalTurnFinished) for ev in events)
    opts = seen_calls[0]["options"]
    assert opts.env["CLAUDE_CONFIG_DIR"] == str((tmp_path / ".claude-native-auth").resolve())
    assert "ANTHROPIC_BASE_URL" not in opts.env
    assert opts.env.get("DBUS_SESSION_BUS_ADDRESS") == "unix:path=/tmp/fake-bus"
    assert opts.add_dirs == [str(extra_dir)]
    assert opts.model == "claude-sonnet-5-5"
    query_items = seen_calls[0]["queries"][0]
    assert isinstance(query_items, list)
    blocks = query_items[0]["message"]["content"]
    assert blocks[0]["type"] == "text" and "Timezone: UTC" in blocks[0]["text"]
    assert blocks[1]["type"] == "image" and blocks[1]["source"]["media_type"] == "image/png"
    assert len(recorded_calls) == 1
    assert recorded_calls[0].usage is not None
    assert recorded_calls[0].usage.input_tokens == 130
    assert recorded_calls[0].usage.output_tokens == 30


async def test_conformance_delta_handoff_and_dynamic_stop_fallback():
    history = SimpleNamespace(
        nodes=(
            SourceNode("e1", {"role": "user", "content": "Start Claude"}),
            SourceNode("e2", {"role": "assistant", "content": "Claude reply"}),
            SourceNode("e3", {"role": "user", "content": "Switch to Gemini"}),
            SourceNode("e4", {"role": "assistant", "content": "Gemini insight"}),
            SourceNode("e5", {"role": "user", "content": "Back to Claude"}),
        ),
    )
    delta = _build_cross_backend_delta_handoff(
        history, since_event_id="e2", current_message="Back to Claude",
    )
    assert delta is not None
    assert "Start Claude" not in delta
    assert "Switch to Gemini" in delta
    assert "Gemini insight" in delta
    assert delta.count("Back to Claude") == 1
    assert _build_cross_backend_delta_handoff(
        history, since_event_id="missing", current_message="Back",
    ) is None

    # ExternalTaskRunControlAdapter falls back to cancelling task when runner has no active session yet.
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def _slow_turn() -> None:
        started.set()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    task = asyncio.create_task(_slow_turn())
    await started.wait()

    class _EmptyRunner:
        def has_active_session(self, _key: str) -> bool:
            return False

        async def stop(self, _key: str) -> None:
            return None

        def notify_steer(self, _key: str) -> None:
            return None

    adapter = ExternalTaskRunControlAdapter(_EmptyRunner(), "websocket:dyn", fallback_task=task)
    await adapter.request_stop()
    await asyncio.wait_for(cancelled.wait(), timeout=2)
    ctrl = SessionRunController()
    handle = ActiveRunHandle(
        run_id="r1", turn_id="t1", source_incarnation="inc-1",
        state="running", cancel_requested=False, active_task=task,
        workspace_scope=None, started_at=0.0, harness_kind="antigravity_acp", adapter=adapter,
    )
    ctrl.register("websocket:dyn", handle)
    ctrl.unregister("websocket:dyn", handle)


async def test_conformance_dynamic_turn_recovery_without_harness_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    session_key = "websocket:dyn-recover"
    sessions = SessionManager(tmp_path)
    meta = {
        "webui": True,
        EXTERNAL_ACTIVE_RUN_KEY: "run-dyn-1",
    }
    recovered: list[tuple[str, str, str]] = []

    coord = RecoveryCoordinator.__new__(RecoveryCoordinator)
    coord.sessions = sessions
    monkeypatch.setattr(RecoveryCoordinator, "_recovery_candidates", lambda _self: [session_key])
    monkeypatch.setattr(coord.sessions, "read_startup_header_metadata", lambda _k: {"metadata": dict(meta)})
    monkeypatch.setattr(RecoveryCoordinator, "_websocket_route_for", lambda _self, _k, _m: ("websocket", "dyn-recover"))
    monkeypatch.setattr(RecoveryCoordinator, "_needs_recovery", staticmethod(lambda _m: False))
    monkeypatch.setattr(RecoveryCoordinator, "_has_unfinished_webui_transcript", lambda _self, _k: False)

    async def _fake_recover(_self: RecoveryCoordinator, key: str, chat_id: str, run_id: str) -> None:
        recovered.append((key, chat_id, run_id))
        assert EXTERNAL_RECOVERY_KEY not in meta

    monkeypatch.setattr(RecoveryCoordinator, "_recover_external_run", _fake_recover)
    await coord.scan()
    assert recovered == [(session_key, "dyn-recover", "run-dyn-1")]
    assert json.dumps(harness_capabilities())


@pytest.mark.parametrize("harness", ALL_HARNESSES)
def test_conformance_child_tool_authorization_canonical_and_native(harness: str, tmp_path: Path):
    from kohaku.agent.loop import AgentLoop

    spec = get_harness_spec(harness)
    assert spec is not None
    ws = (tmp_path / "repo").resolve()
    ws.mkdir()
    checked: list[tuple[str, str]] = []

    class _DummyPolicy:
        def validate_path(self, target: Path, op: str, **_kw: object) -> Path:
            checked.append((op, str(target)))
            return target

        def validate_exec(self, command: str, _ws: Path, **_kw: object) -> None:
            checked.append(("exec", command))
            return None

    loop = AgentLoop.__new__(AgentLoop)
    loop.sessions = SimpleNamespace(
        desktop_permissions=SimpleNamespace(is_current_full_reference=lambda _r: True),
    )
    loop._fork_dependencies = SimpleNamespace(resource_policy=_DummyPolicy())
    child = SimpleNamespace(
        admission=SimpleNamespace(harness=harness),
        external_tool_is_current=lambda _name: True,
        workspace_full_reference=None,
        workspace_task_reference=None,
    )
    read_tool = next(iter(spec.path_read_tools))
    edit_tool = next(iter(spec.edit_tools))
    exec_tool = next(iter(spec.exec_tools))
    path_key = spec.default_path_arg_keys[0]
    cmd_key = spec.command_arg_keys[0]

    assert loop._authorize_claude_child_tool(cast(Any, child), ws, read_tool, {path_key: "README.md"}) is True
    assert loop._authorize_claude_child_tool(cast(Any, child), ws, edit_tool, {path_key: "out.txt"}) is True
    assert loop._authorize_claude_child_tool(cast(Any, child), ws, exec_tool, {cmd_key: "pytest -q"}) is True
    assert checked[0][0] == "read"
    assert checked[1][0] == "write"
    assert checked[2] == ("exec", "pytest -q")


async def test_conformance_claude_batch_ready_emits_after_assistant_tool_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    from types import ModuleType

    from kohaku.harness import claude_sdk

    fake_sdk = ModuleType("claude_agent_sdk")

    class _Opts:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

    class _StreamEvent:
        def __init__(self, event: dict[str, Any], session_id: str = "s1") -> None:
            self.event = event
            self.session_id = session_id

    class _ToolUseBlock:
        def __init__(self, id: str, name: str, input: dict[str, Any]) -> None:
            self.id = id
            self.name = name
            self.input = input

    class _AssistantMessage:
        def __init__(self, content: list[Any], session_id: str = "s1") -> None:
            self.content = content
            self.session_id = session_id

    class _Client:
        def __init__(self, options: Any, transport: Any) -> None:
            self.options = options
            self.transport = transport

        async def connect(self) -> None:
            return None

        async def disconnect(self) -> None:
            return None

        async def query(self, _prompt: Any) -> None:
            return None

        async def receive_response(self) -> AsyncGenerator[Any, None]:
            # StreamEvent message_stop arrives BEFORE AssistantMessage with ToolUseBlock.
            yield _StreamEvent({"type": "message_stop"})
            yield _AssistantMessage([_ToolUseBlock("tu-1", "mcp__kohaku__notes", {"action": "list"})])
            yield fake_sdk.ResultMessage(  # type: ignore[attr-defined]
                session_id="s1", is_error=False, terminal_reason=None, subtype="success", result="done",
            )

    class _ResultMessage:
        def __init__(self, **kw: Any) -> None:
            self.__dict__.update(kw)

    fake_sdk.ClaudeAgentOptions = _Opts  # type: ignore[attr-defined]
    fake_sdk.ClaudeSDKClient = _Client  # type: ignore[attr-defined]
    fake_sdk.HookMatcher = lambda **kw: SimpleNamespace(**kw)  # type: ignore[attr-defined]
    fake_sdk.SystemMessage = type("SystemMessage", (), {})  # type: ignore[attr-defined]
    fake_sdk.StreamEvent = _StreamEvent  # type: ignore[attr-defined]
    fake_sdk.AssistantMessage = _AssistantMessage  # type: ignore[attr-defined]
    fake_sdk.TextBlock = type("TextBlock", (), {})  # type: ignore[attr-defined]
    fake_sdk.ThinkingBlock = type("ThinkingBlock", (), {})  # type: ignore[attr-defined]
    fake_sdk.ToolUseBlock = _ToolUseBlock  # type: ignore[attr-defined]
    fake_sdk.UserMessage = type("UserMessage", (), {})  # type: ignore[attr-defined]
    fake_sdk.ResultMessage = _ResultMessage  # type: ignore[attr-defined]

    monkeypatch.setattr(claude_sdk, "import_module", lambda name: fake_sdk if name == "claude_agent_sdk" else __import__(name))
    monkeypatch.setattr(claude_sdk, "managed_bwrap_available", lambda: True)
    monkeypatch.setattr(claude_sdk.shutil, "which", lambda _name: "/usr/bin/socat")
    monkeypatch.setattr(claude_sdk.sys, "platform", "linux")

    async def _bridge_factory(_rt: Any, _src: Any) -> Any:
        return SimpleNamespace(base_url="http://127.0.0.1:1234", auth_token="tok", close=lambda: asyncio.sleep(0))

    ws = tmp_path / "ws"
    ws.mkdir()
    backend = claude_sdk.ClaudeSDKBackend(_bridge_factory, state_dir=tmp_path / ".claude-sdk")
    state = _make_source_state("websocket:batch")
    store = _FakeSourceStore("websocket:batch", state)
    writer = SourceTurnWriter(cast(Any, store), cast(Any, store), run_id="r-batch")
    req = ExternalTurnRequest(
        session_key="websocket:batch",
        run_id="r-batch",
        binding=SessionHarnessBinding("external", "claude_sdk", None, None, 0),
        workspace=ws,
        prompt="hi",
        runtime=_make_runtime(),
        hook=_NoopHook(),
        writer=writer,
        is_authorized=lambda: True,
    )
    proc = await backend.start(req, resume=None, fork_session=False)
    try:
        async def _approve(*_args: object) -> Any:
            return "deny"

        events = [ev async for ev in proc.run(req, _approve)]
    finally:
        await proc.close()

    kinds = [type(ev).__name__ for ev in events]
    assert "ExternalToolIntent" in kinds and "ExternalToolBatchReady" in kinds
    assert kinds.index("ExternalToolIntent") < kinds.index("ExternalToolBatchReady")


def test_conformance_antigravity_unwrap_and_write_scope_mode():
    from kohaku.harness.antigravity_acp import _unwrap_tool_call

    bridged = frozenset({"notes", "delegate_task"})
    assert _unwrap_tool_call(
        "call_mcp_tool",
        {"ServerName": "kohaku", "ToolName": "notes", "Arguments": {"action": "list"}},
        bridged_names=bridged,
    ) == ("notes", {"action": "list"}, True)
    assert _unwrap_tool_call(
        "mcp__kohaku__notes", {"action": "list"}, bridged_names=bridged,
    ) == ("notes", {"action": "list"}, True)
    assert _unwrap_tool_call(
        "delegate_task", {"contract": "x"}, bridged_names=bridged,
    ) == ("delegate_task", {"contract": "x"}, True)
    assert _unwrap_tool_call(
        "view_file", {"AbsolutePath": "/repo/a.py"}, bridged_names=bridged,
    ) == ("view_file", {"AbsolutePath": "/repo/a.py"}, False)


async def test_conformance_bridged_report_work_update_receives_trusted_identity(
    tmp_path: Path,
):
    from kohaku.projects.reporting_tool import commit_worker_report

    ws = tmp_path / "ws"
    ws.mkdir()
    session_key = "websocket:worker-conf"
    state = _make_source_state(session_key)
    store = _FakeSourceStore(session_key, state)
    writer = SourceTurnWriter(cast(Any, store), cast(Any, store), run_id="r-worker")
    captured: list[ToolExecutionIdentity] = []

    class _ReportProbe(Tool):
        @property
        def name(self) -> str:
            return "report_work_update"

        @property
        def description(self) -> str:
            return "Report work update."

        @property
        def parameters(self) -> dict[str, Any]:
            return {"type": "object", "properties": {"finding": {"type": "string"}}}

        async def execute(self, **_kwargs: Any) -> str:
            req = current_request_context()
            assert req is not None and req.tool_execution is not None
            assert req.tool_execution.tool_name == "report_work_update"
            captured.append(req.tool_execution)
            # Confirm real reporting_tool accepts the identity (not missing-identity error).
            try:
                await commit_worker_report(
                    cast(Any, None),
                    request_ctx=req,
                    finding="Progress update",
                )
            except Exception as exc:
                assert "requires a trusted tool execution identity" not in str(exc)
            return "checked"

    tools = ToolRegistry()
    tools.register(_ReportProbe())

    class _Proc:
        async def run(
            self, request: ExternalTurnRequest, _approve: RequestApproval,
        ) -> AsyncGenerator[ExternalEvent, None]:
            assert request.execute_bridged_tool is not None
            res = await request.execute_bridged_tool("report_work_update", {"finding": "ok"})
            assert res["is_error"] is False
            yield ExternalTurnFinished()

        async def close(self) -> None:
            return None

    class _Backend:
        async def start(
            self, _request: ExternalTurnRequest, *, resume: str | None, fork_session: bool,
        ) -> _Proc:
            del resume, fork_session
            return _Proc()

    runner = ExternalHarnessRunner({"antigravity_acp": _Backend()})
    req_ctx = RequestContext(
        channel="websocket",
        chat_id="worker-conf",
        session_key=session_key,
        source_state=state,
    )
    with request_context(req_ctx):
        await run_direct_turn(
            runner,
            context=TurnContext(
                run_id="r-worker",
                session_key=session_key,
                source_writer=writer,
                execution_owner=cast(Any, store),
            ),
            binding=SessionHarnessBinding("external", "antigravity_acp", None, None, 0),
            scope=build_workspace_scope(ws, "restricted"),
            prompt="report",
            runtime=_make_runtime(external_harness="antigravity_acp"),
            policy=ExternalToolPolicy(write_scope=(), allow_bridged_tools=True),
            permissions=cast(Any, _DummyPermissions()),
            hook=_NoopHook(),
            events=EventSink(),
            usage_source="user",
            private_roots=(),
            is_closing=lambda: False,
            workspace_is_authorized=lambda: True,
            tools=tools,
            persist_session_binding=False,
        )
    assert len(captured) == 1
    assert captured[0].tool_name == "report_work_update"
    assert captured[0].run_id == "r-worker"
    assert captured[0].stream_id == writer.stream_id


def test_conformance_claude_chat_gemini_then_custom_switching_and_pruned_history(
    tmp_path: Path,
):
    from kohaku.agent.loop import _build_cross_backend_handoff
    from kohaku.session.harness_binding import updated_external_resume

    ws = str((tmp_path / "repo").resolve())

    def _select_turn(
        binding: SessionHarnessBinding,
        runtime: Any,
        metadata: dict[str, Any],
        source_history: Any,
        current_message: str,
    ) -> tuple[SessionHarnessBinding, str, str, bool]:
        """Mirror AgentLoop's unified external routing/handoff selection logic."""
        plan = resolve_turn_execution(binding, runtime)
        assert plan is not None
        pre_last = (
            source_history.nodes[-1].event_id
            if source_history.nodes
            else None
        )
        raw_map = metadata.get("external_resume")
        resume_entry = (
            raw_map.get(plan.resume_slot)
            if isinstance(raw_map, dict)
            else None
        )
        resume_sid: str | None = None
        if (
            plan.persist_session_binding
            and resume_entry is None
            and binding.external_session_id is not None
        ):
            resume_sid = binding.external_session_id
            turn_prompt = current_message
        elif resume_entry is not None and resume_entry["workspace"] == ws:
            if pre_last is not None and resume_entry["last_event_id"] == pre_last:
                resume_sid = resume_entry["session_id"]
                turn_prompt = current_message
            else:
                delta = _build_cross_backend_delta_handoff(
                    source_history,
                    since_event_id=resume_entry["last_event_id"],
                    current_message=current_message,
                )
                if delta is not None:
                    resume_sid = resume_entry["session_id"]
                    turn_prompt = delta
                else:
                    turn_prompt = _build_cross_backend_handoff(source_history, current_message)
        else:
            turn_prompt = _build_cross_backend_handoff(source_history, current_message)
        turn_binding = (
            replace(binding, external_session_id=resume_sid)
            if plan.persist_session_binding
            else SessionHarnessBinding("external", plan.harness, resume_sid, None, 0)
        )
        return turn_binding, turn_prompt, plan.resume_slot, plan.persist_session_binding

    gemini_rt = _make_runtime(
        "antigravity/gemini-4-neon",
        external_harness="antigravity_acp",
        model_transport="provider_coupled",
    )
    custom_rt = _make_runtime("openai/gpt-5")

    # Scenario 1: Harness=Claude chat, Turn 1 on Gemini -> Turn 2 on Custom Model
    binding_fresh = SessionHarnessBinding("external", "claude_sdk", None, None, 0)
    meta1: dict[str, Any] = {}
    t1_hist = SimpleNamespace(nodes=(), messages=lambda: [])
    t1_binding, t1_prompt, t1_slot, t1_persist = _select_turn(
        binding_fresh, gemini_rt, meta1, t1_hist, "Inspect with Gemini",
    )
    assert t1_persist is False
    assert t1_slot == "antigravity_acp"
    assert t1_binding.harness == "antigravity_acp"
    assert t1_prompt == "Inspect with Gemini"
    meta1["external_resume"] = updated_external_resume(
        meta1, t1_slot, {"session_id": "agy-1", "last_event_id": "e2", "workspace": ws},
    )

    t2_msgs = [
        {"role": "user", "content": "Inspect with Gemini"},
        {"role": "assistant", "content": "Found bug in parser.py"},
        {"role": "user", "content": "Fix it with custom model"},
    ]
    t2_hist = SimpleNamespace(
        nodes=(
            SourceNode("e1", t2_msgs[0]),
            SourceNode("e2", t2_msgs[1]),
            SourceNode("e3", t2_msgs[2]),
        ),
        messages=lambda: t2_msgs,
    )
    t2_binding, t2_prompt, t2_slot, t2_persist = _select_turn(
        binding_fresh, custom_rt, meta1, t2_hist, "Fix it with custom model",
    )
    assert t2_persist is True
    assert t2_slot == "claude_sdk:kohaku_bridge"
    assert t2_binding.external_session_id is None
    assert "Found bug in parser.py" in t2_prompt
    assert "Fix it with custom model" in t2_prompt

    # Scenario 2: Turn 1 Custom -> Turn 2 Gemini -> Turn 3 Custom (delta resume), then pruned history
    binding_live = SessionHarnessBinding("external", "claude_sdk", "cc-sid-1", ws, 1)
    meta2: dict[str, Any] = {
        "external_resume": updated_external_resume(
            {}, "claude_sdk:kohaku_bridge", {"session_id": "cc-sid-1", "last_event_id": "c2", "workspace": ws},
        ),
    }
    t3_msgs = [
        {"role": "user", "content": "Start on Claude"},
        {"role": "assistant", "content": "Initial Claude plan"},
        {"role": "user", "content": "Ask Gemini opinion"},
        {"role": "assistant", "content": "Gemini suggests edge test"},
        {"role": "user", "content": "Apply edge test"},
    ]
    t3_hist = SimpleNamespace(
        nodes=(
            SourceNode("c1", t3_msgs[0]),
            SourceNode("c2", t3_msgs[1]),
            SourceNode("c3", t3_msgs[2]),
            SourceNode("c4", t3_msgs[3]),
            SourceNode("c5", t3_msgs[4]),
        ),
        messages=lambda: t3_msgs,
    )
    t3_binding, t3_prompt, _slot, t3_persist = _select_turn(
        binding_live, custom_rt, meta2, t3_hist, "Apply edge test",
    )
    assert t3_persist is True
    assert t3_binding.external_session_id == "cc-sid-1"
    assert "Start on Claude" not in t3_prompt
    assert "Gemini suggests edge test" in t3_prompt

    # If compaction pruned c2, resume_sid must reset to None (never reuse stale binding.external_session_id).
    pruned_msgs = [
        {"role": "user", "content": "Summary after compaction"},
        {"role": "user", "content": "Continue work"},
    ]
    pruned_hist = SimpleNamespace(
        nodes=(SourceNode("p1", pruned_msgs[0]), SourceNode("p2", pruned_msgs[1])),
        messages=lambda: pruned_msgs,
    )
    t4_binding, t4_prompt, _slot, t4_persist = _select_turn(
        binding_live, custom_rt, meta2, pruned_hist, "Continue work",
    )
    assert t4_persist is True
    assert t4_binding.external_session_id is None
    assert "Summary after compaction" in t4_prompt
    assert "Continue work" in t4_prompt
