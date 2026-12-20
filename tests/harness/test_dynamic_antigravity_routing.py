"""Unit tests for multi-backend ExternalHarnessRunner, external_resume, handoff, and preset routing."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from kohaku.agent.child_backend import ChildBackendRegistry
from kohaku.agent.loop import (
    _build_cross_backend_handoff,
    _last_history_event_id,
    _last_snapshot_event_id,
)
from kohaku.agent.tools.base import Tool
from kohaku.harness.backend import (
    ExternalEvent,
    ExternalSessionStarted,
    ExternalText,
    ExternalTurnFinished,
    ExternalTurnRequest,
    RequestApproval,
)
from kohaku.harness.direct import _collect_bridged_tools
from kohaku.harness.runner import ExternalHarnessRunner
from kohaku.session.harness_binding import (
    EXTERNAL_RESUME_KEY,
    SessionHarnessBinding,
    external_binding,
    is_external_harness,
    read_external_resume,
    updated_external_resume,
    validate_harness_update,
)


def test_harness_binding_supports_antigravity_and_external_resume():
    assert is_external_harness("claude_sdk") is True
    assert is_external_harness("antigravity_acp") is True
    assert is_external_harness("native") is False

    meta = {
        "harness_binding": SessionHarnessBinding(
            "external", "antigravity_acp", "sid-1", "/repo", 1
        ).payload()
    }
    parsed = external_binding(meta)
    assert parsed is not None
    assert parsed.harness == "antigravity_acp"
    assert parsed.external_session_id == "sid-1"
    validate_harness_update(meta, {}, ())

    # Dynamic external_resume coexists without setting HARNESS_BINDING_KEY
    dynamic_meta: dict[str, object] = {}
    next_resume = updated_external_resume(
        dynamic_meta,
        "antigravity_acp",
        {"session_id": "acp-42", "last_event_id": "ev-7", "workspace": "/tmp/ws"},
    )
    dynamic_meta[EXTERNAL_RESUME_KEY] = next_resume
    assert external_binding(dynamic_meta) is None
    assert read_external_resume(dynamic_meta, "antigravity_acp") == {
        "session_id": "acp-42",
        "last_event_id": "ev-7",
        "workspace": "/tmp/ws",
    }
    assert ChildBackendRegistry().resolve("delegated", "antigravity_acp").backend_name == "external"


def test_build_cross_backend_handoff_skips_duplicate_current_message():
    history = SimpleNamespace(
        messages=lambda: [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer"},
            {"role": "user", "content": "Follow up"},
        ]
    )
    prompt = _build_cross_backend_handoff(history, "Follow up")
    assert "## Prior conversation context" in prompt
    assert "User: First question" in prompt
    assert "Assistant: First answer" in prompt
    assert prompt.count("Follow up") == 1


def test_collect_bridged_tools_filters_unavailable_tools():
    class _DummyTool(Tool):
        def __init__(self, name: str, allowed: bool) -> None:
            self._name = name
            self._allowed = allowed

        @property
        def name(self) -> str:
            return self._name

        @property
        def description(self) -> str:
            return "desc"

        @property
        def parameters(self) -> dict[str, Any]:
            return {"type": "object", "properties": {}}

        def available_for_request(self) -> bool:
            return self._allowed

        async def execute(self, **_kwargs: Any) -> str:
            return "ok"

    registry = SimpleNamespace(
        iter_tools=lambda: [_DummyTool("public_tool", True), _DummyTool("notes", False)]
    )
    bridged = _collect_bridged_tools(cast(Any, registry))
    assert [t.name for t in bridged] == ["public_tool"]


class _FakeProcess:
    def __init__(self, label: str) -> None:
        self._label = label

    async def run(
        self, _request: ExternalTurnRequest, _approve: RequestApproval
    ) -> AsyncGenerator[ExternalEvent, None]:
        yield ExternalSessionStarted(f"{self._label}-sid")
        yield ExternalText(f"from:{self._label}")
        yield ExternalTurnFinished()

    async def close(self) -> None:
        return None


class _FakeBackend:
    def __init__(self, label: str) -> None:
        self._label = label

    async def start(
        self, _request: ExternalTurnRequest, *, resume: str | None, fork_session: bool
    ) -> _FakeProcess:
        del resume, fork_session
        return _FakeProcess(self._label)


@pytest.mark.asyncio
async def test_external_runner_routes_multiple_backends_without_mutating_binding(tmp_path: Path):
    runner = ExternalHarnessRunner(
        {
            "claude_sdk": _FakeBackend("claude"),
            "antigravity_acp": _FakeBackend("agy"),
        }
    )
    metadata: dict[str, object] = {}
    updates: list[dict[str, object]] = []
    seen_sids: list[str] = []

    class _FakeWriter:
        run_id = "run-1"
        committed_state = SimpleNamespace(incarnation="inc-1")
        committed_events: list[object] = []
        failed = False
        owner = SimpleNamespace(
            key="websocket:chat-1",
            validate_dispatch=lambda: None,
            read_snapshot=lambda: SimpleNamespace(header={"metadata": dict(metadata)}, events=[]),
        )
        store = SimpleNamespace(
            update_metadata=lambda _key, upd, removals=(): updates.append(dict(upd))
        )

        def append_message(self, msg: dict[str, object]) -> dict[str, object]:
            return {"_event_id": "ev-1", **msg}

    from kohaku.agent.hook import AgentHook

    class _NoopHook(AgentHook):
        pass

    req = ExternalTurnRequest(
        session_key="websocket:chat-1",
        run_id="run-1",
        binding=SessionHarnessBinding("external", "antigravity_acp", None, None, 0),
        workspace=tmp_path,
        prompt="hi",
        runtime=cast(Any, SimpleNamespace(model="antigravity/gemini-4-neon")),
        hook=cast(Any, _NoopHook()),
        writer=cast(Any, _FakeWriter()),
        is_authorized=lambda: True,
        retain_process=False,
        persist_session_binding=False,
        on_session_id=lambda sid: seen_sids.append(sid) or True,
    )
    outcome = await runner.run(req)
    assert outcome.content == "from:agy"
    assert seen_sids[-1] == "agy-sid"
    assert all(sid == "agy-sid" for sid in seen_sids)
    assert all("harness_binding" not in upd for upd in updates)


@pytest.mark.asyncio
async def test_external_runner_dynamic_resume_switch_and_workspace_change(tmp_path: Path):
    from kohaku.agent.hook import AgentHook

    class _NoopHook(AgentHook):
        pass

    starts: list[tuple[Path, str | None]] = []
    next_id = 0

    class _SeqProcess:
        def __init__(self, sid: str) -> None:
            self._sid = sid

        async def run(
            self, _request: ExternalTurnRequest, _approve: RequestApproval
        ) -> AsyncGenerator[ExternalEvent, None]:
            yield ExternalSessionStarted(self._sid)
            yield ExternalText(f"sid:{self._sid}")
            yield ExternalTurnFinished()

        async def close(self) -> None:
            return None

    class _SeqBackend:
        async def start(
            self, request: ExternalTurnRequest, *, resume: str | None, fork_session: bool
        ) -> _SeqProcess:
            nonlocal next_id
            del fork_session
            starts.append((request.workspace, resume))
            if resume is not None:
                return _SeqProcess(resume)
            next_id += 1
            return _SeqProcess(f"sid-{next_id}")

    class _FakeWriter:
        def __init__(self, run_id: str) -> None:
            self.run_id = run_id
            self.committed_state = SimpleNamespace(incarnation="inc-1")
            self.committed_events: list[object] = []
            self.failed = False
            self.owner = SimpleNamespace(
                key="websocket:chat-dyn",
                validate_dispatch=lambda: None,
                read_snapshot=lambda: SimpleNamespace(header={"metadata": {}}, events=[]),
            )
            self.store = SimpleNamespace(
                update_metadata=lambda _key, _upd, removals=(): None
            )

        def append_message(self, msg: dict[str, object]) -> dict[str, object]:
            return {"_event_id": f"ev-{self.run_id}", **msg}

    runner = ExternalHarnessRunner({"antigravity_acp": _SeqBackend()})
    ws1 = (tmp_path / "ws1").resolve()
    ws2 = (tmp_path / "ws2").resolve()
    ws1.mkdir()
    ws2.mkdir()

    def _req(run_id: str, ws: Path, ext_sid: str | None) -> ExternalTurnRequest:
        return ExternalTurnRequest(
            session_key="websocket:chat-dyn",
            run_id=run_id,
            binding=SessionHarnessBinding("external", "antigravity_acp", ext_sid, None, 0),
            workspace=ws,
            prompt="hi",
            runtime=cast(Any, SimpleNamespace(model="antigravity/gemini-4-neon")),
            hook=cast(Any, _NoopHook()),
            writer=cast(Any, _FakeWriter(run_id)),
            is_authorized=lambda: True,
            retain_process=True,
            persist_session_binding=False,
        )

    try:
        # Turn 1: fresh session on ws1
        out1 = await runner.run(_req("r1", ws1, None))
        assert out1.content == "sid:sid-1"
        # Turn 2: resume sid-1 on ws1
        out2 = await runner.run(_req("r2", ws1, "sid-1"))
        assert out2.content == "sid:sid-1"
        # Turn 3: Local turn happened in between -> ext_sid=None must NOT reuse stale sid-1
        out3 = await runner.run(_req("r3", ws1, None))
        assert out3.content == "sid:sid-2"
        # Turn 4: workspace switched to ws2 -> must succeed without workspace-lock error
        out4 = await runner.run(_req("r4", ws2, None))
        assert out4.content == "sid:sid-3"
    finally:
        await runner.shutdown()

    # Turn 2 reuses the retained sid-1 process directly without calling start();
    # Turn 3 (after a Local turn) and Turn 4 (workspace change) start fresh processes.
    assert starts == [
        (ws1, None),
        (ws1, None),
        (ws2, None),
    ]


def test_history_and_snapshot_event_id_helpers():
    history = SimpleNamespace(
        nodes=(
            SimpleNamespace(event_id="ev-1"),
            SimpleNamespace(event_id=""),
            SimpleNamespace(event_id="ev-2"),
        )
    )
    assert _last_history_event_id(history) == "ev-2"
    assert _last_history_event_id(SimpleNamespace(nodes=())) is None
    assert _last_history_event_id(None) is None

    events = [
        {"_event_id": "ev-10", "role": "user"},
        {"role": "assistant"},
        {"_event_id": "ev-11", "role": "assistant"},
    ]
    assert _last_snapshot_event_id(events) == "ev-11"
    assert _last_snapshot_event_id([]) is None
    assert _last_snapshot_event_id(None) is None


@pytest.mark.asyncio
async def test_delegation_preset_routes_to_antigravity_and_applies_reasoning_effort(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from kohaku.agent.delegation import ForegroundAgentManager

    monkeypatch.setattr("kohaku.agent.delegation.antigravity_acp_available", lambda: True)
    seen_presets: list[str] = []

    class _FakeAgyProvider:
        external_harness = "antigravity_acp"
        provider_name = "antigravity"

        def get_default_model(self) -> str:
            return "antigravity/gemini-4-neon"

    class _FakeRuntime:
        provider = _FakeAgyProvider()
        model = "antigravity/gemini-4-neon"
        context_window_tokens = 120000
        generation = SimpleNamespace(reasoning_effort=None, max_tokens=4096)

        def with_generation_overrides(self, **_kwargs: Any) -> _FakeRuntime:
            return self

    def _resolve(name: str) -> Any:
        seen_presets.append(name)
        if name == "agy-pro":
            return _FakeRuntime()
        raise KeyError(name)

    mgr = ForegroundAgentManager(provider=cast(Any, _FakeAgyProvider()), workspace=tmp_path)
    mgr.bind_preset_resolver(_resolve)

    # Unknown preset is rejected cleanly
    unknown_res = await mgr._run_role(
        role="planner",
        prompt="plan",
        assignment="do thing",
        tools=cast(Any, SimpleNamespace(tool_names=[])),
        max_iterations=3,
        preset="missing-preset",
    )
    assert unknown_res.stop_reason == "policy_blocked"
    assert "missing-preset" in (unknown_res.final_content or "")

    # Valid Antigravity preset resolves harness="antigravity_acp" (reaches canonical child check,
    # NOT "Unknown or unavailable model preset" or "Choose native, claude_sdk, or antigravity_acp")
    valid_res = await mgr._run_role(
        role="planner",
        prompt="plan",
        assignment="do thing",
        tools=cast(Any, SimpleNamespace(tool_names=[])),
        max_iterations=3,
        preset="agy-pro",
        reasoning_effort="high",
    )
    assert seen_presets == ["missing-preset", "agy-pro"]
    assert valid_res.stop_reason == "policy_blocked"
    assert "canonical child execution is unavailable" in (valid_res.final_content or "")
