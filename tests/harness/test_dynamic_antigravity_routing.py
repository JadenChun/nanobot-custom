"""Unit tests for multi-backend ExternalHarnessRunner, external_resume, handoff, and preset routing."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from kohaku.agent.child_backend import ChildBackendRegistry
from kohaku.agent.loop import _build_cross_backend_handoff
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
        {"session_id": "acp-42", "last_source_revision": 7, "workspace": "/tmp/ws"},
    )
    dynamic_meta[EXTERNAL_RESUME_KEY] = next_resume
    assert external_binding(dynamic_meta) is None
    assert read_external_resume(dynamic_meta, "antigravity_acp") == {
        "session_id": "acp-42",
        "last_source_revision": 7,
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
