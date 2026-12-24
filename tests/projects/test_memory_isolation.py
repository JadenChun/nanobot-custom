"""Tests for Increment-2 WP-8 memory, Dream, search, and prompt isolation."""

from __future__ import annotations

import ast
import asyncio
import json
from copy import deepcopy
from pathlib import Path
from typing import Any, cast

import pytest

from kohaku.agent.loop import AgentLoop
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.agent.turn import TurnRequest
from kohaku.config.schema import Config
from kohaku.context.memory_pipeline import MemoryPipeline, MemorySearchTool, Rollout
from kohaku.context_repo.policy import ResourceAccessPolicy
from kohaku.projects.memory_guard import ProjectMemoryGuard
from kohaku.projects.models import SourceOrigin
from kohaku.projects.store import WorkStore
from kohaku.providers.base import LLMProvider, LLMResponse, ToolCallRequest
from kohaku.session.manager import Session
from kohaku.utils.llm_runtime import LLMRuntime

_ACME_PHRASE = "ACME_PRIVATE_COBALT_ZEBRA_917"
_ORDINARY_PHRASE = "GENERAL_PREFERENCE_CONCISE_PROPOSALS_402"
_HEADINGS = (
    "Active Objective & Constraints",
    "Files Inspected / Modified",
    "Key Decisions, Findings & Verified Facts",
    "Open Errors, Blockers & Unresolved Questions",
    "Next Concrete Steps & Artifact Handles",
)


class _OfflineIsolationProvider(LLMProvider):
    def __init__(self) -> None:
        super().__init__(provider_name="synthetic")
        self.calls: list[tuple[list[dict[str, Any]], str | None, str | None]] = []

    def get_default_model(self) -> str:
        return "synthetic-model"

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        reasoning_effort: str | None = None,
        **kwargs: object,
    ) -> LLMResponse:
        self.calls.append((deepcopy(messages), model, reasoning_effort))
        first = str(messages[0].get("content", ""))
        if first.startswith("Summarize historical evidence"):
            return LLMResponse(
                content="\n\n".join(
                    f"## {idx}. {heading}\nSummary fact {idx}."
                    for idx, heading in enumerate(_HEADINGS, 1)
                )
            )
        if first.startswith("Extract reusable lessons"):
            user_text = str(messages[1].get("content", ""))
            return LLMResponse(content=f"- Learned: {user_text[:120]}")
        if "## Pending rollout files" in str(messages):
            if any(m.get("role") == "tool" for m in messages):
                return LLMResponse(content="Consolidated memory.")
            return LLMResponse(
                content=None,
                tool_calls=[
                    ToolCallRequest(
                        id="write-idx",
                        name="write_file",
                        arguments={
                            "path": "memory/memory_summary.md",
                            "content": "<!-- kohaku-memory-summary: v1 -->\n\nGeneral -> memory/MEMORY.md\n",
                        },
                    ),
                    ToolCallRequest(
                        id="write-hb",
                        name="write_file",
                        arguments={
                            "path": "memory/MEMORY.md",
                            "content": f"# Handbook\n\n- {_ORDINARY_PHRASE}\n",
                        },
                    ),
                ],
            )
        return LLMResponse(content="Acknowledged.")


def _make_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Config:
    monkeypatch.setattr("kohaku.migration_guard.require_runtime_ready", lambda: None)
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    config = Config()
    config.bind_source_path(tmp_path / "instance" / "config.json")
    config.agents.defaults.workspace = str(workspace)
    config.agents.defaults.model = "synthetic-model"
    config.agents.defaults.model_preset = None
    config.agents.defaults.max_tool_iterations = 4
    config.tools.permissions.profile = "strict"
    config.tools.agent_browser.enabled = False
    config.tools.agent_device.enabled = False
    config.tools.human_input.enabled = False
    config.tools.restrict_to_workspace = True
    return config


def _upgrade_canonical(loop: AgentLoop, key: str) -> None:
    session = loop.sessions.get_or_create(key)
    loop.sessions.save(session)
    jsonl_store = getattr(loop.sessions, "_jsonl_store")
    jsonl_store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    loop.sessions.invalidate(key)


def _seed_canonical_exchange(loop: AgentLoop, key: str, phrase: str) -> SourceOrigin:
    session = loop.sessions.get_or_create(key)
    session.add_message("user", f"Keep this confidential: {phrase}")
    session.add_message("assistant", f"Recorded note referencing {phrase}.")
    session.add_message("user", "Continue with next check.")
    session.add_message("assistant", f"Confirmed status for {phrase}.")
    loop.sessions.save(session)
    _upgrade_canonical(loop, key)
    backend = loop.sessions.source_backend(key)
    assert backend is not None
    final_snap = backend.source.load_source_snapshot(key)
    return SourceOrigin.from_origin(final_snap.state)


def test_core_runtime_and_memory_pipeline_never_import_kohaku_projects() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    for rel in ("kohaku/context/memory_pipeline.py", "kohaku/agent/loop.py"):
        tree = ast.parse((repo_root / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("kohaku.projects"), (
                        f"{rel} must not import {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert not node.module.startswith("kohaku.projects"), (
                    f"{rel} must not import from {node.module}"
                )


async def test_exit2_isolation_acme_and_home_compact_unlink_into_beacon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("dulwich.hooks.ShellHook.execute", lambda self, *a, **k: None)
    config = _make_config(tmp_path, monkeypatch)
    provider = _OfflineIsolationProvider()
    loop = AgentLoop.from_config(config, tool_registry=ToolRegistry(), provider=provider)
    try:
        work_store = WorkStore.for_runtime(tmp_path / "instance", owner_store_id="owner-main")
        await work_store.initialize()
        shared_folder = str(config.workspace_path)
        acme = await work_store.create_project(name="Acme", workspace_refs=[shared_folder])
        beacon = await work_store.create_project(name="Beacon", workspace_refs=[shared_folder])

        acme_key = "webui:acme-chat"
        home_key = "webui:home-chat"
        beacon_key = "webui:beacon-chat"

        acme_origin = _seed_canonical_exchange(loop, acme_key, _ACME_PHRASE)
        home_origin = _seed_canonical_exchange(loop, home_key, _ACME_PHRASE)
        beacon_origin = _seed_canonical_exchange(loop, beacon_key, "BEACON_BASELINE_ONLY")

        acme_asg = await work_store.link_session(
            origin=acme_origin,
            project_id=acme.id,
            role="drafting",
            started_source_revision=1,
        )
        await work_store.link_session(
            origin=beacon_origin,
            project_id=beacon.id,
            role="drafting",
            started_source_revision=1,
        )

        guard = ProjectMemoryGuard(
            work_store,
            home_session_key_provider=lambda: home_key,
        )
        await guard.mark_session_excluded(
            origin=home_origin,
            reason="home_session",
        )
        loop.set_memory_eligibility_checker(guard)

        # Compact both Acme and Home -> zero rollout captures / extractions
        res_acme = await loop.execute_turn(TurnRequest(content="/compact", session_key=acme_key))
        assert res_acme.content == "Session compacted."
        res_home = await loop.execute_turn(TurnRequest(content="/compact", session_key=home_key))
        assert res_home.content == "Session compacted."
        bg_tasks = list(loop._background_tasks)  # pyright: ignore[reportPrivateUsage]
        if bg_tasks:
            await asyncio.gather(*bg_tasks)

        extract_calls = [
            c for c in provider.calls if str(c[0][0].get("content", "")).startswith("Extract")
        ]
        assert extract_calls == []
        state_path = config.workspace_path / "memory" / "state.json"
        if state_path.exists():
            state_data = cast(dict[str, Any], json.loads(state_path.read_text(encoding="utf-8")))
            assert not state_data.get("pending_rollouts")

        # Unlink Acme (retire assignment -> active = 0); historical assignment stays excluded
        await work_store.retire_assignment(
            acme_asg.id, expected_revision=acme_asg.revision, ended_source_revision=2
        )
        assert guard.is_session_memory_eligible(
            acme_key,
            incarnation=acme_origin.incarnation,
            generation=acme_origin.generation,
        ) is False
        assert guard.is_session_memory_eligible(
            home_key,
            incarnation=home_origin.incarnation,
            generation=home_origin.generation,
        ) is False

        # Run a Beacon turn in the same shared folder and inspect actual prompt messages
        beacon_res = await loop.execute_turn(
            TurnRequest(content="Draft Beacon introduction.", session_key=beacon_key)
        )
        assert beacon_res.error is None
        beacon_prompt_calls = [
            c for c in provider.calls if "Draft Beacon introduction." in str(c[0])
        ]
        assert len(beacon_prompt_calls) == 1
        assert _ACME_PHRASE not in str(beacon_prompt_calls[0][0])

        # Search across all scopes from MemorySearchTool -> zero hits for Acme phrase
        policy = ResourceAccessPolicy(workspace=config.workspace_path, restrict_to_workspace=True)
        search_tool = MemorySearchTool(
            config.workspace_path,
            loop.sessions,
            policy,
            eligibility_checker=guard,
        )
        for scope in ("all", "sessions", "rollouts", "memory"):
            hits = cast(
                list[dict[str, str]],
                json.loads(await search_tool.execute(_ACME_PHRASE, scope=scope)),
            )
            assert hits == []
    finally:
        await loop.aclose()


@pytest.mark.parametrize("ordinary_key", ["cli:ordinary-chat", "webui:home-chat"])
async def test_pending_rollout_extraction_dream_and_fts5_purge_after_exclusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ordinary_key: str
) -> None:
    monkeypatch.setattr("dulwich.hooks.ShellHook.execute", lambda self, *a, **k: None)
    config = _make_config(tmp_path, monkeypatch)
    provider = _OfflineIsolationProvider()
    loop = AgentLoop.from_config(config, tool_registry=ToolRegistry(), provider=provider)
    try:
        work_store = WorkStore.for_runtime(tmp_path / "instance", owner_store_id="owner-main")
        await work_store.initialize()
        acme = await work_store.create_project(name="Acme")

        acme_key = "webui:pre-link-acme"
        acme_origin = _seed_canonical_exchange(loop, acme_key, _ACME_PHRASE)
        _seed_canonical_exchange(loop, ordinary_key, _ORDINARY_PHRASE)

        guard = ProjectMemoryGuard(
            work_store, home_session_key_provider=lambda: "webui:home-chat"
        )
        policy = ResourceAccessPolicy(workspace=config.workspace_path, restrict_to_workspace=True)
        search_tool = MemorySearchTool(
            config.workspace_path,
            loop.sessions,
            policy,
            eligibility_checker=guard,
        )

        # Before linking, Acme appears in FTS5 search index
        before_hits = cast(
            list[dict[str, str]],
            json.loads(await search_tool.execute(_ACME_PHRASE, scope="sessions")),
        )
        assert any(hit["source"] == acme_key for hit in before_hits)
        ordinary_hits = cast(
            list[dict[str, str]],
            json.loads(await search_tool.execute(_ORDINARY_PHRASE, scope="sessions")),
        )
        assert any(hit["source"] == ordinary_key for hit in ordinary_hits)

        # Capture a rollout BEFORE linking
        acme_session = loop.sessions.read_session_snapshot(acme_key)
        ordinary_session = loop.sessions.read_session_snapshot(ordinary_key)
        assert acme_session is not None and ordinary_session is not None
        pipeline = MemoryPipeline(loop.context.memory, eligibility_checker=guard)
        queued_before_link = pipeline.capture_rollout(acme_session)
        assert queued_before_link is not None
        ordinary_rollout = pipeline.capture_rollout(ordinary_session)
        assert ordinary_rollout is not None

        # Extract ordinary rollout while unlinked -> queued for Dream
        runtime = LLMRuntime.capture(provider, "synthetic-model", context_window_tokens=16_000)
        pending_count = await pipeline.extract_session_rollout(ordinary_rollout, runtime)
        assert pending_count == 1

        # Link Acme AFTER queued_before_link was captured -> extract_session_rollout must reject
        await work_store.link_session(
            origin=acme_origin,
            project_id=acme.id,
            role="research",
            started_source_revision=1,
        )
        assert await pipeline.extract_session_rollout(queued_before_link, runtime) == 0

        # Also test mid-extraction race before _record: construct rollout whose session is excluded
        raced_rollout = Rollout(
            key="a" * 24,
            stamp="b" * 16,
            revision=99,
            path="20261213-raced-aaaaaaaaaa.md",
            evidence=f"user: {_ACME_PHRASE}",
            session_key=acme_key,
            incarnation=acme_origin.incarnation,
            generation=acme_origin.generation,
        )
        assert pipeline._record(raced_rollout, f"- {_ACME_PHRASE}") == 0  # pyright: ignore[reportPrivateUsage]

        # Also simulate an already-recorded pending rollout whose session later becomes excluded
        already_pending_key = "webui:became-excluded"
        became_origin = _seed_canonical_exchange(loop, already_pending_key, "BECAME_EXCLUDED_99")
        became_session = loop.sessions.read_session_snapshot(already_pending_key)
        assert became_session is not None
        became_rollout = pipeline.capture_rollout(became_session)
        assert became_rollout is not None
        assert await pipeline.extract_session_rollout(became_rollout, runtime) == 2
        await guard.mark_session_excluded(origin=became_origin, reason="manual_exclusion")

        # Run Dream consolidation: Dream prompt must contain ONLY ordinary rollout, never excluded ones
        dream_prompts: list[str] = []

        async def _capture_dream(prompt: str, operation: str) -> object:
            dream_prompts.append(prompt)
            return await loop.process_direct(
                prompt,
                session_key="dream:test",
                ephemeral=True,
                tools=loop.context.memory.build_dream_tools(operation_id=operation),
                runtime=runtime,
            )

        dream_result = await pipeline.consolidate_memories(_capture_dream)
        assert dream_result is not None
        assert "1 rollout(s)" in dream_result
        assert len(dream_prompts) == 1
        assert _ORDINARY_PHRASE in dream_prompts[0]
        assert _ACME_PHRASE not in dream_prompts[0]
        assert "BECAME_EXCLUDED_99" not in dream_prompts[0]
        handbook = (config.workspace_path / "memory" / "MEMORY.md").read_text(encoding="utf-8")
        assert _ORDINARY_PHRASE in handbook
        assert _ACME_PHRASE not in handbook

        # Re-running MemorySearchTool purges stale FTS5 rows for excluded sessions
        after_hits = cast(
            list[dict[str, str]],
            json.loads(await search_tool.execute(_ACME_PHRASE, scope="all")),
        )
        assert after_hits == []
        became_hits = cast(
            list[dict[str, str]],
            json.loads(await search_tool.execute("BECAME_EXCLUDED_99", scope="all")),
        )
        assert became_hits == []
    finally:
        await loop.aclose()


async def test_prompt_context_eligibility_blocks_project_sections_and_other_sessions(
    tmp_path: Path,
) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-1")
    await store.initialize()

    acme = await store.create_project(name="Acme")
    beacon = await store.create_project(name="Beacon")
    acme_origin = SourceOrigin(
        store_identity="store-1", session_key="webui:acme", incarnation="inc-1", generation=0
    )
    beacon_origin = SourceOrigin(
        store_identity="store-1", session_key="webui:beacon", incarnation="inc-2", generation=0
    )
    await store.link_session(origin=acme_origin, project_id=acme.id, role="drafting")
    await store.link_session(origin=beacon_origin, project_id=beacon.id, role="drafting")
    guard = ProjectMemoryGuard(store)
    assert guard.is_prompt_context_eligible(
        "webui:beacon",
        project_id=beacon.id,
        incarnation="inc-2",
        generation=0,
        section_ids=("identity", "memory"),
    ) is True
    # Forbidden turn-only project section inside cached template -> rejected
    assert guard.is_prompt_context_eligible(
        "webui:beacon",
        project_id=beacon.id,
        section_ids=("identity", "project_decisions"),
        is_cached_template=True,
    ) is False
    # Cross-project session -> rejected
    assert guard.is_prompt_context_eligible(
        "webui:acme",
        project_id=beacon.id,
    ) is False


async def test_work_store_failure_keeps_linked_sessions_excluded_and_ordinary_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _make_config(tmp_path, monkeypatch)
    provider = _OfflineIsolationProvider()
    loop = AgentLoop.from_config(config, tool_registry=ToolRegistry(), provider=provider)
    try:
        store = WorkStore.for_runtime(tmp_path / "broken", owner_store_id="owner-broken")
        await store.initialize()
        await ProjectMemoryGuard(store).mark_session_excluded(
            session_key="cli:linked", reason="project_linked"
        )

        def _raise_read(_fn: object) -> object:
            raise OSError("work.db unavailable")

        monkeypatch.setattr(store, "run_read_sync", _raise_read)
        guard = ProjectMemoryGuard(store)
        loop.set_memory_eligibility_checker(guard)

        # The marker file written before the link committed still excludes
        # the linked session; ordinary chats keep global memory.
        assert guard.is_session_memory_eligible("cli:linked") is False
        assert guard.is_session_memory_eligible("cli:ordinary") is True
        # Without any marker location the guard cannot tell, so it fails closed.
        assert ProjectMemoryGuard(None).is_session_memory_eligible("cli:ordinary") is False

        linked = Session(key="cli:linked")
        linked.add_message("user", "Remember the Acme budget.")
        assert loop.memory_pipeline.capture_rollout(linked) is None

        policy = ResourceAccessPolicy(workspace=config.workspace_path, restrict_to_workspace=True)
        search_tool = MemorySearchTool(
            config.workspace_path,
            loop.sessions,
            policy,
            eligibility_checker=guard,
        )
        _seed_canonical_exchange(loop, "cli:ordinary-search", _ORDINARY_PHRASE)
        _seed_canonical_exchange(loop, "cli:linked", _ACME_PHRASE)
        assert json.loads(await search_tool.execute(_ORDINARY_PHRASE, scope="sessions")) != []
        assert json.loads(await search_tool.execute(_ACME_PHRASE, scope="sessions")) == []

        # An untrustworthy marker file fails closed for every session.
        store.memory_markers_path.write_text("{not json")
        assert guard.is_session_memory_eligible("cli:ordinary") is False

        # Ordinary direct chat continues normally while Projects is unavailable.
        direct = await loop.execute_turn(
            TurnRequest(content="Say hello directly.", session_key="cli:direct-chat")
        )
        assert direct.error is None
        assert direct.content == "Acknowledged."
    finally:
        await loop.aclose()


async def test_home_private_search_and_immediate_notes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sqlite3
    from dataclasses import replace

    from kohaku.agent.tools.context import RequestContext, request_context
    from kohaku.projects.assistant_tools import RememberTool

    config = _make_config(tmp_path, monkeypatch)
    loop = AgentLoop.from_config(config, tool_registry=ToolRegistry(), provider=_OfflineIsolationProvider())
    try:
        home, worker = 'websocket:home', 'websocket:worker'
        for key in (home, worker):
            loop.sessions.get_or_create(key).metadata['webui'] = True
        origin = _seed_canonical_exchange(loop, worker, _ACME_PHRASE)
        _seed_canonical_exchange(loop, home, 'Welcome')
        from types import SimpleNamespace

        def saved(key: str):
            return SimpleNamespace(webui=True, state=loop.sessions.source_backend(key).source.load_source_snapshot(key).state)

        monkeypatch.setattr(loop.sessions, 'read_saved_source_metadata', saved)
        work = WorkStore.for_runtime(tmp_path / 'instance', owner_store_id=origin.store_identity)
        project = await work.create_project(name='Acme')
        await work.link_session(origin=origin, project_id=project.id, role='Drafting')
        guard = ProjectMemoryGuard(work, store_identity=origin.store_identity,
                                   home_session_key_provider=lambda: home)
        loop.set_memory_eligibility_checker(guard)
        search = MemorySearchTool(config.workspace_path, loop.sessions,
            ResourceAccessPolicy(workspace=config.workspace_path, restrict_to_workspace=True),
            eligibility_checker=guard)
        tool = RememberTool(loop.memory_pipeline, loop.sessions, lambda: home)
        quote = 'Remember my preference for marigolds'
        ctx = RequestContext(channel='websocket', chat_id='home', session_key=home,
            original_user_text=quote, source_state=loop.sessions.read_saved_source_metadata(home).state)
        args = dict(note='Prefers marigolds', request_quote=quote)
        for other in (replace(ctx, sender_id='subagent'), replace(ctx, session_key=worker)):
            with request_context(other):
                assert await search.execute(_ACME_PHRASE) == '[]'
                assert (await tool.execute(**args)).is_error
        with request_context(ctx):
            hit, = json.loads(await search.execute(_ACME_PHRASE))
            assert hit['project'] == 'Acme' and hit['source'] == worker
            assert (await tool.execute(note='Wrong', request_quote='not in the message')).is_error
            note = await tool.execute(**args)
            assert note.endswith(': Prefers marigolds'), note
            assert await tool.execute(**args) == note
        assert await search.execute(_ACME_PHRASE) == '[]'
        assert len(loop.memory_pipeline._state().pending_rollouts) == 1
        for scope in ('all', 'memory'):
            assert 'Prefers marigolds' in await search.execute('marigolds', scope=scope)
        with sqlite3.connect(config.workspace_path / 'memory' / 'memory_index.sqlite') as db:
            assert not db.execute('SELECT 1 FROM content WHERE source=?', (worker,)).fetchall()
        assert _ACME_PHRASE not in loop.memory_pipeline.raw_path.read_text()
        assert note in loop.memory_pipeline.raw_path.read_text()
        await guard.mark_session_excluded(origin=origin, reason='manual_exclusion')
        with request_context(ctx):
            assert await search.execute(_ACME_PHRASE) == '[]'
    finally:
        await loop.aclose()
