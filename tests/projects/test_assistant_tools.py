"""Tests for main-assistant-only lookup_project_work and manage_chats."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from kohaku.agent.tools.context import RequestContext, request_context
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.cli.gateway_runtime import attach_home_assistant_tools, attach_reporting_tool
from kohaku.config.schema import Config, ModelPresetConfig, ProviderConfig, ProvidersConfig
from kohaku.projects.assistant_tools import (
    LOOKUP_TOOL_NAME,
    MANAGE_CHATS_TOOL_NAME,
    LookupProjectWorkTool,
    ManageChatsTool,
    WorkProposalPayload,
)
from kohaku.projects.models import SourceOrigin, WorkEntryPayload
from kohaku.projects.presentations import PresentationStore
from kohaku.projects.projection import ProjectsReadProjection
from kohaku.projects.reporting_tool import REPORTING_TOOL_NAME
from kohaku.projects.store import WorkStore


@dataclass(frozen=True)
class _FakeSourceState:
    store_identity: str
    session_key: str
    incarnation: str
    generation: int
    revision: int = 1


@dataclass(frozen=True)
class _FakeSettledTurn:
    store_identity: str
    session_key: str
    incarnation: str
    generation: int
    turn_id: str | None
    run_id: str
    source_revision: int
    event_count: int
    settled_at: str
    disposition: str = "completed"


@dataclass(frozen=True)
class _FakeSavedMetadata:
    state: _FakeSourceState
    webui: bool = True
    workspace_scope: object = None
    workspace_scope_present: bool = False
    last_settled_turn: _FakeSettledTurn | None = None
    recovery_required: bool = False
    has_execution_lease: bool = False


class _FakeSavedSourceReader:
    def __init__(self) -> None:
        self.items: dict[str, _FakeSavedMetadata] = {}

    def read_saved_source_metadata(self, key: str) -> _FakeSavedMetadata | None:
        return self.items.get(key)


class _FakeRunStateReader:
    def __init__(self) -> None:
        self.states: dict[str, dict[str, Any]] = {}

    def snapshot(self, session_key: str) -> dict[str, Any] | None:
        return self.states.get(session_key)


class _FakeApprovalsReader:
    def __init__(self) -> None:
        self.approvals: dict[str, list[Any]] = {}

    def pending_approvals_for_key(self, session_key: str) -> list[Any]:
        return list(self.approvals.get(session_key, ()))


def _config(tmp_path: Path) -> Config:
    return Config(
        agents={
            "defaults": {
                "workspace": str(tmp_path / "workspace"),
                "model": "openai/gpt-4o",
                "provider": "openai",
            }
        },
        providers=ProvidersConfig(
            openai=ProviderConfig(api_key="sk-test"),
            lm_studio=ProviderConfig(api_base="http://127.0.0.1:1234/v1"),
        ),
        model_presets={
            "strata": ModelPresetConfig(model="qwen2.5-32b", provider="lm_studio"),
        },
        superagent={
            "modelRouting": {
                "mainAssistant": "default",
                "roleDefaults": {
                    "writing": {"preset": "strata", "description": "Drafting and editing"},
                    "research": {"preset": "default", "description": "Research"},
                },
            }
        },
    )


async def _seed_environment(tmp_path: Path):
    store_id = hashlib.sha256(str(tmp_path.resolve()).encode()).hexdigest()
    store = WorkStore.for_runtime(tmp_path, owner_store_id=store_id)
    await store.initialize()

    source_reader = _FakeSavedSourceReader()
    run_state_reader = _FakeRunStateReader()
    approvals_reader = _FakeApprovalsReader()

    acme = await store.create_project(
        name="Acme Proposal",
        workspace_refs=[str(tmp_path / "work" / "acme")],
    )
    (tmp_path / "work" / "acme").mkdir(parents=True, exist_ok=True)

    draft_origin = SourceOrigin(
        store_identity=store_id,
        session_key="websocket:acme-drafting",
        incarnation="inc-draft",
        generation=0,
    )
    asgn_draft = await store.link_session(
        project_id=acme.id,
        role="writing",
        origin=draft_origin,
    )
    source_reader.items[draft_origin.session_key] = _FakeSavedMetadata(
        state=_FakeSourceState(
            store_identity=store_id,
            session_key=draft_origin.session_key,
            incarnation="inc-draft",
            generation=0,
            revision=1,
        ),
        workspace_scope={"project_path": str(tmp_path / "work" / "acme"), "access_mode": "restricted"},
        workspace_scope_present=True,
    )

    research_origin = SourceOrigin(
        store_identity=store_id,
        session_key="websocket:acme-research",
        incarnation="inc-res",
        generation=0,
    )
    asgn_research = await store.link_session(
        project_id=acme.id,
        role="research",
        origin=research_origin,
    )
    source_reader.items[research_origin.session_key] = _FakeSavedMetadata(
        state=_FakeSourceState(
            store_identity=store_id,
            session_key=research_origin.session_key,
            incarnation="inc-res",
            generation=0,
            revision=1,
        ),
        workspace_scope={"project_path": str(tmp_path / "work" / "acme"), "access_mode": "restricted"},
        workspace_scope_present=True,
    )
    run_state_reader.states[research_origin.session_key] = {
        "state": "running",
        "source_incarnation": "inc-res",
        "working_direction": "Checking annual support fees",
        "run_id": "run-res-1",
        "turn_id": "turn-res-1",
    }

    budget_note = await store.append_work_entry(
        project_id=acme.id,
        kind="note",
        actor_kind="owner",
        actor_id="owner",
        payload=WorkEntryPayload(summary="RM 22,000 ceiling"),
    )

    # Second project to verify cross-project isolation
    beacon = await store.create_project(name="Beacon Audit")
    beacon_entry = await store.append_work_entry(
        project_id=beacon.id,
        kind="note",
        actor_kind="owner",
        actor_id="owner",
        payload=WorkEntryPayload(summary="BEACON_ONLY_NOTE"),
    )

    # Archived project (must never be exposed)
    await store.create_project(name="HIDDEN_ARCHIVED_PROJ", archived=True)

    cfg = _config(tmp_path)
    projection = ProjectsReadProjection(
        store,
        source_reader=source_reader,
        run_state_reader=run_state_reader,
        approvals_reader=approvals_reader,
        config_provider=lambda: cfg,
    )
    clock = [datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)]
    presentations = PresentationStore(store, now_fn=lambda: clock[0])

    home_origin = SourceOrigin(
        store_identity=store_id,
        session_key="websocket:home",
        incarnation="inc-home",
        generation=0,
    )
    return {
        "store_id": store_id,
        "store": store,
        "cfg": cfg,
        "projection": projection,
        "presentations": presentations,
        "clock": clock,
        "home_origin": home_origin,
        "acme": acme,
        "asgn_draft": asgn_draft,
        "asgn_research": asgn_research,
        "draft_origin": draft_origin,
        "budget_note": budget_note,
        "beacon": beacon,
        "beacon_entry": beacon_entry,
        "source_reader": source_reader,
        "run_state_reader": run_state_reader,
        "approvals_reader": approvals_reader,
    }


async def test_tool_visibility_gating_home_only_never_workers_or_helpers(tmp_path: Path) -> None:
    from kohaku.agent.tools.mcp import MCPProvider
    from kohaku.webui.mcp_home import McpServersTool

    env = await _seed_environment(tmp_path)
    registry = ToolRegistry()
    attach_reporting_tool(
        registry,
        env["store"],
        home_session_key_provider=lambda: "websocket:home",
    )
    attach_home_assistant_tools(
        registry,
        work_store=env["store"],
        projection=env["projection"],
        home_session_key_provider=lambda: "websocket:home",
        config_provider=lambda: env["cfg"],
        presentations=env["presentations"],
        source_reader=env["source_reader"],
        run_state_reader=env["run_state_reader"],
        approvals_reader=env["approvals_reader"],
        extra_tools=(McpServersTool(MCPProvider({}, registry), tmp_path),),
    )

    home_ctx = RequestContext(
        channel="websocket",
        chat_id="home",
        session_key="websocket:home",
        source_state=env["home_origin"],
    )
    worker_ctx = RequestContext(
        channel="websocket",
        chat_id="acme-drafting",
        session_key="websocket:acme-drafting",
        source_state=env["draft_origin"],
    )
    helper_ctx = RequestContext(
        channel="subagent",
        chat_id="home",
        session_key="delegated:child-1",
        sender_id="subagent",
        metadata={"is_subagent": True, "parent_session_key": "websocket:home"},
    )
    manual_ctx = RequestContext(
        channel="websocket",
        chat_id="manual-chat",
        session_key="websocket:manual-chat",
        source_state=_FakeSourceState(
            store_identity=env["store_id"],
            session_key="websocket:manual-chat",
            incarnation="inc-man",
            generation=0,
        ),  # type: ignore[arg-type]
    )

    with request_context(home_ctx):
        names = {registry.schema_name(s) for s in registry.get_definitions()}
        assert {LOOKUP_TOOL_NAME, MANAGE_CHATS_TOOL_NAME, "mcp_servers"} <= names
        assert REPORTING_TOOL_NAME not in names
        assert registry.dispatch_error(LOOKUP_TOOL_NAME) is None
        assert registry.dispatch_error(MANAGE_CHATS_TOOL_NAME) is None

    for non_home_ctx in (worker_ctx, helper_ctx, manual_ctx):
        with request_context(non_home_ctx):
            names = {registry.schema_name(s) for s in registry.get_definitions()}
            assert "mcp_servers" not in names
            assert registry.dispatch_error("mcp_servers") is not None
            assert LOOKUP_TOOL_NAME not in names
            assert MANAGE_CHATS_TOOL_NAME not in names
            assert registry.dispatch_error(LOOKUP_TOOL_NAME) is not None
            assert registry.dispatch_error(MANAGE_CHATS_TOOL_NAME) is not None
            err_res = await registry.execute(
                MANAGE_CHATS_TOOL_NAME,
                {"action": "cancel", "proposal_id": "prop_old"},
            )
            assert "only available to the Kohaku Home main assistant" in str(err_res)

    with request_context(worker_ctx):
        worker_names = {registry.schema_name(s) for s in registry.get_definitions()}
        assert REPORTING_TOOL_NAME in worker_names


async def test_lookup_project_work_finds_visible_and_withholds_archived(tmp_path: Path) -> None:
    env = await _seed_environment(tmp_path)
    tool = LookupProjectWorkTool(
        work_store=env["store"],
        projection=env["projection"],
        home_session_key="websocket:home",
    )
    home_ctx = RequestContext(
        channel="websocket",
        chat_id="home",
        session_key="websocket:home",
        source_state=env["home_origin"],
    )
    with request_context(home_ctx):
        raw = await tool.execute(query="Beacon")
        payload = json.loads(raw)
        assert payload["found"] is True
        assert [m["name"] for m in payload["matches"]] == ["Beacon Audit"]

        # Archived project cannot be discovered by query
        archived_raw = await tool.execute(query="HIDDEN_ARCHIVED_PROJ")
        archived_payload = json.loads(archived_raw)
        assert archived_payload["found"] is False
        assert archived_payload["matches"] == []


@pytest.mark.parametrize("mode", ["read_only", "clarify", "start_fresh", "reuse_idle"])
def test_old_cards_still_parse(mode: str) -> None:
    card = WorkProposalPayload.model_validate({
        "proposal_id": "prop_old", "mode": mode, "fit_rationale": "old card",
        "workspace_scope": {"shared_context_summary": "old"},
    })
    assert card.chat_action is None and not card.full_access and not card.managed


@pytest.mark.parametrize("mode", ["idle", "steer", "queue", "fallback", "reset"])
async def test_manage_chats_targets_the_listed_origin(tmp_path: Path, monkeypatch, mode: str) -> None:
    from kohaku.projects.creation import ProjectCreation
    from kohaku.session.session_handles import SessionHandleResolver

    env = await _seed_environment(tmp_path)
    origin = env["draft_origin"]
    reader = env["source_reader"]
    key = origin.session_key
    state = reader.items[key].state
    home = env["home_origin"]
    ctx = RequestContext(channel="websocket", chat_id="home", session_key=home.session_key,
                         source_state=home, listed_chats={"kumo": state})
    monkeypatch.setattr(SessionHandleResolver, "resolve", lambda *_: SimpleNamespace(session_key=key))
    reader.read_session_metadata = lambda _: {"metadata": {"title": "Draft"}}
    if mode == "reset":
        reader.items[key] = replace(reader.items[key], state=replace(state, generation=1))
    elif mode != "idle":
        env["run_state_reader"].states[key] = dict(
            state="running", source_incarnation=origin.incarnation, run_id="run", turn_id="turn",
            can_steer=mode != "fallback",
        )
    runtime = SimpleNamespace(
        agent=SimpleNamespace(sessions=reader, run_control=env["run_state_reader"]),
        dispatcher=SimpleNamespace(store=env["store"]),
        approval=SimpleNamespace(sandbox=lambda _: True, enabled=lambda: False),
        invalidator=SimpleNamespace(notify_work_changed=lambda **_: None),
    )
    creation = ProjectCreation(runtime)
    tool = ManageChatsTool(home_session_key=home.session_key, creation=creation)
    message = "Don't include the tests. Keep the data intact."
    args = dict(action="send", chat="@kumo", message=message, summary="Draft review",
                timing="after" if mode == "queue" else "now")
    with request_context(ctx):
        assert (await tool.execute(**args, automatic=True)).is_error
        result = await tool.execute(**args)
        if mode == "reset":
            assert result.is_error and "changed" in result
            return
        card = WorkProposalPayload.model_validate_json(result)
        assert card.expected_origin == origin and card.instruction == message and card.managed
        assert card.mode == {"idle": "reuse_idle", "steer": "steer_active"}.get(mode, "queue_next_turn")
        if mode == "fallback":
            assert any("Cannot steer" in warning for warning in card.warnings)
        if mode == "steer":
            assert (card.target_turn_id, card.target_run_id) == ("turn", "run")
        if mode in ("queue", "fallback"):
            assert card.predecessor_turn_id == "turn"
        assert (await tool.execute(action="cancel")).is_error
        result = await tool.execute(action="cancel", proposal_id=card.proposal_id)
        assert json.loads(result)["state"] == "dismissed"


@pytest.mark.parametrize('changed', [False, True])
async def test_stop_card_targets_only_the_listed_run(tmp_path: Path, monkeypatch, changed: bool) -> None:
    from kohaku.projects.creation import ProjectCreation
    from kohaku.session.session_handles import SessionHandleResolver

    env = await _seed_environment(tmp_path)
    home, origin = env['home_origin'], env['draft_origin']
    reader, runs = env['source_reader'], env['run_state_reader']
    reader.items[home.session_key] = _FakeSavedMetadata(state=home)
    key = origin.session_key
    ctx = RequestContext(channel='websocket', chat_id='home', session_key=home.session_key,
                         source_state=home, listed_chats={'kumo': reader.items[key].state})
    monkeypatch.setattr(SessionHandleResolver, 'resolve', lambda *_: SimpleNamespace(session_key=key))
    reader.read_session_metadata = lambda _: {'metadata': {'title': 'Draft'}}
    runs.states[key] = dict(can_stop=True, source_incarnation=origin.incarnation,
                            turn_id='turn', run_id='first')
    tasks, stops = [], []

    async def stop(target):
        assert target.chat_id == 'acme-drafting' and target.source_incarnation == origin.incarnation
        assert target.turn_id == 'turn' and target.run_id == 'first'
        if target.run_id != runs.states[key]['run_id']:
            return False
        stops.append(target)
        return True

    runtime = SimpleNamespace(
        agent=SimpleNamespace(sessions=reader, run_control=runs, stop_run_target=stop),
        dispatcher=SimpleNamespace(store=env['store']), spawn=tasks.append,
        invalidator=SimpleNamespace(notify_work_changed=lambda **_: None),
    )
    service = ProjectCreation(runtime, home_key=lambda: home.session_key)
    service.mutations = SimpleNamespace()
    tool = ManageChatsTool(home_session_key=home.session_key, creation=service)
    with request_context(ctx):
        card = WorkProposalPayload.model_validate_json(await tool.execute(action='stop', chat='@kumo'))
    assert not stops and not tasks and card.chat_action == 'stop'
    if changed:
        runs.states[key]['run_id'] = 'second'
    await service.decide(None, card.proposal_id, 'accept')
    task, = tasks
    await task
    assert len(stops) == int(not changed)
    state = await env['store'].run_read(lambda c: c.execute('SELECT state FROM work_proposals').fetchone()[0])
    assert state == ('pending' if changed else 'accepted')
