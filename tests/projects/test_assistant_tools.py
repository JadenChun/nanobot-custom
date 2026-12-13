"""Tests for main-assistant-only lookup_project_work and suggest-only propose_work_action."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from kohaku.agent.tools.context import RequestContext, request_context
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.cli.gateway_runtime import attach_home_assistant_tools, attach_reporting_tool
from kohaku.config.schema import Config, ModelPresetConfig, ProviderConfig, ProvidersConfig
from kohaku.projects.assistant_tools import (
    LOOKUP_TOOL_NAME,
    PROPOSE_TOOL_NAME,
    LookupProjectWorkTool,
    ProposeWorkActionTool,
    WorkProposalPayload,
)
from kohaku.projects.models import SourceOrigin, WorkEntryPayload
from kohaku.projects.presentations import PresentationItem, PresentationStore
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
    out_acme = await store.create_outcome(project_id=acme.id, objective="Deliver Q4 proposal")

    draft_origin = SourceOrigin(
        store_identity=store_id,
        session_key="websocket:acme-drafting",
        incarnation="inc-draft",
        generation=0,
    )
    asgn_draft = await store.link_session(
        project_id=acme.id,
        outcome_id=out_acme.id,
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
        outcome_id=out_acme.id,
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

    dec_budget = await store.append_work_entry(
        project_id=acme.id,
        outcome_id=out_acme.id,
        kind="decision",
        actor_kind="owner",
        actor_id="owner",
        subject="budget",
        payload=WorkEntryPayload(summary="RM 22,000 ceiling"),
    )
    question_entry = await store.append_work_entry(
        project_id=acme.id,
        outcome_id=out_acme.id,
        assignment_id=asgn_draft.id,
        kind="question",
        actor_kind="worker",
        actor_id=asgn_draft.id,
        subject="payment_terms",
        payload=WorkEntryPayload(summary="Net 30 or Net 60?", question_status="open"),
    )

    # Second project to verify cross-project isolation
    beacon = await store.create_project(name="Beacon Audit")
    out_beacon = await store.create_outcome(project_id=beacon.id, objective="Security review")
    beacon_entry = await store.append_work_entry(
        project_id=beacon.id,
        outcome_id=out_beacon.id,
        kind="decision",
        actor_kind="owner",
        actor_id="owner",
        subject="beacon_secret",
        payload=WorkEntryPayload(summary="BEACON_ONLY_DECISION"),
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
        "out_acme": out_acme,
        "asgn_draft": asgn_draft,
        "asgn_research": asgn_research,
        "draft_origin": draft_origin,
        "dec_budget": dec_budget,
        "question_entry": question_entry,
        "beacon": beacon,
        "beacon_entry": beacon_entry,
        "source_reader": source_reader,
        "run_state_reader": run_state_reader,
        "approvals_reader": approvals_reader,
    }


async def test_tool_visibility_gating_home_only_never_workers_or_helpers(tmp_path: Path) -> None:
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
        assert {LOOKUP_TOOL_NAME, PROPOSE_TOOL_NAME} <= names
        assert REPORTING_TOOL_NAME not in names
        assert registry.dispatch_error(LOOKUP_TOOL_NAME) is None
        assert registry.dispatch_error(PROPOSE_TOOL_NAME) is None

    for non_home_ctx in (worker_ctx, helper_ctx, manual_ctx):
        with request_context(non_home_ctx):
            names = {registry.schema_name(s) for s in registry.get_definitions()}
            assert LOOKUP_TOOL_NAME not in names
            assert PROPOSE_TOOL_NAME not in names
            assert registry.dispatch_error(LOOKUP_TOOL_NAME) is not None
            assert registry.dispatch_error(PROPOSE_TOOL_NAME) is not None
            err_res = await registry.execute(
                PROPOSE_TOOL_NAME,
                {"user_intent": "test", "mode": "read_only"},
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


async def test_propose_work_action_modes_suggest_only_and_safety_checks(tmp_path: Path) -> None:
    env = await _seed_environment(tmp_path)
    tool = ProposeWorkActionTool(
        work_store=env["store"],
        projection=env["projection"],
        home_session_key="websocket:home",
        config_provider=lambda: env["cfg"],
        presentations=env["presentations"],
        source_reader=env["source_reader"],
        run_state_reader=env["run_state_reader"],
        approvals_reader=env["approvals_reader"],
        default_workspace=tmp_path / "workspace",
    )
    home_ctx = RequestContext(
        channel="websocket",
        chat_id="home",
        session_key="websocket:home",
        message_id="msg-home-turn-1",
        source_state=env["home_origin"],
    )

    with request_context(home_ctx):
        # 1. read_only status query
        ro = WorkProposalPayload.model_validate_json(
            await tool.execute(
                user_intent="How is Acme Proposal going?",
                mode="read_only",
                project_id=env["acme"].id,
            )
        )
        assert ro.mode == "read_only"
        assert ro.executable_in_inc3 is False
        assert ro.workspace_scope.grants_new_access is False
        assert ro.presentation_id is not None

        # 2. reuse_idle (suggest-only: executable_in_inc3 is ALWAYS False, grants_new_access is False)
        reuse = WorkProposalPayload.model_validate_json(
            await tool.execute(
                user_intent="Continue drafting the cost breakdown using the RM 22,000 ceiling.",
                mode="reuse_idle",
                project_id=env["acme"].id,
                outcome_id=env["out_acme"].id,
                destination_assignment_id=env["asgn_draft"].id,
                instruction="Continue drafting the cost breakdown using the RM 22,000 ceiling.",
                evidence_ids=[env["dec_budget"].id],
            )
        )
        assert reuse.mode == "reuse_idle"
        assert reuse.executable_in_inc3 is False
        assert reuse.workspace_scope.grants_new_access is False
        assert reuse.destination_assignment_id == env["asgn_draft"].id
        assert reuse.destination_session_key == "websocket:acme-drafting"
        assert reuse.model_choice is not None
        assert reuse.model_choice.preset == "strata"
        assert reuse.model_choice.locality == "local"
        assert "Local (lm_studio / qwen2.5-32b)" in reuse.model_choice.locality_disclosure
        assert reuse.source_evidence[0].verified is True

        # 3. steer_active on running Research worker (with same model works, changing model clarifies)
        steer_ok = WorkProposalPayload.model_validate_json(
            await tool.execute(
                user_intent="Also check annual pricing",
                mode="steer_active",
                project_id=env["acme"].id,
                destination_assignment_id=env["asgn_research"].id,
                instruction="Also check annual pricing.",
            )
        )
        assert steer_ok.mode == "steer_active"
        assert steer_ok.executable_in_inc3 is False

        steer_model_swap = WorkProposalPayload.model_validate_json(
            await tool.execute(
                user_intent="Steer research using strata",
                mode="steer_active",
                project_id=env["acme"].id,
                destination_assignment_id=env["asgn_research"].id,
                instruction="Also check annual pricing.",
                model_preset="strata",
            )
        )
        assert steer_model_swap.mode == "clarify"
        assert "steering_model_change_disallowed" in steer_model_swap.warnings

        # 4. Negative instruction -> clarify, NEVER saves or proposes confirm_decision
        neg = WorkProposalPayload.model_validate_json(
            await tool.execute(
                user_intent="Don't use RM 25,000",
                mode="confirm_decision",
                project_id=env["acme"].id,
                question_entry_id=env["question_entry"].id,
                decision_value="RM 25,000",
            )
        )
        assert neg.mode == "clarify"
        assert neg.executable_in_inc3 is False
        assert neg.owner_action_hint is None
        assert neg.clarification_prompt is not None
        assert "negative_instruction_requires_clarification" in neg.warnings
        # Confirm WorkStore still has original open question untouched
        entries = await env["store"].list_work_entries(project_id=env["acme"].id)
        q_current = next(e for e in entries if e.id == env["question_entry"].id)
        assert q_current.payload.question_status == "open"

        # 5. Valid confirm_decision mapped to Inc 2 owner action -> executable_in_inc3=True
        confirm = WorkProposalPayload.model_validate_json(
            await tool.execute(
                user_intent="Use Net 30 for payment terms",
                mode="confirm_decision",
                project_id=env["acme"].id,
                question_entry_id=env["question_entry"].id,
                decision_value="Net 30",
            )
        )
        assert confirm.mode == "confirm_decision"
        assert confirm.executable_in_inc3 is True
        assert confirm.owner_action_hint is not None
        assert confirm.owner_action_hint.action == "projects.question.resolve"
        assert confirm.owner_action_hint.payload["answer_value"] == "Net 30"
        assert confirm.owner_action_hint.payload["expected_revision"] == env["question_entry"].revision

        # 6. Conflicting locality constraint -> clarify with disclosure
        locality_conflict = WorkProposalPayload.model_validate_json(
            await tool.execute(
                user_intent="Continue research locally only",
                mode="queue_next_turn",
                project_id=env["acme"].id,
                destination_assignment_id=env["asgn_research"].id,
                instruction="Summarize quotes",
                model_preset="default",
                requested_locality="local",
            )
        )
        assert locality_conflict.mode == "clarify"
        assert locality_conflict.executable_in_inc3 is False
        assert "locality_mismatch" in locality_conflict.warnings
        assert locality_conflict.model_choice is not None
        assert locality_conflict.model_choice.matches_requested_locality is False

        # 7. Cross-project evidence rejected -> clarify, zero leakage
        cross_ev = WorkProposalPayload.model_validate_json(
            await tool.execute(
                user_intent="Continue drafting with beacon decision",
                mode="reuse_idle",
                project_id=env["acme"].id,
                destination_assignment_id=env["asgn_draft"].id,
                instruction="Use budget",
                evidence_ids=[env["beacon_entry"].id],
            )
        )
        assert cross_ev.mode == "clarify"
        assert "unverified_source_evidence" in cross_ev.warnings
        assert "BEACON_ONLY_DECISION" not in json.dumps(cross_ev.model_dump(mode="json"))

        # 8. Lookalike / ambiguous project target without project_id -> clarify
        await env["store"].create_project(name="Acme Billing")
        ambig = WorkProposalPayload.model_validate_json(
            await tool.execute(
                user_intent="Continue Acme",
                mode="reuse_idle",
                instruction="Keep going",
            )
        )
        assert ambig.mode == "clarify"
        assert "ambiguous_project_target" in ambig.warnings

        # 9. Card ordinal binding + expiry -> clarify when expired
        card = await env["presentations"].record_presentation(
            origin=env["home_origin"],
            message_id="msg-list-1",
            audience="owner_home",
            card_kind="projects_summary",
            ttl_seconds=30.0,
            items=[
                PresentationItem(
                    ordinal=1,
                    item_type="project",
                    item_id=env["acme"].id,
                    project_id=env["acme"].id,
                    revision=env["acme"].revision,
                    label="Acme Proposal",
                ),
                PresentationItem(
                    ordinal=2,
                    item_type="project",
                    item_id=env["beacon"].id,
                    project_id=env["beacon"].id,
                    revision=env["beacon"].revision,
                    label="Beacon Audit",
                ),
            ],
        )
        ordinal_ok = WorkProposalPayload.model_validate_json(
            await tool.execute(
                user_intent="Check the second one",
                mode="read_only",
                card_reference="the second one",
                presentation_id=card.id,
            )
        )
        assert ordinal_ok.mode == "read_only"
        assert ordinal_ok.project_id == env["beacon"].id
        assert ordinal_ok.project_name == "Beacon Audit"

        # Expire the card and retry -> clarify
        env["clock"][0] = env["clock"][0] + timedelta(seconds=45)
        ordinal_expired = WorkProposalPayload.model_validate_json(
            await tool.execute(
                user_intent="Check the second one",
                mode="read_only",
                card_reference="the second one",
                presentation_id=card.id,
            )
        )
        assert ordinal_expired.mode == "clarify"
        assert "presentation_expired" in ordinal_expired.warnings
