"""Tests for main-assistant-only lookup_project_work and suggest-only propose_work_action."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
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


_DISPATCH_FIELDS = {
    "step_id", "step_revision", "assignment_revision", "required_inputs", "expected_origin",
    "target_run_id", "target_turn_id", "predecessor_turn_id",
}


async def _dispatch_proposal(env: Any, mode: str, **overrides: Any) -> WorkProposalPayload:
    tool = ProposeWorkActionTool(
        work_store=env["store"], projection=env["projection"], home_session_key="websocket:home",
        config_provider=env["cfg"], source_reader=env["source_reader"],
        run_state_reader=env["run_state_reader"], approvals_reader=env["approvals_reader"],
        session_reader=env.get("session_reader"),
    )
    args: dict[str, Any] = dict(
        user_intent="Continue the draft", mode=mode, project_id=env["acme"].id,
        outcome_id=env["out_acme"].id, destination_assignment_id=env["asgn_draft"].id,
        instruction="Continue the draft", record_presentation=False,
    )
    args.update(overrides)
    with request_context(RequestContext(
        channel="websocket", chat_id="home", session_key="websocket:home",
        source_state=env["home_origin"],
    )):
        return WorkProposalPayload.model_validate_json(await tool.execute(**args))


@pytest.mark.parametrize("mode", ["reuse_idle", "steer_active", "queue_next_turn"])
async def test_dispatch_context_reads_store_and_session_and_round_trips(
    tmp_path: Path, mode: str,
) -> None:
    from kohaku.projects.checkout_overlap import WriterInventory
    from kohaku.projects.dispatcher import DispatchCapabilities, ProjectsDispatcher
    from kohaku.projects.model_routing import ResolvedModelChoice
    from tests.projects.test_dispatcher import Queue

    env: Any = await _seed_environment(tmp_path)
    key = env["draft_origin"].session_key
    if mode != "reuse_idle":
        env["run_state_reader"].states[key] = {
            "state": "running", "source_incarnation": "inc-draft",
            "run_id": "run-current", "turn_id": "turn-current", "can_steer": True,
        }
    # Corrections must use the latest project-wide subject revision, even when
    # the model cites old evidence or supplies fake dispatch fields directly.
    await env["store"].append_work_entry(
        project_id=env["acme"].id, kind="decision", subject="budget", revision=2,
        actor_kind="owner", actor_id="owner", payload=WorkEntryPayload(summary="New budget"),
    )
    await env["store"].update_outcome(
        env["out_acme"].id, expected_revision=1, next_action="Continue draft",
    )
    proposal = await _dispatch_proposal(
        env, mode, step_id="forged-step", step_revision=999, assignment_revision=999,
        required_inputs={"fake": 999}, expected_origin={"session_key": "websocket:fake"},
        target_run_id="forged-run", target_turn_id="forged-turn", predecessor_turn_id="forged-prev",
        evidence_ids=[env["dec_budget"].id],
    )
    assert proposal.mode == mode
    # The proposed action is its own step; a later proposal for the same
    # outcome gets a distinct claim key and is never blocked by this one.
    assert proposal.step_id == proposal.proposal_id
    assert proposal.step_revision == 1
    later = await _dispatch_proposal(env, mode, evidence_ids=[env["dec_budget"].id])
    assert later.step_id == later.proposal_id != proposal.step_id
    assert proposal.assignment_revision == env["asgn_draft"].revision
    assert proposal.required_inputs == {"budget": 2}
    assert proposal.expected_origin == env["draft_origin"]
    assert proposal.target_run_id == ("run-current" if mode == "steer_active" else None)
    assert proposal.target_turn_id == ("turn-current" if mode == "steer_active" else None)
    assert proposal.predecessor_turn_id == ("turn-current" if mode == "queue_next_turn" else None)
    assert proposal.model_choice is not None

    draft_path, research_path = tmp_path / "draft", tmp_path / "research"
    draft_path.mkdir()
    research_path.mkdir()
    binding = ResolvedModelChoice.model_validate(proposal.model_choice.model_dump())
    dispatcher = ProjectsDispatcher(
        env["store"], Queue(tmp_path / "queue"),
        capabilities=DispatchCapabilities(True, True, True),
        source_reader=env["source_reader"], config=env["cfg"], active_model=lambda *_: binding,
        writers=lambda: WriterInventory({
            env["asgn_draft"].id: draft_path, env["asgn_research"].id: research_path,
        }),
    )
    response = await dispatcher.confirm_dispatch(
        operation_id="op-proposal", project_id=proposal.project_id, outcome_id=proposal.outcome_id,
        assignment_id=proposal.destination_assignment_id, instruction=proposal.instruction,
        mode={"reuse_idle": "start", "steer_active": "steer", "queue_next_turn": "next_turn"}[mode],
        model_binding=binding, **proposal.model_dump(include=_DISPATCH_FIELDS),
    )
    assert response["status"] == {
        "reuse_idle": "authorized", "steer_active": "consumed", "queue_next_turn": "queued",
    }[mode]


async def test_next_turn_dispatch_context_uses_verified_settled_turn(tmp_path: Path) -> None:
    env: Any = await _seed_environment(tmp_path)
    key = env["draft_origin"].session_key
    meta = env["source_reader"].items[key]
    settled = _FakeSettledTurn(
        store_identity=meta.state.store_identity, session_key=key, incarnation="inc-draft",
        generation=0, turn_id="turn-settled", run_id="run-settled", source_revision=1,
        event_count=2, settled_at="2026-12-13T12:00:00Z",
    )
    env["source_reader"].items[key] = replace(meta, last_settled_turn=settled)
    proposal = await _dispatch_proposal(env, "queue_next_turn")
    assert proposal.predecessor_turn_id == "turn-settled"
    assert proposal.target_turn_id is None
    assert proposal.expected_origin == env["draft_origin"]


@pytest.mark.parametrize("problem", [
    "no_outcome", "no_predecessor", "wrong_settled_origin", "future_settled_revision",
    "stopped_predecessor", "execution_lease", "run_origin_mismatch", "missing_turn",
    "missing_run", "stopping", "steer_disabled", "recovery", "missing_source", "reader_error",
])
async def test_unresolved_dispatch_context_is_all_none_with_warning(
    tmp_path: Path, problem: str,
) -> None:
    env: Any = await _seed_environment(tmp_path)
    key = env["draft_origin"].session_key
    mode = "queue_next_turn"
    args: dict[str, Any] = {}
    meta = env["source_reader"].items[key]
    if problem == "no_outcome":
        args["outcome_id"] = None
    elif problem in {"wrong_settled_origin", "future_settled_revision", "stopped_predecessor"}:
        settled = _FakeSettledTurn(
            store_identity=meta.state.store_identity, session_key=key,
            incarnation="wrong" if problem == "wrong_settled_origin" else "inc-draft",
            generation=0, turn_id="turn-settled", run_id="run-settled",
            source_revision=99 if problem == "future_settled_revision" else 1,
            event_count=2, settled_at="2026-12-13T12:00:00Z",
            disposition="stopped" if problem == "stopped_predecessor" else "completed",
        )
        env["source_reader"].items[key] = replace(meta, last_settled_turn=settled)
    elif problem == "execution_lease":
        env["source_reader"].items[key] = replace(meta, has_execution_lease=True)
    elif problem == "recovery":
        env["source_reader"].items[key] = replace(meta, recovery_required=True)
    elif problem == "missing_source":
        del env["source_reader"].items[key]
    elif problem == "reader_error":
        def fail(_key: str) -> None:
            raise OSError("reader unavailable")
        env["run_state_reader"].snapshot = fail
    elif problem != "no_predecessor":
        mode = "steer_active" if problem == "steer_disabled" else mode
        env["run_state_reader"].states[key] = {
            "state": "stopping" if problem == "stopping" else "running",
            "source_incarnation": "wrong" if problem == "run_origin_mismatch" else "inc-draft",
            "turn_id": None if problem == "missing_turn" else "turn-current",
            "run_id": None if problem == "missing_run" else "run-current", "can_steer": False,
        }
    proposal = await _dispatch_proposal(env, mode, **args)
    assert all(value is None for value in proposal.model_dump(include=_DISPATCH_FIELDS).values())
    if proposal.mode != "clarify":
        assert any("Dispatch context could not be verified" in warning for warning in proposal.warnings)


@pytest.mark.parametrize("mode", ["read_only", "clarify", "start_fresh", "confirm_decision"])
async def test_non_dispatch_proposals_and_legacy_payloads_have_no_dispatch_fields(
    tmp_path: Path, mode: str,
) -> None:
    env: Any = await _seed_environment(tmp_path)
    args: dict[str, Any] = {}
    if mode == "confirm_decision":
        args = {"question_entry_id": env["question_entry"].id, "decision_value": "Net 30"}
    proposal = await _dispatch_proposal(env, mode, **args)
    assert all(value is None for value in proposal.model_dump(include=_DISPATCH_FIELDS).values())
    legacy = WorkProposalPayload.model_validate_json(proposal.model_dump_json(exclude=_DISPATCH_FIELDS))
    assert legacy == proposal


async def test_recovery_required_session_allows_owner_confirmed_reuse_idle_when_resolvable(
    tmp_path: Path,
) -> None:
    env: Any = await _seed_environment(tmp_path)
    key = env["draft_origin"].session_key
    meta = env["source_reader"].items[key]
    env["source_reader"].items[key] = replace(meta, recovery_required=True)
    # Seed a resolvable interrupted tool call snapshot (no unresolved filesystem effects).
    env["session_reader"] = SimpleNamespace(
        read_session_snapshot=lambda _k: SimpleNamespace(
            messages=[
                {"role": "user", "content": "render keyframe", "_event_id": "ev-u1"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call-comfy-1",
                            "type": "function",
                            "function": {"name": "mcp_comfy_generate_image", "arguments": "{}"},
                        }
                    ],
                    "_event_id": "ev-a1",
                    "_execution_ids": ["exec-comfy-1"],
                },
            ],
            metadata={"execution_recovery_required": True, "workspace_scope": meta.workspace_scope},
            last_consolidated=0,
        )
    )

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
        lookup_raw = await tool.execute(project_id=env["acme"].id)
    lookup_data = json.loads(lookup_raw)
    draft_row = next(
        row
        for row in lookup_data["matches"][0]["assignments"]
        if row["session_key"] == key
    )
    assert draft_row["live_state"] == "unknown"
    assert draft_row["is_running"] is False
    assert draft_row["recovery_required"] is True
    assert "STOPPED" in draft_row["status_note"]
    assert "reuse_idle" in draft_row["status_note"]

    # Owner-confirmed reuse_idle succeeds with full dispatch_context and an explicit warning.
    proposal = await _dispatch_proposal(env, "reuse_idle")
    assert proposal.mode == "reuse_idle"
    assert proposal.step_id is not None
    assert proposal.expected_origin == env["draft_origin"]
    assert any("interrupted during a tool call" in w for w in proposal.warnings)

    # Unresolvable filesystem effects still fail closed to clarify.
    env["session_reader"] = SimpleNamespace(
        read_session_snapshot=lambda _k: SimpleNamespace(
            messages=[
                {"role": "user", "content": "write file", "_event_id": "ev-u1"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call-w1",
                            "type": "function",
                            "function": {"name": "write_file", "arguments": "{}"},
                        }
                    ],
                    "_event_id": "ev-a1",
                    "_execution_ids": ["exec-w1"],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call-w1",
                    "name": "write_file",
                    "content": "interrupted",
                    "_event_id": "ev-t1",
                    "_execution_id": "exec-w1",
                    "_dispatched": True,
                    "_outcome_status": "error",
                },
            ],
            metadata={"execution_recovery_required": True, "workspace_scope": meta.workspace_scope},
            last_consolidated=0,
        )
    )
    blocked = await _dispatch_proposal(env, "reuse_idle")
    assert blocked.mode == "clarify"
    assert "session_recovery_required" in blocked.warnings


async def test_reuse_idle_allows_settled_turn_ending_in_tool_result(
    tmp_path: Path,
) -> None:
    env: Any = await _seed_environment(tmp_path)
    key = env["draft_origin"].session_key
    meta = env["source_reader"].items[key]
    env["session_reader"] = SimpleNamespace(
        read_session_snapshot=lambda _k: SimpleNamespace(
            messages=[
                {"role": "user", "content": "render keyframe", "_event_id": "ev-u1"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call-comfy-1",
                            "type": "function",
                            "function": {"name": "mcp_comfy_generate_image", "arguments": "{}"},
                        }
                    ],
                    "_event_id": "ev-a1",
                    "_execution_ids": ["exec-comfy-1"],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call-comfy-1",
                    "name": "mcp_comfy_generate_image",
                    "content": "[Interrupted before the tool returned.]",
                    "_event_id": "ev-t1",
                    "_execution_id": "exec-comfy-1",
                    "_outcome_status": "interrupted",
                    "_dispatched": False,
                },
            ],
            metadata={"workspace_scope": meta.workspace_scope},
            last_consolidated=0,
        )
    )
    proposal = await _dispatch_proposal(env, "reuse_idle")
    assert proposal.mode == "reuse_idle"
    assert proposal.step_id is not None
    assert proposal.expected_origin == env["draft_origin"]


async def test_propose_work_action_dismisses_pending_proposal(tmp_path: Path) -> None:
    from kohaku.agent.tools.base import ToolResult
    from kohaku.projects.lifecycle import LaunchHeldError

    env: Any = await _seed_environment(tmp_path)
    calls: list[tuple[str, str, str]] = []

    async def fake_decide(pid: str, key: str, decision: str) -> dict[str, Any]:
        calls.append((pid, key, decision))
        if key == "prop_locked":
            raise LaunchHeldError("The proposal changed")
        return {"project_id": pid, "proposal_id": key, "state": "dismissed"}

    tool = ProposeWorkActionTool(
        work_store=env["store"],
        projection=env["projection"],
        home_session_key="websocket:home",
        config_provider=env["cfg"],
    )
    tool.creation = SimpleNamespace(decide=fake_decide)  # type: ignore[assignment]
    home_ctx = RequestContext(
        channel="websocket",
        chat_id="home",
        session_key="websocket:home",
        source_state=env["home_origin"],
    )

    with request_context(home_ctx):
        missing = await tool.execute(user_intent="cancel old proposal", mode="dismiss")
        assert isinstance(missing, ToolResult)
        assert missing.is_error

        dismissed_raw = await tool.execute(
            user_intent="cancel old proposal",
            mode="dismiss",
            project_id=env["acme"].id,
            proposal_id="prop_old",
        )
        assert json.loads(dismissed_raw) == {
            "project_id": env["acme"].id,
            "proposal_id": "prop_old",
            "state": "dismissed",
        }

        await env["store"].run_write(
            lambda c: c.execute(
                """INSERT INTO work_proposals(id,project_id,source,payload,state,expires_at,reason)
                   VALUES(?,?,?,?,'pending',unixepoch()+900,NULL)""",
                ("prop_lookup", env["acme"].id, env["home_origin"].model_dump_json(), "{}"),
            ).rowcount
        )
        inferred_raw = await tool.execute(
            user_intent="cancel superseded proposal",
            mode="dismiss",
            proposal_id="prop_lookup",
        )
        assert json.loads(inferred_raw) == {
            "project_id": env["acme"].id,
            "proposal_id": "prop_lookup",
            "state": "dismissed",
        }

        locked = await tool.execute(
            user_intent="cancel already-sent proposal",
            mode="dismiss",
            project_id=env["acme"].id,
            proposal_id="prop_locked",
        )
        assert isinstance(locked, ToolResult)
        assert locked.is_error
        assert "The proposal changed" in locked

    assert calls == [
        (env["acme"].id, "prop_old", "dismiss"),
        (env["acme"].id, "prop_lookup", "dismiss"),
        (env["acme"].id, "prop_locked", "dismiss"),
    ]
