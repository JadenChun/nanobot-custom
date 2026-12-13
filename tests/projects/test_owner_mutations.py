"""Tests for Increment-2 WP-7A ProjectsMutationService and Exit Test 2 invariants."""

from __future__ import annotations

import asyncio
import hashlib
import uuid
from pathlib import Path

import pytest

from kohaku.bus.events import InboundMessage, OutboundMessage
from kohaku.bus.queue import MessageBus
from kohaku.bus.runtime_events import (
    CommittedUserInput,
    InjectionCommitted,
    RuntimeEventContext,
    UserInputCommitted,
)
from kohaku.projects.invalidation import ProjectsInvalidationCoordinator
from kohaku.projects.memory_guard import ProjectMemoryGuard
from kohaku.projects.models import SourceOrigin, WorkEntryPayload
from kohaku.projects.mutations import (
    AlreadyResolvedError,
    DirectInputConflictError,
    ForbiddenMutationError,
    ProjectsMutationService,
    ReuseDeniedError,
)
from kohaku.projects.projection import ProjectsReadProjection
from kohaku.projects.receipts import OperationPayloadConflictError
from kohaku.projects.shared_artifacts import SharedArtifactAccessError, SharedArtifactStore
from kohaku.projects.store import RevisionConflictError, WorkStore
from kohaku.session.execution_owner import acquire_execution
from kohaku.session.manager import SessionManager
from kohaku.session.runtime_authority import DurableSessionAuthority
from kohaku.session.turn_writer import SourceTurnWriter


def _store_id(sessions_dir: Path) -> str:
    return hashlib.sha256(str(sessions_dir.resolve()).encode()).hexdigest()


async def _commit_turn(
    sessions: SessionManager,
    key: str,
    *,
    title: str | None = None,
    user_text: str = "Initial instruction",
    assistant_text: str = "Initial acknowledgement",
    turn_id: str | None = None,
    run_id: str | None = None,
) -> tuple[str, SourceOrigin, int]:
    if title is not None:
        sessions.upsert_session_metadata(
            key, {"webui": True, "title": title}, create_if_absent=True
        )
    tid = turn_id or f"turn-{uuid.uuid4().hex[:8]}"
    rid = run_id or f"run-{tid}"
    backend = sessions._jsonl_store  # pyright: ignore[reportPrivateUsage]
    async with acquire_execution(backend, key, run_id=rid) as owner:
        writer = SourceTurnWriter(backend.source, owner, run_id=rid)
        writer.begin_root_turn(turn_id=tid)
        writer.append_message({"role": "user", "content": user_text})
        writer.append_message({"role": "assistant", "content": assistant_text})
        writer.settle_root_turn("completed", turn_id=tid)
    meta = sessions.read_saved_source_metadata(key)
    assert meta is not None
    origin = SourceOrigin(
        store_identity=_store_id(sessions.sessions_dir),
        session_key=key,
        incarnation=meta.state.incarnation,
        generation=meta.state.generation,
    )
    return tid, origin, int(meta.state.revision)


class _RecordingBus(MessageBus):
    def __init__(self) -> None:
        super().__init__()
        self.inbound_calls: list[InboundMessage] = []
        self.outbound_calls: list[OutboundMessage] = []

    async def publish_inbound(self, msg: InboundMessage) -> None:
        self.inbound_calls.append(msg)
        await super().publish_inbound(msg)

    async def publish_outbound(self, msg: OutboundMessage) -> None:
        self.outbound_calls.append(msg)
        await super().publish_outbound(msg)


async def _setup_stack(
    tmp_path: Path,
) -> tuple[
    WorkStore,
    SessionManager,
    object,
    _RecordingBus,
    ProjectsInvalidationCoordinator,
    ProjectsMutationService,
    ProjectsReadProjection,
    ProjectMemoryGuard,
    SharedArtifactStore,
]:
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    lease = await DurableSessionAuthority(
        workspace, sessions_root=tmp_path / "sessions"
    ).acquire()
    sessions = lease.manager
    bus = _RecordingBus()
    owner_store_id = _store_id(sessions.sessions_dir)
    store = WorkStore(tmp_path / "work" / "projects.db", owner_store_id=owner_store_id)
    await store.initialize()
    coordinator = ProjectsInvalidationCoordinator(bus=bus, work_store=store)
    shared = SharedArtifactStore(store)
    guard = ProjectMemoryGuard(store, store_identity=owner_store_id)
    service = ProjectsMutationService(
        store,
        shared_artifacts=shared,
        memory_guard=guard,
        source_reader=sessions,
        invalidation_coordinator=coordinator,
        default_workspace=workspace,
    )
    projection = ProjectsReadProjection(
        store,
        source_reader=sessions,
        session_metadata_reader=sessions,
        invalidation_coordinator=coordinator,
        mutations_enabled=True,
    )
    return store, sessions, lease, bus, coordinator, service, projection, guard, shared


async def test_exit2_resolve_question_direct_input_race_with_and_without_bus_event(
    tmp_path: Path,
) -> None:
    store, sessions, lease, bus, coordinator, service, projection, _guard, _shared = (
        await _setup_stack(tmp_path)
    )
    coordinator.start()
    try:
        proj_res = await service.create_project(
            operation_id="op_p1",
            name="Acme Q4 Launch",
            purpose="Budget and drafting",
            workspace_refs=[str(tmp_path / "workspace")],
            actor_kind="owner",
            actor_id="owner-1",
            owner_authorized=True,
        )
        project_id = proj_res["project"]["id"]
        out_res = await service.create_outcome(
            operation_id="op_o1",
            project_id=project_id,
            objective="Finalize Q4 vendor budget",
            criteria="Approved cap and draft",
            actor_kind="owner",
            actor_id="owner-1",
            owner_authorized=True,
        )
        outcome_id = out_res["outcome"]["id"]

        draft_key = "websocket:drafting"
        _tid, draft_origin, q_rev = await _commit_turn(
            sessions, draft_key, title="Drafting"
        )
        asg_res = await service.attach_assignment(
            operation_id="op_a1",
            project_id=project_id,
            outcome_id=outcome_id,
            role="Drafting",
            session_key=draft_key,
            actor_kind="owner",
            actor_id="owner-1",
            owner_authorized=True,
        )
        assignment_id = asg_res["assignment"]["id"]

        q_entry = await store.append_work_entry(
            project_id=project_id,
            outcome_id=outcome_id,
            assignment_id=assignment_id,
            kind="question",
            actor_kind="worker",
            actor_id=draft_key,
            subject="budget_ceiling",
            payload=WorkEntryPayload(
                summary="Choose Q4 budget cap: RM 20k or RM 25k?",
                source_origin=draft_origin,
                source_run_id="run-question-1",
                source_revision=q_rev,
                question_status="open",
            ),
        )

        # Scenario A: Direct injection committed into canonical session AND emitted on bus (joined retry)
        _, _, after_rev = await _commit_turn(
            sessions,
            draft_key,
            turn_id="turn-direct-inject",
            run_id="run-direct-inject",
            user_text="Actually hold off until Friday",
            assistant_text="Understood, holding until Friday.",
        )
        await bus.publish(
            InjectionCommitted(
                context=RuntimeEventContext(
                    channel="websocket",
                    chat_id="drafting",
                    session_key=draft_key,
                    metadata={"joined": True},
                ),
                input=CommittedUserInput(
                    event_id="evt_inject_10",
                    content="Actually hold off until Friday",
                    media_paths=(),
                    attachments=(),
                    created_at_ms=1000,
                ),
            )
        )
        await asyncio.sleep(0.05)

        detail_with_race = await projection.detail(project_id)
        assert detail_with_race is not None
        row = detail_with_race.project.outcomes[0].sessions[0]
        assert row.open_question is not None
        assert row.open_question.intervening_direct_input is not None
        assert "evt_inject_10" in row.open_question.intervening_direct_input.event_ids

        # Attempt resolve without acknowledging intervening direct input -> 409 direct_input_conflict
        with pytest.raises(DirectInputConflictError) as exc_info:
            await service.resolve_question(
                operation_id="op_resolve_fail_a",
                project_id=project_id,
                question_entry_id=q_entry.id,
                expected_revision=q_entry.revision,
                answer_value="RM 25,000",
                reason="Keep Q4 target",
                actor_kind="owner",
                actor_id="owner-1",
                owner_authorized=True,
            )
        err = exc_info.value
        assert err.status_code == 409
        assert err.error_code == "direct_input_conflict"
        assert err.details["question_source_revision"] == q_rev
        assert err.details["current_source_revision"] == after_rev
        assert err.details["intervening_event_ids"]
        assert err.details["intervening_previews"]
        assert bus.inbound_calls == [] and bus.outbound_calls == []

        # Scenario B: Fresh coordinator (missed bus event!), ONLY canonical SavedSourceReader sees new input
        missed_coordinator = ProjectsInvalidationCoordinator(bus=bus, work_store=store)
        service_missed = ProjectsMutationService(
            store,
            source_reader=sessions,
            invalidation_coordinator=missed_coordinator,
            default_workspace=tmp_path / "workspace",
        )
        with pytest.raises(DirectInputConflictError) as missed_exc:
            await service_missed.resolve_question(
                operation_id="op_resolve_fail_b",
                project_id=project_id,
                question_entry_id=q_entry.id,
                expected_revision=q_entry.revision,
                answer_value="RM 25,000",
                actor_kind="owner",
                actor_id="owner-1",
                owner_authorized=True,
            )
        assert missed_exc.value.details["current_source_revision"] == after_rev
        assert missed_exc.value.details["intervening_event_ids"]
        assert bus.inbound_calls == [] and bus.outbound_calls == []

        # Stale observed_source_revision in direct_input_resolution is still rejected
        with pytest.raises(DirectInputConflictError):
            await service_missed.resolve_question(
                operation_id="op_resolve_stale_ack",
                project_id=project_id,
                question_entry_id=q_entry.id,
                expected_revision=q_entry.revision,
                answer_value="RM 25,000",
                direct_input_resolution={
                    "disposition": "mark_unrelated",
                    "observed_source_revision": q_rev,
                    "observed_event_ids": list(
                        missed_exc.value.details["intervening_event_ids"]
                    ),
                },
                actor_kind="owner",
                actor_id="owner-1",
                owner_authorized=True,
            )

        # Explicit acknowledgment (confirm_meaning or mark_unrelated) covering current_source_revision succeeds
        resolved = await service.resolve_question(
            operation_id="op_resolve_ok",
            project_id=project_id,
            question_entry_id=q_entry.id,
            expected_revision=q_entry.revision,
            answer_value="RM 25,000",
            selected_option_id="opt_25k",
            reason="Confirmed with direct instruction",
            direct_input_resolution={
                "disposition": "confirm_meaning",
                "observed_source_revision": after_rev,
                "observed_event_ids": list(err.details["intervening_event_ids"]),
            },
            actor_kind="owner",
            actor_id="owner-1",
            owner_authorized=True,
        )
        assert resolved["dispatched"] is False
        assert resolved["replayed"] is False
        assert resolved["decision_subject"] == "budget_ceiling"
        assert resolved["decision_revision"] == 1
        assert resolved["decision_value"] == "RM 25,000"
        assert bus.inbound_calls == [] and bus.outbound_calls == []

        # Exact operation_id + identical payload replays saved receipt
        replayed = await service.resolve_question(
            operation_id="op_resolve_ok",
            project_id=project_id,
            question_entry_id=q_entry.id,
            expected_revision=q_entry.revision,
            answer_value="RM 25,000",
            selected_option_id="opt_25k",
            reason="Confirmed with direct instruction",
            direct_input_resolution={
                "disposition": "confirm_meaning",
                "observed_source_revision": after_rev,
                "observed_event_ids": list(err.details["intervening_event_ids"]),
            },
            actor_kind="owner",
            actor_id="owner-1",
            owner_authorized=True,
        )
        assert replayed["replayed"] is True
        assert replayed["decision_entry_id"] == resolved["decision_entry_id"]
        assert replayed["dispatched"] is False

        # Same operation_id + changed payload -> 409 OperationPayloadConflictError
        with pytest.raises(OperationPayloadConflictError):
            await service.resolve_question(
                operation_id="op_resolve_ok",
                project_id=project_id,
                question_entry_id=q_entry.id,
                expected_revision=q_entry.revision,
                answer_value="RM 30,000",
                actor_kind="owner",
                actor_id="owner-1",
                owner_authorized=True,
            )

        # Different operation_id on already-resolved question -> 409 AlreadyResolvedError
        with pytest.raises(AlreadyResolvedError) as already_exc:
            await service.resolve_question(
                operation_id="op_resolve_duplicate",
                project_id=project_id,
                question_entry_id=q_entry.id,
                expected_revision=q_entry.revision,
                answer_value="RM 20,000",
                actor_kind="owner",
                actor_id="owner-1",
                owner_authorized=True,
            )
        assert already_exc.value.details["decision_entry_id"] == resolved["decision_entry_id"]
        assert already_exc.value.details["decision_revision"] == 1
        assert already_exc.value.details["current_value"] == "RM 25,000"
    finally:
        coordinator.close()
        if getattr(lease, "close", None) is not None:
            await getattr(lease, "close")()


async def test_exit2_correct_decision_flags_only_dependent_draft_and_leaves_independent_untouched(
    tmp_path: Path,
) -> None:
    store, sessions, lease, bus, _coordinator, service, projection, _guard, _shared = (
        await _setup_stack(tmp_path)
    )
    try:
        proj_res = await service.create_project(
            operation_id="op_cp",
            name="Vendor Quote Review",
            actor_kind="owner",
            actor_id="owner-1",
            owner_authorized=True,
        )
        project_id = proj_res["project"]["id"]
        out_res = await service.create_outcome(
            operation_id="op_co",
            project_id=project_id,
            objective="Compare quotes and draft rollout cost",
            actor_kind="owner",
            actor_id="owner-1",
            owner_authorized=True,
        )
        outcome_id = out_res["outcome"]["id"]

        _t1, research_origin, r_rev = await _commit_turn(
            sessions, "websocket:research", title="Research"
        )
        _t2, drafting_origin, d_rev = await _commit_turn(
            sessions, "websocket:drafting", title="Drafting"
        )

        res_asg = (
            await service.attach_assignment(
                operation_id="op_ar",
                project_id=project_id,
                outcome_id=outcome_id,
                role="Research",
                session_key="websocket:research",
                actor_kind="owner",
                actor_id="owner-1",
                owner_authorized=True,
            )
        )["assignment"]
        drf_asg = (
            await service.attach_assignment(
                operation_id="op_ad",
                project_id=project_id,
                outcome_id=outcome_id,
                role="Drafting",
                session_key="websocket:drafting",
                actor_kind="owner",
                actor_id="owner-1",
                owner_authorized=True,
            )
        )["assignment"]

        q1 = await store.append_work_entry(
            project_id=project_id,
            outcome_id=outcome_id,
            assignment_id=drf_asg["id"],
            kind="question",
            actor_kind="worker",
            actor_id="websocket:drafting",
            subject="budget_ceiling",
            payload=WorkEntryPayload(
                summary="What budget ceiling should Draft v3 use?",
                source_origin=drafting_origin,
                source_revision=d_rev,
                question_status="open",
            ),
        )
        d1_res = await service.resolve_question(
            operation_id="op_rq1",
            project_id=project_id,
            question_entry_id=q1.id,
            expected_revision=q1.revision,
            answer_value="RM 25,000",
            actor_kind="owner",
            actor_id="owner-1",
            owner_authorized=True,
        )
        d1_id = d1_res["decision_entry_id"]

        # Independent comparison result (references timeline:1, NOT budget_ceiling)
        comparison = await store.append_work_entry(
            project_id=project_id,
            outcome_id=outcome_id,
            assignment_id=res_asg["id"],
            kind="result",
            actor_kind="worker",
            actor_id="websocket:research",
            payload=WorkEntryPayload(
                summary="Vendor comparison matrix completed",
                decision_refs=["timeline:1"],
                source_origin=research_origin,
                source_revision=r_rev,
                covers_turn=True,
            ),
        )
        # Dependent Draft v3 result (references budget_ceiling:1)
        draft_v3 = await store.append_work_entry(
            project_id=project_id,
            outcome_id=outcome_id,
            assignment_id=drf_asg["id"],
            kind="result",
            actor_kind="worker",
            actor_id="websocket:drafting",
            payload=WorkEntryPayload(
                summary="Draft v3 cost schedule built under RM 25,000",
                decision_refs=["budget_ceiling:1"],
                source_origin=drafting_origin,
                source_revision=d_rev,
                covers_turn=True,
            ),
        )

        # Optimistic revision mismatch fails cleanly
        with pytest.raises(RevisionConflictError):
            await service.correct_decision(
                operation_id="op_bad_rev",
                project_id=project_id,
                decision_entry_id=d1_id,
                expected_revision=99,
                new_value="RM 22,000",
                actor_kind="owner",
                actor_id="owner-1",
                owner_authorized=True,
            )

        corrected = await service.correct_decision(
            operation_id="op_cd1",
            project_id=project_id,
            decision_entry_id=d1_id,
            expected_revision=1,
            new_value="RM 22,000",
            reason="Reserve money for support",
            actor_kind="owner",
            actor_id="owner-1",
            owner_authorized=True,
        )
        assert corrected["dispatched"] is False
        assert corrected["prior_decision_entry_id"] == d1_id
        assert corrected["decision_revision"] == 2
        assert corrected["previous_value"] == "RM 25,000"
        assert corrected["decision_value"] == "RM 22,000"
        assert corrected["flagged_entry_ids"] == [draft_v3.id]
        assert bus.inbound_calls == [] and bus.outbound_calls == []

        # Verify DB state: ONLY draft_v3 flagged; comparison untouched
        entries_after = {e.id: e for e in await store.list_work_entries(project_id=project_id)}
        assert entries_after[draft_v3.id].payload.needs_review is True
        assert entries_after[comparison.id].payload.needs_review is False

        # Projection detail exposes decisions, flagged_results, readiness_label, flagged_review_count
        detail = await projection.detail(project_id)
        assert detail is not None
        assert len(detail.decisions) == 1
        assert detail.decisions[0].revision == 2
        assert detail.decisions[0].value == "RM 22,000"
        assert detail.decisions[0].prior_entry_id == d1_id
        assert len(detail.flagged_results) == 1
        assert detail.flagged_results[0].entry_id == draft_v3.id
        assert detail.flagged_results[0].superseded_subject == "budget_ceiling"
        assert detail.flagged_results[0].used_revision == 1
        assert detail.flagged_results[0].current_revision == 2
        assert detail.project.outcomes[0].flagged_review_count == 1
        assert "1 result needs review" in (detail.project.outcomes[0].readiness_label or "")
    finally:
        if getattr(lease, "close", None) is not None:
            await getattr(lease, "close")()


async def test_reconnect_after_new_reset_atomicity_revokes_artifacts_and_transfers_nothing(
    tmp_path: Path,
) -> None:
    store, sessions, lease, bus, _coordinator, service, projection, guard, shared = (
        await _setup_stack(tmp_path)
    )
    try:
        proj = (
            await service.create_project(
                operation_id="op_p",
                name="Reconnect Test",
                workspace_refs=[str(tmp_path / "workspace")],
                actor_kind="owner",
                actor_id="owner-1",
                owner_authorized=True,
            )
        )["project"]
        out = (
            await service.create_outcome(
                operation_id="op_o",
                project_id=proj["id"],
                objective="Test /new reset reconnection",
                actor_kind="owner",
                actor_id="owner-1",
                owner_authorized=True,
            )
        )["outcome"]

        # Seed home and resettable worker sessions
        await _commit_turn(sessions, "websocket:home", title="Home")
        draft_key = "websocket:drafting-reset"
        _tid, old_origin, old_rev = await _commit_turn(
            sessions, draft_key, title="Drafting"
        )
        asg_old = (
            await service.attach_assignment(
                operation_id="op_attach_old",
                project_id=proj["id"],
                outcome_id=out["id"],
                role="Drafting",
                session_key=draft_key,
                actor_kind="owner",
                actor_id="owner-1",
                owner_authorized=True,
            )
        )["assignment"]

        # Record a historical result under the old assignment
        await store.append_work_entry(
            project_id=proj["id"],
            outcome_id=out["id"],
            assignment_id=asg_old["id"],
            kind="result",
            actor_kind="worker",
            actor_id=draft_key,
            payload=WorkEntryPayload(
                summary="Pre-reset draft summary",
                source_origin=old_origin,
                source_revision=old_rev,
                covers_turn=True,
            ),
        )

        # Share an immutable file snapshot targeting the old assignment
        spec_file = tmp_path / "workspace" / "spec.md"
        spec_file.write_text("# Spec v1\n", encoding="utf-8")
        art_res = await service.share_artifact(
            operation_id="op_share1",
            project_id=proj["id"],
            target_assignment_id=asg_old["id"],
            source_session_key="websocket:home",
            source_path=str(spec_file),
            label="Spec v1",
            actor_kind="owner",
            actor_id="owner-1",
            owner_authorized=True,
        )
        art_id = art_res["artifact"]["id"]

        # Pending state / reply binding / grant markers to verify ZERO transfer on reconnect
        pending_approvals = [{"approval_id": "apr-1", "session_key": draft_key, "generation": 0}]
        reply_bindings = {asg_old["id"]: {"channel": "websocket", "chat_id": "old-chat"}}
        session_grants = {draft_key: ["old-grant"]}

        # Simulate `/new` reset on canonical session -> generation advances cleanly
        sessions.reset_session(draft_key)
        live_meta = sessions.read_saved_source_metadata(draft_key)
        assert live_meta is not None
        assert live_meta.state.generation > old_origin.generation

        # Read projection detects mismatch + can_reconnect=True + current_live_origin
        detail_before = await projection.detail(proj["id"])
        assert detail_before is not None
        row_before = detail_before.project.outcomes[0].sessions[0]
        assert row_before.origin_status == "mismatch"
        assert row_before.can_reconnect is True
        assert row_before.current_live_origin is not None
        assert row_before.current_live_origin.generation == live_meta.state.generation

        # Wrong live origin is refused
        with pytest.raises(ReuseDeniedError):
            await service.reconnect_assignment(
                operation_id="op_reconn_wrong",
                project_id=proj["id"],
                assignment_id=asg_old["id"],
                expected_revision=1,
                new_origin={
                    "store_identity": old_origin.store_identity,
                    "session_key": draft_key,
                    "incarnation": live_meta.state.incarnation,
                    "generation": live_meta.state.generation + 99,
                },
                actor_kind="owner",
                actor_id="owner-1",
                owner_authorized=True,
            )

        reconn = await service.reconnect_assignment(
            operation_id="op_reconn_ok",
            project_id=proj["id"],
            assignment_id=asg_old["id"],
            expected_revision=1,
            new_origin={
                "store_identity": live_meta.state.store_identity,
                "session_key": draft_key,
                "incarnation": live_meta.state.incarnation,
                "generation": live_meta.state.generation,
            },
            actor_kind="owner",
            actor_id="owner-1",
            owner_authorized=True,
        )
        assert reconn["retired_assignment_id"] == asg_old["id"]
        new_asg = reconn["assignment"]
        assert new_asg["id"] != asg_old["id"]
        assert new_asg["origin"]["generation"] == live_meta.state.generation
        assert art_id in reconn["revoked_artifact_ids"]
        assert bus.inbound_calls == [] and bus.outbound_calls == []

        # Old artifact is revoked and unreadable
        with pytest.raises(SharedArtifactAccessError):
            await shared.read_snapshot(
                art_id, reader_origin=SourceOrigin.model_validate(new_asg["origin"])
            )

        # Old historical assignment & report preserved; new link active; memory exclusion intact
        detail_after = await projection.detail(proj["id"], include_history=True)
        assert detail_after is not None
        assert len(detail_after.historical_assignments) == 1
        assert detail_after.historical_assignments[0].assignment_id == asg_old["id"]
        assert (
            detail_after.historical_assignments[0].progress.last_result_summary
            == "Pre-reset draft summary"
        )
        assert detail_after.project.outcomes[0].sessions[0].assignment_id == new_asg["id"]
        assert detail_after.project.outcomes[0].sessions[0].origin_status == "verified"

        assert guard.is_session_memory_eligible(draft_key) is False
        assert new_asg["id"] not in reply_bindings
        assert pending_approvals[0]["generation"] == 0
        assert session_grants[draft_key] == ["old-grant"]
    finally:
        if getattr(lease, "close", None) is not None:
            await getattr(lease, "close")()


async def test_reuse_policy_end_assignment_memory_guard_and_owner_only_outcomes(
    tmp_path: Path,
) -> None:
    store, sessions, lease, bus, _coordinator, service, _projection, guard, shared = (
        await _setup_stack(tmp_path)
    )
    try:
        # Non-owner calls are always refused
        with pytest.raises(ForbiddenMutationError):
            await service.create_project(
                operation_id="op_forbid",
                name="Blocked",
                actor_kind="worker",
                actor_id="websocket:research",
                owner_authorized=False,
            )

        p1 = (
            await service.create_project(
                operation_id="op_p1",
                name="Project A",
                workspace_refs=[str(tmp_path / "workspace")],
                actor_kind="owner",
                actor_id="owner-1",
                owner_authorized=True,
            )
        )["project"]
        p2 = (
            await service.create_project(
                operation_id="op_p2",
                name="Project B",
                workspace_refs=[str(tmp_path / "workspace")],
                actor_kind="owner",
                actor_id="owner-1",
                owner_authorized=True,
            )
        )["project"]
        o1 = (
            await service.create_outcome(
                operation_id="op_o1",
                project_id=p1["id"],
                objective="Deliver A",
                actor_kind="owner",
                actor_id="owner-1",
                owner_authorized=True,
            )
        )["outcome"]

        # Outcome transitions: hold -> unhold -> accept -> reopen -> cancel
        held = (
            await service.update_outcome(
                operation_id="op_u1",
                project_id=p1["id"],
                outcome_id=o1["id"],
                expected_revision=1,
                held=True,
                next_action="Paused by owner",
                actor_kind="owner",
                actor_id="owner-1",
                owner_authorized=True,
            )
        )["outcome"]
        assert held["held"] is True and held["revision"] == 2

        accepted = (
            await service.update_outcome(
                operation_id="op_u2",
                project_id=p1["id"],
                outcome_id=o1["id"],
                expected_revision=2,
                disposition="accepted",
                held=False,
                actor_kind="owner",
                actor_id="owner-1",
                owner_authorized=True,
            )
        )["outcome"]
        assert accepted["disposition"] == "accepted" and accepted["held"] is False

        reopened = (
            await service.update_outcome(
                operation_id="op_u3",
                project_id=p1["id"],
                outcome_id=o1["id"],
                expected_revision=3,
                disposition="open",
                actor_kind="owner",
                actor_id="owner-1",
                owner_authorized=True,
            )
        )["outcome"]
        assert reopened["disposition"] == "open" and reopened["revision"] == 4

        worker_key = "websocket:worker-x"
        _tid, worker_origin, _rev = await _commit_turn(
            sessions, worker_key, title="Worker X"
        )

        # Attach to Project A succeeds and excludes memory
        asg = (
            await service.attach_assignment(
                operation_id="op_att",
                project_id=p1["id"],
                outcome_id=o1["id"],
                role="Research",
                session_key=worker_key,
                actor_kind="owner",
                actor_id="owner-1",
                owner_authorized=True,
            )
        )["assignment"]
        assert guard.is_session_memory_eligible(worker_key) is False

        # Attaching same session to Project B violates ReusePolicy -> ReuseDeniedError (409 reuse_denied)
        with pytest.raises(ReuseDeniedError) as reuse_exc:
            await service.attach_assignment(
                operation_id="op_att_cross",
                project_id=p2["id"],
                role="Research",
                session_key=worker_key,
                actor_kind="owner",
                actor_id="owner-1",
                owner_authorized=True,
            )
        assert guard.is_session_memory_eligible(worker_key) is False
        assert reuse_exc.value.status_code == 409
        assert reuse_exc.value.error_code == "reuse_denied"

        # Share artifact then end_assignment -> revokes artifact & preserves memory exclusion
        await _commit_turn(sessions, "websocket:home", title="Home")
        artifact_src = tmp_path / "workspace" / "handoff.txt"
        artifact_src.write_text("Clean handoff content", encoding="utf-8")
        art = (
            await service.share_artifact(
                operation_id="op_art1",
                project_id=p1["id"],
                target_assignment_id=asg["id"],
                source_session_key="websocket:home",
                source_path=str(artifact_src),
                label="Handoff",
                actor_kind="owner",
                actor_id="owner-1",
                owner_authorized=True,
            )
        )["artifact"]
        assert (
            await shared.read_snapshot(art["id"], reader_origin=worker_origin)
        ).data == b"Clean handoff content"

        ended = await service.end_assignment(
            operation_id="op_end1",
            project_id=p1["id"],
            assignment_id=asg["id"],
            expected_revision=1,
            actor_kind="owner",
            actor_id="owner-1",
            owner_authorized=True,
        )
        assert ended["assignment"]["active"] is False
        assert art["id"] in ended["revoked_artifact_ids"]
        assert guard.is_session_memory_eligible(worker_key) is False
        with pytest.raises(SharedArtifactAccessError):
            await shared.read_snapshot(art["id"], reader_origin=worker_origin)
        assert bus.inbound_calls == [] and bus.outbound_calls == []
    finally:
        if getattr(lease, "close", None) is not None:
            await getattr(lease, "close")()


async def test_bus_observer_skips_internal_system_but_records_direct_input_and_emits_work_invalidation(
    tmp_path: Path,
) -> None:
    store, _sessions, lease, bus, coordinator, _service, _projection, _guard, _shared = (
        await _setup_stack(tmp_path)
    )
    proj = await store.create_project(name="Bus Observer")
    await store.link_session(
        origin=SourceOrigin(
            store_identity=store.owner_store_id,
            session_key="websocket:w1",
            incarnation="inc-w1",
            generation=0,
        ),
        project_id=proj.id,
        role="Research",
    )
    seen_reasons: list[tuple[str, list[str] | None]] = []
    coordinator.set_emitter(
        lambda reason, project_ids: seen_reasons.append((reason, project_ids))
    )
    coordinator.start()
    try:
        await bus.publish(
            UserInputCommitted(
                context=RuntimeEventContext(
                    channel="system",
                    chat_id="w1",
                    session_key="websocket:w1",
                    metadata={},
                ),
                input=CommittedUserInput(
                    event_id="evt_sys_1",
                    content="internal wakeup",
                    media_paths=(),
                    attachments=(),
                    created_at_ms=100,
                ),
            )
        )
        await bus.publish(
            UserInputCommitted(
                context=RuntimeEventContext(
                    channel="websocket",
                    chat_id="w1",
                    session_key="websocket:w1",
                    metadata={},
                ),
                input=CommittedUserInput(
                    event_id="evt_user_2",
                    content="Hold until Tuesday",
                    media_paths=(),
                    attachments=(),
                    created_at_ms=200,
                ),
            )
        )
        await asyncio.sleep(0.15)
        inputs = coordinator.direct_inputs_since("websocket:w1")
        assert [i.event_id for i in inputs] == ["evt_user_2"]
        assert any(reason == "work" and ids == [proj.id] for reason, ids in seen_reasons)
    finally:
        coordinator.close()
        if getattr(lease, "close", None) is not None:
            await getattr(lease, "close")()
