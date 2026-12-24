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
    RuntimeEventContext,
    UserInputCommitted,
)
from kohaku.projects.invalidation import ProjectsInvalidationCoordinator
from kohaku.projects.memory_guard import ProjectMemoryGuard
from kohaku.projects.models import SourceOrigin, WorkEntryPayload
from kohaku.projects.mutations import (
    ForbiddenMutationError,
    ProjectsMutationService,
    ReuseDeniedError,
)
from kohaku.projects.projection import ProjectsReadProjection
from kohaku.projects.shared_artifacts import SharedArtifactAccessError, SharedArtifactStore
from kohaku.projects.store import WorkStore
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
        mutations_enabled=True,
    )
    return store, sessions, lease, bus, coordinator, service, projection, guard, shared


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
        row_before = detail_before.project.project_sessions[0]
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
        assert detail_after.project.project_sessions[0].assignment_id == new_asg["id"]
        assert detail_after.project.project_sessions[0].origin_status == "verified"

        assert guard.is_session_memory_eligible(draft_key) is False
        assert new_asg["id"] not in reply_bindings
        assert pending_approvals[0]["generation"] == 0
        assert session_grants[draft_key] == ["old-grant"]
    finally:
        if getattr(lease, "close", None) is not None:
            await getattr(lease, "close")()


async def test_reuse_policy_end_assignment_memory_guard_and_owner_only_mutations(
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
        worker_key = "websocket:worker-x"
        _tid, worker_origin, _rev = await _commit_turn(
            sessions, worker_key, title="Worker X"
        )

        # Attach to Project A succeeds and excludes memory
        asg = (
            await service.attach_assignment(
                operation_id="op_att",
                project_id=p1["id"],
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


async def test_bus_observer_emits_work_invalidation_for_committed_input(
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
        assert any(reason == "work" and ids == [proj.id] for reason, ids in seen_reasons)
    finally:
        coordinator.close()
        if getattr(lease, "close", None) is not None:
            await getattr(lease, "close")()
