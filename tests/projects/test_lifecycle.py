"""WP-14 across independent SQLite and canonical session stores."""

import asyncio
import os
import sqlite3
import sys
from pathlib import Path

import pytest

from kohaku.agent.tools.context import RequestContext, ToolExecutionIdentity
from kohaku.config.schema import Config, ModelPresetConfig
from kohaku.projects import store as schema
from kohaku.projects.lifecycle import (
    LaunchHeldError,
    LaunchInput,
    LaunchOwner,
    LaunchRequest,
    Predecessor,
    SessionLifecycle,
)
from kohaku.projects.model_routing import resolve_routing_choice
from kohaku.projects.models import SourceOrigin, WorkEntryPayload
from kohaku.projects.receipts import OperationPayloadConflictError, canonical_payload_digest
from kohaku.projects.reporting_tool import WorkerReportEligibilityError, commit_worker_report
from kohaku.projects.store import ActiveAssignmentConflictError, RevisionConflictError, WorkStore
from kohaku.security.workspace_access import build_workspace_scope
from kohaku.session.allocation import SandboxChat, SessionAllocator
from kohaku.session.execution_owner import acquire_execution
from kohaku.session.manager import SessionManager
from kohaku.session.model_selection import (
    model_preset_from_metadata,
    reasoning_effort_from_metadata,
)
from kohaku.session.next_turn_preferences import update_preferences
from kohaku.session.runtime_authority import DurableSessionAuthority
from kohaku.session.source_store import SourceSnapshot
from kohaku.session.turn_writer import SourceTurnWriter
from tests.projects.dispatch_support import KEY, dispatcher, link, request, seed

OWNER = LaunchOwner(principal="owner", installation="desktop")


def service(root: Path, manager: SessionManager | None = None) -> SessionLifecycle:
    sessions = manager or SessionManager(root / "workspace", sessions_root=root / "sessions")
    config = Config(model_presets={
        "deep": ModelPresetConfig(model="anthropic/claude-opus-4-6", provider="anthropic"),
    })
    return SessionLifecycle(
        WorkStore(root / "work.db", owner_store_id="owner"), SessionAllocator(sessions),
        config=lambda: config, visible=lambda owner, req, origin: owner.principal == "owner",
        authorize=lambda owner, req, origin: build_workspace_scope(req.workspace, "restricted"),
        settled=lambda origin: True,
    )


async def setup_launch(root: Path, svc: SessionLifecycle) -> LaunchRequest:
    origin = await seed(svc.queue.backend)
    await link(svc.store, origin)
    await svc.store.update_project("p", expected_revision=1, workspace_refs=[str(root)])
    await svc.store.append_work_entry(
        project_id="p", kind="note", entry_id="budget", actor_kind="owner", actor_id="owner",
        payload=WorkEntryPayload(summary="RM 25,000"),
    )
    return LaunchRequest(
        project_id="p", request_id="replace", role="Drafting",
        title="Draft the proposal", workspace=str(root.resolve()),
        choice=resolve_routing_choice(
            svc.config(), preset_name="deep", reasoning_effort="high", scope="session_default",
        ),
        predecessor=Predecessor(assignment_id="a", revision=1, origin=origin),
        inputs=(LaunchInput(entry_id="budget", revision=1),),
    )


async def crash(root: Path, point: str) -> None:
    svc = service(root)
    req = await setup_launch(root, svc)
    if point == "reserved":
        await svc.reserve(OWNER, req)
        os._exit(88)
    allocate = svc.allocator.allocate

    def lose_reply(chat: SandboxChat) -> SourceSnapshot:
        allocate(chat)
        os._exit(88)

    def verify(owner: LaunchOwner, req: LaunchRequest, origin: SourceOrigin | None):
        if origin:
            os._exit(88)
        return build_workspace_scope(root, "restricted")

    if point == "allocated":
        svc.allocator.allocate = lose_reply
    if point == "before_link":
        svc.authorize = verify
    await svc.launch(OWNER, req)
    os._exit(88)


@pytest.mark.parametrize("point", ["reserved", "allocated", "before_link", "linked"])
async def test_restart(tmp_path: Path, point: str) -> None:
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "tests.projects.test_lifecycle", str(tmp_path), point,
    )
    assert await process.wait() == 88
    svc = service(tmp_path)
    found = await svc.lookup(OWNER, "replace")
    assert found
    req, prior = found
    assert prior.state == {"allocated": "unknown", "before_link": "allocated"}.get(point, point)
    assert await svc.pending(OWNER) == ([] if point == "linked" else [found])
    result = await svc.reconcile(OWNER, req.request_id)
    assert result.state == "linked" and result.origin and result.successor_id
    reopened = service(tmp_path)
    assert await reopened.launch(OWNER, req) == result
    assert len(list(reopened.queue.backend.sessions_dir.glob("*.jsonl"))) == 2
    assert len(list((reopened.queue.backend.sessions_dir / ".execution-locks").glob(".allocation-*"))) == 1
    old = await reopened.store.get_assignment("a")
    assert old and not old.active and old.ended_source_revision and old.revision == 2
    assert reopened.queue.backend.source.load_source_snapshot(KEY).events
    current = await reopened.store.get_assignment(result.successor_id)
    assert current and current.active and current.origin == result.origin and current.role == req.role
    new = reopened.queue.backend.source.load_source_snapshot(result.origin.session_key)
    assert not new.events and new.checkpoint is None
    metadata = new.header["metadata"]
    assert metadata["title"] == req.title and metadata["title_user_edited"]
    assert metadata["workspace_scope"] == {"project_path": req.workspace, "access_mode": "restricted"}
    assert model_preset_from_metadata(metadata) == "deep"
    assert reasoning_effort_from_metadata(metadata) == "high"
    assert "budget" not in str(metadata)
    assert not reopened.queue.reconcile_session(result.origin.session_key)


async def test_managed_create(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    lease = await DurableSessionAuthority(workspace, sessions_root=tmp_path / "sessions").acquire()
    try:
        svc = service(tmp_path, lease.manager)
        await svc.store.create_project(name="Proposal", project_id="p")
        req = LaunchRequest(
            request_id="create", project_id="p", role="Research", title="Research",
            workspace=str(workspace.resolve()), choice=resolve_routing_choice(
                svc.config(), preset_name="deep", scope="session_default",
            ),
        )
        result = await svc.launch(OWNER, req)
        assert result.origin
        saved = lease.manager.read_saved_source_metadata(result.origin.session_key)
        assert saved and saved.webui and not saved.has_execution_lease
        assert saved.workspace_scope == build_workspace_scope(workspace, "restricted").metadata()
        assert not lease.manager.get_or_create(result.origin.session_key).messages
        assert result.successor_id
        assert lease.manager.delete_session(result.origin.session_key)
        replacement = req.model_copy(update={
            "request_id": "replace-deleted",
            "predecessor": Predecessor(
                assignment_id=result.successor_id, revision=1, origin=result.origin,
            ),
        })
        successor = await svc.launch(OWNER, replacement)
        assert successor.origin and successor.origin != result.origin
        assert lease.manager.resolve_session_mode(result.origin.session_key).state == "deleted"
    finally:
        assert lease.close
        await lease.close()


async def test_competing_replacements(tmp_path: Path) -> None:
    svc = service(tmp_path)
    req = await setup_launch(tmp_path, svc)
    other = req.model_copy(update={"request_id": "other"})
    results = await asyncio.gather(
        svc.launch(OWNER, req), service(tmp_path).launch(OWNER, other), return_exceptions=True,
    )
    assert sum(isinstance(r, (ActiveAssignmentConflictError, RevisionConflictError)) for r in results) == 1
    assert len(list(svc.queue.backend.sessions_dir.glob("*.jsonl"))) == 2
    winner = req if await svc.lookup(OWNER, req.request_id) else other
    assert (await svc.launch(OWNER, winner)).state == "linked"
    with pytest.raises(OperationPayloadConflictError):
        await svc.launch(OWNER, winner.model_copy(update={"title": "different"}))
    assert await svc.lookup(LaunchOwner(principal="owner", installation="mobile"), winner.request_id) is None
    svc.visible = lambda *_: False
    with pytest.raises(PermissionError):
        await svc.launch(OWNER, winner)


async def test_replacement_fences_source_and_withdraws_verified_delivery(tmp_path: Path) -> None:
    svc = service(tmp_path)
    req = await setup_launch(tmp_path, svc)
    assert req.predecessor
    args = request(req.predecessor.origin)
    dispatch = dispatcher(svc.store, svc.queue, "next_turn")
    result = await dispatch.confirm_dispatch(operation_id="op", **args)
    await svc.reserve(OWNER, req)
    await dispatcher(svc.store, svc.queue, "next_turn").confirm_dispatch(
        operation_id="op2", **{**args, "step_id": "other"},
    )
    await svc.launch(OWNER, req)
    rows = await svc.store.run_read(lambda c: c.execute(
        "SELECT status,claim_state FROM dispatch_attempts ORDER BY created_at"
    ).fetchall())
    assert [tuple(row) for row in rows] == [("held", "released"), ("held", "active")]
    assert svc.queue.lookup_receipt(KEY, result["action_id"]).status == "withdrawn"


async def test_uncertain_never_reallocates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    svc = service(tmp_path)
    req = await setup_launch(tmp_path, svc)

    def timeout(chat: SandboxChat) -> SourceSnapshot:
        raise TimeoutError

    monkeypatch.setattr(svc.allocator, "allocate", timeout)
    with pytest.raises(LaunchHeldError):
        await svc.launch(OWNER, req)
    with pytest.raises(LaunchHeldError):
        await service(tmp_path).launch(OWNER, req)
    assert len(list(svc.queue.backend.sessions_dir.glob("*.jsonl"))) == 1


async def test_atomic_failure_and_intervening_preferences(tmp_path: Path) -> None:
    svc = service(tmp_path)
    req = await setup_launch(tmp_path, svc)
    await svc.store.run_write(lambda c: c.execute("""
        CREATE TRIGGER fail_link BEFORE INSERT ON assignments
        BEGIN SELECT RAISE(ABORT, 'link fault'); END
    """))
    with pytest.raises(sqlite3.IntegrityError, match="link fault"):
        await svc.launch(OWNER, req)
    reopened = service(tmp_path)
    old = await reopened.store.get_assignment("a")
    assert old and old.active and old.revision == 1
    found = await reopened.lookup(OWNER, req.request_id)
    assert found and found[1].state == "allocated" and found[1].origin
    await reopened.store.run_write(lambda c: c.execute("DROP TRIGGER fail_link"))
    update_preferences(reopened.queue.backend, found[1].origin.session_key, {"model_preset": "other"})
    with pytest.raises(LaunchHeldError, match="fresh"):
        await reopened.launch(OWNER, req)


async def test_writers_origin_and_inputs(tmp_path: Path) -> None:
    svc = service(tmp_path)
    req = await setup_launch(tmp_path, svc)
    async with acquire_execution(svc.queue.backend, KEY, run_id="direct"):
        with pytest.raises(LaunchHeldError):
            await svc.launch(OWNER, req)
    svc.settled = lambda _: False
    with pytest.raises(LaunchHeldError):
        await svc.launch(OWNER, req)
    await svc.store.run_write(lambda c: c.execute("UPDATE assignments SET revision=2"))
    with pytest.raises(RevisionConflictError):
        await service(tmp_path).launch(OWNER, req)
    assert len(list(svc.queue.backend.sessions_dir.glob("*.jsonl"))) == 1


async def test_late_report(tmp_path: Path) -> None:
    svc = service(tmp_path)
    req = await setup_launch(tmp_path, svc)
    state = svc.queue.backend.source.load_source_snapshot(KEY).state

    def context(execution: str) -> RequestContext:
        return RequestContext(
            channel="websocket", chat_id="draft", session_key=KEY, turn_id="turn_4",
            workspace=tmp_path, source_state=state, tool_execution=ToolExecutionIdentity(
                execution_id=execution, event_id="event", ordinal=0, run_id="previous",
                stream_id="stream", tool_call_id="call", tool_name="report_work_update",
            ),
        )

    original = await commit_worker_report(svc.store, context("first"), finding="Draft 1")
    result = await svc.launch(OWNER, req)
    replay = await commit_worker_report(svc.store, context("first"), finding="Draft 1")
    assert replay.replayed and replay.entry == original.entry and replay.assignment_id == "a"
    with pytest.raises(WorkerReportEligibilityError):
        await commit_worker_report(svc.store, context("late"), finding="Draft 2")
    assert result.successor_id
    assert not await svc.store.list_work_entries(project_id="p", assignment_id=result.successor_id)


@pytest.mark.parametrize("change", ["input", "history", "permission", "origin", "revision", "model"])
async def test_lost_reply_then_changed_evidence(
    tmp_path: Path, change: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc = service(tmp_path)
    req = await setup_launch(tmp_path, svc)
    allocate = svc.allocator.allocate
    allocated: list[str] = []

    def lose_reply(chat: SandboxChat) -> SourceSnapshot:
        allocated.append(allocate(chat).state.session_key)
        raise TimeoutError

    monkeypatch.setattr(svc.allocator, "allocate", lose_reply)
    with pytest.raises(LaunchHeldError):
        await svc.launch(OWNER, req)
    reopened = service(tmp_path)
    if change == "input":
        await reopened.store.run_write(
            lambda c: c.execute("UPDATE work_entries SET revision=2 WHERE id='budget'").rowcount
        )
    elif change == "history":
        async with acquire_execution(reopened.queue.backend, allocated[0], run_id="manual") as owner:
            writer = SourceTurnWriter(reopened.queue.backend.source, owner, run_id="manual")
            writer.begin_root_turn(turn_id="manual")
            writer.append_message({"role": "user", "content": "private"})
            writer.settle_root_turn("completed", turn_id="manual")
    elif change == "model":
        reopened.config = Config
    elif change == "permission":
        def deny(owner: LaunchOwner, req: LaunchRequest, origin: SourceOrigin | None):
            raise PermissionError

        reopened.authorize = deny
    elif change == "origin":
        await reopened.store.run_write(lambda c: c.execute("UPDATE assignments SET generation=1"))
    else:
        await reopened.store.run_write(lambda c: c.execute("UPDATE assignments SET revision=2"))
    with pytest.raises((LaunchHeldError, RevisionConflictError, PermissionError)):
        await reopened.reconcile(OWNER, req.request_id)
    pending = await reopened.pending(OWNER)
    assert len(pending) == 1 and pending[0][1].state == "allocated"
    assert pending[0][1].origin and pending[0][1].origin.session_key == allocated[0]
    old = await reopened.store.get_assignment("a")
    assert old and old.active


@pytest.mark.parametrize("reason", ["scope", "model", "missing_input", "admission"])
async def test_fail_closed_before_allocation(tmp_path: Path, reason: str) -> None:
    svc = service(tmp_path)
    req = await setup_launch(tmp_path, svc)
    if reason == "scope":
        svc.authorize = lambda *_: build_workspace_scope(tmp_path, "full")
    elif reason == "model":
        svc.config = Config
    elif reason == "missing_input":
        req = req.model_copy(update={"inputs": (LaunchInput(entry_id="missing", revision=1),)})
    else:
        assert req.predecessor
        await dispatcher(svc.store, svc.queue, "next_turn").confirm_dispatch(
            operation_id="op", **request(req.predecessor.origin),
        )
        row = svc.queue.reconcile_session(KEY)[0]
        svc.queue._transition(row, "unconfirmed", "delivery_interrupted")
    with pytest.raises(LaunchHeldError):
        await svc.launch(OWNER, req)
    assert len(list(svc.queue.backend.sessions_dir.glob("*.jsonl"))) == 1


if __name__ == "__main__":
    asyncio.run(crash(Path(sys.argv[1]), sys.argv[2]))


@pytest.mark.parametrize("state", ["reserved", "unknown"])
async def test_abandon_frees_both_slots_and_ignores_project_changes(
    tmp_path: Path, state: str,
) -> None:
    svc = service(tmp_path)
    req = await setup_launch(tmp_path, svc)
    await svc.reserve(OWNER, req)
    if state == "unknown":
        await svc.store.run_write(lambda c: c.execute(
            "UPDATE launch_reservations SET state='unknown'"
        ).rowcount)
    await svc.store.update_project("p", expected_revision=2, archived=True)

    def deny(*_: object):
        raise PermissionError("authorization refused")

    svc.authorize = deny
    result = await svc.abandon(OWNER, req.request_id)
    assert result.state == "abandoned"
    assert await svc.abandon(OWNER, req.request_id) == result
    assert not await svc.pending(OWNER)
    prior = await svc.lookup(OWNER, req.request_id)
    assert prior and prior[1] == result
    await svc.store.update_project("p", expected_revision=3, archived=False)
    reopened = service(tmp_path)
    replacement = req.model_copy(update={"request_id": "new-confirmation"})
    assert (await reopened.reserve(OWNER, replacement)).state == "reserved"
    assert len(await svc.store.list_assignments(active_only=True)) == 1


async def test_abandon_refuses_linked_and_wrong_identity(tmp_path: Path) -> None:
    svc = service(tmp_path)
    req = await setup_launch(tmp_path, svc)
    await svc.launch(OWNER, req)
    with pytest.raises(LaunchHeldError):
        await svc.abandon(OWNER, req.request_id)
    with pytest.raises(LaunchHeldError):
        await svc.abandon(LaunchOwner(principal="owner", installation="other"), req.request_id)


async def test_abandon_fences_an_inflight_allocation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    svc = service(tmp_path)
    req = await setup_launch(tmp_path, svc)
    allocate = svc.allocator.allocate

    def late(chat: SandboxChat) -> SourceSnapshot:
        # The owner's exit commits while the allocation worker is in flight.
        asyncio.run(svc.abandon(OWNER, req.request_id))
        return allocate(chat)

    monkeypatch.setattr(svc.allocator, "allocate", late)
    result = await svc.launch(OWNER, req)
    assert result.state == "abandoned" and result.origin is None
    assert (await svc.reconcile(OWNER, req.request_id)).state == "abandoned"
    assert len(await svc.store.list_assignments()) == 1
    found = svc.allocator.sessions
    assert found.read_existing_canonical_source("websocket:" + result.identity)
    old = await svc.store.get_assignment("a")
    assert old and old.active


@pytest.mark.parametrize("branch", ["absent", "found", "read_error", "lookup_error"])
async def test_startup_launch_lookup_only(
    tmp_path: Path, branch: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc = service(tmp_path)
    req = await setup_launch(tmp_path, svc)
    await svc.reserve(OWNER, req)
    chat = svc._chat(OWNER, req, None)
    if branch in ("found", "lookup_error"):
        svc.allocator.allocate(chat)
    await svc.store.run_write(lambda c: c.execute(
        "UPDATE launch_reservations SET state='unknown'"
    ).rowcount)

    def fail(*_: object, **__: object):
        raise OSError("probe unavailable")

    monkeypatch.setattr(svc.allocator, "allocate", fail)
    if branch == "read_error":
        monkeypatch.setattr(svc.allocator.sessions, "read_existing_canonical_source", fail)
    elif branch == "lookup_error":
        monkeypatch.setattr(svc.allocator, "lookup", fail)
    await svc.sweep_unknown()
    prior = await svc.lookup(OWNER, req.request_id)
    assert prior
    expected = {"absent": "abandoned", "found": "linked"}.get(branch, "unknown")
    assert prior[1].state == expected
    assert len(await svc.store.list_assignments()) == (2 if branch == "found" else 1)


async def test_v6_populated_upgrade_is_idempotent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with monkeypatch.context() as patch:
        patch.setattr(schema, "CURRENT_SCHEMA_VERSION", 6)
        svc = service(tmp_path)
        req = await setup_launch(tmp_path, svc)
        assert req.predecessor
        # Seed v6 data directly: the current lifecycle requires the current schema.
        await svc.store.run_write(lambda c: c.execute(
            """INSERT INTO launch_reservations (
                identity,principal,installation,request_id,payload_digest,confirmed_json,
                project_id,role,predecessor_id,predecessor_revision,state,created_at,updated_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,'reserved','before','before')""",
            (svc._identity(OWNER, req.request_id), OWNER.principal, OWNER.installation, req.request_id,
             canonical_payload_digest(req.model_dump(mode="json")), req.model_dump_json(), req.project_id,
             req.role, req.predecessor.assignment_id, req.predecessor.revision),
        ).rowcount)
        await svc.store.run_write(lambda c: c.execute(
            """INSERT INTO creation_previews VALUES ('tree','p',2,'worktree','digest','{}','pending',1)"""
        ).rowcount)
        before = await svc.store.run_read(lambda c: dict(c.execute(
            "SELECT * FROM launch_reservations"
        ).fetchone()))
    with monkeypatch.context() as patch:
        patch.setattr(schema, "CURRENT_SCHEMA_VERSION", 7)
        v7 = service(tmp_path)
        assert await v7.store.initialize() == 7
        await v7.store.run_write(schema._migrate_v7)
    reopened = service(tmp_path)
    assert await reopened.store.initialize() == schema.CURRENT_SCHEMA_VERSION
    del before["outcome_id"]  # dropped by version 12
    assert await reopened.store.run_read(lambda c: dict(c.execute(
        "SELECT * FROM launch_reservations"
    ).fetchone())) == before
    preview = await reopened.store.run_read(lambda c: c.execute(
        "SELECT * FROM creation_previews"
    ).fetchone())
    assert preview["state"] == "pending" and preview["failure_reason"] is None
    await reopened.store.run_write(lambda c: c.execute(
        "UPDATE creation_previews SET state='failed',failure_reason='receipt_missing'"
    ).rowcount)
    await reopened.abandon(OWNER, req.request_id)
    assert (await reopened.reserve(OWNER, req.model_copy(update={"request_id": "new"}))).state == "reserved"
    assert not await reopened.store.run_read(lambda c: c.execute("PRAGMA foreign_key_check").fetchall())


def test_v7_rewrite_refuses_drifted_ddl() -> None:
    assert schema._rewrite_ddl("CHECK(a IN ('x'))", ("'x'", "'x','y'")) == "CHECK(a IN ('x','y'))"
    with pytest.raises(RuntimeError, match="unexpected DDL"):
        schema._rewrite_ddl("CHECK(a IN ('z'))", ("'x'", "'x','y'"))
