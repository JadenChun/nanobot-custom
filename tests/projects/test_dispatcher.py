import asyncio
import json
import os
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from kohaku.config.schema import Config, ModelPresetConfig
from kohaku.projects.checkout_overlap import Writer, WriterInventory
from kohaku.projects.dispatcher import (
    DispatchCapabilities,
    DispatchError,
    PreReleaseGate,
    ProjectsDispatcher,
    RoutedInputMode,
    RoutedInputStatus,
)
from kohaku.projects.model_routing import resolve_routing_choice
from kohaku.projects.models import SourceOrigin
from kohaku.projects.protocols import SavedSourceStateLike
from kohaku.projects.store import WorkStore
from kohaku.session.input_attempt import InputAttemptSource


@dataclass(frozen=True)
class Record:
    action_id: str
    session_key: str
    mode: RoutedInputMode
    payload_digest: str
    source_origin: InputAttemptSource
    instruction: str
    owner_id: str
    one_action_model_binding: dict[str, Any] | None = None
    target_run_id: str | None = None
    target_turn_id: str | None = None
    predecessor_turn_id: str | None = None
    status: RoutedInputStatus = "queued"
    receipt_id: str = "receipt"
    admitted_turn_id: str | None = None
    followup_id: str | None = None
    hold_reason: str | None = None


class Queue:
    def __init__(self, path: Path):
        self.path = path
        self.calls = 0
        self.fail = ""
        self.crash = False

    def interrupt(self, point: str) -> None:
        if self.fail == point:
            if self.crash:
                os._exit(88)
            raise TimeoutError

    def read(self) -> Record:
        data = json.loads(self.path.read_text())
        data["source_origin"] = InputAttemptSource(**data["source_origin"])
        return Record(**data)

    def save(self, row: Record) -> Record:

        self.path.write_text(json.dumps(asdict(row)))
        return row

    def lookup_receipt(self, session_key: str, action_id: str) -> Record | None:

        if not self.path.exists():
            return None
        row = self.read()
        return row if row.action_id == action_id and row.session_key == session_key else None

    def snapshot_records(self) -> list[Record]:
        return [self.read()] if self.path.exists() else []

    def reconcile_session(self, session_key: str) -> object:
        return None

    def withdraw_action(
        self, session_key: str, action_id: str, *, acknowledge_uncertain: bool = False
    ) -> Record | None:
        row = self.lookup_receipt(session_key, action_id)
        if row and row.status in ("queued", "held"):
            return self.save(replace(row, status="withdrawn"))
        if row and row.status == "unconfirmed" and acknowledge_uncertain:
            return self.save(replace(row, status="withdrawn", hold_reason="marked_not_sent"))
        return row

    def reserve(self, mode: RoutedInputMode, args: dict[str, Any]) -> Record:
        self.calls += 1
        self.interrupt("claim")
        row = self.save(Record(mode=mode, **args))
        self.interrupt("queue")
        return row

    def enqueue_next_turn(self, **kwargs: Any) -> Record:
        return self.reserve("next_turn", kwargs)

    async def submit_start(self, *, pre_release_gate: PreReleaseGate, **kwargs: Any) -> Record:
        return await self.release(self.reserve("start", kwargs), pre_release_gate)

    async def submit_steer(self, *, pre_release_gate: PreReleaseGate, **kwargs: Any) -> Record:
        return await self.release(self.reserve("steer", kwargs), pre_release_gate)

    async def release_next_eligible(
        self, session_key: str, *, pre_release_gate: PreReleaseGate
    ) -> Record:

        row = self.read()
        assert row.session_key == session_key
        return await self.release(row, pre_release_gate)

    async def release(self, row: Record, gate: PreReleaseGate) -> Record:
        decision = await gate(row)
        row = self.save(replace(row, status=decision.status, hold_reason=decision.reason))
        self.interrupt("authorization")
        if decision.allowed and (row.mode == "steer" or self.fail == "consumption"):
            row = self.save(replace(row, status="consumed", followup_id="follow"))
        self.interrupt("consumption")
        return row


@pytest.fixture
async def dispatcher(tmp_path: Path) -> ProjectsDispatcher:
    store = WorkStore(tmp_path / "work.db", owner_store_id="owner")
    await store.create_project(name="Project", project_id="p")
    await store.link_session(
        origin=origin, project_id="p", role="Drafting", assignment_id="a"
    )
    return ProjectsDispatcher(
        store,
        Queue(tmp_path / "queue"),
        writers=lambda: WriterInventory({"a": tmp_path}),
        capabilities=DispatchCapabilities(True, True, True),
    )


origin = SourceOrigin(
    store_identity="owner", session_key="websocket:draft", incarnation="inc", generation=1
)


def request(mode: str = "start", op: str = "op") -> dict[str, Any]:
    return dict(
        operation_id=op,
        project_id="p",
        step_id="draft",
        step_revision=1,
        assignment_id="a",
        assignment_revision=1,
        mode=mode,
        instruction="Draft cost",
        expected_origin=origin,
        predecessor_turn_id="turn_4",
        target_run_id="run",
        target_turn_id="turn",
    )


async def test_devices(dispatcher: ProjectsDispatcher) -> None:
    results = await asyncio.gather(
        *(dispatcher.confirm_dispatch(**request(op=op)) for op in ("a", "b")),
        return_exceptions=True,
    )
    assert [r.code for r in results if isinstance(r, DispatchError)] == ["duplicate_step_claim"]
    (winner,) = await dispatcher.list_active_dispatches("p")
    args = request(op=winner["operation_id"])
    assert (await dispatcher.confirm_dispatch(**args))["replayed"]
    with pytest.raises(DispatchError, match="payload_conflict"):
        await dispatcher.confirm_dispatch(**{**args, "instruction": "different"})
    assert isinstance(dispatcher.queue, Queue) and dispatcher.queue.calls == 1


@pytest.mark.parametrize(
    "mode,label",
    [
        ("start", "Start authorized · awaiting worker"),
        ("steer", "Guidance applied"),
        ("next_turn", "Queued after turn 4"),
    ],
)
async def test_modes(dispatcher: ProjectsDispatcher, mode: str, label: str) -> None:
    dispatcher.capabilities = DispatchCapabilities()
    with pytest.raises(DispatchError, match="mode_disabled"):
        await dispatcher.confirm_dispatch(**request(mode))
    dispatcher.capabilities = DispatchCapabilities(**{mode: True})
    assert (await dispatcher.confirm_dispatch(**request(mode)))["delivery_label"] == label


@pytest.mark.parametrize(
    "failure,status",
    [
        # No destination receipt exists, so it was never admitted: release the claim.
        ("claim", "rejected"),
        # A lost acknowledgement adopts the destination's queued receipt.
        ("queue", "queued"),
        ("authorization", "authorized"),
        ("consumption", "consumed"),
    ],
)
async def test_restart(dispatcher: ProjectsDispatcher, failure: str, status: str) -> None:
    q = dispatcher.queue
    assert isinstance(q, Queue)
    q.fail = failure
    args = request("next_turn" if failure == "queue" else "start")
    immediate = (await dispatcher.confirm_dispatch(**args))["status"]
    assert immediate == ("unconfirmed" if failure == "claim" else status)
    queue = Queue(q.path)
    reopened = ProjectsDispatcher(
        WorkStore(dispatcher.store.db_path, owner_store_id="owner"),
        queue,
        writers=dispatcher.writers,
    )
    (result,) = await reopened.reconcile_all_pending()
    assert result["status"] == status
    assert (await reopened.confirm_dispatch(**args))["replayed"] and queue.calls == 0


@pytest.mark.parametrize(
    "mode,status", [("start", "authorized"), ("next_turn", "withdrawn"), ("steer", "consumed")]
)
async def test_withdraw(dispatcher: ProjectsDispatcher, mode: str, status: str) -> None:
    result = await dispatcher.confirm_dispatch(**request(mode))

    async def withdraw() -> dict[str, Any]:
        return await dispatcher.withdraw_dispatch(
            operation_id="withdraw", project_id="p", action_id=result["action_id"]
        )

    response = await withdraw()
    assert response["reconciliation_requested"] and response["status"] == status
    assert (await withdraw())["replayed"]


async def test_model(dispatcher: ProjectsDispatcher) -> None:
    config = Config(
        model_presets={"deep": ModelPresetConfig(model="openai/gpt-4o", provider="openai")}
    )
    dispatcher.config = config
    binding = resolve_routing_choice(config, preset_name="deep")
    args = request("next_turn")
    with pytest.raises(DispatchError, match="model binding"):
        await dispatcher.confirm_dispatch(**args, model_binding=binding, requested_locality="local")
    await dispatcher.confirm_dispatch(**args, model_binding=binding)
    config.model_presets["deep"].model = "openai/gpt-4o-mini"
    row = await dispatcher.queue.release_next_eligible(
        origin.session_key, pre_release_gate=dispatcher.pre_release_gate
    )
    assert row and row.status == "held"


async def test_overlap(dispatcher: ProjectsDispatcher, tmp_path: Path) -> None:
    dispatcher.writers = lambda: WriterInventory(
        {"a": tmp_path}, (Writer("helper", tmp_path, "helper"),)
    )
    with pytest.raises(DispatchError, match="checkout overlap"):
        await dispatcher.confirm_dispatch(**request())
    result = await dispatcher.confirm_dispatch(**request(), allow_manual_overlap_override=True)
    assert "Manual override" in result["overlap_warning"]


async def test_withdraw_before_claim(
    dispatcher: ProjectsDispatcher, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = dispatcher.store.run_write
    reserved = asyncio.Event()
    resume = asyncio.Event()

    async def pause_after_reservation(fn: Any) -> Any:
        result = await original(fn)
        if not reserved.is_set():
            reserved.set()
            await resume.wait()
        return result

    monkeypatch.setattr(dispatcher.store, "run_write", pause_after_reservation)
    task = asyncio.create_task(dispatcher.confirm_dispatch(**request()))
    await asyncio.wait_for(reserved.wait(), 3)
    (pending,) = await dispatcher.list_active_dispatches("p")
    assert pending["delivery_label"] == "Ready"
    result = await dispatcher.withdraw_dispatch(
        operation_id="withdraw", project_id="p", action_id=pending["action_id"]
    )
    resume.set()
    assert result["withdrawn_before_claim"] and (await task)["status"] == "withdrawn"
    assert isinstance(dispatcher.queue, Queue) and dispatcher.queue.calls == 0


@pytest.mark.parametrize("change", ["retire", "overlap", "position"])
async def test_gate_rechecks(dispatcher: ProjectsDispatcher, change: str, tmp_path: Path) -> None:
    result = await dispatcher.confirm_dispatch(**request("next_turn"))
    record = dispatcher.queue.lookup_receipt(origin.session_key, result["action_id"])
    assert isinstance(record, Record)
    if change == "retire":
        await dispatcher.store.retire_assignment("a", expected_revision=1)
    elif change == "overlap":
        dispatcher.writers = lambda: WriterInventory({"a": tmp_path}, (Writer("external", None),))
    else:
        record = replace(record, predecessor_turn_id="other")
    decision = await dispatcher.pre_release_gate(record)
    assert not decision.allowed and decision.status == (
        "unconfirmed" if change == "position" else "held"
    )


async def test_timeout_during_gate(dispatcher: ProjectsDispatcher) -> None:
    dispatcher.gate_timeout = 0
    result = await dispatcher.confirm_dispatch(**request())
    # The destination never woke the turn, so this is a reviewable hold.
    assert result["status"] == "held"
    assert result["hold_reason"] == "Held · authorization timed out"
    assert (await dispatcher.confirm_dispatch(**request()))["replayed"]


async def test_assignment_guard(dispatcher: ProjectsDispatcher) -> None:
    await dispatcher.store.link_session(
        origin=origin.model_copy(update={"session_key": "other"}),
        project_id="p",
        role="Other",
        assignment_id="b",
    )
    with pytest.raises(DispatchError, match="checkout overlap"):
        await dispatcher.confirm_dispatch(**request())
    with pytest.raises(DispatchError, match="assignment changed"):
        await dispatcher.confirm_dispatch(**{**request(), "assignment_revision": 2})



async def crash_child(path: Path, point: str) -> None:
    queue = Queue(path / "queue")
    queue.fail = point
    queue.crash = True
    dispatcher = ProjectsDispatcher(
        WorkStore(path / "work.db", owner_store_id="owner"),
        queue,
        writers=lambda: WriterInventory({"a": path}),
        capabilities=DispatchCapabilities(True, True, True),
    )
    await dispatcher.confirm_dispatch(**request("next_turn" if point == "queue" else "start"))


@pytest.mark.parametrize(
    "point,local,destination",
    [
        ("claim", "unconfirmed", "rejected"),
        ("queue", "queued", "queued"),
        ("authorization", "authorized", "authorized"),
        ("consumption", "consumed", "consumed"),
    ],
)
async def test_process_exit(
    dispatcher: ProjectsDispatcher, tmp_path: Path, point: str, local: str, destination: str
) -> None:
    # Run the submitter in a child so neither exception handling nor finally
    # blocks can record the acknowledgement after the simulated crash.
    child = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "import asyncio,runpy,sys; from pathlib import Path; "
        "asyncio.run(runpy.run_path(sys.argv[1])['crash_child'](Path(sys.argv[2]),sys.argv[3]))",
        __file__,
        str(tmp_path),
        point,
    )
    assert await child.wait() == 88
    (before,) = await dispatcher.list_active_dispatches("p")
    assert before["status"] == local
    queue = Queue(tmp_path / "queue")
    startup = ProjectsDispatcher(
        WorkStore(tmp_path / "work.db", owner_store_id="owner"), queue, writers=dispatcher.writers
    )
    (recovered,) = await startup.reconcile_all_pending()
    assert recovered["status"] == destination
    assert (
        await startup.confirm_dispatch(**request("next_turn" if point == "queue" else "start"))
    )["replayed"]
    assert queue.calls == 0


async def test_timeout_after_authorization_commit_is_revoked(
    dispatcher: ProjectsDispatcher, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The authorization thread commits after the gate gave up: hold, never release."""
    await dispatcher.confirm_dispatch(**request("next_turn"))
    original = dispatcher.store.run_write

    async def slow_commit(fn: Any) -> Any:
        result = await original(fn)
        if getattr(fn, "__name__", "") == "authorize":
            await asyncio.sleep(5)
        return result

    monkeypatch.setattr(dispatcher.store, "run_write", slow_commit)
    dispatcher.gate_timeout = 0.05
    row = await dispatcher.queue.release_next_eligible(
        origin.session_key, pre_release_gate=dispatcher.pre_release_gate
    )
    assert row.status == "held" and row.hold_reason == "Held · authorization timed out"
    (item,) = await dispatcher.list_active_dispatches("p")
    assert item["status"] == "held"
    # A second gate pass on the same attempt cannot authorize it again.
    monkeypatch.setattr(dispatcher.store, "run_write", original)
    stale = replace(row, status="queued", hold_reason=None)
    decision = await dispatcher.pre_release_gate(stale)
    assert not decision.allowed and decision.status == "unconfirmed"
    (item,) = await dispatcher.list_active_dispatches("p")
    assert item["status"] == "held"


@pytest.mark.parametrize("error", ["sqlite", "store"])
async def test_projects_unavailable_gate_holds(
    dispatcher: ProjectsDispatcher, monkeypatch: pytest.MonkeyPatch, error: str
) -> None:
    import sqlite3

    from kohaku.projects.store import WorkStoreError

    await dispatcher.confirm_dispatch(**request("next_turn"))
    queue = dispatcher.queue
    assert isinstance(queue, Queue)
    record = queue.read()

    async def broken(fn: Any) -> Any:
        raise sqlite3.OperationalError("locked") if error == "sqlite" else WorkStoreError("x")

    monkeypatch.setattr(dispatcher.store, "run_read", broken)
    decision = await dispatcher.pre_release_gate(record)
    assert (decision.allowed, decision.status) == (False, "held")
    assert decision.reason == "Held · Projects unavailable"
    monkeypatch.undo()
    (item,) = await dispatcher.list_active_dispatches("p")
    assert item["status"] == "queued"


async def test_late_queued_receipt_never_moves_status_back(
    dispatcher: ProjectsDispatcher,
) -> None:
    result = await dispatcher.confirm_dispatch(**request("next_turn"))
    assert result["status"] == "queued"
    queue = dispatcher.queue
    assert isinstance(queue, Queue)
    stale = queue.read()
    released = await queue.release_next_eligible(
        origin.session_key, pre_release_gate=dispatcher.pre_release_gate
    )
    assert released.status == "authorized"
    assert stale.status == "queued"
    (item,) = await dispatcher.list_active_dispatches("p")
    assert item["status"] == "authorized"
    uncertain = replace(released, status="unconfirmed", hold_reason="delivery_interrupted")
    queue.save(uncertain)
    (item,) = await dispatcher.list_active_dispatches("p")
    assert item["status"] == "unconfirmed" and item["hold_reason"] == "delivery_interrupted"


async def test_owner_marks_unconfirmed_not_sent(dispatcher: ProjectsDispatcher) -> None:
    q = dispatcher.queue
    assert isinstance(q, Queue)
    q.fail = "authorization"
    result = await dispatcher.confirm_dispatch(**request())
    assert result["status"] == "authorized"
    q.fail = ""
    q.save(replace(q.read(), status="unconfirmed", hold_reason="delivery_interrupted"))
    action = result["action_id"]

    async def withdraw(op: str, ack: bool) -> dict[str, Any]:
        return await dispatcher.withdraw_dispatch(
            operation_id=op, project_id="p", action_id=action, acknowledge_uncertain=ack
        )

    plain = await withdraw("plain", False)
    assert plain["status"] == "unconfirmed" and plain["reconciliation_requested"]
    marked = await withdraw("ack", True)
    assert marked["status"] == "withdrawn" and marked["delivery_label"] == "Marked not sent"
    assert q.read().status == "withdrawn" and q.read().hold_reason == "marked_not_sent"
    assert (await withdraw("ack", True))["replayed"]
    with pytest.raises(DispatchError, match="payload_conflict"):
        await withdraw("ack", False)
    assert await dispatcher.list_active_dispatches("p") == []
    # The step claim is released: a fresh confirmation may claim the same step.
    fresh = await dispatcher.confirm_dispatch(**request(op="fresh"))
    assert fresh["action_id"] != action and q.calls == 2


@pytest.mark.parametrize("legacy_marker", [False, True])
async def test_owner_withdraws_store_only_hold(
    dispatcher: ProjectsDispatcher, legacy_marker: bool,
) -> None:
    """An abandoned reservation has no destination receipt and must not pin the step."""
    original = dispatcher.store.run_write
    calls = 0

    async def crash_after_reservation(fn: Any) -> Any:
        nonlocal calls
        calls += 1
        result = await original(fn)
        if calls == 1:
            raise asyncio.CancelledError
        return result

    setattr(dispatcher.store, "run_write", crash_after_reservation)
    with pytest.raises(asyncio.CancelledError):
        await dispatcher.confirm_dispatch(**request())
    setattr(dispatcher.store, "run_write", original)
    await dispatcher.hold_abandoned_reservations()
    (held,) = await dispatcher.list_active_dispatches("p")
    assert held["status"] == "held"
    if legacy_marker:
        # v8 seeds conservative authorization audit markers for old held rows.
        await dispatcher.store.run_write(lambda c: c.execute(
            "UPDATE dispatch_attempts SET authorization_possible=1 WHERE action_id=?",
            (held["action_id"],),
        ).rowcount)
    # A verified interrupted-before-claim hold is absence proof despite the audit marker.
    result = await dispatcher.withdraw_dispatch(
        operation_id="w", project_id="p", action_id=held["action_id"]
    )
    assert result["status"] == "withdrawn"
    assert await dispatcher.list_active_dispatches("p") == []


async def test_confirm_start_settles_interrupted_session_when_callback_succeeds(
    dispatcher: ProjectsDispatcher,
) -> None:
    """Owner-confirmed start dispatch settles an interrupted session cleanly."""
    from types import SimpleNamespace

    meta_state = {"recovery_required": True}

    def read_meta(_key: str) -> Any:
        return SimpleNamespace(
            state=SimpleNamespace(
                store_identity=origin.store_identity,
                session_key=origin.session_key,
                incarnation=origin.incarnation,
                generation=origin.generation,
            ),
            recovery_required=meta_state["recovery_required"],
            has_execution_lease=False,
        )

    settled_keys: list[str] = []

    async def settle_ok(state: SavedSourceStateLike) -> bool:
        settled_keys.append(state.session_key)
        meta_state["recovery_required"] = False
        return True

    dispatcher.source_reader = SimpleNamespace(read_saved_source_metadata=read_meta)  # type: ignore[assignment]
    dispatcher.settle_interrupted = settle_ok

    result = await dispatcher.confirm_dispatch(**request("start", op="settle-ok"))
    assert settled_keys == [origin.session_key]
    assert result["status"] == "authorized"

    # When settlement refuses (e.g., unresolved filesystem effects), confirm fails closed.
    meta_state["recovery_required"] = True

    async def settle_fail(_state: SavedSourceStateLike) -> bool:
        return False

    dispatcher.settle_interrupted = settle_fail
    with pytest.raises(DispatchError) as exc_info:
        await dispatcher.confirm_dispatch(**{**request("start", op="settle-fail"), "step_id": "s2"})
    assert exc_info.value.code == "origin_mismatch"


@pytest.mark.parametrize("case", ["direct", "quarantined", "missing", "contradiction"])
async def test_consumed_delivery_across_upgrade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    from kohaku.projects import store as schema
    from kohaku.projects.dispatcher import DispatchRequest
    from kohaku.projects.receipts import canonical_payload_digest

    path = tmp_path / "work.db"
    queue = Queue(tmp_path / "queue")
    req = DispatchRequest.model_validate(request("next_turn"))
    digest = canonical_payload_digest({
        **req.model_dump(mode="json"), "outcome_id": None, "required_inputs": {"selection": 1},
    })
    queue.save(Record(
        action_id="act", receipt_id="r", session_key=origin.session_key, mode="next_turn",
        source_origin=InputAttemptSource("owner", origin.session_key, "inc", 1),
        payload_digest=digest, instruction="Other" if case == "contradiction" else req.instruction,
        status="consumed", owner_id="owner", predecessor_turn_id="turn_4",
    ))
    with monkeypatch.context() as patch:
        patch.setattr(schema, "CURRENT_SCHEMA_VERSION", 11)
        old = WorkStore(path, owner_store_id="owner")
        await old.create_project(name="Project", project_id="p")
        await old.link_session(origin=origin, project_id="p", role="Drafting", assignment_id="a")
        await old.run_write(lambda c: c.execute("""
            INSERT INTO operation_receipts(operation_id,operation_kind,project_id,actor_kind,
              actor_id,payload_digest,status,result_json,created_at)
            VALUES('op','dispatch','p','owner','owner',?,'committed',
              '{"manual":false,"locality":null,"destination_label":"Draft","overlap_warning":null}',datetime('now'))""", (digest,)))
        await old.run_write(lambda c: c.execute("""
            INSERT INTO dispatch_attempts(action_id,operation_id,project_id,step_id,step_revision,
              assignment_id,assignment_revision,mode,actor_kind,actor_id,source_store_identity,
              source_session_key,source_incarnation,source_generation,target_run_id,target_turn_id,
              predecessor_turn_id,payload_digest,instruction,required_inputs_json,status,
              receipt_check,receipt_id,created_at,updated_at)
            VALUES('act','op','p','draft',1,'a',1,'next_turn','owner','owner','owner',?,'inc',1,
              'run','turn','turn_4',?,?,'{"selection":1}','claimed','verified','r',
              datetime('now'),datetime('now'))""", (origin.session_key, digest, req.instruction)))
        if case != "direct":
            patch.setattr(schema, "CURRENT_SCHEMA_VERSION", 12)
            await WorkStore(path, owner_store_id="owner").run_write(lambda c: c.execute(
                "UPDATE dispatch_attempts SET receipt_check='quarantined'"))
    backup = tmp_path / "work.v11.db"
    if case == "missing":
        backup.unlink()
    expected = "unconfirmed" if case in ("missing", "contradiction") else "consumed"
    for _ in range(2):
        dispatcher = ProjectsDispatcher(
            WorkStore(path, owner_store_id="owner"), queue, writers=lambda: WriterInventory({}),
        )
        await dispatcher.reconcile_all_pending()
        (delivery,) = await dispatcher.list_active_dispatches("p")
        assert delivery["status"] == expected
        assert queue.calls == 0 and queue.read().status == "consumed"
        backup.unlink(missing_ok=True)


async def test_gateway_settle_interrupted_publishes_recovered_event(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from kohaku.bus.outbound_events import RecoveryStateEvent
    from kohaku.bus.queue import MessageBus
    from kohaku.projects.gateway_dispatch import GatewayDispatch
    from kohaku.session.manager import SessionManager
    from tests.session.test_execution_auto_recovery import add_unresolved_call, fence

    chat_id = "proj-settle-1"
    key = f"websocket:{chat_id}"
    sessions = SessionManager(tmp_path / "ws", sessions_root=tmp_path / "sessions")
    session = sessions.get_or_create(key)
    sessions.save(session)
    backend = sessions.source_backend(key)
    assert backend is None
    store = sessions._store
    store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    sessions.invalidate(key)
    backend = sessions.source_backend(key)
    assert backend is not None
    add_unresolved_call(backend, key, tool="exec")
    fence(backend, key)
    snap = backend.source.load_source_snapshot(key)
    bus = MessageBus()
    runtime = GatewayDispatch.__new__(GatewayDispatch)
    runtime.agent = SimpleNamespace(sessions=sessions, bus=bus)  # type: ignore[assignment]

    settled = await runtime.settle_interrupted(snap.state)

    assert settled is True
    reloaded = backend.source.load_source_snapshot(key)
    assert "execution_recovery_required" not in reloaded.header["metadata"]
    assert bus.outbound_size == 1
    msg = await bus.consume_outbound()
    assert msg.channel == "websocket"
    assert msg.chat_id == chat_id
    assert isinstance(msg.event, RecoveryStateEvent)
    assert msg.event.status == "recovered"
    assert msg.event.reason == "acknowledged"
    assert msg.event.recovery_id == "canonical:canonical"
