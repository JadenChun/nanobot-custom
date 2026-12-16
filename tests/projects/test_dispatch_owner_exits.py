"""Every stuck dispatch state has an owner exit, and none of them ever replays."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from kohaku.projects import DispatchCapabilities, DispatchError, WorkStore, WriterInventory
from kohaku.session.execution_owner import acquire_execution
from kohaku.session.input_attempt import InputAttemptSource
from kohaku.session.routed_queue import (
    DestinationRoutedQueue,
    OneActionModelBinding,
    RoutedInputRecord,
)
from tests.projects.dispatch_support import KEY, backend, dispatcher, link, request, seed


def step(origin, step_id: str, mode: str = "next_turn", **changes):
    return {**request(origin, mode), "step_id": step_id, **changes}


async def test_stopped_next_turns_never_exhaust_the_session(tmp_path: Path) -> None:
    queue = DestinationRoutedQueue(backend(tmp_path))
    origin = await seed(queue.backend)
    store = WorkStore(tmp_path / "work.db", owner_store_id=origin.store_identity)
    await link(store, origin)
    service = dispatcher(store, queue, "next_turn")
    actions = []
    for i in range(4):
        result = await service.confirm_dispatch(operation_id=f"op{i}", **step(origin, f"s{i}"))
        assert result["status"] == "queued"
        row = await queue.release_next_eligible(
            KEY,
            settled_predecessor="turn_4",
            stopped=True,
            pre_release_gate=service.pre_release_gate,
        )
        assert row and row.status == "held"
        actions.append(result["action_id"])
    with pytest.raises(DispatchError, match="capacity_exceeded"):
        await service.confirm_dispatch(operation_id="op4", **step(origin, "s4"))
    withdrawn = await service.withdraw_dispatch(
        operation_id="w0", project_id="p", action_id=actions[0]
    )
    assert withdrawn["status"] == "withdrawn"
    receipt = queue.lookup_receipt(KEY, actions[0])
    assert receipt and receipt.status == "withdrawn" and not receipt.admitted_turn_id
    result = await service.confirm_dispatch(operation_id="op5", **step(origin, "s4"))
    assert result["status"] == "queued"


async def test_unconfirmed_start_blocks_until_marked_not_sent(tmp_path: Path) -> None:
    woken: list[RoutedInputRecord] = []
    queue = DestinationRoutedQueue(backend(tmp_path), wake_turn=woken.append)
    origin = await seed(queue.backend)
    store = WorkStore(tmp_path / "work.db", owner_store_id=origin.store_identity)
    await link(store, origin)
    service = dispatcher(store, queue, "start")
    service.capabilities = DispatchCapabilities(start=True, next_turn=True)
    first = await service.confirm_dispatch(operation_id="a", **step(origin, "s1", "start"))
    assert first["status"] == "authorized" and len(woken) == 1
    # The worker was lost before any consumption evidence: genuinely ambiguous.
    queue.mark_uncertain(woken[0])
    with pytest.raises(DispatchError, match="worker_busy"):
        await service.confirm_dispatch(operation_id="b", **step(origin, "s2", "start"))
    queued = await service.confirm_dispatch(operation_id="n", **step(origin, "n"))
    assert queued["status"] == "queued"
    gate = service.pre_release_gate
    assert (
        await queue.release_next_eligible(KEY, settled_predecessor="turn_4", pre_release_gate=gate)
        is None
    )
    plain = await service.withdraw_dispatch(
        operation_id="w1", project_id="p", action_id=first["action_id"]
    )
    assert plain["status"] == "unconfirmed" and plain["reconciliation_requested"]
    marked = await service.withdraw_dispatch(
        operation_id="w2", project_id="p", action_id=first["action_id"], acknowledge_uncertain=True
    )
    assert marked["status"] == "withdrawn" and marked["delivery_label"] == "Marked not sent"
    replay = await service.withdraw_dispatch(
        operation_id="w2", project_id="p", action_id=first["action_id"], acknowledge_uncertain=True
    )
    assert replay["replayed"] and replay["status"] == "withdrawn"
    released = await queue.release_next_eligible(
        KEY, settled_predecessor="turn_4", pre_release_gate=gate
    )
    assert released and released.status == "authorized"
    # The acknowledged attempt is never woken again.
    assert [row.action_id for row in woken] == [first["action_id"], queued["action_id"]]


async def test_failed_steer_never_strands_queued_next_turn(tmp_path: Path) -> None:
    from kohaku.agent.loop import AgentLoop
    from kohaku.agent.tools.exec_session import ExecSessionManager
    from kohaku.config.schema import Config
    from kohaku.projects import ProjectsInvalidationCoordinator
    from kohaku.projects.gateway_dispatch import GatewayDispatch

    destination = backend(tmp_path)
    origin = await seed(destination)
    store = WorkStore(tmp_path / "work.db", owner_store_id=origin.store_identity)
    await link(store, origin)
    agent = Mock(spec=AgentLoop)
    agent.sessions = Mock(routed_backend=destination)
    agent.run_control = Mock()
    agent.run_control.enqueue_steer = AsyncMock(return_value=False)
    agent.run_control.active_run.return_value = SimpleNamespace(
        run_id="run", turn_id="turn_5", can_steer=True, cancel_requested=False
    )
    agent.pending_approvals_for_key.return_value = []
    config = Config()
    config.superagent.dispatch.steer = True
    config.superagent.dispatch.next_turn = True
    runtime = GatewayDispatch(
        store, agent, config, ExecSessionManager(), Mock(spec=ProjectsInvalidationCoordinator)
    )
    service = runtime.dispatcher
    service.source_reader = None
    service.on_queued = None
    service.writers = lambda: WriterInventory({"a": destination.sessions_dir})
    try:
        async with acquire_execution(destination, KEY, run_id="run") as owner:
            owner.begin_root_turn(turn_id="turn_5")
            steer = await service.confirm_dispatch(
                operation_id="steer", **step(origin, "s", "steer", target_turn_id="turn_5")
            )
            queued = await service.confirm_dispatch(
                operation_id="next", **step(origin, "n", predecessor_turn_id="turn_5")
            )
            owner.record_root_turn_settlement("completed")
        assert steer["status"] == "unconfirmed" and queued["status"] == "queued"
        agent.run_control.enqueue_steer.assert_awaited_once()
        # The authorized copy is not left behind for settlement to act on.
        assert runtime.followups == {}
        await runtime.settle(KEY, "turn_5", True)
        async with asyncio.timeout(5):
            while runtime.tasks:
                await asyncio.gather(*runtime.tasks)
        receipt = runtime.queue.lookup_receipt(KEY, queued["action_id"])
        assert receipt and receipt.status != "queued" and receipt.admitted_turn_id
        agent.execute_turn.assert_awaited_once()
        steer_receipt = runtime.queue.lookup_receipt(KEY, steer["action_id"])
        assert steer_receipt and steer_receipt.hold_reason == "delivery_uncertain"
        # The owner exit closes the ambiguous steer without resending it.
        marked = await service.withdraw_dispatch(
            operation_id="ack",
            project_id="p",
            action_id=steer["action_id"],
            acknowledge_uncertain=True,
        )
        assert marked["status"] == "withdrawn"
        agent.run_control.enqueue_steer.assert_awaited_once()
    finally:
        await runtime.close()


async def test_steer_delivery_exception_drops_followup(tmp_path: Path) -> None:
    from kohaku.agent.loop import AgentLoop
    from kohaku.agent.tools.exec_session import ExecSessionManager
    from kohaku.config.schema import Config
    from kohaku.projects import ProjectsInvalidationCoordinator
    from kohaku.projects.gateway_dispatch import GatewayDispatch

    destination = backend(tmp_path)
    origin = await seed(destination)
    agent = Mock(spec=AgentLoop)
    agent.sessions = Mock(routed_backend=destination)
    agent.run_control = Mock()
    agent.run_control.enqueue_steer = AsyncMock(side_effect=RuntimeError("mailbox closed"))
    runtime = GatewayDispatch(
        WorkStore(tmp_path / "work.db", owner_store_id=origin.store_identity),
        agent,
        Config(),
        ExecSessionManager(),
        Mock(spec=ProjectsInvalidationCoordinator),
    )
    row = RoutedInputRecord(
        action_id="s",
        owner_id="owner",
        session_key=KEY,
        source_origin=InputAttemptSource(**origin.model_dump()),
        mode="steer",
        instruction="Draft cost",
        payload_digest="d",
        target_run_id="run",
        target_turn_id="turn_5",
        followup_id=uuid4().hex,
    )
    with pytest.raises(RuntimeError):
        await runtime.steer(row)
    assert runtime.followups == {}


@pytest.mark.parametrize("change", ["owner", "digest", "receipt", "binding", "duplicate"])
async def test_quarantine_owner_exit_preserves_suspect_ledger(tmp_path: Path, change: str) -> None:
    queue = DestinationRoutedQueue(backend(tmp_path))
    origin = await seed(queue.backend)
    store = WorkStore(tmp_path / "work.db", owner_store_id=origin.store_identity)
    await link(store, origin)
    service = dispatcher(store, queue, "next_turn")
    sent = await service.confirm_dispatch(operation_id="first", **request(origin))
    row = queue.lookup_receipt(KEY, sent["action_id"])
    assert row
    updates = {
        "owner": {"owner_id": "another"}, "digest": {"payload_digest": "different"},
        "receipt": {"receipt_id": "different"},
        "binding": {"one_action_model_binding": OneActionModelBinding(
            preset="other", provider="p", model="m", locality="local", config_fingerprint="f")},
    }
    with queue.backend.locked_session_files():
        queue._save([row, row] if change == "duplicate" else [row.model_copy(update=updates[change])])
    suspect = queue.path.read_bytes()
    (view,) = await service.list_active_dispatches("p")
    assert (view["status"], view["hold_reason"], view["receipt"]) == ("unconfirmed", "receipt_mismatch", None)
    with pytest.raises(DispatchError, match="receipt_mismatch"):
        await service.withdraw_dispatch(operation_id="plain", project_id="p", action_id=row.action_id)
    with pytest.raises(DispatchError, match="duplicate_step_claim"):
        await service.confirm_dispatch(operation_id="blocked", **request(origin))
    closed = await service.withdraw_dispatch(
        operation_id="ack", project_id="p", action_id=row.action_id, acknowledge_uncertain=True,
    )
    assert (closed["status"], closed["delivery_label"]) == ("withdrawn", "Marked not sent")
    assert queue.path.read_bytes() == suspect
    assert await service.list_active_dispatches("p") == []
    assert await store.run_read(lambda c: c.execute(
        "SELECT claim_state FROM dispatch_attempts WHERE action_id=?", (row.action_id,),
    ).fetchone()[0]) == "released"
    # Closing only the quarantined claim permits a new claim without erasing evidence.
    fresh = await service.confirm_dispatch(operation_id="fresh", **request(origin))
    assert fresh["status"] == "queued" and fresh["action_id"] != row.action_id


@pytest.mark.parametrize("terminal", ["withdrawn", "rejected"])
async def test_terminal_release_is_lazy_and_idempotent(tmp_path: Path, terminal: str) -> None:
    queue = DestinationRoutedQueue(backend(tmp_path))
    origin = await seed(queue.backend)
    store = WorkStore(tmp_path / "work.db", owner_store_id=origin.store_identity)
    await link(store, origin)
    service = dispatcher(store, queue, "next_turn")
    sent = await service.confirm_dispatch(operation_id="first", **request(origin))
    row = queue.lookup_receipt(KEY, sent["action_id"])
    assert row
    queue._transition(row, terminal)
    # A fresh confirmation itself reconciles the requested step, without opening its page.
    fresh = await service.confirm_dispatch(operation_id="fresh", **request(origin))
    assert fresh["status"] == "queued"
    for _ in range(2):
        assert [r["action_id"] for r in await service.list_active_dispatches("p")] == [fresh["action_id"]]
    assert await store.run_read(lambda c: c.execute(
        "SELECT claim_state,status FROM dispatch_attempts WHERE action_id=?", (row.action_id,),
    ).fetchone()[0]) == "released"


async def test_consumed_retains_step_claim_but_frees_capacity(tmp_path: Path) -> None:
    queue = DestinationRoutedQueue(backend(tmp_path), max_pending_per_session=1)
    origin = await seed(queue.backend)
    store = WorkStore(tmp_path / "work.db", owner_store_id=origin.store_identity)
    await link(store, origin)
    service = dispatcher(store, queue, "start")
    first = await service.confirm_dispatch(operation_id="first", **request(origin, "start"))
    receipt = queue.lookup_receipt(KEY, first["action_id"])
    assert receipt and receipt.admitted_turn_id
    queue.confirm_consumed(KEY, receipt.action_id, delivery_id=receipt.admitted_turn_id)
    (view,) = await service.list_active_dispatches("p")
    assert view["status"] == "consumed"
    assert await store.run_read(lambda c: tuple(c.execute(
        "SELECT status,claim_state,authorization_possible,destination_receipt_json FROM dispatch_attempts"
    ).fetchone())) == ("claimed", "active", 1, None)
    with pytest.raises(DispatchError, match="duplicate_step_claim"):
        await service.confirm_dispatch(operation_id="blocked", **request(origin, "start"))
    second = await service.confirm_dispatch(operation_id="next", **step(origin, "another", "start"))
    assert second["status"] == "authorized"


async def test_followup_consumption_is_synchronous_and_keeps_mapping_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kohaku.agent.loop import AgentLoop
    from kohaku.agent.tools.exec_session import ExecSessionManager
    from kohaku.config.schema import Config
    from kohaku.projects import ProjectsInvalidationCoordinator
    from kohaku.projects.gateway_dispatch import GatewayDispatch

    destination = backend(tmp_path)
    origin = await seed(destination)
    agent = Mock(spec=AgentLoop)
    agent.sessions = Mock(routed_backend=destination)
    invalidator = Mock(spec=ProjectsInvalidationCoordinator)
    runtime = GatewayDispatch(
        WorkStore(tmp_path / "work.db", owner_store_id=origin.store_identity),
        agent, Config(), ExecSessionManager(), invalidator,
    )
    row = RoutedInputRecord(
        action_id="action", owner_id="owner", session_key=KEY,
        source_origin=InputAttemptSource(**origin.model_dump()), mode="steer", instruction="Draft",
        payload_digest="digest", status="authorized", followup_id="follow", admitted_turn_id="turn",
    )
    with destination.locked_session_files():
        runtime.queue._save([row])
    runtime.followups["follow"] = row
    original = runtime.queue._save

    def fail(_rows):
        raise OSError("fsync failed")

    monkeypatch.setattr(runtime.queue, "_save", fail)
    # The agent loop's acknowledgement callback never sees the storage failure.
    runtime.followups_consumed(KEY, ("follow",))
    assert runtime.followups == {"follow": row} and not runtime.tasks
    assert runtime.queue.lookup_receipt(KEY, "action").status == "authorized"
    invalidator.notify_work_changed.assert_not_called()
    monkeypatch.setattr(runtime.queue, "_save", original)
    runtime.followups_consumed(KEY, ("follow",))
    assert runtime.queue.lookup_receipt(KEY, "action").status == "consumed"
    assert runtime.followups == {} and not runtime.tasks
    invalidator.notify_work_changed.assert_called_once_with(session_key=KEY)


async def test_read_uses_one_snapshot_and_missing_is_never_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = DestinationRoutedQueue(backend(tmp_path))
    origin = await seed(queue.backend)
    store = WorkStore(tmp_path / "work.db", owner_store_id=origin.store_identity)
    await link(store, origin)
    service = dispatcher(store, queue, "next_turn")
    for i in range(3):
        await service.confirm_dispatch(operation_id=f"op{i}", **step(origin, f"s{i}"))
    reads = Mock(wraps=queue._read)
    monkeypatch.setattr(queue, "_read", reads)
    assert len(await service.list_active_dispatches("p")) == 3
    assert reads.call_count == 1
    with queue.backend.locked_session_files():
        queue._save([])
    views = await service.list_active_dispatches("p")
    assert {r["status"] for r in views} == {"unconfirmed"}
    assert await store.run_read(lambda c: c.execute(
        "SELECT count(*) FROM dispatch_attempts WHERE claim_state='active'"
    ).fetchone()[0]) == 3
    queue.path.write_text("{")
    await service.reconcile_all_pending()
    assert {r["status"] for r in await service.list_active_dispatches("p")} == {"unconfirmed"}
    assert queue.path.read_text() == "{"


@pytest.mark.parametrize("after_effect", [False, True])
async def test_withdraw_retry_finishes_interrupted_effect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, after_effect: bool,
) -> None:
    queue = DestinationRoutedQueue(backend(tmp_path))
    origin = await seed(queue.backend)
    store = WorkStore(tmp_path / "work.db", owner_store_id=origin.store_identity)
    await link(store, origin)
    service = dispatcher(store, queue, "next_turn")
    sent = await service.confirm_dispatch(operation_id="first", **request(origin))
    withdraw = queue.withdraw_action

    def fail(*args, **kwargs):
        if after_effect:
            withdraw(*args, **kwargs)
        raise OSError("exit interrupted")

    monkeypatch.setattr(queue, "withdraw_action", fail)
    args = dict(operation_id="exit", project_id="p", action_id=sent["action_id"])
    with pytest.raises(OSError, match="exit interrupted"):
        await service.withdraw_dispatch(**args)
    monkeypatch.setattr(queue, "withdraw_action", withdraw)
    result = await service.withdraw_dispatch(**args)
    assert result["replayed"] and result["status"] == "withdrawn"
    assert await service.list_active_dispatches("p") == []
    assert (await service.confirm_dispatch(operation_id="fresh", **request(origin)))["status"] == "queued"


async def test_completed_plain_withdrawal_never_cancels_later_uncertainty(tmp_path: Path) -> None:
    queue = DestinationRoutedQueue(backend(tmp_path))
    origin = await seed(queue.backend)
    store = WorkStore(tmp_path / "work.db", owner_store_id=origin.store_identity)
    await link(store, origin)
    service = dispatcher(store, queue, "start")
    sent = await service.confirm_dispatch(operation_id="first", **request(origin, "start"))
    args = dict(operation_id="exit", project_id="p", action_id=sent["action_id"])
    assert (await service.withdraw_dispatch(**args))["status"] == "authorized"
    row = queue.lookup_receipt(KEY, sent["action_id"])
    assert row
    queue.mark_uncertain(row)
    assert (await service.withdraw_dispatch(**args))["status"] == "unconfirmed"
    assert queue.lookup_receipt(KEY, row.action_id).status == "unconfirmed"


@pytest.mark.parametrize("contradiction", ["consumed", "mismatch"])
async def test_historical_released_attempt_never_reactivates_or_fences_successor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contradiction: str,
) -> None:
    queue = DestinationRoutedQueue(backend(tmp_path))
    origin = await seed(queue.backend)
    store = WorkStore(tmp_path / "work.db", owner_store_id=origin.store_identity)
    await link(store, origin)
    service = dispatcher(store, queue, "next_turn")
    prior = await service.confirm_dispatch(operation_id="prior", **request(origin))
    old = queue.lookup_receipt(KEY, prior["action_id"])
    assert old
    queue.withdraw_action(KEY, old.action_id)
    fresh = await service.confirm_dispatch(operation_id="fresh", **request(origin))
    await store.run_write(lambda c: c.execute(
        "UPDATE dispatch_attempts SET status='withdrawn',receipt_check='pending' WHERE action_id=?",
        (old.action_id,),
    ).rowcount)
    with queue.backend.locked_session_files():
        records = queue._read()
        suspect = old.model_copy(update={"status": "consumed"} if contradiction == "consumed" else {"owner_id": "other"})
        queue._save([suspect if r.action_id == old.action_id else r for r in records])
    reads = Mock(wraps=queue._read)
    monkeypatch.setattr(queue, "_read", reads)
    for name in ("submit_start", "submit_steer", "release_next_eligible"):
        monkeypatch.setattr(queue, name, AsyncMock(side_effect=AssertionError("startup attempted work")))
    wake = Mock(side_effect=AssertionError("startup woke work"))
    queue.wake_turn = wake
    monkeypatch.setattr(service, "pre_release_gate", AsyncMock(side_effect=AssertionError("startup called gate")))
    await service.reconcile_all_pending(interrupt_delivery=True)
    assert reads.call_count == 1
    state = await store.run_read(lambda c: [tuple(r) for r in c.execute(
        "SELECT action_id,claim_state,review_flagged FROM dispatch_attempts ORDER BY created_at"
    )])
    assert state == [(old.action_id, "released", 1), (fresh["action_id"], "active", 0)]
    assert queue.lookup_receipt(KEY, old.action_id) == suspect
    before = await store.run_read(lambda c: [tuple(r) for r in c.execute("SELECT * FROM dispatch_attempts")])
    await service.reconcile_all_pending(interrupt_delivery=True)
    assert await store.run_read(lambda c: [tuple(r) for r in c.execute("SELECT * FROM dispatch_attempts")]) == before
    await service.withdraw_dispatch(operation_id="exit", project_id="p", action_id=fresh["action_id"])
    assert (await service.confirm_dispatch(operation_id="third", **request(origin)))["status"] == "queued"
    wake.assert_not_called()


async def test_correction_flags_authorization_even_after_owner_releases_claim(tmp_path: Path) -> None:
    from kohaku.projects import ProjectsMutationService

    queue = DestinationRoutedQueue(backend(tmp_path))
    origin = await seed(queue.backend)
    store = WorkStore(tmp_path / "work.db", owner_store_id=origin.store_identity)
    await link(store, origin)
    service = dispatcher(store, queue, "start")
    sent = await service.confirm_dispatch(operation_id="first", **request(origin, "start"))
    row = queue.lookup_receipt(KEY, sent["action_id"])
    assert row
    queue.mark_uncertain(row)
    await service.withdraw_dispatch(
        operation_id="ack", project_id="p", action_id=row.action_id, acknowledge_uncertain=True,
    )
    await ProjectsMutationService(store).correct_decision(
        operation_id="correction", project_id="p", decision_entry_id="budget",
        expected_revision=1, new_value="RM 22,000",
    )
    assert await store.run_read(lambda c: tuple(c.execute(
        "SELECT authorization_possible,review_flagged,claim_state,status FROM dispatch_attempts"
    ).fetchone())) == (1, 1, "released", "claimed")


async def test_missing_held_receipt_requires_quarantine_acknowledgment(tmp_path: Path) -> None:
    queue = DestinationRoutedQueue(backend(tmp_path))
    origin = await seed(queue.backend)
    store = WorkStore(tmp_path / "work.db", owner_store_id=origin.store_identity)
    await link(store, origin)
    service = dispatcher(store, queue, "next_turn")
    sent = await service.confirm_dispatch(operation_id="first", **request(origin))
    await service._hold_failed_gate(sent["action_id"], "Held · authorization timed out")
    with queue.backend.locked_session_files():
        queue._save([])
    (view,) = await service.list_active_dispatches("p")
    assert view["status"] == "unconfirmed"
    result = await service.withdraw_dispatch(
        operation_id="plain", project_id="p", action_id=sent["action_id"],
    )
    assert result["status"] == "unconfirmed"
    assert await store.run_read(lambda c: c.execute(
        "SELECT claim_state FROM dispatch_attempts"
    ).fetchone()[0]) == "active"
    await service.reconcile_all_pending()
    (view,) = await service.list_active_dispatches("p")
    assert view["hold_reason"] == "receipt_mismatch"
    closed = await service.withdraw_dispatch(
        operation_id="ack", project_id="p", action_id=sent["action_id"], acknowledge_uncertain=True,
    )
    assert closed["status"] == "withdrawn"
