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
from kohaku.session.routed_queue import DestinationRoutedQueue, RoutedInputRecord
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
        await service.record_destination(row)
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
    await service.record_destination(queue.mark_uncertain(woken[0]))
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
