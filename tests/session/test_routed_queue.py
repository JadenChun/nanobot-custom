"""WP-11 tests against canonical file-backed sessions."""

import asyncio
import hashlib
from unittest.mock import Mock

import pytest

from kohaku.agent.loop import AgentLoop, TurnContext
from kohaku.session.execution_owner import acquire_execution
from kohaku.session.input_attempt import InputAttemptConflictError, RoutedActionEvidence
from kohaku.session.manager import JsonlSessionStore, Session
from kohaku.session.next_turn_preferences import read_preferences, update_preferences
from kohaku.session.routed_queue import (
    CapacityExceededError,
    DestinationRoutedQueue,
    OneActionModelBinding,
    PreReleaseDecision,
    SourceOrigin,
)


def seed(store, key):
    session = Session(key)
    store.save(session)
    snapshot = store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    return dict(
        session_key=key,
        owner_id="owner",
        source_origin=SourceOrigin.from_state(snapshot.state),
        instruction="private instruction",
        payload_digest=hashlib.sha256(b"private instruction").hexdigest(),
    )


@pytest.fixture
def destination(tmp_path):
    store = JsonlSessionStore(tmp_path / "workspace", sessions_root=tmp_path / "private")
    return DestinationRoutedQueue(store), seed(store, "websocket:target")


async def allow(row):
    return PreReleaseDecision(True, "authorized")


async def settle(store, key, disposition="completed"):
    async with acquire_execution(store, key, run_id="run") as owner:
        owner.begin_root_turn(turn_id="turn")
        owner.record_root_turn_settlement(disposition)


def enqueue(q, args, action="a"):
    return q.enqueue_next_turn(**args, action_id=action, predecessor_turn_id="turn")


async def test_start(destination):
    q, args = destination
    key = args["session_key"]
    async with acquire_execution(q.backend, key, run_id="busy"):
        busy = await q.submit_start(**args, action_id="busy", pre_release_gate=allow)
        assert busy.status == "rejected" and busy.mode == "start"
    row = await q.submit_start(**args, action_id="a", pre_release_gate=allow)
    assert row.status == "authorized" and row.admitted_turn_id
    assert await q.submit_start(**args, action_id="a", pre_release_gate=allow) == row
    assert q.withdraw_action(key, "a") == row
    assert q.confirm_consumed(key, "a", delivery_id=row.admitted_turn_id).status == "consumed"
    assert q.withdraw_action(key, "a").status == "consumed"
    with pytest.raises(ValueError):
        await q.submit_start(
            **{**args, "instruction": "changed"}, action_id="a", pre_release_gate=allow
        )
    other = seed(q.backend, "websocket:other")
    bad = await q.submit_start(
        **{**args, "source_origin": other["source_origin"]}, action_id="x", pre_release_gate=allow
    )
    assert bad.status == "rejected"


@pytest.mark.parametrize(
    "run,turn,capable,accepted,status",
    [
        ("run", "turn", True, True, "authorized"),
        ("run", "turn", True, False, "unconfirmed"),
        ("stale", "turn", True, True, "rejected"),
        ("run", "stale", True, True, "rejected"),
        ("run", "turn", False, True, "rejected"),
    ],
)
async def test_steer(destination, run, turn, capable, accepted, status):
    q, args = destination
    key = args["session_key"]
    sent = []

    async def deliver(row):
        assert q.lookup_receipt(key, "s") == row
        sent.append(row.followup_id)
        return accepted

    q.active_steer = lambda key: ("run", "turn") if capable else None
    q.deliver_steer = deliver
    async with acquire_execution(q.backend, key, run_id="run") as owner:
        owner.begin_root_turn(turn_id="turn")
        kwargs = dict(
            **args,
            action_id="s",
            target_run_id=run,
            target_turn_id=turn,
            followup_id="follow",
            pre_release_gate=allow,
        )
        row = await q.submit_steer(**kwargs)
        assert row.mode == "steer" and row.status == status
        assert await q.submit_steer(**kwargs) == row
        assert sent == ([] if status == "rejected" else ["follow"])
        assert q.withdraw_action(key, "s") == row
        if sent:
            consumed = q.confirm_consumed(key, "s", delivery_id="follow")
            assert consumed.status == "consumed" and consumed.followup_id == "follow"


async def test_restart_gate_and_withdrawal(destination, tmp_path):
    q, args = destination
    key = args["session_key"]
    async with acquire_execution(q.backend, key, run_id="run") as owner:
        owner.begin_root_turn(turn_id="turn")
        first = enqueue(q, args)
        second = enqueue(q, args, "second")
        assert second.order_index > first.order_index
        assert q.path.stat().st_mode & 0o777 == 0o600
        assert q.withdraw_action(key, "a").status == "withdrawn"
        owner.record_root_turn_settlement("completed")
    reopened = DestinationRoutedQueue(
        JsonlSessionStore(tmp_path / "workspace", sessions_root=tmp_path / "private")
    )
    assert reopened.lookup_receipt(key, "second") == second
    entered = asyncio.Event()
    finish = asyncio.Event()

    async def gate(row):
        assert row.order_index == second.order_index
        entered.set()
        await finish.wait()
        return await allow(row)

    task = asyncio.create_task(
        reopened.release_next_eligible(key, settled_predecessor="turn", pre_release_gate=gate)
    )
    await asyncio.wait_for(entered.wait(), 2)
    assert q.withdraw_action(key, "second").status == "unconfirmed"
    assert (
        await q.release_next_eligible(key, settled_predecessor="turn", pre_release_gate=allow)
        is None
    )
    finish.set()
    result = await task
    assert result.status == "authorized" and result.admitted_turn_id
    assert q.lookup_receipt(key, "second") == result


@pytest.mark.parametrize(
    "case", ["stopped", "direct_input_intervened", "missing", "failed", "replacement", "correction"]
)
async def test_hold(destination, case):
    q, args = destination
    key = args["session_key"]
    enqueue(q, args)
    if case == "replacement":
        assert q.backend.delete(key)
        seed(q.backend, key)
    elif case != "missing":
        await settle(q.backend, key, "failed" if case == "failed" else "completed")

    async def deny(row):
        assert case == "correction"
        return PreReleaseDecision(False, "held", "changed", True)

    result = await q.release_next_eligible(
        key,
        settled_predecessor="turn",
        pre_release_gate=deny,
        stopped=case == "stopped",
        direct_input_intervened=case == "direct_input_intervened",
    )
    assert result.status == "held"
    assert result.review_flagged == (case == "correction")


def test_bounds_and_evidence(destination):
    q, args = destination
    q = DestinationRoutedQueue(q.backend, max_pending_per_owner=1, max_pending_per_session=1)
    row = enqueue(q, args)
    evidence = row.evidence()
    assert RoutedActionEvidence.parse_evidence(evidence.evidence()) == evidence
    assert args["instruction"] not in str(evidence.evidence())
    with pytest.raises(InputAttemptConflictError):
        RoutedActionEvidence.parse_evidence({**evidence.evidence(), "instruction": "extra"})
    with pytest.raises(CapacityExceededError, match="owner"):
        enqueue(q, seed(q.backend, "websocket:other"), "b")
    with pytest.raises(CapacityExceededError, match="session"):
        enqueue(q, {**args, "owner_id": "other"}, "c")
    q.withdraw_action(args["session_key"], "a")
    assert enqueue(q, args, "c").status == "queued"


@pytest.mark.parametrize("directory", [True, False])
def test_symlink(destination, tmp_path, directory):
    q, args = destination
    if directory:
        q.path.parent.rename(tmp_path / "original-locks")
        q.path.parent.symlink_to(tmp_path)
    else:
        q.path.parent.mkdir(exist_ok=True)
        q.path.symlink_to(tmp_path / "absent")
    with pytest.raises(ValueError):
        enqueue(q, args)


async def test_binding(destination):
    q, args = destination
    key = args["session_key"]
    prefs = update_preferences(q.backend, key, {"model_preset": "newer"})
    binding = OneActionModelBinding(
        preset="once",
        provider="local",
        model="model",
        locality="local",
        config_fingerprint="sha256:abc",
    )
    row = await q.submit_start(
        **args, action_id="a", one_action_model_binding=binding, pre_release_gate=allow
    )
    loop = Mock(spec=AgentLoop)
    loop.runtime_resolver = Mock()
    runtime = loop.runtime_resolver.resolve_preset.return_value
    runtime.model = "model"
    runtime.provider.provider_name = "local"
    ctx = Mock(
        spec=TurnContext,
        one_action_model_binding=q.lookup_receipt(key, row.action_id).one_action_model_binding,
    )
    AgentLoop._admit_turn_preferences(loop, ctx)
    assert ctx.runtime is runtime
    loop.runtime_resolver.resolve_preset.assert_called_once_with("once", exact=True)
    loop.admit_next_turn_workspace_scope.assert_not_called()
    assert prefs and read_preferences(q.backend, key) == prefs
    runtime.model = "changed"
    with pytest.raises(ValueError):
        AgentLoop._admit_turn_preferences(loop, ctx)


async def test_real_turn_preserves_newer_direct_selection(tmp_path, monkeypatch):
    from kohaku.agent.turn import DeliveryTarget, TurnRequest, TurnSource
    from kohaku.config.schema import Config, ModelPresetConfig
    from kohaku.providers.base import LLMProvider, LLMResponse
    from kohaku.providers.factory import ProviderSnapshot
    from kohaku.runtime_composition import RuntimeComposition

    class Provider(LLMProvider):
        async def chat(self, messages, tools=None, model=None, **kwargs):
            return LLMResponse(content=f"from {model}", finish_reason="stop")

        def get_default_model(self):
            return "openai/gpt-4.1"

    provider = Provider(provider_name="openai")
    monkeypatch.setattr("kohaku.providers.factory.make_provider", lambda config: provider)
    config = Config()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    config.agents.defaults.workspace = str(workspace)
    config.model_presets = {
        name: ModelPresetConfig(provider="openai", model=model, context_window_tokens=16000)
        for name, model in [("once", "openai/gpt-4.1"), ("direct", "openai/o3")]
    }
    composition = RuntimeComposition.define(config, sessions_root=tmp_path / "sessions")
    handle = await composition.acquire()
    try:
        loop = handle.agent
        loop.runtime_resolver._preset_snapshot_loader = lambda name: ProviderSnapshot(
            provider=provider,
            model=config.model_presets[name].model,
            context_window_tokens=16000,
            signature=(name,),
        )
        key = "websocket:target"

        def request(turn):
            return TurnRequest(
                content="hello",
                session_key=key,
                source=TurnSource.GATEWAY,
                route=DeliveryTarget(channel="websocket", chat_id="target"),
                metadata={"webui": True, "webui_turn_id": turn},
            )

        loop.set_session_model_preset(key, "once")
        await loop.execute_turn(request("initial"))
        backend = handle.sessions.source_backend(key)
        assert backend
        q = DestinationRoutedQueue(backend)
        binding = OneActionModelBinding(
            preset="once",
            provider="openai",
            model="openai/gpt-4.1",
            locality="cloud",
            config_fingerprint="sha256:abc",
        )
        row = await q.submit_start(
            action_id="action",
            session_key=key,
            owner_id="owner",
            source_origin=SourceOrigin.from_state(backend.source.load_source_snapshot(key).state),
            instruction="hello",
            payload_digest=hashlib.sha256(b"hello").hexdigest(),
            pre_release_gate=allow,
            one_action_model_binding=binding,
        )
        assert row.admitted_turn_id
        prefs = loop.set_next_turn_model_preset(key, "direct")
        result = await loop.execute_turn(
            request(row.admitted_turn_id), one_action_model_binding=row.one_action_model_binding
        )
        assert result.content == "from openai/gpt-4.1", result.error
        assert prefs and read_preferences(backend, key) == prefs
        q.confirm_consumed(key, "action", delivery_id=row.admitted_turn_id)
        direct = await loop.execute_turn(request("direct"))
        assert direct.content == "from openai/o3"
        assert read_preferences(backend, key) is None
    finally:
        await composition.aclose()


async def test_gate_interruption_never_replays(destination):
    q, args = destination
    key = args["session_key"]
    await settle(q.backend, key)
    enqueue(q, args)

    async def interrupted(row):
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await q.release_next_eligible(key, pre_release_gate=interrupted, settled_predecessor="turn")
    reopened = DestinationRoutedQueue(q.backend)
    # The turn wakes only after authorization, so an interrupted gate is a hold.
    held = reopened.lookup_receipt(key, "a")
    assert held.status == "held" and held.hold_reason == "gate_interrupted"
    assert not held.admitted_turn_id
    assert (
        await reopened.release_next_eligible(
            key, pre_release_gate=allow, settled_predecessor="turn"
        )
        is None
    )
    assert reopened.withdraw_action(key, "a").status == "withdrawn"


async def test_changed_steer_target_during_gate(destination):
    q, args = destination
    key = args["session_key"]
    q.active_steer = lambda key: ("run", "turn")

    async def replace_target(row):
        q.active_steer = lambda key: ("run", "replacement")
        return await allow(row)

    async def unexpected_delivery(row):
        pytest.fail("stale guidance reached delivery")

    q.deliver_steer = unexpected_delivery
    async with acquire_execution(q.backend, key, run_id="run") as owner:
        owner.begin_root_turn(turn_id="turn")
        row = await q.submit_steer(
            **args,
            action_id="s",
            target_run_id="run",
            target_turn_id="turn",
            pre_release_gate=replace_target,
        )
    assert row.status == "rejected" and row.mode == "steer"
    assert row.followup_id
    assert q.reconcile_session(key) == [row]


async def test_held_rows_are_withdrawable_and_free_capacity(destination):
    """Confirm next_turn, then Stop, four times: the owner can still free the session."""
    q, args = destination
    key = args["session_key"]
    for action in ("h0", "h1", "h2", "h3"):
        enqueue(q, args, action)
        held = await q.release_next_eligible(key, pre_release_gate=allow, stopped=True)
        assert held.status == "held" and held.hold_reason == "stopped"
    with pytest.raises(CapacityExceededError, match="session"):
        enqueue(q, args, "h4")
    withdrawn = q.withdraw_action(key, "h0")
    assert withdrawn.status == "withdrawn" and not withdrawn.admitted_turn_id
    assert enqueue(q, args, "h4").status == "queued"


async def test_unconfirmed_needs_explicit_owner_acknowledgement(destination):
    q, args = destination
    key = args["session_key"]
    woken = []
    q.wake_turn = woken.append
    first = await q.submit_start(**args, action_id="a", pre_release_gate=allow)
    assert first.status == "authorized" and woken == [first]
    # Authorized is never cancelled by a withdrawal or an acknowledgement.
    assert q.withdraw_action(key, "a", acknowledge_uncertain=True).status == "authorized"
    uncertain = q.mark_uncertain(first)
    assert uncertain.status == "unconfirmed"
    blocked = await q.submit_start(**args, action_id="b", pre_release_gate=allow)
    assert blocked.status == "rejected" and blocked.hold_reason == "busy"
    assert q.withdraw_action(key, "a").status == "unconfirmed"
    closed = q.withdraw_action(key, "a", acknowledge_uncertain=True)
    assert closed.status == "withdrawn" and closed.hold_reason == "marked_not_sent"
    assert q.withdraw_action(key, "a", acknowledge_uncertain=True) == closed
    with pytest.raises(ValueError):
        q.confirm_consumed(key, "a", delivery_id=first.admitted_turn_id)
    third = await q.submit_start(**args, action_id="c", pre_release_gate=allow)
    assert third.status == "authorized" and [r.action_id for r in woken] == ["a", "c"]


async def test_acknowledgement_wins_over_a_gate_still_running(destination):
    q, args = destination
    key = args["session_key"]
    woken = []
    q.wake_turn = woken.append
    entered, finish = asyncio.Event(), asyncio.Event()

    async def slow(row):
        entered.set()
        await finish.wait()
        return await allow(row)

    task = asyncio.create_task(q.submit_start(**args, action_id="a", pre_release_gate=slow))
    await asyncio.wait_for(entered.wait(), 2)
    assert q.withdraw_action(key, "a").status == "unconfirmed"
    assert q.withdraw_action(key, "a", acknowledge_uncertain=True).status == "withdrawn"
    finish.set()
    result = await task
    assert result.status == "withdrawn" and not result.admitted_turn_id and woken == []


async def test_stale_copy_transition_updates_the_durable_row(destination):
    q, args = destination
    key = args["session_key"]
    q.active_steer = lambda key: ("run", "turn")

    async def refuse(row):
        return False

    q.deliver_steer = refuse
    async with acquire_execution(q.backend, key, run_id="run") as owner:
        owner.begin_root_turn(turn_id="turn")
        seen = []

        async def capture(row):
            decision = await allow(row)
            seen.append(row)
            return decision

        row = await q.submit_steer(
            **args,
            action_id="s",
            target_run_id="run",
            target_turn_id="turn",
            pre_release_gate=capture,
        )
    assert row.status == "unconfirmed" and row.hold_reason == "delivery_uncertain"
    authorized = row.model_copy(update={"status": "authorized", "hold_reason": None})
    # A settlement holding the stale authorized copy neither raises nor rewrites.
    assert q.mark_uncertain(authorized) == row
    assert q._transition(seen[0], "held", "late").followup_id == row.followup_id
    assert q.lookup_receipt(key, "s").admitted_turn_id == row.admitted_turn_id
    with pytest.raises(ValueError, match="Unknown routed receipt"):
        q._transition(row.model_copy(update={"receipt_id": "missing"}), "held")


@pytest.mark.parametrize("allowed", [False, True])
async def test_late_gate_cannot_replace_authorization_or_wake_twice(destination, allowed):
    q, args = destination
    wakes = []
    q.wake_turn = wakes.append

    async def gate(row):
        # Another completion has already committed authorization while this gate awaited.
        q._transition(row, "authorized", admitted_turn_id="winner")
        return PreReleaseDecision(allowed, "authorized" if allowed else "held", "late refusal")

    row = await q.submit_start(**args, action_id="a", pre_release_gate=gate)
    assert (row.status, row.admitted_turn_id, row.hold_reason) == ("authorized", "winner", None)
    assert wakes == []
    assert q.lookup_receipt(args["session_key"], "a") == row


async def test_consumption_cannot_reopen_owner_acknowledged_withdrawal(destination):
    q, args = destination
    row = await q.submit_start(**args, action_id="a", pre_release_gate=allow)
    assert row.admitted_turn_id
    q.mark_uncertain(row)
    closed = q.withdraw_action(args["session_key"], "a", acknowledge_uncertain=True)
    with pytest.raises(ValueError, match="No delivery outstanding"):
        q.confirm_consumed(args["session_key"], "a", delivery_id=row.admitted_turn_id)
    assert q.lookup_receipt(args["session_key"], "a") == closed
