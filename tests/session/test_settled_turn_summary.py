"""Tests for session-generic durable last_settled_turn and browse verification."""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pytest

from kohaku.agent.loop import AgentLoop
from kohaku.agent.turn import DeliveryTarget, RunStatus, TurnRequest
from kohaku.bus.events import InboundMessage
from kohaku.bus.runtime_events import TurnCompleted
from kohaku.providers.base import LLMResponse
from kohaku.session.execution_owner import (
    ExecutionOwnershipError,
    acquire_execution,
)
from kohaku.session.input_attempt import (
    INPUT_ATTEMPT_METADATA_KEY,
    InputAttempt,
    InputAttemptSource,
    fingerprint,
    principal_tag,
)
from kohaku.session.persistence_metadata import (
    DURABLE_METADATA_KEYS,
    LAST_SETTLED_TURN_METADATA_KEY,
)
from kohaku.session.runtime_authority import DurableSessionAuthority
from kohaku.session.session_mode import SessionModeError, SessionModeResolver
from kohaku.session.source import SourceValidationError
from kohaku.session.source_store import (
    SettledTurnSummary,
    SourceSessionStore,
    parse_settled_turn_summary,
)
from kohaku.session.turn_writer import SourceTurnWriter
from tests.migration.test_local_runtime_activation import (
    _config,
    _running_composition,
    _ScriptedProvider,
)
from tests.session.test_source_store import candidate

KEY = "websocket:settled-turn"


@pytest.fixture(autouse=True)
def _projects_observation_enabled(monkeypatch):
    """The loop records settled root turns only when the gateway enables Projects."""
    monkeypatch.setattr(AgentLoop, "projects_observation_enabled", True)


@asynccontextmanager
async def _reopen_authority(config):
    lease = await DurableSessionAuthority(
        config.workspace_path,
        sessions_root=config.runtime_data_dir / "sessions",
    ).acquire()
    try:
        yield lease.manager
    finally:
        assert lease.close is not None
        await lease.close()


@asynccontextmanager
async def _managed(root: Path, *, verify_registered_modes: bool = True):
    workspace = root / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    if verify_registered_modes:
        lease = await DurableSessionAuthority(workspace, sessions_root=root / "sessions").acquire()
        try:
            yield lease.manager
        finally:
            assert lease.close is not None
            await lease.close()
    else:
        from kohaku.session.manager import SessionManager
        from kohaku.session.mode_storage import LifetimeWriterLease

        writer = LifetimeWriterLease(workspace, root / "sessions")
        writer.acquire()
        close_resolver = None

        def retain_close(action):
            nonlocal close_resolver
            close_resolver = action

        try:
            access = writer.issue_access(operator=False)
            manager = SessionManager(
                workspace,
                sessions_root=root / "sessions",
                _managed_access=access,
            )
            SessionManager.compose_session_modes(
                manager,
                lambda: SessionModeResolver,
                retain_close,
                operator=False,
                verify_registered_modes=False,
            )
            yield manager
        finally:
            if close_resolver is not None:
                close_resolver()
            writer.close()


@contextmanager
def _forbid_source_body(manager, monkeypatch, key: str = KEY):
    path = manager._get_session_path(key).stat()
    read = os.read

    def check_read(fd, length):
        target = os.fstat(fd)
        assert (target.st_dev, target.st_ino) != (path.st_dev, path.st_ino)
        return read(fd, length)

    def unexpected(*args, **kwargs):
        pytest.fail("browse loaded or parsed the source body")

    with monkeypatch.context() as patch:
        patch.setattr(os, "read", check_read)
        patch.setattr(SourceSessionStore, "_read_unlocked", unexpected)
        yield


def _seed(manager, key: str = KEY) -> None:
    assert manager.upsert_session_metadata(key, {"webui": True}, create_if_absent=True)


def test_session_package_contains_no_project_policy_identifiers() -> None:
    session_dir = Path(__file__).resolve().parents[2] / "kohaku" / "session"
    forbidden = ("project_id", "outcome_id", "assignment_id")
    for path in session_dir.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"{token} leaked into {path}"


async def test_completed_failed_stopped_interrupted_turns_survive_cold_reopen_without_body_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Completed turn via AgentLoop -> cold reopen -> header-only browse
    (tmp_path / "completed").mkdir(parents=True, exist_ok=True)
    config = _config(tmp_path / "completed")
    provider = _ScriptedProvider([LLMResponse(content="done")])
    async with _running_composition(config, provider, monkeypatch) as (handle, _):
        chat_id = "settled-completed"
        key = f"websocket:{chat_id}"
        assert handle.sessions.upsert_session_metadata(key, {"webui": True}, create_if_absent=True)
        result = await handle.agent.execute_turn(TurnRequest(
            content="Finish the task.",
            session_key=key,
            route=DeliveryTarget(channel="websocket", chat_id=chat_id),
            metadata={"webui": True, "webui_turn_id": "turn-completed"},
        ))
        assert result.status is RunStatus.COMPLETED
        snap = handle.sessions.source_backend(key).source.load_source_snapshot(key)
        expected_state = snap.state
        expected_count = len(snap.events)

    async with _reopen_authority(config) as manager:
        with _forbid_source_body(manager, monkeypatch, key):
            saved = manager.read_saved_source_metadata(key)
        assert saved is not None
        assert saved.recovery_required is False
        settled = saved.last_settled_turn
        assert isinstance(settled, SettledTurnSummary)
        assert settled.store_identity == expected_state.store_identity
        assert settled.session_key == key
        assert settled.incarnation == expected_state.incarnation
        assert settled.generation == expected_state.generation
        assert settled.turn_id == "turn-completed"
        assert settled.run_id == result.run_id
        assert settled.source_revision == expected_state.revision
        assert settled.event_count == expected_count
        assert settled.disposition == "completed"
        parsed_time = datetime.fromisoformat(settled.settled_at)
        assert parsed_time.tzinfo is timezone.utc or parsed_time.utcoffset() == timezone.utc.utcoffset(None)

    # 2. Failed turn via AgentLoop -> cold reopen -> disposition == "failed"
    (tmp_path / "failed").mkdir(parents=True, exist_ok=True)
    fail_config = _config(tmp_path / "failed")
    fail_provider = _ScriptedProvider([LLMResponse(content="provider boom", finish_reason="error")])
    async with _running_composition(fail_config, fail_provider, monkeypatch) as (handle, _):
        chat_id = "settled-failed"
        key = f"websocket:{chat_id}"
        assert handle.sessions.upsert_session_metadata(key, {"webui": True}, create_if_absent=True)
        failed = await handle.agent.execute_turn(TurnRequest(
            content="Run and fail.",
            session_key=key,
            route=DeliveryTarget(channel="websocket", chat_id=chat_id),
            metadata={"webui": True, "webui_turn_id": "turn-failed"},
        ))
        assert failed.status is RunStatus.ERROR
        fail_snap = handle.sessions.source_backend(key).source.load_source_snapshot(key)

    async with _reopen_authority(fail_config) as manager:
        with _forbid_source_body(manager, monkeypatch, key):
            saved = manager.read_saved_source_metadata(key)
        assert saved is not None and saved.last_settled_turn is not None
        assert saved.last_settled_turn.disposition == "failed"
        assert saved.last_settled_turn.turn_id == "turn-failed"
        assert saved.last_settled_turn.run_id == failed.run_id
        assert saved.last_settled_turn.event_count == len(fail_snap.events)
        assert saved.recovery_required is False

    # 3. Stopped turn via explicit Stop -> cold reopen -> disposition == "stopped"
    (tmp_path / "stopped").mkdir(parents=True, exist_ok=True)
    stop_config = _config(tmp_path / "stopped")
    stop_provider = _ScriptedProvider([], block_first=True)
    async with _running_composition(stop_config, stop_provider, monkeypatch) as (handle, _):
        chat_id = "settled-stopped"
        key = f"websocket:{chat_id}"
        assert handle.sessions.upsert_session_metadata(key, {"webui": True}, create_if_absent=True)
        completions: list[TurnCompleted] = []
        handle.bus.subscribe(completions.append, TurnCompleted)
        await handle.bus.publish_inbound(InboundMessage(
            channel="websocket",
            sender_id="webui",
            chat_id=chat_id,
            content="Work until stopped.",
            metadata={"webui": True, "webui_turn_id": "turn-stopped"},
        ))
        await asyncio.wait_for(stop_provider.first_started.wait(), timeout=5)
        target = handle.agent.stop_target_for_key(key)
        assert target is not None
        from tests.agent.test_original_chat_stop_target import stop_direct

        await stop_direct(handle.agent, target, chat_id=chat_id)
        async with asyncio.timeout(5):
            while not completions:
                await asyncio.sleep(0)
        assert completions[0].outcome == "cancelled"

    async with _reopen_authority(stop_config) as manager:
        with _forbid_source_body(manager, monkeypatch, key):
            saved = manager.read_saved_source_metadata(key)
        assert saved is not None and saved.last_settled_turn is not None
        assert saved.last_settled_turn.disposition == "stopped"
        assert saved.last_settled_turn.turn_id == "turn-stopped"
        assert saved.recovery_required is False

    # 4. Interrupted turn (external cancellation without explicit Stop) -> disposition == "interrupted"
    (tmp_path / "interrupted").mkdir(parents=True, exist_ok=True)
    int_config = _config(tmp_path / "interrupted")
    int_provider = _ScriptedProvider([], block_first=True)
    async with _running_composition(int_config, int_provider, monkeypatch) as (handle, _):
        chat_id = "settled-interrupted"
        key = f"websocket:{chat_id}"
        assert handle.sessions.upsert_session_metadata(key, {"webui": True}, create_if_absent=True)
        task = asyncio.create_task(handle.agent.execute_turn(TurnRequest(
            content="Interrupt mid-turn.",
            session_key=key,
            route=DeliveryTarget(channel="websocket", chat_id=chat_id),
            metadata={"webui": True, "webui_turn_id": "turn-interrupted"},
        )))
        await asyncio.wait_for(int_provider.first_started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    async with _reopen_authority(int_config) as manager:
        with _forbid_source_body(manager, monkeypatch, key):
            saved = manager.read_saved_source_metadata(key)
        assert saved is not None and saved.last_settled_turn is not None
        assert saved.last_settled_turn.disposition == "interrupted"
        assert saved.last_settled_turn.turn_id == "turn-interrupted"
        assert saved.recovery_required is False


async def test_close_mismatch_and_unresolved_effects_override_optimistic_turn_disposition(
    tmp_path: Path,
) -> None:
    async with _managed(tmp_path) as manager:
        _seed(manager)
        backend = manager._jsonl_store
        async with acquire_execution(backend, KEY, run_id="run-unresolved") as owner:
            writer = SourceTurnWriter(backend.source, owner, run_id="run-unresolved")
            writer.begin_root_turn(turn_id="turn-unresolved")
            writer.begin_tool_batch({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "exec", "arguments": "{}"}}],
            })
            # Even if a caller attempts optimistic settlement, a failed/unresolved writer refuses "completed".
            writer.owner.recovery_required = True
            with pytest.raises(SourceValidationError):
                writer.settle_root_turn("completed", turn_id="turn-unresolved")
            writer.settle_root_turn("stopped", turn_id="turn-unresolved")
        saved = manager.read_saved_source_metadata(KEY)
        assert saved is not None
        assert saved.recovery_required is True
        assert saved.last_settled_turn is not None
        assert saved.last_settled_turn.disposition == "interrupted"
        assert saved.last_settled_turn.turn_id == "turn-unresolved"

    # Interrupted quiesce() also forces close disposition to "interrupted".
    async with _managed(tmp_path / "quiesce") as manager:
        _seed(manager)
        backend = manager._jsonl_store
        started = asyncio.Event()
        release = asyncio.Event()

        async def child_effect() -> None:
            started.set()
            await release.wait()

        async def run_owner() -> None:
            async with acquire_execution(backend, KEY, run_id="run-quiesce") as owner:
                writer = SourceTurnWriter(backend.source, owner, run_id="run-quiesce")
                writer.append_message({"role": "user", "content": "hi"})
                writer.append_message({"role": "assistant", "content": "ok"})
                owner.track_task(asyncio.create_task(child_effect()))
                await started.wait()
                writer.settle_root_turn("completed", turn_id="turn-quiesce")

        task = asyncio.create_task(run_owner())
        await started.wait()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        saved = manager.read_saved_source_metadata(KEY)
        assert saved is not None and saved.last_settled_turn is not None
        assert saved.last_settled_turn.disposition == "interrupted"
        assert saved.last_settled_turn.turn_id == "turn-quiesce"


async def test_compaction_preserves_and_reset_and_fork_clear_settled_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _managed(tmp_path) as manager:
        _seed(manager)
        backend = manager._jsonl_store
        async with acquire_execution(backend, KEY, run_id="run-1") as owner:
            writer = SourceTurnWriter(backend.source, owner, run_id="run-1")
            writer.append_message({"role": "user", "content": "first"})
            writer.append_message({"role": "assistant", "content": "reply"})
            writer.settle_root_turn("completed", turn_id="turn-1")

        before = manager.read_saved_source_metadata(KEY)
        assert before is not None and before.last_settled_turn is not None

        # Compaction (context checkpoint + advance_consolidated) preserves last_settled_turn
        snap = backend.source.load_source_snapshot(KEY)
        compacted = backend.source.commit_context_checkpoint(KEY, snap.state, candidate(snap))
        advanced = backend.source.advance_consolidated(KEY, compacted.state, 2)
        assert advanced.state.revision > before.state.revision
        with _forbid_source_body(manager, monkeypatch):
            after_compact = manager.read_saved_source_metadata(KEY)
        assert after_compact is not None
        assert after_compact.last_settled_turn == before.last_settled_turn
        assert after_compact.state.same_origin(before.state)

        # Fork creates a new origin and clears inherited last_settled_turn
        fork_key = "websocket:forked-turn"
        assert manager.fork_session_before_user_index(KEY, fork_key, 1) is not None
        with _forbid_source_body(manager, monkeypatch, fork_key):
            fork_meta = manager.read_saved_source_metadata(fork_key)
        assert fork_meta is not None
        assert fork_meta.last_settled_turn is None
        assert not fork_meta.state.same_origin(before.state)
        # Source retains its settled turn.
        assert manager.read_saved_source_metadata(KEY).last_settled_turn == before.last_settled_turn

        # Reset advances generation and clears inherited last_settled_turn
        assert manager.reset_session(KEY) is not None
        with _forbid_source_body(manager, monkeypatch):
            after_reset = manager.read_saved_source_metadata(KEY)
        assert after_reset is not None
        assert after_reset.last_settled_turn is None
        assert after_reset.state.generation == before.state.generation + 1
        raw_reset_header = backend.source.load_source_snapshot(KEY).header["metadata"]
        assert LAST_SETTLED_TURN_METADATA_KEY not in raw_reset_header


async def test_helper_subagent_maintenance_and_bus_notification_cannot_overwrite_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    provider = _ScriptedProvider([
        LLMResponse(content="root settled"),
        LLMResponse(content="compacted summary"),
    ])
    async with _running_composition(config, provider, monkeypatch) as (handle, _):
        chat_id = "protect-root"
        key = f"websocket:{chat_id}"
        assert handle.sessions.upsert_session_metadata(key, {"webui": True}, create_if_absent=True)
        root_res = await handle.agent.execute_turn(TurnRequest(
            content="Main request",
            session_key=key,
            route=DeliveryTarget(channel="websocket", chat_id=chat_id),
            metadata={"webui": True, "webui_turn_id": "turn-root"},
        ))
        assert root_res.status is RunStatus.COMPLETED
        baseline = handle.sessions.read_saved_source_metadata(key)
        assert baseline is not None and baseline.last_settled_turn is not None

        backend = handle.sessions.source_backend(key)
        assert backend is not None

        # 1. Helper child stream and child task cannot settle root turn; bare maintenance close cannot overwrite.
        async with acquire_execution(backend, key, run_id="maintenance-run") as owner:
            root_writer = SourceTurnWriter(backend.source, owner, run_id="maintenance-run")
            child_writer = root_writer.child_stream()
            with pytest.raises(SourceValidationError):
                child_writer.settle_root_turn("failed", turn_id="turn-child")

            async def rogue_child_task() -> None:
                with pytest.raises(ExecutionOwnershipError):
                    owner.record_root_turn_settlement("failed", turn_id="turn-rogue")

            task = asyncio.create_task(rogue_child_task())
            owner.track_task(task)
            await task

        assert handle.sessions.read_saved_source_metadata(key).last_settled_turn == baseline.last_settled_turn

        # 2. Idle compaction maintenance close does not overwrite last_settled_turn.
        await handle.agent.compact_idle_source(
            key, before=datetime.now(timezone.utc), min_messages=1,
        )
        assert handle.sessions.read_saved_source_metadata(key).last_settled_turn == baseline.last_settled_turn

        # 3. /compact and /model commands do not overwrite last_settled_turn.
        compact_res = await handle.agent.execute_turn(TurnRequest(
            content="/compact",
            session_key=key,
            route=DeliveryTarget(channel="websocket", chat_id=chat_id),
            metadata={"webui": True, "webui_turn_id": "turn-compact"},
        ))
        assert compact_res.status is RunStatus.COMMAND
        assert handle.sessions.read_saved_source_metadata(key).last_settled_turn == baseline.last_settled_turn

        model_res = await handle.agent.execute_turn(TurnRequest(
            content="/model",
            session_key=key,
            route=DeliveryTarget(channel="websocket", chat_id=chat_id),
            metadata={"webui": True, "webui_turn_id": "turn-model"},
        ))
        assert model_res.status is RunStatus.COMMAND
        assert handle.sessions.read_saved_source_metadata(key).last_settled_turn == baseline.last_settled_turn

        # 4. Joined duplicate InputAttempt does not overwrite last_settled_turn.
        snap = backend.source.load_source_snapshot(key)
        first_user = next(ev for ev in snap.events if ev.get("role") == "user")
        async with acquire_execution(backend, key, run_id="attempt-run") as owner:
            writer = SourceTurnWriter(backend.source, owner, run_id="attempt-run")
            attempt = InputAttempt(
                InputAttemptSource.from_state(owner.read_snapshot().state),
                "attempt-join-1",
                fingerprint("joined prompt"),
                principal_tag("local"),
            )
            writer.admit_input({"role": "user", "content": "joined prompt"}, attempt)
            writer.settle_root_turn("completed", turn_id="attempt-join-1")
        after_attempt = handle.sessions.read_saved_source_metadata(key)
        assert after_attempt is not None and after_attempt.last_settled_turn is not None
        assert after_attempt.last_settled_turn.turn_id == "attempt-join-1"

        joined_res = await handle.agent.execute_turn(TurnRequest(
            content="joined prompt",
            session_key=key,
            route=DeliveryTarget(channel="websocket", chat_id=chat_id),
            metadata={
                "webui": True,
                "webui_turn_id": "attempt-join-1",
                INPUT_ATTEMPT_METADATA_KEY: attempt,
            },
        ))
        assert joined_res.stop_reason == "input_attempt_joined"
        assert handle.sessions.read_saved_source_metadata(key).last_settled_turn == after_attempt.last_settled_turn
        assert first_user["content"] == "Main request"

    # 5. Closing an execution owner on a brand-new session never invents a completed user turn.
    async with _managed(tmp_path / "bare") as manager:
        _seed(manager)
        backend = manager._jsonl_store
        async with acquire_execution(backend, KEY, run_id="bare-close"):
            pass
        meta = manager.read_saved_source_metadata(KEY)
        assert meta is not None
        assert meta.last_settled_turn is None


async def test_reserved_metadata_rejects_external_clobbering_and_tampered_summary(
    tmp_path: Path,
) -> None:
    assert LAST_SETTLED_TURN_METADATA_KEY in DURABLE_METADATA_KEYS
    async with _managed(tmp_path) as manager:
        _seed(manager)
        backend = manager._jsonl_store
        async with acquire_execution(backend, KEY, run_id="real-run") as owner:
            writer = SourceTurnWriter(backend.source, owner, run_id="real-run")
            writer.append_message({"role": "user", "content": "hello"})
            writer.append_message({"role": "assistant", "content": "world"})
            writer.settle_root_turn("completed", turn_id="turn-real")

        before = manager.read_saved_source_metadata(KEY)
        assert before is not None and before.last_settled_turn is not None
        forged = {
            **before.last_settled_turn.to_dict(),
            "run_id": "forged-run",
            "disposition": "failed",
        }
        assert manager.upsert_session_metadata(KEY, {LAST_SETTLED_TURN_METADATA_KEY: forged}) is True
        backend.source.update_metadata(
            KEY,
            {LAST_SETTLED_TURN_METADATA_KEY: forged},
            removals=(LAST_SETTLED_TURN_METADATA_KEY,),
        )
        after = manager.read_saved_source_metadata(KEY)
        assert after is not None and after.last_settled_turn == before.last_settled_turn

        # Direct describe_saved_source rejects mismatched origin, future revision/order, or invalid payload.
        header = deepcopy_header = json.loads(
            backend.get_session_path(KEY).read_text(encoding="utf-8").splitlines()[0]
        )
        assert parse_settled_turn_summary(header["metadata"][LAST_SETTLED_TURN_METADATA_KEY]) == before.last_settled_turn

        bad_cases = [
            {**forged, "incarnation": "wrong-incarnation"},
            {**forged, "generation": before.state.generation + 1},
            {**forged, "source_revision": before.state.revision + 5},
            {**forged, "event_count": 99},
            {**forged, "disposition": "unknown"},
            {**forged, "settled_at": "2026-12-13T10:00:00"},
        ]
        for bad in bad_cases:
            tampered = json.loads(json.dumps(deepcopy_header))
            tampered["metadata"][LAST_SETTLED_TURN_METADATA_KEY] = bad
            described = backend.source.describe_saved_source(
                tampered, event_count=2, expected_key=KEY,
            )
            assert described.last_settled_turn is None


@pytest.mark.parametrize("phase", ["before", "after"])
async def test_failed_settlement_publication_preserves_recovery_required_and_unverified_browse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str,
) -> None:
    async with _managed(tmp_path) as manager:
        _seed(manager)
        backend = manager._jsonl_store
        with pytest.raises(OSError):
            async with acquire_execution(backend, KEY, run_id="fail-close") as owner:
                writer = SourceTurnWriter(backend.source, owner, run_id="fail-close")
                writer.append_message({"role": "user", "content": "msg"})
                writer.settle_root_turn("completed", turn_id="turn-fail-pub")
                if phase == "before":
                    real_replace = os.replace
                    calls = 0

                    def fail_first_replace(src, dst):
                        nonlocal calls
                        calls += 1
                        if calls == 1:
                            raise OSError("replace")
                        return real_replace(src, dst)

                    monkeypatch.setattr("kohaku.session.manager.os.replace", fail_first_replace)
                else:
                    monkeypatch.setattr(
                        type(backend),
                        "_fsync_directory",
                        staticmethod(lambda *_: (_ for _ in ()).throw(OSError("fsync"))),
                    )
        monkeypatch.undo()
        assert manager.resolve_session_mode(KEY).state == "active"
        with _forbid_source_body(manager, monkeypatch):
            meta = manager.read_saved_source_metadata(KEY)
        assert meta is not None
        assert meta.recovery_required is True
        if phase == "before":
            assert meta.last_settled_turn is None


async def test_unverified_browse_proof_after_restart_fails_closed_without_body_scan_or_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "reopen"
    async with _managed(root, verify_registered_modes=True) as manager:
        _seed(manager)
        backend = manager._jsonl_store
        async with acquire_execution(backend, KEY, run_id="r1") as owner:
            writer = SourceTurnWriter(backend.source, owner, run_id="r1")
            writer.append_message({"role": "user", "content": "persisted"})
            writer.append_message({"role": "assistant", "content": "settled"})
            writer.settle_root_turn("completed", turn_id="t1")
        expected = manager.read_saved_source_metadata(KEY)
        assert expected is not None and expected.last_settled_turn is not None

    # Cold reopen without pre-verified proofs: browse refuses without reading body or repairing.
    async with _managed(root, verify_registered_modes=False) as manager:
        with _forbid_source_body(manager, monkeypatch), pytest.raises(
            SessionModeError, match="saved session source is unverified",
        ):
            manager.read_saved_source_metadata(KEY)
        # Normal source recovery proves coverage without opening a chat.
        assert manager.resolve_session_mode(KEY).state == "active"
        with _forbid_source_body(manager, monkeypatch):
            recovered = manager.read_saved_source_metadata(KEY)
        assert recovered == expected
