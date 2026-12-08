"""Cross-turn reasoning replay: sidecar write, rejoin, lifecycle and no-leak boundaries."""

from __future__ import annotations

import dataclasses
import json
from contextlib import asynccontextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from kohaku.agent.loop import AgentLoop
from kohaku.agent.runner import AgentRunner, AgentRunSpec
from kohaku.agent.tools.base import Tool
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.agent.turn import TurnContext
from kohaku.providers.base import GenerationSettings, LLMProvider, LLMResponse, ToolCallRequest
from kohaku.providers.openai_responses.reasoning_replay import (
    REASONING_REPLAY_KEY,
    estimate_reasoning_replay_tokens,
)
from kohaku.providers.openai_responses.replay_route import ReplayTarget
from kohaku.session import provider_records as pr
from kohaku.session.execution_owner import acquire_execution
from kohaku.session.manager import JsonlSessionStore, Session, SessionManager
from kohaku.session.runtime_authority import DurableSessionAuthority
from kohaku.session.session_export import export_canonical_session
from kohaku.session.source import new_source_event
from kohaku.session.source_projection import source_nodes
from kohaku.session.source_request import SourceTranscript
from kohaku.session.turn_writer import SourceTurnWriter
from kohaku.utils.helpers import _estimate_prompt_tokens_with_source, build_assistant_message
from kohaku.utils.llm_runtime import LLMRuntime
from tests.attachments.test_media_publication_retention import backend_store, publish

KEY = "test:cross-turn"
BLOB = "ENCRYPTED-REASONING-BLOB-"
TARGET = ReplayTarget("openai_codex", "gpt-6.1-sol")


def blob(name: str) -> str:
    return BLOB + name + "-" + "A" * 2000


def payload(name: str = "ONE", *, provider: str = TARGET.provider, model: str = TARGET.model) -> dict:
    return {
        "provider": provider,
        "model": model,
        "items": [{"type": "reasoning", "id": "rs_" + name, "summary": [], "encrypted_content": blob(name)}],
    }


class EchoTool(Tool):
    @property
    def name(self) -> str:
        return "echo"

    @property
    def description(self) -> str:
        return "echo"

    @property
    def parameters(self) -> dict:
        return {"type": "object", "properties": {}}

    async def execute(self, **kwargs) -> str:
        return "echoed"


class ScriptedProvider(LLMProvider):
    """Replays a fixed script and records every request it receives."""

    def __init__(self, script, *, target=TARGET, target_error: Exception | None = None) -> None:
        super().__init__(provider_name="fixture")
        self.script = list(script)
        self.target = target
        self.target_error = target_error
        self.seen: list[list[dict]] = []

    def get_default_model(self) -> str:
        return "fixture"

    def reasoning_replay_target(self, model=None):
        if self.target_error is not None:
            raise self.target_error
        return self.target

    async def chat(self, messages, **kwargs):
        self.seen.append(deepcopy(messages))
        return self.script.pop(0)

    chat_stream = chat

    async def chat_with_context(self, *, provider_context, **kwargs):
        return await self.chat(**kwargs)

    async def chat_stream_with_context(self, *, provider_context, **kwargs):
        return await self.chat(**kwargs)


def tool_step(name: str) -> LLMResponse:
    return LLMResponse(
        content="",
        tool_calls=[ToolCallRequest(id="call_" + name, name="echo", arguments={})],
        reasoning_replay=payload(name),
    )


def final_step(name: str, text: str = "done") -> LLMResponse:
    return LLMResponse(content=text, reasoning_replay=payload(name))


def runtime_for(provider: LLMProvider) -> LLMRuntime:
    return LLMRuntime(provider, "fixture", GenerationSettings(max_tokens=256), 128_000)


@pytest.fixture
def store(tmp_path):
    backend = JsonlSessionStore(tmp_path)
    session = Session(KEY)
    backend.save(session)
    backend.source.upgrade_source_session(
        session.key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    return backend


async def run_turn(store, provider, user: str, *, run_id: str, rejoin: bool = True):
    """One canonical turn the way the loop builds it: append input, rejoin, run."""
    registry = ToolRegistry()
    registry.register(EchoTool())
    runtime = runtime_for(provider)
    async with acquire_execution(store, KEY, run_id=run_id) as owner:
        writer = SourceTurnWriter(store.source, owner, run_id=run_id)
        writer.append_message({"role": "user", "content": user})
        snapshot = owner.read_snapshot()
        nodes = tuple(source_nodes(snapshot.events))
        if rejoin:
            AgentLoop._rejoin_provider_reasoning(writer, snapshot, runtime, nodes)
        result = await AgentRunner().run(AgentRunSpec(
            initial_messages=None,
            tools=registry,
            runtime=runtime,
            max_iterations=4,
            max_tool_result_chars=2048,
            workspace=store.workspace,
            session_key=owner.key,
            turn_context=TurnContext(run_id=run_id, session_key=owner.key, execution_owner=owner),
            source_writer=writer,
            source_transcript=SourceTranscript(nodes),
            source_initial_eligible_ids=frozenset(),
        ))
        return result, writer, owner.read_snapshot()


async def first_turn(store, *, names=("ONE", "TWO")):
    provider = ScriptedProvider([tool_step(names[0]), final_step(names[1])])
    result, writer, snapshot = await run_turn(store, provider, "go", run_id="run-1")
    assert result.final_content == "done" and not writer.failed
    return snapshot


def stored(store, snapshot, target: ReplayTarget = TARGET) -> dict[str, dict]:
    return store.source.read_provider_reasoning(
        snapshot, provider=target.provider, model=target.model,
    )


def assistant_ids(snapshot) -> list[str]:
    return [e["_event_id"] for e in snapshot.events if e["role"] == "assistant"]


def disk_files(store) -> list[Path]:
    roots = {store.sessions_dir, store.workspace}
    return sorted({p for root in roots for p in Path(root).rglob("*") if p.is_file()})


def outside_sidecar(store) -> str:
    return "".join(
        p.read_text(errors="replace") for p in disk_files(store)
        if pr.records_path(store, KEY).parent not in p.parents
    )


# -- canonical write ---------------------------------------------------------


async def test_turn_stores_one_record_per_assistant_event_and_nothing_else(store):
    snapshot = await first_turn(store)

    ids = assistant_ids(snapshot)
    assert [e["role"] for e in snapshot.events] == ["user", "assistant", "tool", "assistant"]
    got = stored(store, snapshot)
    assert set(got) == set(ids) and len(ids) == 2
    assert got[ids[0]] == payload("ONE") and got[ids[1]] == payload("TWO")

    assert all(REASONING_REPLAY_KEY not in e for e in snapshot.events)
    leaked = outside_sidecar(store)
    assert BLOB not in leaked and REASONING_REPLAY_KEY not in leaked
    # The blob lives in exactly one place: the private sidecar.
    sidecar = pr.records_path(store, KEY)
    assert sidecar.is_file() and blob("ONE") in sidecar.read_text()
    assert [p for p in disk_files(store) if blob("ONE") in p.read_text(errors="replace")] == [sidecar]


async def test_turn_without_reasoning_writes_no_sidecar(store):
    provider = ScriptedProvider([LLMResponse(content="plain")])
    result, writer, snapshot = await run_turn(store, provider, "go", run_id="run-plain")
    assert result.final_content == "plain" and not writer.failed
    assert not pr.records_path(store, KEY).exists()


@pytest.mark.parametrize("response", [
    LLMResponse(content="   ", reasoning_replay=payload("DANGLING")),
    LLMResponse(content=None, reasoning_replay=payload("DANGLING")),
    LLMResponse(content="partial", finish_reason="error", reasoning_replay=payload("DANGLING")),
], ids=["blank", "none", "error"])
async def test_interrupted_reasoning_is_never_stored(store, response):
    async with acquire_execution(store, KEY, run_id="run-int") as owner:
        writer = SourceTurnWriter(store.source, owner, run_id="run-int")
        writer.append_message({"role": "user", "content": "go"})
        spec = SimpleNamespace(source_writer=writer)
        assert AgentRunner._record_source_response(spec, response) is None  # type: ignore[arg-type]
        snapshot = owner.read_snapshot()

    assert [e["role"] for e in snapshot.events] == ["user"]
    assert stored(store, snapshot) == {}
    assert not pr.records_path(store, KEY).exists()


async def test_record_source_response_stores_for_tool_batch(store):
    async with acquire_execution(store, KEY, run_id="run-ok") as owner:
        writer = SourceTurnWriter(store.source, owner, run_id="run-ok")
        writer.append_message({"role": "user", "content": "go"})
        spec = SimpleNamespace(source_writer=writer)
        batch_id = AgentRunner._record_source_response(spec, tool_step("BATCH"))  # type: ignore[arg-type]
        assert isinstance(batch_id, str)
        snapshot = owner.read_snapshot()
    assert stored(store, snapshot).get(batch_id) == payload("BATCH")


@pytest.mark.parametrize("target", [
    "kohaku.session.source_store.append_record",
    "kohaku.session.provider_records._append_lines",
])
async def test_sidecar_write_failure_never_fails_the_turn(store, monkeypatch, target):
    def boom(*args, **kwargs):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(target, boom)
        provider = ScriptedProvider([tool_step("ONE"), final_step("TWO", "survived")])
        result, writer, snapshot = await run_turn(store, provider, "go", run_id="run-fail")

    assert result.final_content == "survived"
    assert not writer.failed
    assert [e["role"] for e in snapshot.events] == ["user", "assistant", "tool", "assistant"]
    assert stored(store, snapshot) == {}

    # The store is still healthy afterwards: the next turn records normally.
    provider = ScriptedProvider([final_step("THREE", "later")])
    result, writer, snapshot = await run_turn(store, provider, "again", run_id="run-after")
    assert result.final_content == "later" and not writer.failed
    assert list(stored(store, snapshot).values()) == [payload("THREE")]


# -- rejoin ------------------------------------------------------------------


async def rejoin(store, provider) -> tuple[tuple, object]:
    async with acquire_execution(store, KEY, run_id="run-rejoin") as owner:
        writer = SourceTurnWriter(store.source, owner, run_id="run-rejoin")
        snapshot = owner.read_snapshot()
        nodes = tuple(source_nodes(snapshot.events))
        AgentLoop._rejoin_provider_reasoning(writer, snapshot, runtime_for(provider), nodes)
    return nodes, snapshot


async def test_matching_route_attaches_to_assistant_nodes_only(store):
    await first_turn(store)
    nodes, snapshot = await rejoin(store, ScriptedProvider([]))

    carrying = [n for n in nodes if REASONING_REPLAY_KEY in n.message]
    assert [n.message["role"] for n in carrying] == ["assistant", "assistant"]
    assert [n.event_id for n in carrying] == assistant_ids(snapshot)
    assert carrying[0].message[REASONING_REPLAY_KEY] == payload("ONE")
    assert all(
        REASONING_REPLAY_KEY not in n.message for n in nodes if n.message["role"] != "assistant"
    )
    assert all(REASONING_REPLAY_KEY not in e for e in snapshot.events)  # canonical stays clean


@pytest.mark.parametrize("provider", [
    ScriptedProvider([], target=ReplayTarget("openai", "gpt-6.1-sol")),
    ScriptedProvider([], target=ReplayTarget("openai_codex", "gpt-5.4")),
    ScriptedProvider([], target=None),
    ScriptedProvider([], target_error=RuntimeError("provider exploded")),
], ids=["other-provider", "other-model", "no-target", "raising-provider"])
async def test_unmatched_route_attaches_and_counts_nothing(store, provider):
    await first_turn(store)
    nodes, snapshot = await rejoin(store, provider)

    assert all(REASONING_REPLAY_KEY not in n.message for n in nodes)
    baseline = [n.message for n in source_nodes(snapshot.events)]
    assert _estimate_prompt_tokens_with_source([n.message for n in nodes]) == (
        _estimate_prompt_tokens_with_source(baseline)
    )
    # Records for the other route are retained, not collected, so switching back replays.
    assert set(stored(store, snapshot)) == set(assistant_ids(snapshot))


async def test_matching_route_is_counted_exactly(store):
    await first_turn(store)
    nodes, snapshot = await rejoin(store, ScriptedProvider([]))
    baseline = [n.message for n in source_nodes(snapshot.events)]
    extra = estimate_reasoning_replay_tokens(payload("ONE")) + estimate_reasoning_replay_tokens(
        payload("TWO")
    )
    assert extra > 500
    more, _ = _estimate_prompt_tokens_with_source([n.message for n in nodes])
    base, _ = _estimate_prompt_tokens_with_source(baseline)
    assert more - base == extra


async def test_checkpoint_boundary_excludes_covered_records(store):
    snapshot = await first_turn(store)
    first, second = assistant_ids(snapshot)

    checkpointed = dataclasses.replace(snapshot, checkpoint={"boundary": 2})
    assert store.source.covered_event_ids(checkpointed) == {
        e["_event_id"] for e in snapshot.events[:2]
    }
    got = stored(store, checkpointed)
    assert set(got) == {second} and first not in got
    # Covered records are garbage-collected from the file once seen.
    assert blob("ONE") not in pr.records_path(store, KEY).read_text()
    assert blob("TWO") in pr.records_path(store, KEY).read_text()


async def test_consolidation_boundary_excludes_covered_records(store):
    snapshot = await first_turn(store)
    _first, second = assistant_ids(snapshot)
    current = store.source.load_source_snapshot(KEY)
    advanced = store.source.advance_consolidated(KEY, current.state, 2)

    assert store.source.covered_event_ids(advanced) == {e["_event_id"] for e in snapshot.events[:2]}
    nodes, _ = await rejoin(store, ScriptedProvider([]))
    assert [n.event_id for n in nodes if REASONING_REPLAY_KEY in n.message] == [second]


# -- full cross-turn ---------------------------------------------------------


async def test_second_turn_first_request_replays_the_first_turns_reasoning(store):
    turn_one = await first_turn(store)
    old_ids = assistant_ids(turn_one)

    provider = ScriptedProvider([final_step("THREE", "second")])
    result, writer, snapshot = await run_turn(store, provider, "follow up", run_id="run-2")

    assert result.final_content == "second" and not writer.failed
    first_request = provider.seen[0]
    assistants = [m for m in first_request if m.get("role") == "assistant"]
    assert [m[REASONING_REPLAY_KEY] for m in assistants] == [payload("ONE"), payload("TWO")]
    assert all(REASONING_REPLAY_KEY not in m for m in first_request if m.get("role") != "assistant")
    assert first_request[-1] == {"role": "user", "content": "follow up"}

    # Canonical history and the turn result still carry no key; the new answer is recorded.
    assert all(REASONING_REPLAY_KEY not in e for e in snapshot.events)
    assert REASONING_REPLAY_KEY not in json.dumps(result.messages, default=str)
    got = stored(store, snapshot)
    assert set(got) == set(assistant_ids(snapshot)) and set(old_ids) < set(got)
    assert got[assistant_ids(snapshot)[-1]] == payload("THREE")
    assert BLOB not in outside_sidecar(store)


async def test_second_turn_without_rejoin_replays_nothing(store):
    await first_turn(store)
    provider = ScriptedProvider([final_step("THREE", "second")])
    await run_turn(store, provider, "follow up", run_id="run-2", rejoin=False)
    assert all(REASONING_REPLAY_KEY not in m for m in provider.seen[0])


async def test_route_switch_replays_nothing_and_switching_back_replays_again(store):
    await first_turn(store)

    other = ScriptedProvider([final_step("X", "other")], target=ReplayTarget("openai", "gpt-6.1-sol"))
    await run_turn(store, other, "elsewhere", run_id="run-other")
    assert all(REASONING_REPLAY_KEY not in m for m in other.seen[0])

    back = ScriptedProvider([final_step("Y", "back")])
    await run_turn(store, back, "home again", run_id="run-back")
    replayed = [m[REASONING_REPLAY_KEY] for m in back.seen[0] if REASONING_REPLAY_KEY in m]
    assert replayed[:2] == [payload("ONE"), payload("TWO")]

# -- legacy (JSONL) sessions -----------------------------------------------------

LEGACY_KEY = "test:legacy-replay"


@pytest.fixture
def legacy(tmp_path):
    manager = SessionManager(tmp_path / "workspace", sessions_root=tmp_path / "sessions")
    loop = AgentLoop.__new__(AgentLoop)
    loop.max_tool_result_chars = 2048
    loop.sessions = manager
    return SimpleNamespace(manager=manager, backend=manager._jsonl_store, loop=loop, root=tmp_path)


def legacy_turn(legacy, session, user: str, answer: str, name: str) -> None:
    legacy.loop._save_turn(session, [
        {"role": "user", "content": user},
        build_assistant_message(answer, reasoning_replay=payload(name)),
    ], skip=0)
    legacy.manager.save(session)


def legacy_stored(legacy, session, target: ReplayTarget = TARGET) -> dict[str, dict]:
    return legacy.manager.read_provider_reasoning(
        session, provider=target.provider, model=target.model,
    )


def reload_legacy(legacy) -> Session:
    reloaded = legacy.backend.load(LEGACY_KEY)
    assert reloaded is not None
    return reloaded


def legacy_assistant_ids(session: Session) -> list[str]:
    return [m["_event_id"] for m in session.messages if m["role"] == "assistant"]


def files_outside_sidecar(legacy) -> str:
    sidecar_dir = pr.records_path(legacy.backend, LEGACY_KEY).parent
    return "".join(
        p.read_text(errors="replace") for p in legacy.root.rglob("*")
        if p.is_file() and sidecar_dir not in p.parents
    )


def test_legacy_commit_records_reasoning_under_the_committed_event_id(legacy):
    session = legacy.manager.get_or_create(LEGACY_KEY)
    legacy_turn(legacy, session, "go", "answer", "ONE")

    reloaded = reload_legacy(legacy)
    ids = legacy_assistant_ids(reloaded)
    assert len(ids) == 1
    assert legacy_stored(legacy, reloaded) == {ids[0]: payload("ONE")}

    # The session file, its rendered bytes and everything outside the sidecar are clean.
    rendered = JsonlSessionStore.render_legacy_bytes(reloaded)
    for data in (rendered, files_outside_sidecar(legacy).encode()):
        assert BLOB.encode() not in data and REASONING_REPLAY_KEY.encode() not in data
    assert all(REASONING_REPLAY_KEY not in m for m in reloaded.messages)
    assert blob("ONE") in pr.records_path(legacy.backend, LEGACY_KEY).read_text()


def test_legacy_save_without_reasoning_writes_no_sidecar(legacy):
    session = legacy.manager.get_or_create(LEGACY_KEY)
    legacy.loop._save_turn(session, [
        {"role": "user", "content": "go"}, {"role": "assistant", "content": "plain"},
    ], skip=0)
    legacy.manager.save(session)
    assert not pr.records_path(legacy.backend, LEGACY_KEY).exists()


def test_legacy_save_survives_sidecar_failure(legacy, monkeypatch):
    def boom(*args, **kwargs):
        raise OSError("disk full")

    session = legacy.manager.get_or_create(LEGACY_KEY)
    monkeypatch.setattr("kohaku.session.manager.append_records", boom)
    legacy_turn(legacy, session, "go", "answer", "ONE")

    reloaded = reload_legacy(legacy)
    assert [m["role"] for m in reloaded.messages] == ["user", "assistant"]
    assert legacy_stored(legacy, reloaded) == {}


def test_legacy_history_attaches_payload_to_assistant_rows_only(legacy):
    session = legacy.manager.get_or_create(LEGACY_KEY)
    legacy_turn(legacy, session, "go", "answer", "ONE")
    reloaded = reload_legacy(legacy)
    payloads = legacy_stored(legacy, reloaded)

    history = reloaded.get_model_history(provider_reasoning=payloads)
    assert [m["role"] for m in history] == ["user", "assistant"]
    assert REASONING_REPLAY_KEY not in history[0]
    assert history[1][REASONING_REPLAY_KEY] == payload("ONE")
    # Without payloads, and on the public history path, nothing is attached.
    assert all(REASONING_REPLAY_KEY not in m for m in reloaded.get_model_history())
    assert all(
        REASONING_REPLAY_KEY not in m for m in reloaded.get_history(include_runtime_context=False)
    )
    assert REASONING_REPLAY_KEY not in json.dumps(reloaded.messages)  # in-memory rows stay clean
    # Unknown event ids and non-assistant ids never attach.
    user_id = reloaded.messages[0]["_event_id"]
    stray = reloaded.get_model_history(provider_reasoning={user_id: payload("USER"), "nope": payload("X")})
    assert all(REASONING_REPLAY_KEY not in m for m in stray)


def test_rejoined_legacy_history_round_trips_without_persisting_the_key(legacy):
    session = legacy.manager.get_or_create(LEGACY_KEY)
    legacy_turn(legacy, session, "go", "answer", "ONE")
    session = reload_legacy(legacy)
    history = session.get_model_history(provider_reasoning=legacy_stored(legacy, session))
    assert REASONING_REPLAY_KEY in history[1]

    turn = history + [
        {"role": "user", "content": "again"},
        build_assistant_message("second", reasoning_replay=payload("TWO")),
    ]
    legacy.loop._save_turn(session, turn, skip=len(history))
    legacy.manager.save(session)

    reloaded = reload_legacy(legacy)
    assert [m["role"] for m in reloaded.messages] == ["user", "assistant", "user", "assistant"]
    assert all(REASONING_REPLAY_KEY not in m for m in reloaded.messages)
    assert set(legacy_stored(legacy, reloaded)) == set(legacy_assistant_ids(reloaded))
    assert BLOB not in files_outside_sidecar(legacy)


def test_legacy_summary_checkpoint_prunes_covered_records(legacy):
    session = legacy.manager.get_or_create(LEGACY_KEY)
    legacy_turn(legacy, session, "one", "first", "ONE")
    session = reload_legacy(legacy)
    assert len(legacy_stored(legacy, session)) == 1

    session.commit_summary_checkpoint("summary of the first exchange")
    legacy_turn(legacy, session, "two", "second", "TWO")

    reloaded = reload_legacy(legacy)
    survivors = legacy_stored(legacy, reloaded)
    assert list(survivors.values()) == [payload("TWO")]
    assert blob("ONE") not in pr.records_path(legacy.backend, LEGACY_KEY).read_text()


@pytest.mark.parametrize("reset", ["replace_messages", "clear"])
def test_legacy_replacement_removes_the_sidecar(legacy, reset):
    session = legacy.manager.get_or_create(LEGACY_KEY)
    legacy_turn(legacy, session, "go", "answer", "ONE")
    assert pr.records_path(legacy.backend, LEGACY_KEY).is_file()

    session = reload_legacy(legacy)
    if reset == "clear":
        session.clear()
    else:
        session.replace_messages([])
    legacy.manager.save(session)

    assert not pr.records_path(legacy.backend, LEGACY_KEY).exists()
    assert reload_legacy(legacy).messages == []


def test_legacy_delete_removes_the_sidecar(legacy):
    session = legacy.manager.get_or_create(LEGACY_KEY)
    legacy_turn(legacy, session, "go", "answer", "ONE")
    assert legacy.manager.delete_session(LEGACY_KEY)
    assert not pr.records_path(legacy.backend, LEGACY_KEY).exists()


@pytest.mark.parametrize("provider, expect_payload", [
    (ScriptedProvider([]), True),
    (ScriptedProvider([], target=None), False),
    (ScriptedProvider([], target=ReplayTarget("openai", "gpt-6.1-sol")), False),
    (ScriptedProvider([], target=ReplayTarget("openai_codex", "gpt-5.4")), False),
    (ScriptedProvider([], target_error=RuntimeError("boom")), False),
], ids=["match", "no-target", "other-provider", "other-model", "raising"])
def test_legacy_rejoin_follows_the_provider_route(legacy, provider, expect_payload):
    session = legacy.manager.get_or_create(LEGACY_KEY)
    legacy_turn(legacy, session, "go", "answer", "ONE")
    session = reload_legacy(legacy)

    got = legacy.loop._legacy_reasoning_payloads(session, runtime_for(provider))
    assert got == ({legacy_assistant_ids(session)[0]: payload("ONE")} if expect_payload else {})


def test_legacy_rejoin_ignores_a_stale_origin(legacy):
    session = legacy.manager.get_or_create(LEGACY_KEY)
    legacy_turn(legacy, session, "go", "answer", "ONE")
    session = reload_legacy(legacy)
    session.incarnation = "another-incarnation"  # e.g. the file was replaced out of band
    assert legacy_stored(legacy, session) == {}


# -- lifecycle on a managed (canonical) namespace ----------------------------------


@asynccontextmanager
async def managed(root: Path):
    workspace = root / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    lease = await DurableSessionAuthority(workspace, sessions_root=root / "sessions").acquire()
    try:
        yield lease.manager
    finally:
        assert lease.close is not None
        await lease.close()


MANAGED_KEY = "websocket:reasoning"


def seed_managed(manager, key: str = MANAGED_KEY) -> str:
    """Two exchanges plus a stored record for the first assistant row; returns its id."""
    assert manager.upsert_session_metadata(key, {"webui": True}, create_if_absent=True)
    source = manager._jsonl_store.source
    state = source.load_source_snapshot(key).state
    events = [
        new_source_event({"role": role, "content": f"{role} {i}"}, run_id="t")
        for i in range(2) for role in ("user", "assistant")
    ]
    source.append_source_events(key, state, events)
    snapshot = source.load_source_snapshot(key)
    assistant = next(e["_event_id"] for e in snapshot.events if e["role"] == "assistant")
    assert source.put_provider_reasoning(key, snapshot.state, assistant, payload("MANAGED"))
    return assistant


def managed_sidecar(manager, key: str = MANAGED_KEY) -> Path:
    return pr.records_path(manager._jsonl_store, key)


async def test_delete_session_removes_the_sidecar(tmp_path):
    async with managed(tmp_path) as manager:
        seed_managed(manager)
        assert managed_sidecar(manager).is_file()
        assert manager.delete_session(MANAGED_KEY)
        assert not managed_sidecar(manager).exists()


async def test_reset_session_removes_the_sidecar(tmp_path):
    async with managed(tmp_path) as manager:
        seed_managed(manager)
        assert managed_sidecar(manager).is_file()
        manager.reset_session(MANAGED_KEY)
        assert not managed_sidecar(manager).exists()


async def test_fork_does_not_copy_reasoning(tmp_path):
    async with managed(tmp_path) as manager:
        seed_managed(manager)
        forked = manager.fork_session_before_user_index(MANAGED_KEY, "websocket:forked", 1)
        assert forked is not None and len(forked.messages) == 2
        assert managed_sidecar(manager).is_file()  # source keeps its own
        assert not managed_sidecar(manager, "websocket:forked").exists()
        leaked = [
            p for p in (tmp_path / "sessions").rglob("*")
            if p.is_file() and "forked" in p.name.replace("%3A", ":") and blob("MANAGED") in p.read_text(errors="replace")
        ]
        assert leaked == []


async def test_canonical_export_excludes_reasoning(tmp_path):
    from kohaku.session.runtime_authority import OfflineSessionOperator

    backend, _store = backend_store(tmp_path)
    key = "telegram:export-replay"
    backend.save(Session(key, messages=[
        {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"},
    ]))
    lease = await OfflineSessionOperator(
        backend.workspace, copied_sessions_root=backend.sessions_root,
    ).acquire()
    try:
        manager = lease.manager
        manager.bootstrap_existing_sessions(offline_copy=True)
        manager.convert_legacy_session(key, offline_copy=True)
        source = manager._jsonl_store.source
        snapshot = source.load_source_snapshot(key)
        assistant = next(e["_event_id"] for e in snapshot.events if e["role"] == "assistant")
        assert source.put_provider_reasoning(key, snapshot.state, assistant, payload("EXPORT"))
        assert pr.records_path(manager._jsonl_store, key).is_file()

        result = export_canonical_session(manager, key, tmp_path / "export-bundle")
        exported = result.destination
        files = [exported] if exported.is_file() else [p for p in exported.rglob("*") if p.is_file()]
        assert files
        for path in files:
            text = path.read_text(errors="replace")
            assert BLOB not in text and REASONING_REPLAY_KEY not in text
            assert "provider-records" not in text
    finally:
        await lease.close()


async def test_mode_inventory_tolerates_the_sidecar_directory(tmp_path):
    async with managed(tmp_path) as manager:
        seed_managed(manager)
        assert managed_sidecar(manager).parent.is_dir()
        modes = manager._mode_resolver.list_modes()
        assert modes and all(m.state == "active" for m in modes)
        assert manager.read_session_metadata(MANAGED_KEY) is not None


# -- attachment inventory ----------------------------------------------------------


def test_media_inventory_tolerates_provider_records(tmp_path):
    backend, store = backend_store(tmp_path)
    snapshot = publish(backend, "telegram:replay", [
        {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"},
    ])
    assistant = next(e["_event_id"] for e in snapshot.events if e["role"] == "assistant")
    assert backend.source.put_provider_reasoning(
        snapshot.state.session_key, snapshot.state, assistant, payload("MEDIA"),
    )
    assert pr.records_path(backend, "telegram:replay").is_file()
    with store.custody.maintenance() as (_gate, evidence):
        assert evidence.complete, evidence.reasons


def test_legacy_rows_added_after_a_replacement_still_record(legacy):
    session = legacy.manager.get_or_create(LEGACY_KEY)
    legacy_turn(legacy, session, "old", "old answer", "OLD")
    session = reload_legacy(legacy)
    session.replace_messages([{"role": "user", "content": "kept"}])
    legacy_turn(legacy, session, "new", "new answer", "NEW")

    reloaded = reload_legacy(legacy)
    assert list(legacy_stored(legacy, reloaded).values()) == [payload("NEW")]
    assert blob("OLD") not in pr.records_path(legacy.backend, LEGACY_KEY).read_text()
    assert BLOB not in files_outside_sidecar(legacy)

# -- no-leak regression ------------------------------------------------------------

LEAK_TOKENS = (BLOB, "encrypted_content", REASONING_REPLAY_KEY)


def assert_clean(label: str, value) -> None:
    dumped = value if isinstance(value, str) else json.dumps(value, default=str)
    for token in LEAK_TOKENS:
        assert token not in dumped, f"{label} leaks {token}"


async def test_replayed_turn_leaks_into_no_serializer(store):
    from kohaku.agent.trace import sanitize_trace
    from kohaku.webui.session_context import session_context_payload

    await first_turn(store)
    provider = ScriptedProvider([final_step("THREE", "second")])
    result, _writer, snapshot = await run_turn(store, provider, "follow up", run_id="run-leak")

    # The request itself carries the payload (this is the replay) ...
    assert any(REASONING_REPLAY_KEY in m for m in provider.seen[0])
    # ... and nothing derived from it, or from what the turn left behind, does.
    assert_clean("trace of the request", sanitize_trace(provider.seen[0]))
    assert_clean("run result", result.messages)
    assert_clean("canonical events", snapshot.events)
    session = snapshot.to_session()
    assert_clean("session rows", session.messages)
    assert_clean("public history", session.get_history(include_runtime_context=False))
    assert_clean("model history", session.get_model_history())
    assert_clean("webui session context", session_context_payload(session))
    assert_clean("legacy render", JsonlSessionStore.render_legacy_bytes(session).decode())
    assert_clean("canonical files", outside_sidecar(store))


def test_remote_contract_does_not_mention_provider_reasoning():
    import kohaku.remote

    contract = Path(kohaku.remote.__file__).parent / "contracts" / "operations-v1.json"
    assert_clean("remote operations contract", contract.read_text())


def test_only_the_expected_modules_touch_reasoning_records():
    import kohaku

    root = Path(kohaku.__file__).parent
    sources = {
        path.relative_to(root).as_posix(): path.read_text(errors="replace")
        for path in root.rglob("*.py") if "/tests/" not in path.as_posix()
    }

    def referencing(token: str) -> set[str]:
        return {name for name, text in sources.items() if token in text}

    assert referencing("provider_records") == {
        "agent/loop.py", "session/manager.py", "session/source_store.py",
    }
    assert referencing(".provider-records") == {
        "attachments/_inventory.py", "session/mode_storage.py",
        "session/provider_records.py", "session/session_mode.py",
    }
    assert referencing("REASONING_REPLAY_KEY") == {
        "agent/loop.py", "providers/base.py", "providers/conversation_state.py",
        "providers/openai_compat_provider.py", "providers/openai_responses/reasoning_replay.py",
        "session/manager.py", "session/provider_records.py", "session/turn_writer.py",
        "utils/helpers.py",
    }
    # No outward-facing surface may ever name the key or the sidecar.
    surfaces = ("webui/", "remote/", "api/", "channels/", "cli/")
    for token in ("REASONING_REPLAY_KEY", "provider_records", "provider_reasoning", ".provider-records"):
        assert not [n for n in referencing(token) if n.startswith(surfaces)], token
