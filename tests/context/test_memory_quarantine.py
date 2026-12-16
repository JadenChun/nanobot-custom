"""Regression coverage for eligibility-aware Dream queues and durable evidence quarantine."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from kohaku.agent.loop import AgentLoop
from kohaku.agent.memory import MemoryStore
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.config.schema import Config
from kohaku.context.memory_pipeline import MemoryPipeline, MemorySearchTool, Rollout
from kohaku.context_repo.policy import ResourceAccessPolicy
from kohaku.providers.base import LLMProvider, LLMResponse
from kohaku.session.manager import Session, SessionManager
from kohaku.utils.llm_runtime import LLMRuntime


class _Checker:
    def __init__(self) -> None:
        self.excluded: set[str] = set()
        self.unavailable = False
        self.calls: list[tuple[str, str | None, int | None]] = []

    def is_session_memory_eligible(
        self,
        session_key: str,
        *,
        incarnation: str | None = None,
        generation: int | None = None,
    ) -> bool:
        self.calls.append((session_key, incarnation, generation))
        if self.unavailable:
            raise OSError("Eligibility temporarily unavailable")
        return session_key not in self.excluded


class _Provider(LLMProvider):
    def __init__(self) -> None:
        super().__init__(provider_name="synthetic")
        self.calls = 0

    def get_default_model(self) -> str:
        return "synthetic-model"

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        reasoning_effort: str | None = None,
        **kwargs: object,
    ) -> LLMResponse:
        self.calls += 1
        return LLMResponse(content="- Remember the eligible session lesson.")


def _rollout(number: int) -> Rollout:
    return Rollout(
        key=f"{number:024x}",
        stamp=f"{number:016x}",
        revision=1,
        path=f"20261216-session-{number}.md",
        evidence=f"user: evidence for session {number}",
        session_key=f"cli:session-{number}",
        incarnation=f"inc-{number}",
        generation=2,
    )


@pytest.fixture
def pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MemoryPipeline:
    store = MemoryStore(tmp_path / "workspace")
    # These tests inspect queue selection and prompts; the existing Dream integration
    # tests cover the operation fence and git lifecycle.
    monkeypatch.setattr(store.git, "init", Mock())
    monkeypatch.setattr(store, "reserve_dream_run", Mock(return_value="quarantine-test"))
    return MemoryPipeline(store)


def _exclude(pipeline: MemoryPipeline, *numbers: int) -> _Checker:
    checker = _Checker()
    checker.excluded.update(f"cli:session-{number}" for number in numbers)
    pipeline.set_eligibility_checker(checker)
    return checker


@pytest.mark.parametrize(
    ("record_path", "expected"),
    [("new", 1), ("already_recorded", 1), ("empty", 0), ("no_memory", 0)],
)
def test_memory_record_reconciles_every_count_return(
    pipeline: MemoryPipeline, record_path: str, expected: int,
) -> None:
    for number in range(1, 5):
        assert pipeline._record(_rollout(number), f"- Excluded lesson {number}") == number
    incoming = _rollout(5)
    if record_path == "already_recorded":
        assert pipeline._record(incoming, "- Eligible lesson") == 5
    _exclude(pipeline, 1, 2, 3, 4)
    summary = {"empty": "", "no_memory": "NO_REUSABLE_MEMORY"}.get(
        record_path, "- Eligible lesson",
    )

    assert pipeline._record(incoming, summary) == expected
    # A fresh pipeline must see the reconciled queues and retained provenance on disk.
    state = MemoryPipeline(pipeline.store)._state()
    assert len(state.pending_rollouts) == expected
    assert state.quarantined_rollouts == {
        _rollout(number).key: _rollout(number).path for number in range(1, 5)
    }
    for number in range(1, 5):
        rollout = _rollout(number)
        assert state.pending_provenance[rollout.key]["session_key"] == rollout.session_key
        assert state.rollout_provenance[rollout.path]["session_key"] == rollout.session_key


async def test_memory_queue_threshold_ignores_four_ineligible_rollouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("kohaku.migration_guard.require_runtime_ready", lambda: None)
    config = Config()
    config.bind_source_path(tmp_path / "instance" / "config.json")
    config.agents.defaults.workspace = str(tmp_path / "workspace")
    config.agents.defaults.model = "synthetic-model"
    config.agents.defaults.model_preset = None
    config.tools.agent_browser.enabled = False
    config.tools.agent_device.enabled = False
    config.tools.human_input.enabled = False
    provider = _Provider()
    loop = AgentLoop.from_config(config, tool_registry=ToolRegistry(), provider=provider)
    consolidate = AsyncMock(return_value=None)
    monkeypatch.setattr(loop, "consolidate_rollouts", consolidate)
    try:
        for number in range(1, 5):
            loop.memory_pipeline._record(_rollout(number), f"- Excluded lesson {number}")
        _exclude(loop.memory_pipeline, 1, 2, 3, 4)
        session = Session(key="cli:eligible")
        session.add_message("user", "Remember this eligible lesson.")
        runtime = LLMRuntime.capture(provider, "synthetic-model", context_window_tokens=16_000)
        assert loop.memory_pipeline.threshold == 5

        loop.queue_memory_rollout(session, runtime)
        await asyncio.gather(*list(loop._background_tasks))

        assert provider.calls == 1
        consolidate.assert_not_awaited()
        state = loop.memory_pipeline._state()
        assert len(state.pending_rollouts) == 1
        assert len(state.quarantined_rollouts) == 4
    finally:
        await loop.aclose()


@pytest.mark.parametrize("trigger", ["record", "prepare"])
@pytest.mark.parametrize("missing_file", [False, True])
def test_memory_quarantine_requeues_eligible_evidence_or_drops_missing_summary(
    pipeline: MemoryPipeline, trigger: str, missing_file: bool,
) -> None:
    rollout = _rollout(1)
    pipeline._record(rollout, "- REQUEUED_EVIDENCE")
    checker = _exclude(pipeline, 1)
    assert pipeline._prepare() is None
    assert pipeline._state().quarantined_rollouts == {rollout.key: rollout.path}
    if missing_file:
        (pipeline.rollout_path / rollout.path).unlink()
    checker.excluded.clear()

    if trigger == "record":
        assert pipeline._record(_rollout(2), "NO_REUSABLE_MEMORY") == int(not missing_file)
    batch = pipeline._prepare()
    state = pipeline._state()
    assert state.quarantined_rollouts == {}
    if missing_file:
        assert batch is None
        assert state.pending_rollouts == {}
    else:
        assert batch is not None
        pending, prompt, _operation = batch
        assert pending == {rollout.key: rollout.path}
        assert "REQUEUED_EVIDENCE" in prompt
        assert rollout.path in prompt
    # Reconciliation never deletes the raw evidence or provenance, even if a
    # summary file was already missing when the session became eligible again.
    assert "REQUEUED_EVIDENCE" in pipeline.raw_path.read_text(encoding="utf-8")
    assert rollout.key in state.pending_provenance
    assert rollout.path in state.rollout_provenance
    assert ("cli:session-1", "inc-1", 2) in checker.calls


def test_memory_quarantine_remains_closed_without_checker(pipeline: MemoryPipeline) -> None:
    hidden, visible = _rollout(1), _rollout(2)
    pipeline._record(hidden, "- QUARANTINED_EVIDENCE")
    checker = _exclude(pipeline, 1)
    assert pipeline._prepare() is None
    pipeline.set_eligibility_checker(None)
    pipeline._record(visible, "- PENDING_EVIDENCE")
    # Legacy pending entries without provenance still behave as before when no
    # checker is installed, while quarantined entries cannot be released.
    state = pipeline._state()
    state.pending_provenance.pop(visible.key)
    state.rollout_provenance.pop(visible.path)
    pipeline._save(state)
    checker.excluded.clear()

    batch = pipeline._prepare()
    assert batch is not None
    pending, prompt, _operation = batch
    assert pending == {visible.key: visible.path}
    assert "PENDING_EVIDENCE" in prompt
    assert "QUARANTINED_EVIDENCE" not in prompt
    state = pipeline._state()
    assert state.quarantined_rollouts == {hidden.key: hidden.path}
    assert state.pending_rollouts == pending


@pytest.mark.parametrize("missing_provenance", [False, True])
def test_memory_prepare_quarantines_without_exposing_evidence(
    pipeline: MemoryPipeline, missing_provenance: bool,
) -> None:
    rollout = _rollout(1)
    pipeline._record(rollout, "- PRIVATE_EVIDENCE")
    if missing_provenance:
        state = pipeline._state()
        state.pending_provenance.clear()
        state.rollout_provenance.clear()
        pipeline._save(state)
    checker = _exclude(pipeline)
    checker.unavailable = not missing_provenance

    assert pipeline._prepare() is None
    state = pipeline._state()
    assert state.pending_rollouts == {}
    assert state.quarantined_rollouts == {rollout.key: rollout.path}
    assert "PRIVATE_EVIDENCE" in pipeline.raw_path.read_text(encoding="utf-8")
    if not missing_provenance:
        checker.unavailable = False
        batch = pipeline._prepare()
        assert batch is not None
        assert batch[0] == {rollout.key: rollout.path}


def test_memory_finish_retains_quarantined_and_pending_evidence_past_limit(
    pipeline: MemoryPipeline,
) -> None:
    hidden, processed, pending = _rollout(1), _rollout(2), _rollout(3)
    for rollout, summary in (
        (hidden, "QUARANTINED_EVIDENCE"), (processed, "PROCESSED_EVIDENCE"),
    ):
        pipeline._record(rollout, f"- {summary}")
    _exclude(pipeline, 1)
    batch = pipeline._prepare()
    assert batch is not None
    assert batch[0] == {processed.key: processed.path}
    assert "PROCESSED_EVIDENCE" in batch[1]
    assert "QUARANTINED_EVIDENCE" not in batch[1]
    assert hidden.path not in batch[1]
    # A rollout arriving after batch preparation remains pending at completion.
    pipeline._record(pending, "- STILL_PENDING_EVIDENCE")
    pipeline.max_rollouts = 0
    pipeline._finish(batch[0])

    state = pipeline._state()
    assert state.pending_rollouts == {pending.key: pending.path}
    assert state.quarantined_rollouts == {hidden.key: hidden.path}
    raw = pipeline.raw_path.read_text(encoding="utf-8")
    assert "QUARANTINED_EVIDENCE" in raw
    assert "STILL_PENDING_EVIDENCE" in raw
    assert "PROCESSED_EVIDENCE" not in raw
    assert (pipeline.rollout_path / hidden.path).is_file()
    assert (pipeline.rollout_path / pending.path).is_file()
    assert not (pipeline.rollout_path / processed.path).exists()
    assert hidden.key in state.pending_provenance
    assert hidden.path in state.rollout_provenance


def test_memory_finish_preserves_provenance_if_processed_entry_was_quarantined(
    pipeline: MemoryPipeline,
) -> None:
    rollout = _rollout(1)
    pipeline._record(rollout, "- QUARANTINED_DURING_DREAM")
    batch = pipeline._prepare()
    assert batch is not None
    _exclude(pipeline, 1)
    assert pipeline._prepare() is None
    pipeline.max_rollouts = 0

    pipeline._finish(batch[0])

    state = pipeline._state()
    assert state.quarantined_rollouts == {rollout.key: rollout.path}
    assert rollout.key in state.pending_provenance
    assert rollout.path in state.rollout_provenance
    assert (pipeline.rollout_path / rollout.path).is_file()
    assert "QUARANTINED_DURING_DREAM" in pipeline.raw_path.read_text(encoding="utf-8")


async def test_memory_search_preserves_eligibility_gate_for_quarantined_rollouts(
    pipeline: MemoryPipeline, tmp_path: Path,
) -> None:
    rollout = _rollout(1)
    pipeline._record(rollout, "- QUARANTINESEARCHMARKER")
    checker = _exclude(pipeline)
    sessions = SessionManager(pipeline.workspace, sessions_root=tmp_path / "sessions")
    policy = ResourceAccessPolicy(workspace=pipeline.workspace, restrict_to_workspace=True)
    search = MemorySearchTool(pipeline.workspace, sessions, policy, eligibility_checker=checker)
    assert json.loads(await search.execute("QUARANTINESEARCHMARKER", scope="rollouts"))
    checker.excluded.add("cli:session-1")
    assert pipeline._prepare() is None
    pipeline.max_rollouts = 0
    pipeline._finish({})

    for scope in ("all", "rollouts", "memory", "sessions"):
        assert json.loads(await search.execute("QUARANTINESEARCHMARKER", scope=scope)) == []
    assert (pipeline.rollout_path / rollout.path).is_file()


def test_memory_state_loads_legacy_queue_and_validates_quarantine(pipeline: MemoryPipeline) -> None:
    rollout = _rollout(1)
    pipeline.state_path.write_text(json.dumps({"pending_rollouts": {rollout.key: rollout.path}}))
    state = pipeline._state()
    assert state.pending_rollouts == {rollout.key: rollout.path}
    assert state.quarantined_rollouts == {}
    pipeline.state_path.write_text(json.dumps({
        "quarantined_rollouts": {
            rollout.key: rollout.path,
            "traversal": "../20261216-escape.md",
            "wrong_extension": "20261216-session.txt",
            "wrong_type": 1,
        },
    }))
    assert pipeline._state().quarantined_rollouts == {rollout.key: rollout.path}
