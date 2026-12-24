"""Tests for Increment-1 WP-3 ProjectsReadProjection."""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from kohaku.agent.questions import AskUserTool
from kohaku.agent.tools.context import RequestContext, request_context
from kohaku.config.schema import Config, ModelPresetConfig, ProviderConfig
from kohaku.projects import (
    ProjectsReadProjection,
    SourceOrigin,
    WorkEntryPayload,
    WorkStore,
)
from kohaku.session.runtime_authority import DurableSessionAuthority
from kohaku.session.source_store import SettledTurnSummary
from kohaku.session.turn_writer import SourceTurnWriter


def _origin(
    session_key: str,
    *,
    store_identity: str = "store-alpha",
    incarnation: str = "inc-1",
    generation: int = 0,
) -> SourceOrigin:
    return SourceOrigin(
        store_identity=store_identity,
        session_key=session_key,
        incarnation=incarnation,
        generation=generation,
    )


@dataclass(frozen=True)
class _FakeSourceState:
    store_identity: str
    session_key: str
    incarnation: str
    generation: int
    revision: int


@dataclass(frozen=True)
class _FakeSavedMetadata:
    state: _FakeSourceState
    webui: bool = True
    workspace_scope: object = None
    workspace_scope_present: bool = False
    last_settled_turn: SettledTurnSummary | None = None
    recovery_required: bool = False
    has_execution_lease: bool = False


class _FakeSavedSourceReader:
    def __init__(
        self,
        records: dict[str, _FakeSavedMetadata],
        headers: dict[str, dict[str, Any]] | None = None,
        *,
        raising_keys: dict[str, Exception] | None = None,
    ) -> None:
        self._records = records
        self._headers = headers or {}
        self._raising = raising_keys or {}

    def read_saved_source_metadata(self, key: str) -> _FakeSavedMetadata | None:
        if key in self._raising:
            raise self._raising[key]
        return self._records.get(key)

    def read_session_metadata(self, key: str) -> dict[str, Any] | None:
        return self._headers.get(key)

    def get_or_create(self, key: str) -> object:  # pragma: no cover
        raise AssertionError(f"get_or_create must never be called ({key})")


class _FakeRunStateReader:
    def __init__(self, snapshots: dict[str, dict[str, object]]) -> None:
        self._snapshots = snapshots

    def snapshot(self, session_key: str) -> dict[str, object] | None:
        return self._snapshots.get(session_key)


@dataclass(frozen=True)
class _FakeApproval:
    approval_id: str
    control_session_key: str
    session_key: str
    session_incarnation: str | None
    run_id: str | None
    effect_id: str | None
    generation: int | None
    summary: str
    kind: str = "native"
    turn_id: str | None = None
    tool_name: str | None = "exec"
    command: str | None = None
    save_exclusion_command: str | None = None
    child_id: str | None = None


class _FakeApprovalsReader:
    def __init__(self, by_key: dict[str, list[_FakeApproval]]) -> None:
        self._by_key = by_key

    def pending_approvals_for_key(self, session_key: str) -> list[_FakeApproval]:
        return list(self._by_key.get(session_key, ()))


def _pending_question(request_id: str, session_key: str, prompt: str) -> dict[str, Any]:
    return {"request_id": request_id, "session_key": session_key, "questions": [{"prompt": prompt}]}


async def test_four_example_sessions_grouping_counts_and_external_wait(
    tmp_path: Path,
) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-main")
    await store.initialize()

    evidence_file = tmp_path / "csv-benchmark.json"
    evidence_file.write_text('{"rows": 1000}', encoding="utf-8")

    # Project 1: Acme proposal (folderless) with 2 sessions (Research + Drafting)
    acme = await store.create_project(
        name="Acme",
        purpose="Client costed proposal",
        workspace_refs=[],
    )
    res_origin = _origin("websocket:acme-research", incarnation="inc-res")
    drf_origin = _origin("websocket:acme-drafting", incarnation="inc-drf")
    res_asg = await store.link_session(
        origin=res_origin,
        project_id=acme.id,
        role="Research",
        started_source_revision=1,
    )
    drf_asg = await store.link_session(
        origin=drf_origin,
        project_id=acme.id,
        role="Drafting",
        started_source_revision=1,
    )

    t0 = datetime(2026, 12, 13, 10, 52, tzinfo=timezone.utc)
    t1 = datetime(2026, 12, 13, 11, 18, tzinfo=timezone.utc)
    await store.seed_fixture_entry(
        project_id=acme.id,
        assignment_id=res_asg.id,
        kind="result",
        created_at=t1,
        payload=WorkEntryPayload(
            summary="Three quotes collected",
            next_action="Finish comparison for Drafting",
            source_origin=res_origin,
            source_turn_id="turn-res-1",
            source_run_id="run-res-1",
            source_revision=3,
            covers_turn=True,
        ),
    )
    await store.seed_fixture_entry(
        project_id=acme.id,
        assignment_id=drf_asg.id,
        kind="result",
        created_at=t0,
        payload=WorkEntryPayload(
            summary="Scope and timeline drafted",
            next_action="Draft cost section once budget is set",
            source_origin=drf_origin,
            source_turn_id="turn-drf-1",
            source_run_id="run-drf-1",
            source_revision=2,
            covers_turn=True,
        ),
    )

    # Project 2: Kohaku development with 2 sessions (CSV export + Reconnect)
    kohaku = await store.create_project(
        name="Kohaku",
        purpose="Desktop & Mobile reliability",
        workspace_refs=[str(tmp_path)],
    )
    csv_origin = _origin("websocket:kohaku-csv", incarnation="inc-csv")
    rec_origin = _origin("websocket:kohaku-reconnect", incarnation="inc-rec")
    csv_asg = await store.link_session(
        origin=csv_origin,
        project_id=kohaku.id,
        role="CSV export",
        started_source_revision=1,
    )
    rec_asg = await store.link_session(
        origin=rec_origin,
        project_id=kohaku.id,
        role="Reconnect",
        started_source_revision=1,
    )
    await store.seed_fixture_entry(
        project_id=kohaku.id,
        assignment_id=csv_asg.id,
        kind="result",
        created_at=t1,
        payload=WorkEntryPayload(
            summary="Small-file test passed",
            next_action="Check row count and peak memory",
            evidence_refs=[str(evidence_file)],
            source_origin=csv_origin,
            source_turn_id="turn-csv-1",
            source_run_id="run-csv-1",
            source_revision=3,
            covers_turn=True,
        ),
    )
    yesterday = t0 - timedelta(days=1)
    await store.seed_fixture_entry(
        project_id=kohaku.id,
        assignment_id=rec_asg.id,
        kind="result",
        created_at=yesterday,
        payload=WorkEntryPayload(
            summary="Emulator test passed",
            next_action="Repeat on device",
            external_wait="Waiting for a phone",
            source_origin=rec_origin,
            source_turn_id="turn-rec-1",
            source_run_id="run-rec-1",
            source_revision=2,
            covers_turn=True,
        ),
    )

    saved_records = {
        "websocket:acme-research": _FakeSavedMetadata(
            state=_FakeSourceState("store-alpha", "websocket:acme-research", "inc-res", 0, 4),
            last_settled_turn=SettledTurnSummary(
                store_identity="store-alpha",
                session_key="websocket:acme-research",
                incarnation="inc-res",
                generation=0,
                turn_id="turn-res-1",
                run_id="run-res-1",
                source_revision=3,
                event_count=4,
                settled_at=t1.isoformat(),
                disposition="completed",
            ),
            has_execution_lease=True,
        ),
        "websocket:acme-drafting": _FakeSavedMetadata(
            state=_FakeSourceState("store-alpha", "websocket:acme-drafting", "inc-drf", 0, 3),
            last_settled_turn=SettledTurnSummary(
                store_identity="store-alpha",
                session_key="websocket:acme-drafting",
                incarnation="inc-drf",
                generation=0,
                turn_id="turn-drf-1",
                run_id="run-drf-1",
                source_revision=2,
                event_count=3,
                settled_at=t0.isoformat(),
                disposition="completed",
            ),
            has_execution_lease=True,
        ),
        "websocket:kohaku-csv": _FakeSavedMetadata(
            state=_FakeSourceState("store-alpha", "websocket:kohaku-csv", "inc-csv", 0, 4),
            last_settled_turn=SettledTurnSummary(
                store_identity="store-alpha",
                session_key="websocket:kohaku-csv",
                incarnation="inc-csv",
                generation=0,
                turn_id="turn-csv-1",
                run_id="run-csv-1",
                source_revision=3,
                event_count=4,
                settled_at=t1.isoformat(),
                disposition="completed",
            ),
            has_execution_lease=True,
        ),
        # Reconnect settled a NEWER turn-rec-2 without a report!
        "websocket:kohaku-reconnect": _FakeSavedMetadata(
            state=_FakeSourceState("store-alpha", "websocket:kohaku-reconnect", "inc-rec", 0, 4),
            last_settled_turn=SettledTurnSummary(
                store_identity="store-alpha",
                session_key="websocket:kohaku-reconnect",
                incarnation="inc-rec",
                generation=0,
                turn_id="turn-rec-2",
                run_id="run-rec-2",
                source_revision=4,
                event_count=6,
                settled_at=t1.isoformat(),
                disposition="completed",
            ),
            has_execution_lease=False,
        ),
    }
    headers = {
        "websocket:acme-research": {
            "metadata": {"title": "Acme · Research", "_nanobot_model_preset": "cloud-sonnet"}
        },
        "websocket:acme-drafting": {
            "metadata": {"title": "Acme · Drafting", "_nanobot_model_preset": "local-qwen"}
        },
        "websocket:kohaku-csv": {"metadata": {"title": "Kohaku · CSV export"}},
        "websocket:kohaku-reconnect": {"metadata": {"title": "Kohaku · Reconnect"}},
    }
    run_snapshots = {
        "websocket:acme-research": {
            "state": "running",
            "turn_id": "turn-res-2",
            "run_id": "run-res-2",
            "source_incarnation": "inc-res",
            "started_at": 1000.0,
            "can_stop": True,
            "can_steer": True,
            "working_direction": "Checking support fees",
            "direction_sequence": 3,
        },
        "websocket:acme-drafting": {
            "state": "running",
            "turn_id": "turn-drf-2",
            "run_id": "run-drf-2",
            "source_incarnation": "inc-drf",
            "started_at": 1001.0,
            "can_stop": True,
            "can_steer": True,
            "working_direction": "Writing introduction",
            "direction_sequence": 2,
        },
        "websocket:kohaku-csv": {
            "state": "running",
            "turn_id": "turn-csv-2",
            "run_id": "run-csv-2",
            "source_incarnation": "inc-csv",
            "started_at": 1002.0,
            "can_stop": True,
            "can_steer": True,
            "working_direction": "Testing 100,000 rows",
            "direction_sequence": 4,
        },
    }

    cfg = Config(
        providers={"anthropic": ProviderConfig(api_key="sk-test"), "ollama": ProviderConfig(api_base="http://localhost:11434/v1")},
        model_presets={
            "cloud-sonnet": ModelPresetConfig(model="claude-sonnet-4-5", provider="anthropic"),
            "local-qwen": ModelPresetConfig(model="qwen3:32b", provider="ollama"),
        },
    )
    cfg.agents.defaults.model = "claude-sonnet-4-5"
    cfg.agents.defaults.provider = "anthropic"

    projection = ProjectsReadProjection(
        store,
        source_reader=_FakeSavedSourceReader(saved_records, headers),
        run_state_reader=_FakeRunStateReader(run_snapshots),
        approvals_reader=_FakeApprovalsReader({}),
        config_provider=cfg,
        questions_reader=lambda: [_pending_question(
            "q-budget", "websocket:acme-drafting", "Owner to choose a budget for costs",
        )],
    )

    overview = await projection.overview()
    assert overview.total_projects == 2
    assert overview.has_active_runs is True
    assert overview.active_run_count == 3
    assert overview.needs_attention_count == 1
    assert overview.top_attention is not None
    assert overview.top_attention.kind == "question"
    assert overview.top_attention.id == "question:q-budget"
    assert overview.running_run_count == 2
    assert overview.top_attention.prompt == "Owner to choose a budget for costs"

    acme_view, kohaku_view = overview.projects
    assert acme_view.counts.active_runs == 2
    assert acme_view.counts.needs_attention == 1
    res_row, drf_row = acme_view.project_sessions
    assert res_row.live_activity.state == "running"
    assert res_row.live_activity.direction == "Checking support fees"
    assert res_row.live_activity.direction_sequence == 3
    assert res_row.progress.last_result_summary == "Three quotes collected"
    assert res_row.progress.settlement_status == "covered"
    assert res_row.model_locality == "cloud"
    assert drf_row.live_activity.direction == "Writing introduction"
    assert drf_row.model_locality == "local"
    assert len(drf_row.attention.open_questions) == 1
    assert "\n" not in acme_view.summary

    # Reconnect has external_wait WITHOUT inflating needs_attention!
    assert kohaku_view.counts.active_runs == 1
    assert kohaku_view.counts.needs_attention == 0
    assert kohaku_view.attention_items == []
    csv_row, rec_row = kohaku_view.project_sessions
    assert csv_row.live_activity.direction == "Testing 100,000 rows"
    assert csv_row.progress.evidence_status == "available"
    assert csv_row.progress.settlement_status == "covered"
    assert csv_row.model_locality == "cloud"
    assert rec_row.live_activity.state == "idle"
    assert rec_row.attention.external_wait == "Waiting for a phone"
    assert rec_row.progress.last_result_summary == "Emulator test passed"
    assert rec_row.progress.settlement_status == "unconfirmed"
    assert "\n" not in kohaku_view.summary


async def test_crash_lease_recovery_and_origin_mismatch_fail_closed(
    tmp_path: Path,
) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-main")
    await store.initialize()

    proj = await store.create_project(name="Safety", purpose="State verification")
    lease_origin = _origin("websocket:crash-lease", incarnation="inc-lease")
    rec_origin = _origin("websocket:recovery", incarnation="inc-rec")
    reset_origin = _origin("websocket:reset-chat", incarnation="inc-old", generation=0)
    missing_origin = _origin("websocket:deleted-chat", incarnation="inc-del")

    await store.link_session(origin=lease_origin, project_id=proj.id, role="Lease")
    await store.link_session(origin=rec_origin, project_id=proj.id, role="Recovery")
    reset_asg = await store.link_session(origin=reset_origin, project_id=proj.id, role="Reset")
    await store.link_session(origin=missing_origin, project_id=proj.id, role="Missing")

    # Seed a prior dated result for reset_asg — must stay visible even after /new mismatch!
    await store.seed_fixture_entry(
        project_id=proj.id,
        assignment_id=reset_asg.id,
        kind="result",
        payload=WorkEntryPayload(
            summary="Old origin verified result",
            source_origin=reset_origin,
            source_turn_id="t1",
            source_run_id="r1",
            source_revision=1,
            covers_turn=True,
        ),
    )

    saved = {
        "websocket:crash-lease": _FakeSavedMetadata(
            state=_FakeSourceState("store-alpha", "websocket:crash-lease", "inc-lease", 0, 2),
            has_execution_lease=True,
        ),
        "websocket:recovery": _FakeSavedMetadata(
            state=_FakeSourceState("store-alpha", "websocket:recovery", "inc-rec", 0, 2),
            recovery_required=True,
        ),
        # /new bumped generation to 1 and changed incarnation!
        "websocket:reset-chat": _FakeSavedMetadata(
            state=_FakeSourceState("store-alpha", "websocket:reset-chat", "inc-new", 1, 1),
        ),
    }
    # Even if the new session has a live run and a live approval, reset_asg must NOT leak it!
    run_snapshots = {
        "websocket:reset-chat": {
            "state": "running",
            "turn_id": "t-new",
            "run_id": "r-new",
            "source_incarnation": "inc-new",
            "started_at": 500.0,
            "can_stop": True,
            "working_direction": "Secret new session work",
            "direction_sequence": 1,
        },
        # Mismatched incarnation on recovery session must also be rejected
        "websocket:recovery": {
            "state": "running",
            "turn_id": "t-rec",
            "run_id": "r-rec",
            "source_incarnation": "inc-other",
            "started_at": 500.0,
            "can_stop": True,
        },
    }
    approvals = {
        "websocket:reset-chat": [
            _FakeApproval(
                approval_id="appr-new",
                control_session_key="websocket:reset-chat",
                session_key="websocket:reset-chat",
                session_incarnation="inc-new",
                run_id="r-new",
                effect_id="eff-1",
                generation=1,
                summary="Must not leak to old assignment",
            )
        ]
    }
    projection = ProjectsReadProjection(
        store,
        source_reader=_FakeSavedSourceReader(saved),
        run_state_reader=_FakeRunStateReader(run_snapshots),
        approvals_reader=_FakeApprovalsReader(approvals),
    )

    detail = await projection.detail(proj.id)
    assert detail is not None
    by_role = {row.role: row for row in detail.project.project_sessions}

    # Mid-turn crash lease + no live run -> unknown (never idle!)
    assert by_role["Lease"].origin_status == "verified"
    assert by_role["Lease"].live_activity.state == "unknown"
    assert by_role["Lease"].progress.settlement_status == "unknown"

    # recovery_required -> unknown
    assert by_role["Recovery"].origin_status == "verified"
    assert by_role["Recovery"].live_activity.state == "unknown"

    # Origin mismatch -> unknown live activity & settlement, no leaked direction/approval, prior result kept!
    assert by_role["Reset"].origin_status == "mismatch"
    assert by_role["Reset"].live_activity.state == "unknown"
    assert by_role["Reset"].live_activity.direction is None
    assert by_role["Reset"].attention.pending_approvals == []
    assert by_role["Reset"].progress.last_result_summary == "Old origin verified result"
    assert by_role["Reset"].progress.settlement_status == "unknown"

    # Deleted/missing session -> origin_status == "missing", live_activity == "unknown"
    assert by_role["Missing"].origin_status == "missing"
    assert by_role["Missing"].live_activity.state == "unknown"
    assert detail.project.counts.active_runs == 0
    assert detail.project.counts.needs_attention == 0


async def test_late_report_fills_turn_b_while_turn_c_runs_and_missing_evidence(
    tmp_path: Path,
) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-main")
    await store.initialize()

    proj = await store.create_project(name="Streaming", workspace_refs=[str(tmp_path)])
    origin = _origin("websocket:worker-1", incarnation="inc-w1")
    asg = await store.link_session(
        origin=origin,
        project_id=proj.id,
        role="Worker",
        started_source_revision=1,
    )
    missing_file = tmp_path / "missing-artifact.csv"
    await store.seed_fixture_entry(
        project_id=proj.id,
        assignment_id=asg.id,
        kind="result",
        created_at=datetime(2026, 12, 13, 9, 0, tzinfo=timezone.utc),
        payload=WorkEntryPayload(
            summary="Turn A passed",
            evidence_refs=[str(missing_file)],
            source_origin=origin,
            source_turn_id="turn-A",
            source_run_id="run-A",
            source_revision=2,
            covers_turn=True,
        ),
    )

    saved = {
        "websocket:worker-1": _FakeSavedMetadata(
            state=_FakeSourceState("store-alpha", "websocket:worker-1", "inc-w1", 0, 5),
            last_settled_turn=SettledTurnSummary(
                store_identity="store-alpha",
                session_key="websocket:worker-1",
                incarnation="inc-w1",
                generation=0,
                turn_id="turn-B",
                run_id="run-B",
                source_revision=4,
                event_count=8,
                settled_at="2026-12-13T10:00:00+00:00",
                disposition="completed",
            ),
            has_execution_lease=True,
        )
    }
    runs = {
        "websocket:worker-1": {
            "state": "running",
            "turn_id": "turn-C",
            "run_id": "run-C",
            "source_incarnation": "inc-w1",
            "started_at": 2000.0,
            "can_stop": True,
            "working_direction": "Running turn C",
            "direction_sequence": 1,
        }
    }
    projection = ProjectsReadProjection(
        store,
        source_reader=_FakeSavedSourceReader(saved),
        run_state_reader=_FakeRunStateReader(runs),
    )

    before = await projection.detail(proj.id)
    assert before is not None
    row_before = before.project.project_sessions[0]
    assert row_before.live_activity.state == "running"
    assert row_before.live_activity.turn_id == "turn-C"
    assert row_before.progress.settlement_status == "unconfirmed"
    assert row_before.progress.last_result_summary == "Turn A passed"
    assert row_before.progress.evidence_status == "unavailable"
    assert before.project.counts.active_runs == 1
    assert before.project.counts.needs_attention == 0

    # Now a late report arrives covering turn B while turn C continues running
    await store.seed_fixture_entry(
        project_id=proj.id,
        assignment_id=asg.id,
        kind="result",
        created_at=datetime(2026, 12, 13, 10, 1, tzinfo=timezone.utc),
        payload=WorkEntryPayload(
            summary="Turn B confirmed late",
            next_action="Wait for turn C",
            source_origin=origin,
            source_turn_id="turn-B",
            source_run_id="run-B",
            source_revision=4,
            covers_turn=True,
        ),
    )
    after = await projection.detail(proj.id)
    assert after is not None
    row_after = after.project.project_sessions[0]
    assert row_after.live_activity.state == "running"
    assert row_after.live_activity.turn_id == "turn-C"
    assert row_after.progress.settlement_status == "covered"
    assert row_after.progress.last_result_summary == "Turn B confirmed late"
    assert row_after.progress.evidence_status == "none"
    assert after.project.counts.needs_attention == 0


async def test_zero_llm_calls_and_zero_transcript_scans_with_real_session_manager(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sessions_root = tmp_path / "sessions"
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True)

    lease = await DurableSessionAuthority(
        workspace, sessions_root=sessions_root
    ).acquire()
    manager = lease.manager
    try:
        key = "websocket:real-session"
        assert manager.upsert_session_metadata(
            key, {"webui": True, "title": "Real Session Title"}, create_if_absent=True
        )

        # Settle one real canonical turn via SourceTurnWriter
        backend = manager._jsonl_store  # pyright: ignore[reportPrivateUsage]
        from kohaku.session.execution_owner import acquire_execution
        from kohaku.session.source_store import SourceSessionStore

        async with acquire_execution(backend, key, run_id="run-real-1") as owner:
            writer = SourceTurnWriter(backend.source, owner, run_id="run-real-1")
            writer.begin_root_turn(turn_id="turn-real-1")
            writer.append_message({"role": "user", "content": "private prompt"})
            writer.append_message({"role": "assistant", "content": "private transcript reply"})
            writer.settle_root_turn("completed", turn_id="turn-real-1")

        owner_store_id = hashlib.sha256(str(manager.sessions_dir.resolve()).encode()).hexdigest()
        store = WorkStore.for_runtime(tmp_path / "data", owner_store_id=owner_store_id)
        await store.initialize()

        proj = await store.create_project(name="Real Store")
        asg = await store.link_existing_session(
            source_reader=manager,
            session_key=key,
            project_id=proj.id,
            role="Researcher",
        )
        assert asg.origin.store_identity == owner_store_id

        # Forbid get_or_create and JSONL body reads during projection!
        def forbid(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError(
                "get_or_create / transcript body scan is forbidden during project reads"
            )

        monkeypatch.setattr(manager, "get_or_create", forbid)
        monkeypatch.setattr(backend.source, "load_source_snapshot", forbid)
        monkeypatch.setattr(SourceSessionStore, "_read_unlocked", forbid)
        monkeypatch.setattr(backend, "load", forbid)

        projection = ProjectsReadProjection(
            store,
            source_reader=manager,
            run_state_reader=_FakeRunStateReader({}),
            approvals_reader=_FakeApprovalsReader({}),
            session_metadata_reader=manager,
        )
        overview = await projection.overview()
        assert overview.total_projects == 1
        row = overview.projects[0].project_sessions[0]
        assert row.origin_status == "verified"
        assert row.title == "Real Session Title"
        assert row.live_activity.state == "idle"
        assert row.progress.settlement_status == "unconfirmed"
    finally:
        if lease.close is not None:
            await lease.close()


async def test_pagination_questions_approvals_and_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-main")
    await store.initialize()

    p1 = await store.create_project(name="Project 1")
    p2 = await store.create_project(name="Project 2")
    await store.create_project(name="Project 3", archived=True)

    # A retired historical assignment beside its replacement
    old_origin = _origin("websocket:p1-worker", incarnation="inc-old", generation=0)
    new_origin = _origin("websocket:p1-worker", incarnation="inc-new", generation=1)
    await store.link_session(
        origin=old_origin,
        project_id=p1.id,
        role="Old Worker",
        started_source_revision=1,
    )
    await store.link_session(
        origin=new_origin,
        project_id=p1.id,
        role="Direct Worker",
        retire_existing=True,
        ended_source_revision=3,
        started_source_revision=4,
    )

    p2_origin = _origin("websocket:p2-worker", incarnation="inc-p2")
    await store.link_session(origin=p2_origin, project_id=p2.id, role="P2 Worker")

    saved = {
        "websocket:p1-worker": _FakeSavedMetadata(
            state=_FakeSourceState("store-alpha", "websocket:p1-worker", "inc-new", 1, 5),
        ),
        "websocket:p2-worker": _FakeSavedMetadata(
            state=_FakeSourceState("store-alpha", "websocket:p2-worker", "inc-p2", 0, 2),
        ),
    }
    approvals = {
        "websocket:p2-worker": [
            _FakeApproval(
                approval_id="appr-p2",
                control_session_key="websocket:p2-worker",
                session_key="websocket:p2-worker",
                session_incarnation="inc-p2",
                run_id="run-p2",
                effect_id="eff-p2",
                generation=0,
                summary="Approve rm command",
                kind="external_harness",
            )
        ]
    }
    runs = {
        "websocket:p2-worker": {
            "state": "waiting_approval",
            "turn_id": "turn-p2",
            "run_id": "run-p2",
            "source_incarnation": "inc-p2",
            "started_at": 100.0,
            "can_stop": True,
        }
    }
    projection = ProjectsReadProjection(
        store,
        source_reader=_FakeSavedSourceReader(saved, {
            "websocket:p2-worker": {"metadata": {"title": "Approval session title"}},
        }),
        run_state_reader=_FakeRunStateReader(runs),
        approvals_reader=_FakeApprovalsReader(approvals),
        questions_reader=lambda: [
            _pending_question("q-p1", "websocket:p1-worker", "Choose a direction"),
            _pending_question("q-p2", "websocket:p2-worker", "Assignment question"),
        ],
    )
    # The previous algorithm built every full payload before slicing and aggregating.
    from kohaku.projects.projection import (
        ProjectsOverviewResponse,
        _attention_sort_key,
        _encode_cursor,
    )

    observed_at = datetime(2026, 12, 13, 12, tzinfo=timezone.utc)
    monkeypatch.setattr("kohaku.projects.projection.utc_now", lambda: observed_at)
    async def legacy_pages(include_archived: bool) -> list[ProjectsOverviewResponse]:
        projects = await store.list_projects(include_archived=include_archived)
        payloads = [
            (await projection._project_payload(project, include_history=False))[0]
            for project in projects
        ]
        active_count = sum(payload.counts.active_runs for payload in payloads)
        running_count = sum(
            1
            for payload in payloads
            for row in payload.project_sessions
            if row.live_activity.state == "running"
            and not (
                row.recovery_required or row.attention.pending_approvals or row.attention.open_questions
            )
        )
        attention = sorted(
            (item for payload in payloads for item in payload.attention_items),
            key=_attention_sort_key,
        )
        return [
            ProjectsOverviewResponse(
                observed_at=observed_at.isoformat(), freshness=projection._freshness,
                has_active_runs=active_count > 0, active_run_count=active_count,
                running_run_count=running_count, needs_attention_count=len(attention),
                top_attention=attention[0],
                projects=[payload], total_projects=len(payloads),
                next_cursor=(
                    _encode_cursor(payload.id, include_archived=include_archived)
                    if index + 1 < len(payloads) else None
                ),
            )
            for index, payload in enumerate(payloads)
        ]

    for include_archived in (False, True):
        cursor = None
        for expected in await legacy_pages(include_archived):
            with (
                patch.object(projection, "_project_payload", wraps=projection._project_payload) as full,
                patch.object(projection, "_derive_progress", wraps=projection._derive_progress) as progress,
            ):
                actual = await projection.overview(
                    limit=1, cursor=cursor, include_archived=include_archived,
                )
            assert actual.model_dump(mode="json") == expected.model_dump(mode="json")
            assert [call.args[0].id for call in full.call_args_list] == [expected.projects[0].id]
            assert progress.call_count == len(actual.projects[0].project_sessions)
            cursor = actual.next_cursor
        empty = await projection.overview(
            limit=1,
            cursor=_encode_cursor(expected.projects[0].id, include_archived=include_archived),
            include_archived=include_archived,
        )
        assert empty.model_dump(mode="json") == expected.model_copy(update={
            "projects": [], "next_cursor": None,
        }).model_dump(mode="json")

    # Page 1: limit=1 (excludes archived p3)
    page1 = await projection.overview(limit=1)
    assert page1.total_projects == 2
    assert len(page1.projects) == 1
    assert page1.projects[0].id == p1.id
    assert page1.next_cursor is not None
    # Totals cover ALL non-archived projects even when paginated
    assert page1.active_run_count == 1
    assert page1.needs_attention_count == 3
    assert page1.top_attention is not None
    assert page1.top_attention.kind == "approval"
    assert page1.top_attention.title == "Approval session title"
    assert page1.top_attention.project_id == p2.id
    assert page1.top_attention.approval_target is not None
    assert page1.top_attention.approval_target.approval_id == "appr-p2"

    # Page 2
    page2 = await projection.overview(limit=1, cursor=page1.next_cursor)
    assert len(page2.projects) == 1
    assert page2.projects[0].id == p2.id
    assert page2.next_cursor is None

    # Include archived
    archived_page = await projection.overview(limit=10, include_archived=True)
    assert archived_page.total_projects == 3

    # Invalid cursor & limit rejected
    with pytest.raises(ValueError):
        await projection.overview(cursor="not-valid-base64")
    with pytest.raises(ValueError):
        await projection.overview(cursor=page1.next_cursor, include_archived=True)
    with pytest.raises(ValueError, match="cursor target not found"):
        await projection.overview(cursor=_encode_cursor("missing-project", include_archived=False))
    with pytest.raises(ValueError):
        await projection.overview(limit=0)
    with pytest.raises(ValueError):
        await projection.overview(limit=101)

    # Detail with include_history
    detail_no_hist = await projection.detail(p1.id, include_history=False)
    assert detail_no_hist is not None
    assert len(detail_no_hist.project.project_sessions) == 1
    assert detail_no_hist.historical_assignments == []

    detail_with_hist = await projection.detail(p1.id, include_history=True)
    assert detail_with_hist is not None
    assert len(detail_with_hist.historical_assignments) == 1
    assert detail_with_hist.historical_assignments[0].role == "Old Worker"
    assert detail_with_hist.historical_assignments[0].live_activity.state == "idle"


@pytest.mark.parametrize("read_failure", [False, True])
async def test_projection_metadata_memo_is_bounded_to_one_request(
    tmp_path: Path, read_failure: bool,
) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-main")
    await store.initialize()
    project = await store.create_project(name="Repeated session")
    origin = _origin("websocket:repeated")
    first = await store.link_session(
        origin=origin, project_id=project.id, role="Project session",
    )
    reader = _FakeSavedSourceReader(
        {origin.session_key: _FakeSavedMetadata(
            state=_FakeSourceState("store-alpha", origin.session_key, "inc-1", 0, 3),
        )},
        {origin.session_key: {"metadata": {"title": "First title"}}},
        raising_keys={origin.session_key: OSError("unreadable")} if read_failure else None,
    )
    projection = ProjectsReadProjection(store, source_reader=reader)
    # Simulate the same source referenced by two rows in one overview.
    duplicate = first.model_copy(update={"id": "duplicate"})
    with (
        patch.object(store, "list_assignments", return_value=[first, duplicate]),
        patch.object(reader, "read_saved_source_metadata", wraps=reader.read_saved_source_metadata) as saved,
        patch.object(reader, "read_session_metadata", wraps=reader.read_session_metadata) as header,
    ):
        overview = await projection.overview()
        saved.assert_called_once_with(origin.session_key)
        assert header.call_count == (0 if read_failure else 1)
        assert len(overview.projects[0].project_sessions) == 2

    # A real historical relink also repeats the source in a detail request.
    await store.link_session(
        origin=origin, project_id=project.id, role="Relinked session",
        retire_existing=True, ended_source_revision=2, started_source_revision=3,
    )
    reader._headers[origin.session_key] = {"metadata": {"title": "New title"}}
    with (
        patch.object(reader, "read_saved_source_metadata", wraps=reader.read_saved_source_metadata) as saved,
        patch.object(reader, "read_session_metadata", wraps=reader.read_session_metadata) as header,
    ):
        detail = await projection.detail(project.id, include_history=True)
        assert detail is not None
        saved.assert_called_once_with(origin.session_key)
        assert header.call_count == (0 if read_failure else 1)
        assert len(detail.historical_assignments) == 1
        if not read_failure:
            assert detail.historical_assignments[0].title == "New title"
            assert detail.project.project_sessions[0].title == "New title"


@pytest.mark.parametrize("source_state", [
    "running", "waiting_approval", "stopping", "idle", "mismatch", "missing", "read_failed",
    "recovery", "lease", "snapshot_mismatch",
])
async def test_overview_aggregate_origin_checks_match_full_projection(
    tmp_path: Path, source_state: str,
) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-main")
    await store.initialize()
    await store.create_project(name="First page")
    project = await store.create_project(name="Later page")
    origin = _origin("websocket:later")
    assignment = await store.link_session(origin=origin, project_id=project.id, role="Later worker")
    await store.seed_fixture_entry(
        project_id=project.id, assignment_id=assignment.id, kind="result",
        payload=WorkEntryPayload(summary="Later result", source_origin=origin, source_revision=1),
    )
    reader = _FakeSavedSourceReader(
        {} if source_state == "missing" else {origin.session_key: _FakeSavedMetadata(
            state=_FakeSourceState(
                "store-alpha", origin.session_key, "inc-new" if source_state == "mismatch" else "inc-1",
                0, 2,
            ),
            recovery_required=source_state == "recovery",
            has_execution_lease=source_state == "lease",
        )},
        {origin.session_key: {"metadata": {"title": "Verified title"}}},
        raising_keys={origin.session_key: OSError("read failed")} if source_state == "read_failed" else None,
    )
    snapshots = {} if source_state in {"idle", "lease"} else {origin.session_key: {
        "state": source_state if source_state in {"waiting_approval", "stopping"} else "running",
        "source_incarnation": "inc-other" if source_state == "snapshot_mismatch" else "inc-1",
    }}
    projection = ProjectsReadProjection(
        store, source_reader=reader, run_state_reader=_FakeRunStateReader(snapshots),
        approvals_reader=_FakeApprovalsReader({origin.session_key: [_FakeApproval(
            approval_id="later-approval", control_session_key=origin.session_key,
            session_key=origin.session_key, session_incarnation="inc-1", run_id="run-1",
            effect_id="effect-1", generation=0, summary="Later approval",
        )]}),
        questions_reader=lambda: [_pending_question("q-later", origin.session_key, "Later question")],
    )
    full = await projection.overview(limit=100)
    page = await projection.overview(limit=1)
    from kohaku.projects.projection import _encode_cursor

    expected = full.model_copy(update={
        "projects": full.projects[:1],
        "next_cursor": _encode_cursor(full.projects[0].id, include_archived=False),
    })
    assert page.model_dump(exclude={"observed_at"}) == expected.model_dump(exclude={"observed_at"})
    assert page.active_run_count == int(source_state in {"running", "waiting_approval", "stopping"})
    unverified = source_state in {"mismatch", "missing", "read_failed"}
    assert page.needs_attention_count == (0 if unverified else 2)
    if unverified:
        assert page.top_attention is None
    else:
        assert page.top_attention is not None
        assert page.top_attention.project_id == project.id
        assert page.top_attention.title == "Verified title"


@pytest.mark.parametrize("answered", [True, False])
async def test_ask_user_question_needs_an_answer_until_it_is_resolved(
    tmp_path: Path, answered: bool,
) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-main")
    await store.initialize()
    project = await store.create_project(name="Questions")
    origin = _origin("websocket:asking")
    await store.link_session(origin=origin, project_id=project.id, role="Research")
    refreshed = asyncio.Event()

    async def invalidate() -> None:
        refreshed.set()

    tool = AskUserTool(invalidate)
    projection = ProjectsReadProjection(
        store,
        source_reader=_FakeSavedSourceReader(
            {origin.session_key: _FakeSavedMetadata(
                state=_FakeSourceState("store-alpha", origin.session_key, "inc-1", 0, 2),
            )},
            {origin.session_key: {"metadata": {"title": "Vendor research"}}},
        ),
        run_state_reader=_FakeRunStateReader({origin.session_key: {
            "state": "running", "source_incarnation": "inc-1",
        }}),
        questions_reader=tool.pending,
    )
    before = await projection.overview()
    assert (before.needs_attention_count, before.running_run_count) == (0, 1)

    with request_context(RequestContext(
        channel="websocket", chat_id="asking", session_key=origin.session_key,
    )):
        asking = asyncio.create_task(tool.execute(
            questions=[{"prompt": "Which vendor?"}, {"prompt": "What budget?"}],
        ))
    async with asyncio.timeout(10):
        await refreshed.wait()
    request_id = tool.pending()[0]["request_id"]

    waiting = await projection.overview()
    row = waiting.projects[0].project_sessions[0]
    [item] = row.attention.open_questions
    assert item.model_dump() == {
        "id": f"question:{request_id}",
        "kind": "question",
        "project_id": project.id,
        "project_name": "Questions",
        "assignment_id": row.assignment_id,
        "session_key": origin.session_key,
        "chat_id": "asking",
        "title": "Vendor research",
        "prompt": "Which vendor? \u00b7 What budget?",
        "created_at": None,
        "approval_target": None,
    }
    assert waiting.top_attention == item
    assert waiting.projects[0].attention_items == [item]
    assert waiting.needs_attention_count == waiting.projects[0].counts.needs_attention == 1
    assert (waiting.active_run_count, waiting.running_run_count) == (1, 0)

    refreshed.clear()
    assert tool.reply({
        "request_id": request_id,
        "session_key": origin.session_key,
        "answers": [["Acme"], ["25000"]] if answered else None,
    })
    async with asyncio.timeout(10):
        await asking
    assert refreshed.is_set()

    after = await projection.overview()
    assert after.projects[0].project_sessions[0].attention.open_questions == []
    assert after.top_attention is None
    assert (after.needs_attention_count, after.running_run_count) == (0, 1)
