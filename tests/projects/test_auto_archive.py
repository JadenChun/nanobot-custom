"""Finished project sessions are archived by the gateway's periodic cleanup."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from kohaku.config.schema import SuperAgentConfig, SuperAgentRetentionConfig
from kohaku.projects.models import SourceOrigin, WorkEntryPayload, utc_now
from kohaku.projects.mutations import ProjectsMutationService
from kohaku.projects.projection import ProjectsReadProjection
from kohaku.projects.retention import ProjectsRetentionRuntime, archive_finished_sessions
from kohaku.projects.store import WorkStore
from kohaku.session.manager import SessionManager
from kohaku.session.routed_queue import DestinationRoutedQueue
from kohaku.session.source_store import SettledTurnSummary
from tests.projects.test_projects_projection import (
    _FakeApproval,
    _FakeApprovalsReader,
    _FakeRunStateReader,
    _FakeSavedMetadata,
    _FakeSavedSourceReader,
    _FakeSourceState,
)

KEY = "websocket:worker"
ORIGIN = SourceOrigin(store_identity="store", session_key=KEY, incarnation="inc", generation=0)


async def _store(tmp_path: Path) -> WorkStore:
    store = WorkStore(tmp_path / "work.db", owner_store_id="store")
    await store.create_project(name="Sample", project_id="p")
    await store.create_outcome(project_id="p", objective="Goal", outcome_id="o")
    await store.link_session(
        project_id="p", outcome_id="o", assignment_id="a", role="Drafting", origin=ORIGIN
    )
    return store


def _projection(
    store: WorkStore,
    *,
    run: str | None = None,
    settled_at: datetime | None = None,
    disposition: str = "completed",
    incarnation: str = "inc",
    recovery: bool = False,
    approvals: list[_FakeApproval] | None = None,
) -> ProjectsReadProjection:
    settled = SettledTurnSummary(
        store_identity="store", session_key=KEY, incarnation="inc", generation=0,
        turn_id="turn", run_id="run", source_revision=2, event_count=2,
        settled_at=(settled_at or utc_now()).isoformat(),
        disposition=disposition,  # type: ignore[arg-type]
    )
    saved = _FakeSavedMetadata(
        state=_FakeSourceState("store", KEY, incarnation, 0, 2),
        last_settled_turn=settled, recovery_required=recovery,
    )
    snapshots: dict[str, dict[str, object]] = {} if run is None else {
        KEY: {"state": run, "run_id": "run", "turn_id": "turn", "source_incarnation": "inc"}
    }
    return ProjectsReadProjection(
        store, source_reader=_FakeSavedSourceReader({KEY: saved}),
        run_state_reader=_FakeRunStateReader(snapshots),
        approvals_reader=_FakeApprovalsReader({KEY: approvals or []}),
    )


async def _sweep(
    store: WorkStore, projection: ProjectsReadProjection, *, days: float = 8, quiet_days: int = 7
) -> int:
    return await archive_finished_sessions(
        store, ProjectsMutationService(store), projection,
        quiet_days=quiet_days, now=utc_now() + timedelta(days=days),
    )


async def _archived(store: WorkStore) -> bool:
    link = await store.get_assignment("a")
    assert link is not None and link.active
    return link.archived_at is not None


async def test_archives_after_quiet_days_and_only_once(tmp_path: Path) -> None:
    store = await _store(tmp_path)
    projection = _projection(store)
    assert await _sweep(store, projection, days=6) == 0
    assert await _sweep(store, projection, days=8, quiet_days=0) == 0
    assert not await _archived(store)
    assert await _sweep(store, projection) == 1
    assert await _archived(store)
    detail = await projection.detail("p")
    assert detail is not None and [row.assignment_id for row in detail.archived_sessions] == ["a"]
    assert await _sweep(store, projection, days=30) == 0


@pytest.mark.parametrize("disposition", ["accepted", "cancelled"])
async def test_closed_goal_archives_without_waiting(tmp_path: Path, disposition: str) -> None:
    store = await _store(tmp_path)
    service = ProjectsMutationService(store)
    settled_at = utc_now()
    await service.update_outcome(
        operation_id="close", project_id="p", outcome_id="o", expected_revision=1,
        disposition=disposition,  # type: ignore[arg-type]
    )
    # A turn after the goal closed means the session is still in use.
    assert await _sweep(
        store, _projection(store, settled_at=utc_now() + timedelta(minutes=5)), days=1) == 0
    assert await _sweep(store, _projection(store, settled_at=settled_at), days=0.01) == 1


async def test_restoring_is_respected_for_another_quiet_period(tmp_path: Path) -> None:
    store = await _store(tmp_path)
    service = ProjectsMutationService(store)
    old = utc_now() - timedelta(days=20)
    await store.run_write(lambda c: c.execute(
        "UPDATE assignments SET started_at=? WHERE id='a'", (old.isoformat(),)).rowcount)
    projection = _projection(store, settled_at=old)
    assert await _sweep(store, projection, days=0) == 1
    await service.archive_assignment(
        operation_id="restore", project_id="p", assignment_id="a", archived=False,
        expected_revision=2,
    )
    assert await _sweep(store, projection, days=1) == 0
    assert await _sweep(store, projection, days=8) == 1


@pytest.mark.parametrize("state", [
    "running", "waiting_approval", "stopping", "failed", "interrupted", "recovery", "reset",
    "approval", "question", "review", "external", "held", "claim",
])
async def test_never_archives_while_something_is_open(tmp_path: Path, state: str) -> None:
    store = await _store(tmp_path)
    projection = _projection(store)
    if state in {"running", "waiting_approval", "stopping"}:
        projection = _projection(store, run=state)
    elif state in {"failed", "interrupted"}:
        projection = _projection(store, disposition=state)
    elif state == "recovery":
        projection = _projection(store, recovery=True)
    elif state == "reset":
        projection = _projection(store, incarnation="another")
    elif state == "approval":
        projection = _projection(store, approvals=[_FakeApproval(
            approval_id="x", control_session_key=KEY, session_key=KEY, session_incarnation="inc",
            run_id="run", effect_id="e", generation=0, summary="Run a command")])
    elif state == "held":
        await ProjectsMutationService(store).update_outcome(
            operation_id="hold", project_id="p", outcome_id="o", expected_revision=1, held=True)
    elif state == "claim":
        await store.run_write(lambda c: c.execute("""INSERT INTO dispatch_attempts
            (action_id,operation_id,project_id,outcome_id,step_id,step_revision,assignment_id,
             assignment_revision,mode,actor_kind,actor_id,source_store_identity,
             source_session_key,source_incarnation,source_generation,payload_digest,instruction,
             status,claim_state,created_at,updated_at)
            VALUES ('action','op','p','o','step',1,'a',1,'start','owner','owner','store',
                    'websocket:worker','inc',0,'digest','Work','claimed','active',?,?)""",
            (utc_now().isoformat(), utc_now().isoformat())).rowcount)
    else:
        payload = {
            "question": WorkEntryPayload(summary="Which budget?", question_status="open"),
            "review": WorkEntryPayload(summary="Check this", needs_review=True),
            "external": WorkEntryPayload(summary="Waiting", external_wait="Supplier reply"),
        }[state]
        await store.append_work_entry(
            project_id="p", outcome_id="o", assignment_id="a",
            kind="question" if state == "question" else "note",
            subject="Budget" if state == "question" else None,
            actor_kind="owner", actor_id="owner", payload=payload,
        )
    assert await _sweep(store, projection, days=60) == 0
    assert not await _archived(store)


async def test_answering_a_question_counts_as_activity(tmp_path: Path) -> None:
    store = await _store(tmp_path)
    service = ProjectsMutationService(store)
    old = utc_now() - timedelta(days=20)
    question = await store.append_work_entry(
        project_id="p", outcome_id="o", assignment_id="a", kind="question", subject="Budget",
        actor_kind="owner", actor_id="owner",
        payload=WorkEntryPayload(summary="Which budget?", question_status="open"),
    )
    await store.run_write(lambda c: c.execute(
        "UPDATE assignments SET started_at=? WHERE id='a'", (old.isoformat(),)).rowcount)
    await store.run_write(lambda c: c.execute(
        "UPDATE work_entries SET created_at=?", (old.isoformat(),)).rowcount)
    await service.resolve_question(
        operation_id="answer", project_id="p", question_entry_id=question.id,
        expected_revision=question.revision, answer_value="Small",
    )
    projection = _projection(store, settled_at=old)
    assert await _sweep(store, projection, days=1) == 0
    assert await _sweep(store, projection, days=8) == 1


async def test_question_arriving_during_the_check_is_not_hidden(tmp_path: Path) -> None:
    store = await _store(tmp_path)
    projection = _projection(store, settled_at=utc_now() - timedelta(days=1))
    seen_at = utc_now()
    await store.append_work_entry(
        project_id="p", outcome_id="o", assignment_id="a", kind="question", subject="Budget",
        actor_kind="owner", actor_id="owner",
        payload=WorkEntryPayload(summary="Which budget?", question_status="open"),
    )
    await ProjectsMutationService(store).archive_assignment(
        operation_id="op", project_id="p", assignment_id="a", archived=True, expected_revision=1,
        seen_at=seen_at,
    )
    detail = await projection.detail("p")
    assert detail is not None and detail.archived_sessions == []
    assert len(detail.project.attention_items) == 1


@pytest.mark.parametrize("quiet_days", [7, 0])
async def test_periodic_cleanup_follows_the_setting(tmp_path: Path, quiet_days: int) -> None:
    store = await _store(tmp_path)
    sessions = SessionManager(tmp_path / "workspace", sessions_root=tmp_path / "sessions")
    sleeping = asyncio.Event()

    async def sleep(_delay: float) -> None:
        sleeping.set()
        await asyncio.Future[None]()

    runtime = ProjectsRetentionRuntime(
        [(store, ProjectsMutationService(store))], sessions=sessions,
        queue=DestinationRoutedQueue(sessions.routed_backend),
        config=SuperAgentConfig(
            retention=SuperAgentRetentionConfig(auto_archive_sessions_days=quiet_days)),
        projection=_projection(store), sleep=sleep,
        now_fn=lambda: utc_now() + timedelta(days=8),
    )
    runtime.start()
    try:
        await asyncio.wait_for(sleeping.wait(), 5)
    finally:
        await asyncio.wait_for(runtime.close(), 5)
    assert await _archived(store) is (quiet_days > 0)
