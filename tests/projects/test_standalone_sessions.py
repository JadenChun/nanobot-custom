"""Tracked chats without a Project: report, archive, delete, join, and shared memory."""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from kohaku.agent.tools.context import RequestContext, ToolExecutionIdentity
from kohaku.config.schema import SuperAgentConfig
from kohaku.projects.context_provider import build_projects_runtime_context_provider
from kohaku.projects.memory_guard import ProjectMemoryGuard
from kohaku.projects.models import SourceOrigin, utc_now
from kohaku.projects.mutations import (
    ProjectsMutationError,
    ProjectsMutationService,
    ReuseDeniedError,
)
from kohaku.projects.projection import ProjectsReadProjection
from kohaku.projects.reporting_tool import commit_worker_report, is_reporting_tool_eligible
from kohaku.projects.retention import ProjectsRetentionRuntime, archive_finished_sessions
from kohaku.projects.store import WorkStore, read_memory_exclusion_markers
from kohaku.session.routed_queue import DestinationRoutedQueue
from kohaku.session.source_store import SettledTurnSummary
from tests.projects.dispatch_support import KEY, backend, dispatcher, request, seed
from tests.projects.test_projects_projection import (
    _FakeRunStateReader,
    _FakeSavedMetadata,
    _FakeSavedSourceReader,
    _FakeSourceState,
)


class _Chat:
    """A real routed destination and work store around one tracked chat."""

    def __init__(self, tmp_path: Path, origin: SourceOrigin, queue: DestinationRoutedQueue) -> None:
        self.origin = origin
        self.queue = queue
        self.store = WorkStore(tmp_path / "work.db", owner_store_id=origin.store_identity)
        state = _FakeSourceState(
            origin.store_identity, KEY, origin.incarnation, origin.generation, 4
        )
        settled = SettledTurnSummary(
            store_identity=origin.store_identity, session_key=KEY,
            incarnation=origin.incarnation, generation=origin.generation, turn_id="turn_4",
            run_id="previous", source_revision=4, event_count=2,
            settled_at=utc_now().isoformat(), disposition="completed",
        )
        self.reader = _FakeSavedSourceReader(
            {KEY: _FakeSavedMetadata(state=state, last_settled_turn=settled)}
        )
        self.dispatch = dispatcher(self.store, queue, "start")
        self.runs: dict[str, dict[str, object]] = {}
        self.service = ProjectsMutationService(
            self.store, source_reader=self.reader, dispatcher=self.dispatch,
            run_state_reader=_FakeRunStateReader(self.runs),
        )
        self.guard = ProjectMemoryGuard(self.store, store_identity=origin.store_identity)

    async def report(self, execution: str, finding: str = "Done"):
        context = RequestContext(
            channel="websocket", chat_id="draft", session_key=KEY, turn_id="turn_4",
            source_state=self.reader.read_saved_source_metadata(KEY).state,
            tool_execution=ToolExecutionIdentity(
                execution_id=execution, tool_call_id="call", event_id="event", run_id="previous",
                stream_id="stream", ordinal=0, tool_name="report_work_update",
            ),
        )
        assert await is_reporting_tool_eligible(self.store, context)
        return await commit_worker_report(self.store, context, finding=finding, covers_turn=True)

    async def send(self, *, consumed: bool) -> str:
        sent = await self.dispatch.confirm_dispatch(
            operation_id="send", **{**request(self.origin, "start"), "project_id": None}
        )
        if consumed:
            receipt = self.queue.lookup_receipt(KEY, sent["action_id"])
            assert receipt is not None and receipt.admitted_turn_id
            self.queue.confirm_consumed(KEY, receipt.action_id, delivery_id=receipt.admitted_turn_id)
        return str(sent["action_id"])

    async def archive(self, operation: str, revision: int = 1, project_id: str | None = None):
        return await self.service.archive_assignment(
            operation_id=operation, project_id=project_id, assignment_id="a",
            archived=True, expected_revision=revision,
        )

    async def join(self, operation: str = "join"):
        return await self.service.attach_assignment(
            operation_id=operation, project_id="p", role="Research", session_key=KEY
        )

    async def rows(self, table: str) -> list[dict[str, object]]:
        return await self.store.run_read(
            lambda c: [dict(row) for row in c.execute(f"SELECT * FROM {table} ORDER BY rowid")]
        )


async def _chat(tmp_path: Path, project_id: str | None = None) -> _Chat:
    queue = DestinationRoutedQueue(backend(tmp_path))
    chat = _Chat(tmp_path, await seed(queue.backend), queue)
    await chat.store.create_project(name="Project", project_id="p")
    await chat.store.link_session(
        origin=chat.origin, project_id=project_id, role="chat", assignment_id="a"
    )
    return chat


async def test_report_and_auto_archive(tmp_path: Path) -> None:
    chat = await _chat(tmp_path)
    first = await chat.report("exec-1")
    assert first.project_id is None and first.entry is not None
    assert (await chat.report("exec-1")).replayed
    await chat.send(consumed=True)
    projection = ProjectsReadProjection(
        chat.store, source_reader=chat.reader, run_state_reader=_FakeRunStateReader({})
    )
    later = utc_now() + timedelta(days=30)
    assert await archive_finished_sessions(
        chat.store, chat.service, projection, quiet_days=7, now=later
    ) == 1
    assert await projection.standalone_sessions() == []
    claim = (await chat.rows("dispatch_attempts"))[0]
    assert claim["claim_state"] == "active" and claim["project_id"] is None


async def test_archive_refuses_running_or_undelivered(tmp_path: Path) -> None:
    chat = await _chat(tmp_path)
    await chat.send(consumed=False)
    with pytest.raises(ProjectsMutationError, match="work on the way"):
        await chat.archive("queued")
    with pytest.raises(ProjectsMutationError, match="work on the way"):
        await chat.join()
    receipt = chat.queue.snapshot_records()[0]
    assert receipt.admitted_turn_id
    chat.queue.confirm_consumed(KEY, receipt.action_id, delivery_id=receipt.admitted_turn_id)
    chat.runs[KEY] = {"state": "running"}
    with pytest.raises(ProjectsMutationError, match="running"):
        await chat.archive("running")
    chat.runs.clear()
    await chat.store.run_write(
        lambda c: c.execute("UPDATE dispatch_attempts SET receipt_check='pending'").rowcount
    )
    with pytest.raises(ProjectsMutationError, match="work on the way"):
        await chat.archive("unverified")
    await chat.store.run_write(
        lambda c: c.execute("UPDATE dispatch_attempts SET receipt_check='verified'").rowcount
    )
    assert (await chat.archive("done"))["changed"] is True


@pytest.mark.parametrize("consumed", [False, True])
async def test_delivered_send_does_not_hold_a_project_chat(tmp_path: Path, consumed: bool) -> None:
    chat = await _chat(tmp_path, project_id="p")
    sent = await chat.dispatch.confirm_dispatch(operation_id="send", **request(chat.origin, "start"))
    if not consumed:
        with pytest.raises(ProjectsMutationError, match="work on the way"):
            await chat.archive("project", project_id="p")
        with pytest.raises(ProjectsMutationError) as busy:
            await chat.service.purge_project(
                operation_id="purge", project_id="p", confirm_name="Project"
            )
        assert busy.value.details["active_dispatch_claims"] == 1
        return
    receipt = chat.queue.lookup_receipt(KEY, sent["action_id"])
    assert receipt is not None and receipt.admitted_turn_id
    chat.queue.confirm_consumed(KEY, receipt.action_id, delivery_id=receipt.admitted_turn_id)
    projection = ProjectsReadProjection(
        chat.store, source_reader=chat.reader, dispatcher=chat.dispatch,
        run_state_reader=_FakeRunStateReader({}),
    )
    assert await archive_finished_sessions(
        chat.store, chat.service, projection, quiet_days=7, now=utc_now() + timedelta(days=30)
    ) == 1
    detail = await projection.detail("p")
    assert detail is not None and detail.project.project_sessions == []
    assert [row.assignment_id for row in detail.archived_sessions] == ["a"]
    await chat.service.purge_project(operation_id="purge", project_id="p", confirm_name="Project")
    assert await chat.store.get_project("p") is None


async def test_join_moves_records_and_leaves_shared_memory(tmp_path: Path) -> None:
    chat = await _chat(tmp_path)
    await chat.report("exec-1")
    action = await chat.send(consumed=True)
    marker = chat.store.memory_markers_path
    unreadable = WorkStore(tmp_path / "work.db", owner_store_id=chat.origin.store_identity)

    def fail(*_: object) -> object:
        raise sqlite3.OperationalError("unreadable")

    unreadable.run_read_sync = fail  # type: ignore[method-assign]
    by_marker = ProjectMemoryGuard(unreadable, store_identity=chat.origin.store_identity)
    for guard in (chat.guard, by_marker):
        assert guard.is_session_memory_eligible(KEY)
    assert KEY not in (read_memory_exclusion_markers(marker) or set())

    joined = await chat.join()
    assert joined["assignment"]["id"] == "a" and joined["assignment"]["project_id"] == "p"
    for table in ("assignments", "work_entries", "dispatch_attempts"):
        assert [row["project_id"] for row in await chat.rows(table)] == ["p"]
    for guard in (chat.guard, by_marker):
        assert not guard.is_session_memory_eligible(KEY)
    assert (await chat.join())["replayed"] is True
    assert (await chat.report("exec-1")).replayed
    # The send was digested without a Project and must still verify after the move.
    views = await chat.dispatch.reconcile_all_pending()
    assert [(v["action_id"], v["status"]) for v in views] == [(action, "consumed")]
    assert (await chat.rows("dispatch_attempts"))[0]["receipt_check"] == "verified"


async def test_failed_join_changes_nothing(tmp_path: Path) -> None:
    chat = await _chat(tmp_path)
    await chat.report("exec-1")
    await chat.send(consumed=True)
    await chat.store.run_write(lambda c: c.execute(
        """CREATE TRIGGER fail_join BEFORE UPDATE OF project_id ON dispatch_attempts
           BEGIN SELECT RAISE(ABORT, 'injected'); END"""
    ).rowcount)
    tables = ("assignments", "work_entries", "dispatch_attempts", "memory_exclusions",
              "operation_receipts")
    before = [await chat.rows(table) for table in tables]
    with pytest.raises(Exception, match="injected"):
        await chat.join()
    assert [await chat.rows(table) for table in tables] == before
    assert chat.guard.is_session_memory_eligible(KEY)
    assert KEY not in (read_memory_exclusion_markers(chat.store.memory_markers_path) or set())


async def test_reset_chat_refuses_to_join(tmp_path: Path) -> None:
    chat = await _chat(tmp_path)
    saved = chat.reader.read_saved_source_metadata(KEY)
    chat.reader = _FakeSavedSourceReader({KEY: _FakeSavedMetadata(state=_FakeSourceState(
        chat.origin.store_identity, KEY, chat.origin.incarnation,
        chat.origin.generation + 1, saved.state.revision,
    ))})
    chat.service = ProjectsMutationService(chat.store, source_reader=chat.reader)
    with pytest.raises(ReuseDeniedError) as denied:
        await chat.join()
    assert denied.value.details["reason_code"] == "session_reset_requires_reconnect"


async def test_delete_ends_link_without_excluding_memory(tmp_path: Path) -> None:
    chat = await _chat(tmp_path)

    class _Sessions:
        observer = None

        def add_delete_observer(self, observer) -> None:
            self.observer = observer

        def remove_delete_observer(self, _observer) -> None:
            pass

    async def sleep(_delay: float) -> None:
        await asyncio.Future()

    sessions = _Sessions()
    runtime = ProjectsRetentionRuntime(
        [(chat.store, chat.service)], sessions=sessions,  # type: ignore[arg-type]
        queue=chat.queue, config=SuperAgentConfig(), sleep=sleep,
    )
    runtime.start()
    assert sessions.observer is not None
    sessions.observer(KEY)
    await asyncio.sleep(0)
    await runtime.close()
    link = await chat.store.get_assignment("a")
    assert link is not None and not link.active
    assert await chat.rows("memory_exclusions") == []
    assert chat.guard.is_session_memory_eligible(KEY)


async def test_purging_a_project_leaves_standalone_chats(tmp_path: Path) -> None:
    chat = await _chat(tmp_path)
    await chat.report("exec-1")
    await chat.send(consumed=True)
    tables = ("assignments", "work_entries", "dispatch_attempts")
    before = [await chat.rows(table) for table in tables]
    project = await chat.store.get_project("p")
    assert project is not None
    await chat.service.archive_project(
        operation_id="archive-p", project_id="p", expected_revision=project.revision
    )
    await chat.service.purge_project(
        operation_id="purge-p", project_id="p", confirm_name="Project"
    )
    assert await chat.store.get_project("p") is None
    assert [await chat.rows(table) for table in tables] == before
    assert chat.guard.is_session_memory_eligible(KEY)


async def test_worker_instructions_without_a_project(tmp_path: Path) -> None:
    chat = await _chat(tmp_path)
    await chat.report("exec-1", "Cost drafted")
    provide = build_projects_runtime_context_provider(
        work_store=chat.store,
        projection=ProjectsReadProjection(chat.store),
        home_session_key_provider=lambda: None,
    )
    block = await provide(RequestContext(
        channel="websocket", chat_id="draft", session_key=KEY, persistent_session=True,
        source_state=chat.reader.read_saved_source_metadata(KEY).state,
    ))
    assert block is not None
    assert "report_work_update" in block.content and "Cost drafted" in block.content
    assert "project_id" not in block.content


async def test_other_chats_counts_refresh_and_join(tmp_path: Path) -> None:
    from kohaku.projects.invalidation import ProjectsInvalidationCoordinator

    chat = await _chat(tmp_path)
    await chat.report("first", "Draft complete")
    questions = [{"session_key": KEY, "request_id": "q", "questions": [{"prompt": "Which?"}]}]
    chat.runs[KEY] = {"state": "running", "source_incarnation": chat.origin.incarnation}
    projection = ProjectsReadProjection(
        chat.store, source_reader=chat.reader, run_state_reader=_FakeRunStateReader(chat.runs),
        questions_reader=lambda: questions, dispatcher=chat.dispatch,
    )
    data = await projection.overview()
    assert data.active_run_count == data.needs_attention_count == 1
    assert data.running_run_count == 0 and data.top_attention == data.other_attention[0]
    assert data.other_chats[0].progress.last_result_summary == "Draft complete"
    events: list[object] = []
    invalidator = ProjectsInvalidationCoordinator(
        work_store=chat.store, emitter=lambda reason, ids: events.append((reason, ids)),
    )
    invalidator.notify_work_changed(session_key=KEY)
    await invalidator.flush_now()
    assert events == [("work", None)]
    questions.clear()
    assert (await projection.overview()).running_run_count == 1
    chat.runs.clear()
    await chat.join()
    data = await projection.overview()
    assert not data.other_chats and data.projects[0].project_sessions[0].assignment_id == "a"


async def test_card_without_a_project_belongs_to_the_current_home(tmp_path: Path) -> None:
    from kohaku.projects.creation import ProjectCreation
    from kohaku.projects.lifecycle import LaunchHeldError

    chat = await _chat(tmp_path)
    other_home = chat.origin.model_copy(update={"incarnation": "another-home"})
    for key, source in (("mine", chat.origin), ("theirs", other_home)):
        await chat.store.run_write(lambda c, key=key, source=source: c.execute(
            "INSERT INTO work_proposals VALUES(?,NULL,?,'{}','pending',unixepoch()+900,NULL)",
            (key, source.model_dump_json()),
        ).rowcount)
    runtime = SimpleNamespace(
        dispatcher=chat.dispatch, agent=SimpleNamespace(sessions=chat.reader),
        invalidator=SimpleNamespace(notify_work_changed=lambda **_: None),
    )
    cards = ProjectCreation(cast(Any, runtime), home_key=lambda: KEY)
    with pytest.raises(LaunchHeldError):
        await cards.decide(None, "theirs", "accept")
    with pytest.raises(LaunchHeldError):
        await cards.decide("p", "mine", "dismiss")
    assert (await cards.decide(None, "mine", "dismiss"))["state"] == "dismissed"
    states = {row["id"]: row["state"] for row in await chat.rows("work_proposals")}
    assert states == {"mine": "dismissed", "theirs": "pending"}
