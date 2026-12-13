"""Real session and project fixtures shared by transport and interruption tests."""

from pathlib import Path
from typing import Any

from kohaku.projects import (
    DispatchCapabilities,
    ProjectsDispatcher,
    SourceOrigin,
    WorkEntryPayload,
    WorkStore,
    WriterInventory,
)
from kohaku.session.execution_owner import acquire_execution
from kohaku.session.manager import JsonlSessionStore, Session
from kohaku.session.routed_queue import DestinationRoutedQueue
from kohaku.session.turn_writer import SourceTurnWriter

KEY = "websocket:draft"


def backend(root: Path) -> JsonlSessionStore:
    return JsonlSessionStore(root / "workspace", sessions_root=root / "sessions")


async def seed(destination: JsonlSessionStore) -> SourceOrigin:
    session = Session(KEY)
    destination.save(session)
    destination.source.upgrade_source_session(
        KEY,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    async with acquire_execution(destination, KEY, run_id="previous") as owner:
        writer = SourceTurnWriter(destination.source, owner, run_id="previous")
        writer.begin_root_turn(turn_id="turn_4")
        writer.append_message({"role": "user", "content": "direct input"})
        writer.settle_root_turn("completed", turn_id="turn_4")
    return SourceOrigin.from_origin(destination.source.load_source_snapshot(KEY).state)


async def link(store: WorkStore, origin: SourceOrigin) -> None:
    await store.create_project(name="Project", project_id="p")
    await store.create_outcome(project_id="p", objective="Draft", outcome_id="o")
    await store.link_session(
        origin=origin, project_id="p", role="Drafting", outcome_id="o", assignment_id="a"
    )
    await store.append_work_entry(
        project_id="p",
        kind="decision",
        subject="budget_ceiling",
        entry_id="budget",
        actor_kind="owner",
        actor_id="owner",
        payload=WorkEntryPayload(summary="RM 25,000"),
    )


def request(origin: SourceOrigin, mode: str = "next_turn") -> dict[str, Any]:
    return dict(
        project_id="p",
        outcome_id="o",
        step_id="draft",
        step_revision=1,
        assignment_id="a",
        assignment_revision=1,
        mode=mode,
        instruction="Draft cost",
        expected_origin=origin.model_dump(),
        required_inputs={"budget_ceiling": 1},
        predecessor_turn_id="turn_4",
        target_run_id="run",
        target_turn_id="turn",
        allow_manual_overlap_override=False,
    )


def dispatcher(store: WorkStore, queue: DestinationRoutedQueue, mode: str) -> ProjectsDispatcher:
    return ProjectsDispatcher(
        store,
        queue,
        writers=lambda: WriterInventory({"a": queue.backend.sessions_dir}),
        capabilities=DispatchCapabilities(**{mode: True}),
    )
