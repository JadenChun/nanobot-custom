"""Tests for WP-6 receipts and worker reporting tool."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from kohaku.agent.runner import AgentRunner
from kohaku.agent.tools.context import (
    RequestContext,
    ToolExecutionIdentity,
    request_context,
)
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.agent.turn import TurnContext
from kohaku.projects.models import SourceOrigin, utc_now
from kohaku.projects.projection import ProjectsReadProjection
from kohaku.projects.receipts import (
    OperationPayloadConflictError,
    OperationReceipt,
    canonical_payload_digest,
    get_receipt_by_operation_id,
    get_receipt_by_tool_execution,
    record_receipt_in_tx,
)
from kohaku.projects.reporting_tool import (
    MAX_FINDING_CHARS,
    ReportWorkUpdateTool,
    WorkerReportEligibilityError,
    commit_worker_report,
    is_reporting_tool_eligible,
    reconcile_worker_tool_execution,
)
from kohaku.projects.store import WorkStore
from kohaku.providers.base import LLMResponse, ToolCallRequest
from kohaku.session.execution_owner import acquire_execution
from kohaku.session.manager import JsonlSessionStore, Session
from kohaku.session.turn_writer import SourceTurnWriter
from tests.agent.runner_helpers import make_run_spec


@dataclass(frozen=True)
class _FakeSourceState:
    store_identity: str
    session_key: str
    incarnation: str
    generation: int
    revision: int = 1


@dataclass(frozen=True)
class _FakeSettledTurn:
    store_identity: str
    session_key: str
    incarnation: str
    generation: int
    turn_id: str | None
    run_id: str
    source_revision: int
    event_count: int
    settled_at: str
    disposition: str = "completed"


@dataclass(frozen=True)
class _FakeSavedMetadata:
    state: _FakeSourceState
    webui: bool = True
    workspace_scope: object = None
    workspace_scope_present: bool = False
    last_settled_turn: _FakeSettledTurn | None = None
    recovery_required: bool = False
    has_execution_lease: bool = False


class _FakeSavedSourceReader:
    def __init__(self, metadata: _FakeSavedMetadata) -> None:
        self._metadata = metadata

    def read_saved_source_metadata(self, key: str) -> _FakeSavedMetadata | None:
        if key == self._metadata.state.session_key:
            return self._metadata
        return None


def _exec_identity(
    *,
    execution_id: str = "exec-1",
    event_id: str = "evt-1",
    ordinal: int = 0,
    run_id: str = "run-1",
    stream_id: str = "stream-1",
    tool_call_id: str = "call-1",
) -> ToolExecutionIdentity:
    return ToolExecutionIdentity(
        execution_id=execution_id,
        event_id=event_id,
        ordinal=ordinal,
        run_id=run_id,
        stream_id=stream_id,
        tool_call_id=tool_call_id,
        tool_name="report_work_update",
    )


async def _seed_worker(
    tmp_path: Path,
    *,
    session_key: str = "webui:acme-research",
    with_outcome: bool = True,
    workspace_refs: tuple[str, ...] = (),
) -> tuple[WorkStore, str, str | None, str, SourceOrigin]:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-main")
    await store.initialize()
    project = await store.create_project(
        name="Acme Proposal",
        purpose="Vendor evaluation",
        workspace_refs=workspace_refs,
    )
    outcome_id: str | None = None
    if with_outcome:
        outcome = await store.create_outcome(
            project_id=project.id,
            objective="Compare vendor quotes",
            criteria="Three quotes with support fees",
        )
        outcome_id = outcome.id
    origin = SourceOrigin(
        store_identity="store-alpha",
        session_key=session_key,
        incarnation="inc-1",
        generation=0,
    )
    asg = await store.link_session(
        origin=origin,
        project_id=project.id,
        outcome_id=outcome_id,
        role="research",
        started_source_revision=2,
    )
    return store, project.id, outcome_id, asg.id, origin


# ---------------------------------------------------------------------------
# Receipts module tests
# ---------------------------------------------------------------------------


def test_canonical_payload_digest_is_order_independent_and_change_sensitive() -> None:
    a = canonical_payload_digest({"b": 2, "a": {"y": True, "x": "hello"}})
    b = canonical_payload_digest({"a": {"x": "hello", "y": True}, "b": 2})
    c = canonical_payload_digest({"a": {"x": "hello", "y": 1}, "b": 2})
    assert a == b
    assert a != c


async def test_receipts_idempotent_replay_and_conflict(tmp_path: Path) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-main")
    await store.initialize()
    project = await store.create_project(name="Acme")
    origin = SourceOrigin(
        store_identity="store-alpha",
        session_key="webui:worker-1",
        incarnation="inc-1",
        generation=0,
    )
    digest_v1 = canonical_payload_digest({"summary": "First finding"})
    digest_v2 = canonical_payload_digest({"summary": "Changed finding"})

    first = await store.run_write(
        lambda conn: record_receipt_in_tx(
            conn,
            operation_id="op-1",
            operation_kind="worker_report",
            actor_kind="worker",
            actor_id=origin.session_key,
            payload_digest=digest_v1,
            project_id=project.id,
            origin=origin,
            tool_execution_id="exec-1",
            entry_id="ent-1",
            result={"entry_id": "ent-1"},
        )
    )
    assert isinstance(first, OperationReceipt)
    assert first.status == "committed"

    # Identical operation_id replay returns the original receipt without duplicating rows.
    replay_by_op = await store.run_write(
        lambda conn: record_receipt_in_tx(
            conn,
            operation_id="op-1",
            operation_kind="worker_report",
            actor_kind="worker",
            actor_id=origin.session_key,
            payload_digest=digest_v1,
            project_id=project.id,
            origin=origin,
            tool_execution_id="exec-1",
            entry_id="ent-different-ignored",
            result={"entry_id": "ent-different-ignored"},
        )
    )
    assert replay_by_op == first

    # Identical (origin, tool_execution_id) replay returns the original receipt.
    replay_by_exec = await store.run_write(
        lambda conn: record_receipt_in_tx(
            conn,
            operation_id="op-1-retry",
            operation_kind="worker_report",
            actor_kind="worker",
            actor_id=origin.session_key,
            payload_digest=digest_v1,
            project_id=project.id,
            origin=origin,
            tool_execution_id="exec-1",
            entry_id="ent-2",
            result={"entry_id": "ent-2"},
        )
    )
    assert replay_by_exec == first

    # Modified payload under same operation_id raises OperationPayloadConflictError.
    with pytest.raises(OperationPayloadConflictError):
        await store.run_write(
            lambda conn: record_receipt_in_tx(
                conn,
                operation_id="op-1",
                operation_kind="worker_report",
                actor_kind="worker",
                actor_id=origin.session_key,
                payload_digest=digest_v2,
                project_id=project.id,
                origin=origin,
                tool_execution_id="exec-1",
            )
        )

    # Modified payload under same (origin, tool_execution_id) raises OperationPayloadConflictError.
    with pytest.raises(OperationPayloadConflictError):
        await store.run_write(
            lambda conn: record_receipt_in_tx(
                conn,
                operation_id="op-new",
                operation_kind="worker_report",
                actor_kind="worker",
                actor_id=origin.session_key,
                payload_digest=digest_v2,
                project_id=project.id,
                origin=origin,
                tool_execution_id="exec-1",
            )
        )

    got_op = await get_receipt_by_operation_id(store, "op-1")
    got_exec = await get_receipt_by_tool_execution(store, origin, "exec-1")
    assert got_op == first
    assert got_exec == first


# ---------------------------------------------------------------------------
# Eligibility tests
# ---------------------------------------------------------------------------


async def test_reporting_tool_eligibility_matrix(tmp_path: Path) -> None:
    store, _, _, asg_id, origin = await _seed_worker(tmp_path)
    state = _FakeSourceState(
        store_identity=origin.store_identity,
        session_key=origin.session_key,
        incarnation=origin.incarnation,
        generation=origin.generation,
        revision=3,
    )
    linked_ctx = RequestContext(
        channel="websocket",
        chat_id="acme-research",
        session_key=origin.session_key,
        source_state=state,
    )
    assert await is_reporting_tool_eligible(store, linked_ctx) is True

    tool = ReportWorkUpdateTool(store, home_session_key="webui:home")
    with request_context(linked_ctx):
        assert await tool.is_eligible() is True

    # Home / main assistant is never eligible even if somehow linked.
    assert (
        await is_reporting_tool_eligible(
            store,
            linked_ctx,
            home_session_key=origin.session_key,
        )
        is False
    )
    assert (
        await is_reporting_tool_eligible(
            store,
            RequestContext(
                channel="websocket",
                chat_id="acme-research",
                session_key=origin.session_key,
                source_state=state,
                metadata={"is_home": True},
            ),
        )
        is False
    )

    # Unassigned manual chat is ineligible.
    manual_ctx = RequestContext(
        channel="websocket",
        chat_id="manual-chat",
        session_key="webui:manual-chat",
        source_state=_FakeSourceState(
            store_identity=origin.store_identity,
            session_key="webui:manual-chat",
            incarnation="inc-m",
            generation=0,
        ),
    )
    assert await is_reporting_tool_eligible(store, manual_ctx) is False

    # Subagents / helpers / ephemeral / missing source_state are ineligible.
    assert await is_reporting_tool_eligible(store, None) is False
    assert (
        await is_reporting_tool_eligible(
            store,
            RequestContext(
                channel="websocket",
                chat_id="acme-research",
                session_key=origin.session_key,
                source_state=None,
            ),
        )
        is False
    )
    assert (
        await is_reporting_tool_eligible(
            store,
            RequestContext(
                channel="websocket",
                chat_id="acme-research",
                session_key=origin.session_key,
                source_state=state,
                persistent_session=False,
            ),
        )
        is False
    )
    assert (
        await is_reporting_tool_eligible(
            store,
            RequestContext(
                channel="subagent",
                chat_id="acme-research",
                session_key=origin.session_key,
                source_state=state,
            ),
        )
        is False
    )
    assert (
        await is_reporting_tool_eligible(
            store,
            RequestContext(
                channel="websocket",
                chat_id="acme-research",
                session_key=origin.session_key,
                source_state=state,
                metadata={"delegated_child": True},
            ),
        )
        is False
    )
    assert (
        await is_reporting_tool_eligible(
            store,
            RequestContext(
                channel="websocket",
                chat_id="child-1",
                session_key="delegated:child-1",
                source_state=_FakeSourceState(
                    store_identity=origin.store_identity,
                    session_key="delegated:child-1",
                    incarnation="inc-c",
                    generation=0,
                ),
            ),
        )
        is False
    )

    # Mismatched generation (e.g. post-/new reset) is ineligible.
    reset_ctx = RequestContext(
        channel="websocket",
        chat_id="acme-research",
        session_key=origin.session_key,
        source_state=_FakeSourceState(
            store_identity=origin.store_identity,
            session_key=origin.session_key,
            incarnation=origin.incarnation,
            generation=1,
        ),
    )
    assert await is_reporting_tool_eligible(store, reset_ctx) is False

    # Retired assignment is ineligible.
    await store.retire_assignment(asg_id, expected_revision=1, ended_source_revision=4)
    assert await is_reporting_tool_eligible(store, linked_ctx) is False


# ---------------------------------------------------------------------------
# Privilege refusal, validation, and atomic commit tests
# ---------------------------------------------------------------------------


async def test_worker_privilege_refusals_and_evidence_scope(tmp_path: Path) -> None:
    workspace = tmp_path / "project_ws"
    workspace.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("private", encoding="utf-8")
    inside = workspace / "quotes.md"
    inside.write_text("three quotes", encoding="utf-8")

    store, project_id, _, _, origin = await _seed_worker(
        tmp_path,
        workspace_refs=(str(workspace),),
    )
    tool = ReportWorkUpdateTool(store)
    ctx = RequestContext(
        channel="websocket",
        chat_id="acme-research",
        session_key=origin.session_key,
        turn_id="turn-1",
        workspace=workspace,
        source_state=_FakeSourceState(
            store_identity=origin.store_identity,
            session_key=origin.session_key,
            incarnation=origin.incarnation,
            generation=origin.generation,
            revision=3,
        ),
        tool_execution=_exec_identity(),
    )

    registry = ToolRegistry()
    registry.register(tool)

    with request_context(ctx):
        # Attempt to create outcomes, authorize sends, resolve decisions, or override actor/project.
        for forbidden in (
            {"finding": "ok", "project_id": "other-proj"},
            {"finding": "ok", "assignment_id": "asg-other"},
            {"finding": "ok", "actor_id": "owner"},
            {"finding": "ok", "create_outcome": True},
            {"finding": "ok", "accept_outcome": True},
            {"finding": "ok", "outcome_disposition": "accepted"},
            {"finding": "ok", "authorize_send": True},
            {"question": "Budget?", "resolve_question": True, "decision_answer": "RM 25,000"},
            {"finding": "ok", "kind": "decision"},
        ):
            _, _, prep_err = registry.prepare_call("report_work_update", forbidden)
            assert prep_err is not None
            direct_res = await tool.execute(**forbidden)
            assert direct_res.is_error is True
            assert "refused" in str(direct_res).lower()

        # Question cannot set covers_turn=True or mix with finding.
        q_covers = await tool.execute(question="Which budget?", covers_turn=True)
        assert q_covers.is_error is True
        q_mixed = await tool.execute(question="Which budget?", finding="Drafted")
        assert q_mixed.is_error is True

        # Oversized finding rejected.
        too_long = await tool.execute(finding="x" * (MAX_FINDING_CHARS + 1))
        assert too_long.is_error is True

        # Evidence outside workspace / traversal rejected.
        for bad_ref in (str(outside), "../secret.txt", f"file://{outside}", "javascript:alert(1)"):
            bad_ev = await tool.execute(finding="Done", permitted_evidence=[bad_ref])
            assert bad_ev.is_error is True

        # Permitted evidence inside workspace + artifact ref succeeds.
        ok_ev = await tool.execute(
            finding="Collected quotes",
            permitted_evidence=["quotes.md", "artifact:quotes-v1"],
            covers_turn=True,
        )
        assert ok_ev.is_error is False

    # Missing tool_execution identity is refused even for a linked worker.
    no_exec_ctx = RequestContext(
        channel="websocket",
        chat_id="acme-research",
        session_key=origin.session_key,
        turn_id="turn-1",
        workspace=workspace,
        source_state=ctx.source_state,
        tool_execution=None,
    )
    with request_context(no_exec_ctx):
        res = await tool.execute(finding="No execution identity")
        assert res.is_error is True
        assert "execution identity" in str(res).lower()

    entries = await store.list_work_entries(project_id=project_id)
    assert len(entries) == 1
    assert entries[0].actor_kind == "worker"
    assert entries[0].actor_id == origin.session_key


async def test_intermediate_vs_covers_turn_blocker_question_and_projection(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    evidence_file = workspace / "comparison.md"
    evidence_file.write_text("v2", encoding="utf-8")

    store, project_id, outcome_id, asg_id, origin = await _seed_worker(
        tmp_path,
        workspace_refs=(str(workspace),),
    )
    assert outcome_id is not None
    tool = ReportWorkUpdateTool(store)

    def make_ctx(exec_id: str, ordinal: int, *, rev: int = 3) -> RequestContext:
        return RequestContext(
            channel="websocket",
            chat_id="acme-research",
            session_key=origin.session_key,
            turn_id="trace-42",
            metadata={"webui_turn_id": "turn-42"},
            workspace=workspace,
            source_state=_FakeSourceState(
                store_identity=origin.store_identity,
                session_key=origin.session_key,
                incarnation=origin.incarnation,
                generation=origin.generation,
                revision=rev,
            ),
            tool_execution=_exec_identity(
                execution_id=exec_id,
                event_id=f"evt-{ordinal}",
                ordinal=ordinal,
                run_id="run-42",
                stream_id="stream-42",
                tool_call_id=f"call-{ordinal}",
            ),
        )

    # 1. Intermediate finding + blocker (covers_turn=False) -> note, does not cover turn.
    with request_context(make_ctx("exec-note", 0, rev=3)):
        note_res = await tool.execute(
            finding="Checked vendor 1 and 2; vendor 3 pending",
            blocker="Waiting on vendor 3 SLA sheet",
            covers_turn=False,
        )
        assert note_res.is_error is False
        note_json = json.loads(str(note_res))
        assert note_json["kind"] == "note"
        assert note_json["covers_turn"] is False
        assert note_json["outcome_revision"] == 1

    settled_meta = _FakeSavedMetadata(
        state=_FakeSourceState(
            store_identity=origin.store_identity,
            session_key=origin.session_key,
            incarnation=origin.incarnation,
            generation=origin.generation,
            revision=5,
        ),
        last_settled_turn=_FakeSettledTurn(
            store_identity=origin.store_identity,
            session_key=origin.session_key,
            incarnation=origin.incarnation,
            generation=origin.generation,
            turn_id="turn-42",
            run_id="run-42",
            source_revision=5,
            event_count=4,
            settled_at=utc_now().isoformat(),
            disposition="completed",
        ),
    )
    projection = ProjectsReadProjection(
        store,
        source_reader=_FakeSavedSourceReader(settled_meta),
    )
    mid_detail = await projection.detail(project_id)
    assert mid_detail is not None
    mid_row = mid_detail.project.outcomes[0].sessions[0]
    assert mid_row.progress.settlement_status == "unconfirmed"
    assert mid_row.progress.last_result_summary is None
    assert mid_row.attention.external_wait == "Waiting on vendor 3 SLA sheet"

    # 2. Owner question (separate entry kind='question', open).
    with request_context(make_ctx("exec-q", 1, rev=4)):
        q_res = await tool.execute(
            question="Should support fees include 24/7 SLA?",
            input_versions_used=["budget:v1"],
            next_step="Await owner SLA choice",
        )
        assert q_res.is_error is False
        q_json = json.loads(str(q_res))
        assert q_json["kind"] == "question"
        assert q_json["covers_turn"] is False
        assert q_json["outcome_revision"] == 2

    # 3. Turn-covering result (covers_turn=True) -> kind='result', updates outcome next_action & revision.
    with request_context(make_ctx("exec-final", 2, rev=5)):
        final_res = await tool.execute(
            finding="Comparison v2 complete across all 3 vendors",
            permitted_evidence=["comparison.md"],
            input_versions_used=["budget:v1", "quotes:v2"],
            next_step="Draft cost section using comparison v2",
            covers_turn=True,
        )
        assert final_res.is_error is False
        final_json = json.loads(str(final_res))
        assert final_json["kind"] == "result"
        assert final_json["covers_turn"] is True
        assert final_json["outcome_revision"] == 3

    outcome_after = await store.get_outcome(outcome_id)
    assert outcome_after is not None
    assert outcome_after.disposition == "open"  # Worker never accepts outcome.
    assert outcome_after.next_entry_id == final_json["entry_id"]
    assert outcome_after.next_action == "Draft cost section using comparison v2"
    assert outcome_after.revision == 3

    reopened = WorkStore.for_runtime(tmp_path, owner_store_id="owner-main")
    await reopened.initialize()
    projection = ProjectsReadProjection(reopened, source_reader=_FakeSavedSourceReader(settled_meta))
    assert settled_meta.last_settled_turn
    different_turn = replace(settled_meta, last_settled_turn=replace(
        settled_meta.last_settled_turn, turn_id="turn-other",
    ))
    other = await ProjectsReadProjection(
        reopened, source_reader=_FakeSavedSourceReader(different_turn)
    ).overview()
    assert other.projects[0].outcomes[0].sessions[0].progress.settlement_status == "unconfirmed"
    final_detail = await projection.detail(project_id)
    assert final_detail is not None
    final_row = final_detail.project.outcomes[0].sessions[0]
    assert final_row.progress.settlement_status == "covered"
    assert final_row.progress.last_result_summary == "Comparison v2 complete across all 3 vendors"
    assert final_row.progress.evidence_status == "available"
    assert final_row.attention.external_wait is None
    assert len(final_row.attention.open_questions) == 1
    assert (
        final_row.attention.open_questions[0].prompt
        == "Should support fees include 24/7 SLA?"
    )


async def test_atomic_rollback_on_receipt_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, project_id, outcome_id, _, origin = await _seed_worker(tmp_path)
    assert outcome_id is not None

    def _boom(*args: object, **kwargs: object) -> object:
        raise RuntimeError("simulated crash before receipt insert")

    monkeypatch.setattr("kohaku.projects.reporting_tool.record_receipt_in_tx", _boom)

    ctx = RequestContext(
        channel="websocket",
        chat_id="acme-research",
        session_key=origin.session_key,
        turn_id="turn-1",
        source_state=_FakeSourceState(
            store_identity=origin.store_identity,
            session_key=origin.session_key,
            incarnation=origin.incarnation,
            generation=origin.generation,
            revision=2,
        ),
        tool_execution=_exec_identity(execution_id="exec-rollback"),
    )
    with pytest.raises(RuntimeError, match="simulated crash"):
        await commit_worker_report(
            store,
            ctx,
            finding="Should roll back",
            next_step="Should not persist",
            covers_turn=True,
        )

    assert await store.list_work_entries(project_id=project_id) == []
    outcome = await store.get_outcome(outcome_id)
    assert outcome is not None
    assert outcome.revision == 1
    assert outcome.next_entry_id is None
    assert await get_receipt_by_tool_execution(store, origin, "exec-rollback") is None


# ---------------------------------------------------------------------------
# End-to-end AgentRunner + crash-after-commit replay & reconciliation tests
# ---------------------------------------------------------------------------


async def test_runner_report_crash_recovery_replay_conflict_and_new_call_id(
    tmp_path: Path,
) -> None:
    session_store = JsonlSessionStore(tmp_path / "sessions")
    session = Session("webui:acme-research")
    session_store.save(session)
    upgraded = session_store.source.upgrade_source_session(
        session.key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    origin = SourceOrigin.from_origin(upgraded.state)

    work_store = WorkStore.for_runtime(tmp_path / "work", owner_store_id="owner-main")
    await work_store.initialize()
    project = await work_store.create_project(name="Acme Proposal")
    outcome = await work_store.create_outcome(
        project_id=project.id,
        objective="Finish comparison",
    )
    await work_store.link_session(
        origin=origin,
        project_id=project.id,
        outcome_id=outcome.id,
        role="research",
        started_source_revision=upgraded.state.revision,
    )

    report_tool = ReportWorkUpdateTool(work_store)
    tools = ToolRegistry()
    tools.register(report_tool)

    provider = MagicMock()
    provider.chat_with_retry = AsyncMock(
        side_effect=[
            LLMResponse(
                content="",
                finish_reason="tool_calls",
                tool_calls=[
                    ToolCallRequest(
                        id="call-original",
                        name="report_work_update",
                        arguments={
                            "finding": "Three quotes gathered",
                            "next_step": "Check support costs",
                            "covers_turn": True,
                        },
                    )
                ],
            ),
            LLMResponse(content="Reported.", finish_reason="stop"),
        ]
    )

    async with acquire_execution(session_store, session.key, run_id="run-worker") as owner:
        writer = SourceTurnWriter(session_store.source, owner, run_id="run-worker")
        writer.append_message({"role": "user", "content": "Report status"})
        outer_ctx = RequestContext(
            channel="websocket",
            chat_id="acme-research",
            session_key=session.key,
            turn_id="internal-trace",
            metadata={"webui_turn_id": "turn-10"},
            source_state=owner.read_snapshot().state,
        )
        with request_context(outer_ctx):
            run_result = await AgentRunner().run(
                make_run_spec(
                    provider,
                    initial_messages=[{"role": "user", "content": "Report status"}],
                    tools=tools,
                    model="fixture",
                    max_iterations=3,
                    max_tool_result_chars=1000,
                    source_writer=writer,
                    turn_context=TurnContext(execution_owner=owner, run_id="run-worker"),
                )
            )
            assert outer_ctx.tool_execution is None

        assert run_result.final_content == "Reported."
        events = owner.read_snapshot().events
        batch_event = next(e for e in events if e.get("role") == "assistant" and "tool_calls" in e)
        tool_result_event = next(e for e in events if e.get("role") == "tool")
        committed_exec_id = batch_event["_execution_ids"][0]
        assert tool_result_event["_execution_id"] == committed_exec_id

        tool_payload = json.loads(tool_result_event["content"])
        assert tool_payload["status"] == "committed"
        assert tool_payload["replayed"] is False
        assert tool_payload["tool_execution_id"] == committed_exec_id

    entries = await work_store.list_work_entries(project_id=project.id)
    assert len(entries) == 1
    assert entries[0].id == tool_payload["entry_id"]
    assert entries[0].payload.source_origin == origin
    assert entries[0].payload.source_run_id == "run-worker"
    assert entries[0].payload.source_turn_id == "turn-10"
    assert entries[0].payload.covers_turn is True

    # Crash-recovery reconciliation recovers committed receipt without any provider/model calls.
    provider.chat_with_retry.reset_mock()
    reconciled = await reconcile_worker_tool_execution(
        work_store,
        origin=origin,
        tool_execution_id=committed_exec_id,
    )
    assert reconciled is not None
    assert reconciled.operation_id == tool_payload["operation_id"]
    assert reconciled.entry_id == tool_payload["entry_id"]
    provider.chat_with_retry.assert_not_awaited()

    # Replaying the exact same (SourceOrigin, tool_execution_id) with identical payload returns the receipt
    # without creating a second work entry or bumping outcome revision again.
    replay_ctx = RequestContext(
        channel="websocket",
        chat_id="acme-research",
        session_key=session.key,
        turn_id="turn-10",
        source_state=_FakeSourceState(
            store_identity=origin.store_identity,
            session_key=origin.session_key,
            incarnation=origin.incarnation,
            generation=origin.generation,
            revision=99,
        ),
        tool_execution=_exec_identity(
            execution_id=committed_exec_id,
            event_id=batch_event["_event_id"],
            ordinal=0,
            run_id="run-worker",
            stream_id="stream-replay",
            tool_call_id="call-original",
        ),
    )
    with request_context(replay_ctx):
        replayed_res = await report_tool.execute(
            finding="Three quotes gathered",
            next_step="Check support costs",
            covers_turn=True,
        )
        assert replayed_res.is_error is False
        replayed_json = json.loads(str(replayed_res))
        assert replayed_json["status"] == "replayed"
        assert replayed_json["replayed"] is True
        assert replayed_json["operation_id"] == tool_payload["operation_id"]
        assert replayed_json["entry_id"] == tool_payload["entry_id"]

    assert len(await work_store.list_work_entries(project_id=project.id)) == 1
    outcome_after_replay = await work_store.get_outcome(outcome.id)
    assert outcome_after_replay is not None and outcome_after_replay.revision == 2

    # Replaying the same (SourceOrigin, tool_execution_id) with a modified payload fails with conflict.
    with request_context(replay_ctx):
        conflict_res = await report_tool.execute(
            finding="Modified quotes summary",
            next_step="Check support costs",
            covers_turn=True,
        )
        assert conflict_res.is_error is True
        assert "modified payload" in str(conflict_res).lower()

    with pytest.raises(OperationPayloadConflictError):
        await commit_worker_report(
            work_store,
            replay_ctx,
            finding="Modified quotes summary",
            next_step="Check support costs",
            covers_turn=True,
        )
    assert len(await work_store.list_work_entries(project_id=project.id)) == 1

    # A freshly generated tool call has a new tool_execution_id and creates a distinct identity & entry.
    new_call_ctx = RequestContext(
        channel="websocket",
        chat_id="acme-research",
        session_key=session.key,
        turn_id="turn-11",
        source_state=replay_ctx.source_state,
        tool_execution=_exec_identity(
            execution_id="exec-fresh-call-2",
            event_id="evt-11",
            ordinal=0,
            run_id="run-worker-2",
            stream_id="stream-2",
            tool_call_id="call-new",
        ),
    )
    with request_context(new_call_ctx):
        fresh_res = await report_tool.execute(
            finding="Three quotes gathered",
            next_step="Check support costs",
            covers_turn=True,
        )
        assert fresh_res.is_error is False
        fresh_json = json.loads(str(fresh_res))
        assert fresh_json["status"] == "committed"
        assert fresh_json["replayed"] is False
        assert fresh_json["operation_id"] != tool_payload["operation_id"]
        assert fresh_json["entry_id"] != tool_payload["entry_id"]
        assert fresh_json["tool_execution_id"] == "exec-fresh-call-2"

    assert len(await work_store.list_work_entries(project_id=project.id)) == 2
    assert isinstance(reconciled.created_at.isoformat(), str)
    # Also confirm unlinked eligibility check rejects helper even if tool is invoked directly.
    helper_ctx = RequestContext(
        channel="delegated",
        chat_id="child-1",
        session_key="delegated:child-1",
        source_state=replay_ctx.source_state,
        tool_execution=_exec_identity(execution_id="exec-helper"),
    )
    with pytest.raises(WorkerReportEligibilityError):
        await commit_worker_report(work_store, helper_ctx, finding="Helper sneak")
    # Confirm operation_receipts table has exactly two rows.
    receipt_count = await work_store.run_read(
        lambda conn: int(
            conn.execute("SELECT COUNT(*) FROM operation_receipts").fetchone()[0]
        )
    )
    assert receipt_count == 2
    assert sqlite3.sqlite_version  # sanity
