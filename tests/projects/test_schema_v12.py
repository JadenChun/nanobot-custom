"""Work database version 12: optional Projects, no goals or decisions."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import stat
from pathlib import Path
from typing import Any

import pytest

from kohaku.projects import store as schema
from kohaku.projects.assistant_tools import ProposalWorkspaceScope, WorkProposalPayload
from kohaku.projects.creation import _Draft, _Preview  # pyright: ignore[reportPrivateUsage]
from kohaku.projects.lifecycle import LaunchRequest
from kohaku.projects.model_routing import ResolvedModelChoice
from kohaku.projects.store import SchemaMigrationError, WorkStore

NOW = "2026-12-01T00:00:00+00:00"
REBUILT = (
    "assignments", "work_entries", "dispatch_attempts", "launch_reservations",
    "creation_previews", "work_proposals",
)
Dump = tuple[int, dict[str, list[dict[str, Any]]], list[tuple[Any, ...]]]


def _insert(conn: sqlite3.Connection, table: str, **values: object) -> None:
    conn.execute(
        f"INSERT INTO {table} ({','.join(values)}) VALUES ({','.join('?' for _ in values)})",
        tuple(values.values()),
    )


def _store(path: Path) -> WorkStore:
    return WorkStore(path, owner_store_id="store")


def _dump(path: Path) -> Dump:
    """Return the stored version, every row, and every table, index and trigger."""
    with contextlib.closing(sqlite3.connect(path)) as conn:
        conn.row_factory = sqlite3.Row
        ddl = [tuple(r) for r in conn.execute(
            "SELECT type,name,tbl_name,sql FROM sqlite_master ORDER BY type,name")]
        rows = {
            name: [dict(r) for r in conn.execute(f"SELECT * FROM {name} ORDER BY 1")]
            for kind, name, *_ in ddl if kind == "table" and name != "schema_meta"
        }
        return conn.execute("SELECT version FROM schema_meta").fetchone()[0], rows, ddl


def _project(conn: sqlite3.Connection) -> None:
    _insert(conn, "projects", id="p", name="Project", created_at=NOW, updated_at=NOW)


def _chat(conn: sqlite3.Connection, key: str, **extra: object) -> None:
    values: dict[str, object] = dict(
        id=key, project_id="p", role=key, store_identity="store", session_key=f"websocket:{key}",
        incarnation="inc", generation=0, started_source_revision=1, started_at=NOW)
    _insert(conn, "assignments", **(values | extra))


def _entry(conn: sqlite3.Connection, key: str, kind: str, **extra: object) -> None:
    values: dict[str, object] = dict(
        id=key, project_id="p", kind=kind, actor_kind="owner", actor_id="owner",
        payload_json='{"summary":"s"}', created_at=NOW)
    _insert(conn, "work_entries", **(values | extra))


def _send(conn: sqlite3.Connection, key: str, **extra: object) -> None:
    values: dict[str, object] = dict(
        action_id=key, operation_id=key, project_id="p", step_id=key, step_revision=1,
        assignment_id="active", assignment_revision=1, mode="next_turn", actor_kind="owner",
        actor_id="owner", source_store_identity="store", source_session_key="websocket:active",
        source_incarnation="inc", source_generation=0, payload_digest="d", instruction="Work",
        status="claimed", created_at=NOW, updated_at=NOW)
    _insert(conn, "dispatch_attempts", **(values | extra))


def _launch(conn: sqlite3.Connection, key: str, state: str, **extra: object) -> None:
    values: dict[str, object] = dict(
        identity=key, principal="owner", installation="store", request_id=key, payload_digest="d",
        confirmed_json="{}", project_id="p", role=key, state=state, created_at=NOW, updated_at=NOW)
    if state in ("allocated", "linked"):
        values |= dict(session_key=f"websocket:new-{key}", origin_json="{}")
    _insert(conn, "launch_reservations", **(values | extra))


def _saved_card(retired_inputs: str, **extra: object) -> str:
    card = WorkProposalPayload(
        proposal_id="card", mode="clarify", fit_rationale="f",
        workspace_scope=ProposalWorkspaceScope(shared_context_summary="s"),
    ).model_dump(mode="json")
    retired = {"outcome_id": "goal", "outcome_objective": "Ship", "owner_action_hint": None,
               retired_inputs: {"pick": 1}}
    return json.dumps(card | retired | extra, separators=(",", ":"))


def _saved_preview() -> str:
    preview = _Preview(
        draft=_Draft(operation_id="pre", project_id="p", kind="session", workspace="/w"),
        revision=1,
        directory=(1, 2),
        request=LaunchRequest(
            request_id="pre", project_id="p", role="r", title="t", workspace="/w",
            choice=ResolvedModelChoice(
                preset="default", provider="x", model="m", locality="local",
                config_fingerprint="f", scope="session_default", locality_disclosure="Local"),
        ),
    ).model_dump(mode="json")
    preview["draft"]["outcome_id"] = None
    preview["request"]["outcome_id"] = "goal"
    return json.dumps(preview, separators=(",", ":"))


def _seed_every_kind(conn: sqlite3.Connection) -> None:
    retired_inputs = next(
        str(r[1]) for r in conn.execute("PRAGMA table_info(dispatch_attempts)")
        if str(r[1]).endswith("_inputs_json"))
    _project(conn)
    _insert(conn, "outcomes", id="goal", project_id="p", objective="Ship",
            created_at=NOW, updated_at=NOW)
    _chat(conn, "active", outcome_id="goal")
    _chat(conn, "ended", active=0, ended_at=NOW, ended_source_revision=2)
    _chat(conn, "archived", archived_at=NOW)
    _entry(conn, "decision", "decision", subject="pick", outcome_id="goal")
    _entry(conn, "question", "question")
    _entry(conn, "result", "result", assignment_id="active", outcome_id="goal", operation_id="op")
    _entry(conn, "note", "note", prior_entry_id="decision")
    _entry(conn, "followup", "note", prior_entry_id="result", is_fixture=1)
    _send(conn, "claimed", outcome_id="goal", review_flagged=1, receipt_check="verified",
          **{retired_inputs: '{"pick":1}'})
    _send(conn, "held", status="held", hold_reason="why", destination_receipt_json="{}")
    _send(conn, "released", status="withdrawn", claim_state="released", receipt_id="r")
    _launch(conn, "reserved", "reserved", outcome_id="goal", predecessor_id="active",
            predecessor_revision=1)
    _launch(conn, "unknown", "unknown")
    _launch(conn, "allocated", "allocated")
    _launch(conn, "linked", "linked", successor_id="ended")
    _launch(conn, "abandoned", "abandoned")
    for key, kind, state in (("pre", "session", "pending"), ("tree", "worktree", "failed")):
        _insert(conn, "creation_previews", id=key, project_id="p", project_revision=1, kind=kind,
                digest="d", preview=_saved_preview(), state=state, created_at=1,
                failure_reason="receipt_missing" if state == "failed" else None)
    for key, mode in (("card", "clarify"), ("confirm", "confirm_decision")):
        _insert(conn, "work_proposals", id=key, project_id="p", source="{}", state="pending",
                payload=_saved_card(retired_inputs.removesuffix("_json"), mode=mode), expires_at=1)
    _insert(conn, "shared_artifacts", id="snap", project_id="p", target_assignment_id="active",
            source_store_identity="store", source_session_key="a", source_incarnation="i",
            source_generation=0, target_store_identity="store", target_session_key="b",
            target_incarnation="i", target_generation=0, source_path="/s", snapshot_path="/c",
            sha256_digest="d", byte_size=1, shared_by_actor_id="owner", created_at=NOW)
    _insert(conn, "operation_receipts", operation_id="op", operation_kind="k", project_id="p",
            actor_kind="owner", actor_id="owner", payload_digest="d", status="committed",
            entry_id="decision", result_json="{}", created_at=NOW)
    _insert(conn, "memory_exclusions", id="x", store_identity="store", session_key="websocket:old",
            reason="project_link", project_id="p", created_at=NOW)
    _insert(conn, "delivered_presentations", id="shown", store_identity="store", session_key="h",
            incarnation="i", generation=0, message_id="m", audience="owner", card_kind="project",
            items_json="[]", created_at=NOW)


async def _old_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "work.db"
    with monkeypatch.context() as patch:
        patch.setattr(schema, "CURRENT_SCHEMA_VERSION", 11)
        await _store(path).run_write(_seed_every_kind)
    return path


async def test_upgrade_keeps_everything_but_goals_and_decisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = await _old_database(tmp_path, monkeypatch)
    path.chmod(0o640)
    version, expected, ddl = _dump(path)
    assert version == 11

    monkeypatch.setattr(schema, "CURRENT_SCHEMA_VERSION", 12)
    assert await _store(path).initialize() == 12

    del expected["outcomes"]
    expected["work_entries"] = [
        row for row in expected["work_entries"] if row["kind"] in ("result", "note")]
    next(r for r in expected["work_entries"] if r["id"] == "note")["prior_entry_id"] = None
    expected["work_proposals"] = [r for r in expected["work_proposals"] if r["id"] != "confirm"]
    for rows in expected.values():
        for row in rows:
            for column in list(row):
                if column == "outcome_id" or column.endswith("_inputs_json"):
                    del row[column]
    _, actual, upgraded_ddl = _dump(path)
    # Saved JSON loses the retired keys and is readable by the strict models again.
    (card,) = actual["work_proposals"]
    WorkProposalPayload.model_validate_json(card["payload"])
    old_card = json.loads(expected["work_proposals"][0]["payload"])
    assert json.loads(card["payload"]).items() <= old_card.items()
    expected["work_proposals"][0]["payload"] = card["payload"]
    for old, new in zip(expected["creation_previews"], actual["creation_previews"], strict=True):
        _Preview.model_validate_json(new["preview"])
        old["preview"] = new["preview"]
    assert actual == expected

    backup = tmp_path / "work.v11.db"
    old_version, old_rows, old_ddl = _dump(backup)
    assert (old_version, old_ddl) == (11, ddl)
    assert [r["id"] for r in old_rows["outcomes"]] == ["goal"]
    assert {"decision", "question"} <= {r["kind"] for r in old_rows["work_entries"]}
    assert stat.S_IMODE(backup.stat().st_mode) == 0o640
    assert not list(tmp_path.glob(".work.v11*"))

    new = tmp_path / "new" / "work.db"
    await _store(new).initialize()
    assert _dump(new)[2] == upgraded_ddl
    assert not list(new.parent.glob("work.v*"))


@pytest.mark.parametrize("table", REBUILT)
async def test_failed_rebuild_leaves_version_11(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, table: str,
) -> None:
    path = await _old_database(tmp_path, monkeypatch)
    before = _dump(path)
    connect = WorkStore._connect  # pyright: ignore[reportPrivateUsage]

    def failing(self: WorkStore, *, create_parent: bool = False) -> sqlite3.Connection:
        conn = connect(self, create_parent=create_parent)
        conn.set_authorizer(
            lambda action, name, *_: sqlite3.SQLITE_DENY
            if (action, name) == (sqlite3.SQLITE_DROP_TABLE, table) else sqlite3.SQLITE_OK)
        return conn

    with monkeypatch.context() as patch:
        patch.setattr(WorkStore, "_connect", failing)
        with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
            await _store(path).initialize()
    assert _dump(path) == before
    with contextlib.closing(connect(_store(path))) as conn:
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1


@pytest.mark.parametrize("failure", ["backup", "foreign_key"])
async def test_failed_backup_or_reference_check_leaves_version_11(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    path = await _old_database(tmp_path, monkeypatch)
    if failure == "backup":
        (tmp_path / "work.v11.db").mkdir()  # the finished copy cannot take its name
        message = "Cannot back up"
    else:
        with contextlib.closing(sqlite3.connect(path)) as conn, conn:
            _insert(conn, "work_proposals", id="orphan", project_id="gone", source="{}",
                    payload="{}", state="pending", expires_at=1)
        message = "broken reference"
    before = _dump(path)
    with pytest.raises(SchemaMigrationError, match=message):
        await _store(path).initialize()
    assert _dump(path) == before
    assert not list(tmp_path.glob(".work.v11*"))


async def test_rows_without_a_project_stay_protected(tmp_path: Path) -> None:
    def check(conn: sqlite3.Connection) -> None:
        _project(conn)
        _chat(conn, "active")
        _chat(conn, "alone", project_id=None)

        mismatch = pytest.raises(sqlite3.IntegrityError, match="differs from the chat")
        with mismatch:
            _entry(conn, "a", "note", project_id=None, assignment_id="active")
        with mismatch:
            _entry(conn, "b", "note", assignment_id="alone")
        _entry(conn, "c", "note", project_id=None, assignment_id="alone")
        with mismatch:
            conn.execute("UPDATE work_entries SET assignment_id='active' WHERE id='c'")

        with mismatch:
            _send(conn, "wrong", project_id=None)
        _send(conn, "first", project_id=None, assignment_id="alone", step_id="step")
        with pytest.raises(sqlite3.IntegrityError, match="step_claim"):
            _send(conn, "second", project_id=None, assignment_id="alone", step_id="step")
        with mismatch:
            conn.execute("UPDATE dispatch_attempts SET project_id='p' WHERE action_id='first'")

        for column in ("predecessor_id", "successor_id"):
            extra: dict[str, object] = {column: "active"}
            if column == "predecessor_id":
                extra["predecessor_revision"] = 1
            with mismatch:
                _launch(conn, column, "linked" if column == "successor_id" else "reserved",
                        project_id=None, **extra)
        _launch(conn, "one", "reserved", project_id=None, role="worker")
        with pytest.raises(sqlite3.IntegrityError, match="launch_pending_role"):
            _launch(conn, "two", "reserved", project_id=None, role="worker")

    await _store(tmp_path / "work.db").run_write(check)
