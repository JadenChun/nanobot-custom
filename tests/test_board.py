import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from kohaku.agent.tools.context import RequestContext, ToolExecutionIdentity, request_context
from kohaku.board import _MAX_RECEIPTS, Board, ConflictError
from kohaku.board.tools import BoardTool, origin
from kohaku.session.source_store import SourceState
from kohaku.webui.metadata import WEBSOCKET_TURN_OWNER_METADATA_KEY


def _make_exec_id(execution_id: str, tool_name: str = "notes") -> ToolExecutionIdentity:
    return ToolExecutionIdentity(
        execution_id=execution_id,
        event_id=f"ev-{execution_id}",
        ordinal=0,
        run_id="run-1",
        stream_id="stream-1",
        tool_call_id=f"call-{execution_id}",
        tool_name=tool_name,
    )


def _make_source_state(session_key: str = "websocket:chat-1", generation: int = 1) -> SourceState:
    return SourceState(
        store_identity="store-1",
        session_key=session_key,
        incarnation="inc-1",
        generation=generation,
        revision=1,
        checkpoint_id="cp-1",
        checkpoint_fingerprint="fp-1",
    )


def test_note_persistence_retry_conflict_and_delete(tmp_path):
    path = tmp_path / "board.db"
    board = Board(path, "UTC")
    create = {"operation_id": "create-note", "body": "First draft"}
    note = board.mutate("note.create", create)

    board = Board(path, "UTC")
    assert board.read("notes") == [note]
    assert board.mutate("note.create", create) == note
    assert board.read("notes") == [note]

    update = {
        "operation_id": "update-note",
        "id": note["id"],
        "revision": note["revision"],
        "body": "Latest draft",
    }
    latest = board.mutate("note.update", update)
    assert latest["body"] == "Latest draft"
    assert board.mutate("note.update", update) == latest

    with pytest.raises(ConflictError) as exc_info:
        board.mutate("note.update", {**update, "operation_id": "stale", "body": "Old draft"})
    assert exc_info.value.current == latest
    assert Board(path, "UTC").read("notes") == [latest]

    # Operation ID reuse with different input raises ConflictError
    with pytest.raises(ConflictError):
        board.mutate("note.update", {**update, "body": "Different body"})

    # Delete removes the note and replays idempotently
    delete_payload = {
        "operation_id": "delete-note",
        "id": latest["id"],
        "revision": latest["revision"],
    }
    deleted = board.mutate("note.delete", delete_payload)
    assert deleted["deleted"] is True
    assert board.read("notes") == []
    assert board.mutate("note.delete", delete_payload) == deleted


def test_receipts_pruned_to_bound(tmp_path):
    path = tmp_path / "board.db"
    board = Board(path, "UTC")
    note = board.mutate("note.create", {"operation_id": "op-0", "body": "v0"})
    for i in range(1, _MAX_RECEIPTS + 25):
        note = board.mutate(
            "note.update",
            {
                "operation_id": f"op-{i}",
                "id": note["id"],
                "revision": note["revision"],
                "body": f"v{i}",
            },
        )
    with closing(sqlite3.connect(path)) as db:
        count = db.execute("SELECT COUNT(*) FROM receipts").fetchone()[0]
    assert count == _MAX_RECEIPTS


def test_reminder_persists_until_completed_and_snooze_rejects_recurring(tmp_path):
    path = tmp_path / "board.db"
    at = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
    board = Board(path, "UTC")
    reminder = board.mutate(
        "reminder.create",
        {"operation_id": "create-reminder", "text": "Call Sam", "at": at},
    )
    assert board.read("reminders") == [reminder]

    # Snooze rejects recurring schedule parameters
    with pytest.raises(ValueError, match="one-time"):
        board.mutate(
            "reminder.snooze",
            {
                "operation_id": "bad-snooze",
                "id": reminder["id"],
                "revision": reminder["revision"],
                "every_seconds": 60,
            },
        )

    snoozed = board.mutate(
        "reminder.snooze",
        {
            "operation_id": "good-snooze",
            "id": reminder["id"],
            "revision": reminder["revision"],
            "in_seconds": 600,
        },
    )
    assert snoozed["generation"] == 1

    board.mutate(
        "reminder.complete",
        {
            "operation_id": "complete-reminder",
            "id": snoozed["id"],
            "revision": snoozed["revision"],
        },
    )
    assert Board(path, "UTC").read("reminders") == []
    assert len(Board(path, "UTC").read("history")) == 1


def test_dst_ambiguous_and_gap_rejected(tmp_path):
    board = Board(tmp_path / "board.db", "America/New_York")
    # Fall-back repeated hour (2026-11-01 01:30 America/New_York)
    with pytest.raises(ValueError, match="UTC offset"):
        board.mutate(
            "reminder.create",
            {"operation_id": "dst-ambig", "text": "Fall back", "at": "2026-11-01T01:30:00"},
        )
    # Spring-forward gap (2027-03-14 02:30 America/New_York)
    with pytest.raises(ValueError, match="UTC offset"):
        board.mutate(
            "reminder.create",
            {"operation_id": "dst-gap", "text": "Spring forward", "at": "2027-03-14T02:30:00"},
        )


def test_downtime_catchup_schedules_next_future_occurrence_only(tmp_path):
    path = tmp_path / "board.db"
    board = Board(path, "UTC")
    # Create a 60-second recurring reminder, then backdate it by 10 minutes as if
    # the gateway had been asleep for 10 intervals.
    reminder = board.mutate(
        "reminder.create",
        {"operation_id": "rec-1", "text": "Stretch", "every_seconds": 60},
    )
    old_id = reminder["id"]
    past = reminder["due"] - 660_000
    reminder["id"] = f"{reminder['series']}-{past}"
    reminder["due"] = past
    reminder["original"] = past
    reminder["schedule"]["anchor"] = past - 60_000
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DELETE FROM records WHERE id=?", (old_id,))
        db.execute(
            "INSERT INTO records VALUES(?,?,?)",
            (reminder["id"], "reminder", json.dumps(reminder)),
        )

    batch = board.claim()
    assert len(batch) == 1
    assert batch[0]["id"] == reminder["id"]

    # Only ONE future occurrence should be spawned — no backlog of past-due occurrences.
    active = board.read("reminders")
    assert len(active) == 2
    children = [r for r in active if r["id"] != reminder["id"]]
    assert len(children) == 1
    assert children[0]["due"] > int(datetime.now(timezone.utc).timestamp() * 1000)

    # A second immediate claim should find nothing else due.
    assert board.claim() == []


def test_reschedule_and_cancel_series(tmp_path):
    board = Board(tmp_path / "board.db", "UTC")
    first = board.mutate(
        "reminder.create",
        {"operation_id": "s-create", "text": "Standup", "every_seconds": 3600},
    )
    rescheduled = board.mutate(
        "reminder.reschedule",
        {
            "operation_id": "s-resched",
            "id": first["id"],
            "revision": first["revision"],
            "every_seconds": 7200,
        },
    )
    assert rescheduled["series"] != first["series"]
    assert len(board.read("reminders")) == 1
    assert len(board.read("history")) == 1

    board.mutate(
        "reminder.cancel",
        {
            "operation_id": "s-cancel",
            "id": rescheduled["id"],
            "revision": rescheduled["revision"],
        },
    )
    assert board.read("reminders") == []
    assert len(board.read("history")) == 2


@pytest.mark.asyncio
async def test_board_tool_authority_and_operations(tmp_path):
    board = Board(tmp_path / "board.db", "UTC")
    revoked = False

    async def still_owner() -> bool:
        return not revoked

    grants = {"owner-token-1": ("chat-1", still_owner)}
    notes_tool = BoardTool(board, grants, "notes")
    reminders_tool = BoardTool(board, grants, "reminders")

    # Outside any request context -> unavailable
    assert not notes_tool.available_for_request()

    # Non-websocket channel -> unavailable
    tg_ctx = RequestContext(
        channel="telegram",
        chat_id="chat-1",
        metadata={WEBSOCKET_TURN_OWNER_METADATA_KEY: "owner-token-1"},
        source_state=_make_source_state(),
        tool_execution=_make_exec_id("exec-tg"),
    )
    with request_context(tg_ctx):
        assert not notes_tool.available_for_request()
        res = await notes_tool.execute(action="list")
        assert "owner chat" in res

    # Mismatched chat_id -> unavailable
    wrong_chat_ctx = RequestContext(
        channel="websocket",
        chat_id="chat-other",
        metadata={WEBSOCKET_TURN_OWNER_METADATA_KEY: "owner-token-1"},
        source_state=_make_source_state("websocket:chat-other"),
        tool_execution=_make_exec_id("exec-other"),
    )
    with request_context(wrong_chat_ctx):
        assert not notes_tool.available_for_request()

    # Valid owner context -> create, search, delete note; create, list (with local_time), complete, history reminder
    def make_owner_ctx(exec_id: str, tool_name: str = "notes") -> RequestContext:
        return RequestContext(
            channel="websocket",
            chat_id="chat-1",
            metadata={WEBSOCKET_TURN_OWNER_METADATA_KEY: "owner-token-1"},
            source_state=_make_source_state("websocket:chat-1"),
            tool_execution=_make_exec_id(exec_id, tool_name),
        )

    with request_context(make_owner_ctx("exec-1", "notes")):
        assert notes_tool.available_for_request()
        created = json.loads(await notes_tool.execute(action="create", title="Groceries", body="- [ ] Milk"))
        assert created["id"]
        assert created["link"].startswith("#/projects?notes=")

    with request_context(make_owner_ctx("exec-2", "notes")):
        deleted = json.loads(
            await notes_tool.execute(action="delete", id=created["id"], revision=created["revision"])
        )
        assert deleted["deleted"] is True
        assert "link" not in deleted

    with request_context(make_owner_ctx("exec-3", "reminders")):
        rem = json.loads(
            await reminders_tool.execute(action="create", text="Call dentist", in_seconds=3600)
        )
        assert "local_time" in rem

        listed = json.loads(await reminders_tool.execute(action="list"))
        assert len(listed["matches"]) == 1
        assert "local_time" in listed["matches"][0]
        assert listed["matches"][0]["tz"] == "UTC"
        assert listed["matches"][0]["recurring"] is False

    with request_context(make_owner_ctx("exec-4", "reminders")):
        await reminders_tool.execute(action="complete", id=rem["id"], revision=rem["revision"])

        hist = json.loads(await reminders_tool.execute(action="history"))
        assert len(hist["matches"]) == 1
        assert hist["matches"][0]["state"] == "done"

        got = json.loads(await reminders_tool.execute(action="get", id=rem["id"]))
        assert got["id"] == rem["id"]
        assert "local_time" in got

        # Live revocation denies further calls
        revoked = True
        denied = await notes_tool.execute(action="list")
        assert "expired" in denied


@pytest.mark.asyncio
async def test_ws_http_board_auth_conflict_and_notice_origin(tmp_path):
    from kohaku.webui.ws_http import (
        _WEBUI_MUTATION_PAYLOAD_ATTR,
        _WEBUI_MUTATION_REQUEST_ATTR,
        GatewayHTTPHandler,
    )

    board = Board(tmp_path / "board.db", "UTC")
    state = _make_source_state("websocket:chat-1", generation=2)

    class FakeSessionManager:
        def __init__(self, current_state: SourceState | None):
            self.current_state = current_state

        def read_existing_canonical_source(self, key: str, header_only: bool = False):
            if self.current_state and key == self.current_state.session_key:
                return (None, SimpleNamespace(state=self.current_state))
            return None

    sm = FakeSessionManager(state)
    handler = GatewayHTTPHandler.__new__(GatewayHTTPHandler)
    handler.board = board
    handler.session_manager = sm  # type: ignore[assignment]
    handler.check_api_token = lambda _req: True  # type: ignore[method-assign]

    local_conn = SimpleNamespace()
    non_owner_mobile_conn = SimpleNamespace(
        mobile_identity=SimpleNamespace(installation_id="inst-1", scopes=("chat.read",))
    )

    def make_req(path: str, payload: dict | None = None, ws_mutation: bool = False):
        req = SimpleNamespace(path=path, headers={})
        if payload is not None:
            setattr(req, _WEBUI_MUTATION_PAYLOAD_ATTR, payload)
        if ws_mutation:
            setattr(req, _WEBUI_MUTATION_REQUEST_ATTR, True)
        return req

    # Non-owner mobile client gets 403
    resp = await handler._board_request(non_owner_mobile_conn, make_req("/api/board?kind=notes"), "/api/board")
    assert resp.status_code == 403

    # Direct HTTP POST without WS mutation flag gets 405
    resp = await handler._board_request(
        local_conn,
        make_req("/api/board/change", {"action": "note.create", "operation_id": "op1", "body": "hi"}, ws_mutation=False),
        "/api/board/change",
    )
    assert resp.status_code == 405

    # Create note via WS mutation, then trigger 409 conflict and verify `current` is returned
    created = board.mutate("note.create", {"operation_id": "op-c", "body": "v1"})
    updated = board.mutate(
        "note.update",
        {"operation_id": "op-u", "id": created["id"], "revision": 1, "body": "v2"},
    )
    conflict_resp = await handler._board_request(
        local_conn,
        make_req(
            "/api/board/change",
            {
                "action": "note.update",
                "operation_id": "op-stale",
                "id": created["id"],
                "revision": 1,
                "body": "stale",
            },
            ws_mutation=True,
        ),
        "/api/board/change",
    )
    assert conflict_resp.status_code == 409
    conflict_body = json.loads(conflict_resp.body)
    assert conflict_body["current"] == updated

    # Notices filter by exact source origin (generation mismatch hides notice)
    rem = board.mutate(
        "reminder.create",
        {"operation_id": "op-r", "text": "Ping", "in_seconds": 1},
        source=origin(state),
    )
    # Force due & claim so fired is set
    with closing(sqlite3.connect(board.path)) as db, db:
        rem["due"] = 1
        db.execute("UPDATE records SET data=? WHERE id=?", (json.dumps(rem), rem["id"]))
    assert len(board.claim()) == 1

    ok_notices = await handler._board_request(
        local_conn,
        make_req("/api/board?kind=notices&session=websocket:chat-1"),
        "/api/board",
    )
    assert ok_notices.status_code == 200
    assert len(json.loads(ok_notices.body)["items"]) == 1

    # After session reset (new generation), notice is suppressed and source link is stripped
    sm.current_state = _make_source_state("websocket:chat-1", generation=3)
    reset_notices = await handler._board_request(
        local_conn,
        make_req("/api/board?kind=notices&session=websocket:chat-1"),
        "/api/board",
    )
    assert json.loads(reset_notices.body)["items"] == []

    rems_resp = await handler._board_request(
        local_conn,
        make_req("/api/board?kind=reminders"),
        "/api/board",
    )
    items = json.loads(rems_resp.body)["items"]
    assert len(items) == 1
    assert "source" not in items[0]
