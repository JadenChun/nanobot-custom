from datetime import datetime, timedelta, timezone

import pytest

from kohaku.board import Board


def test_note_persistence_retry_and_stale_revision(tmp_path):
    path = tmp_path / "board"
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

    with pytest.raises(ValueError):
        board.mutate("note.update", {**update, "operation_id": "stale", "body": "Old draft"})
    assert Board(path, "UTC").read("notes") == [latest]


def test_reminder_persists_until_completed(tmp_path):
    path = tmp_path / "board"
    at = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
    reminder = Board(path, "UTC").mutate(
        "reminder.create",
        {"operation_id": "create-reminder", "text": "Call Sam", "at": at},
    )
    board = Board(path, "UTC")
    assert board.read("reminders") == [reminder]
    board.mutate(
        "reminder.complete",
        {
            "operation_id": "complete-reminder",
            "id": reminder["id"],
            "revision": reminder["revision"],
        },
    )
    assert Board(path, "UTC").read("reminders") == []
