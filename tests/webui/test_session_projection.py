from unittest.mock import MagicMock

import pytest

from kohaku.providers.base import LLMUsage
from kohaku.session.model_selection import SESSION_MODEL_PRESET_METADATA_KEY
from kohaku.session.recovery import RECOVERY_METADATA_KEY
from kohaku.webui.session_projection import WebUISessionProjection


def test_attach_fields_restore_session_runtime_metadata() -> None:
    usage = LLMUsage.reported(input_tokens=120, output_tokens=8, total_tokens=175)
    sessions = MagicMock()
    sessions.read_session_metadata.return_value = {
        "metadata": {
            SESSION_MODEL_PRESET_METADATA_KEY: "Deep Research",
            RECOVERY_METADATA_KEY: {
                "status": "recovered",
                "recovery_id": "recovery-1",
                "reason": "answer_restored",
            },
            "_last_usage": usage.to_dict(),
        }
    }

    projection = WebUISessionProjection(sessions)

    assert projection.attach_fields("websocket:chat-1") == {
        "stop_target": None,
        "model_preset": "Deep Research",
        "recovery_state": {
            "status": "recovered",
            "recovery_id": "recovery-1",
            "reason": "answer_restored",
        },
        "usage": usage.to_turn_dict(),
    }
    sessions.read_session_metadata.assert_called_once_with("websocket:chat-1")


def test_attach_fields_tolerate_missing_or_invalid_session_metadata() -> None:
    sessions = MagicMock()
    sessions.read_session_metadata.return_value = {
        "metadata": {SESSION_MODEL_PRESET_METADATA_KEY: 42}
    }
    log = MagicMock()
    projection = WebUISessionProjection(sessions, log=log)

    assert projection.attach_fields("websocket:invalid") == {"model_preset": None, "stop_target": None}
    log.warning.assert_called_once()
    assert WebUISessionProjection(None).attach_fields("websocket:missing") == {"model_preset": None, "stop_target": None}


def test_hydration_events_restore_goal_and_running_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sessions = MagicMock()
    sessions.read_session_metadata.return_value = {
        "metadata": {
            "goal_state": {
                "status": "active",
                "objective": "finish boundary split",
                "ui_summary": "Refactoring",
            }
        }
    }
    monkeypatch.setattr(
        "kohaku.webui.session_projection.websocket_turn_wall_started_at",
        lambda _chat_id: 42.5,
    )
    monkeypatch.setattr(
        "kohaku.webui.session_projection.websocket_turn_id",
        lambda _chat_id: "turn-1",
    )

    events = WebUISessionProjection(sessions).hydration_events(
        "websocket:chat-1",
        "chat-1",
    )

    assert events == (
        {
            "event": "goal_state",
            "chat_id": "chat-1",
            "goal_state": {
                "active": True,
                "status": "active",
                "ui_summary": "Refactoring",
                "objective": "finish boundary split",
            },
        },
        {
            "event": "goal_status",
            "chat_id": "chat-1",
            "status": "running",
            "started_at": 42.5,
            "turn_id": "turn-1",
        },
    )


def test_hydration_events_are_quiet_without_actionable_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sessions = MagicMock()
    sessions.read_session_metadata.return_value = {"metadata": {}}
    monkeypatch.setattr(
        "kohaku.webui.session_projection.websocket_turn_wall_started_at",
        lambda _chat_id: None,
    )

    assert WebUISessionProjection(sessions).hydration_events(
        "websocket:chat-1",
        "chat-1",
    ) == ()


def test_ordinary_checklist_reconnect_matches_running_turn(monkeypatch):
    sessions = MagicMock()
    items = [{"step": "Sort words", "status": "in_progress"}]
    sessions.read_session_metadata.return_value = {
        "metadata": {"plan_state": {"goal_id": None, "turn_id": "A", "items": items}},
    }
    projection = WebUISessionProjection(sessions)
    monkeypatch.setattr("kohaku.webui.session_projection.websocket_turn_wall_started_at",
                        lambda _chat_id: 42.5)
    for turn in ("A", "B"):
        monkeypatch.setattr("kohaku.webui.session_projection.websocket_turn_id",
                            lambda _chat_id, current=turn: current)
        events = projection.hydration_events("websocket:chat-1", "chat-1")
        snapshots = [event["goal_state"] for event in events if event["event"] == "goal_state"]
        if turn == "A":
            assert snapshots[0]["plan_turn_id"] == "A"
            assert snapshots[0]["plan"] == items
        else:
            assert snapshots == []
